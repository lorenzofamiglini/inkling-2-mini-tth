"""
System 1 Decision Lab — Unified Core Library
============================================
Transforms local reasoning / agentic LLMs (Inkling 2 Mini looped transformer &
Ternary Bonsai 2.5 27B) into calibrated single-forward-pass System 1 decision
models with uncertainty-gated fallback to System 2 reasoning.

Architectural synthesis:
  - Cloudflare Clef (Apache 2.0): Frozen backbone + LoRA + JointSchemaHead
    (cross-attention evidence routing_layers + joint cross-field layers + Brier loss)
  - Fastino GLiDE (arXiv:2611.26509): Optional bidirectional full-attention unmasking,
    multi-teacher soft-target KL distillation (0.3 CE + 0.7 KL), recurrent depth,
    margin confidence (top1 - top2), and low-ECE calibration
  - Inkling 2 Mini (Thinking Machines Lab): Trained 3x looped core (layers 6-17)
    exploited via Loop-Trajectory Attention Fusion, per-loop early-exit probes,
    and Loop-Disagreement JSD(p^(t-1) || p^(t)) for System 2 fallback gating.

Supported output types (1..64 simultaneous questions per forward pass):
  - noul         : Bernoulli yes/no probability in [0, 1]
  - choice       : Mutually exclusive categorical softmax distribution
  - score        : Ordered rubric distribution + expected score + std (EMD-regularized)
  - multi_choice : Multi-label independent Bernoulli probabilities (tags/flags)
  - rank         : Candidate list ordering (ListNet / Plackett-Luce over logits)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

QUESTION_TYPES = ("noul", "choice", "score", "multi_choice", "rank")
QTYPE_TO_ID = {t: i for i, t in enumerate(QUESTION_TYPES)}


# ---------------------------------------------------------------------------
# 1. Configuration & Schema Data Structures
# ---------------------------------------------------------------------------

@dataclass
class LoopJointHeadConfig:
    """Mirrors Cloudflare/clef's joint_head_config.json with loop extensions."""

    hidden_size: int = 5120          # Qwen3.8 / Bonsai 2.5 = 5120; auto-set from backbone
    width: int = 1024                # Internal transformer working dimension
    routing_layers: int = 2          # Cross-attention layers (options -> state tokens)
    layers: int = 4                  # Joint cross-field self-attention layers
    heads: int = 16                  # Attention heads (width // heads = 64)
    feedforward: int = 4096          # SwiGLU/GELU FFN intermediate dimension
    dropout: float = 0.1
    max_questions: int = 64
    max_options_per_q: int = 32
    max_loops: int = 4               # Inkling 2 Mini: loops 1, 2, 3 + post-coda
    use_loop_fusion: bool = True     # Learned attention over loop trajectory
    use_loop_probes: bool = True     # Auxiliary per-loop logits for JSD / early-exit

    def to_clef_json(self) -> Dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "width": self.width,
            "routing_layers": self.routing_layers,
            "layers": self.layers,
            "heads": self.heads,
            "feedforward": self.feedforward,
        }


@dataclass
class EncodedQuestionMeta:
    name: str
    qtype: str
    option_keys: List[str]
    option_indices: List[int]        # Indices into flat option list for this record
    numeric_values: Optional[List[float]] = None  # For `score` rubrics


@dataclass
class EncodedRecord:
    """Single prefill sequence with token-level spans for state, questions, and options."""

    input_ids: torch.Tensor                  # [L]
    attention_mask: torch.Tensor             # [L]
    state_span: Tuple[int, int]              # (start_tok, end_tok)
    option_spans: List[Tuple[int, int]]      # [(s, e), ...] len = N_opt
    option_q_ids: List[int]                  # Question index (0..Q-1) for each option
    option_qtype_ids: List[int]              # Question type ID for each option
    option_pos_ids: List[int]                # Position within question (ordinal for score)
    questions: List[EncodedQuestionMeta]
    raw_prompt: str = ""
    targets: Optional[Dict[str, Any]] = None
    teacher_soft: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# 2. Schema Record Encoder (Clef / Jev Compatible + Extended Output Types)
# ---------------------------------------------------------------------------

class SchemaRecordEncoder:
    """
    Formats a Clef/Jev-style decision record:
      {
        "state": <str | dict>,
        "questions": {
          "is_urgent": {"type": "noul", "instructions": "..."},
          "team": {"type": "choice", "instructions": "...", "criteria": {"billing": "...", ...}},
          "severity": {"type": "score", "instructions": "...", "scale": {"1": "Low", ..., "5": "Critical"}},
          "flags": {"type": "multi_choice", "instructions": "...", "criteria": {"pii": "...", "abuse": "..."}},
          "tool_order": {"type": "rank", "instructions": "...", "criteria": {"search": "...", "sql": "..."}}
        }
      }
    into a single prefill-only token sequence with exact token spans for every
    state, question, and option so the JointSchemaHead can pool & route evidence.
    """

    def __init__(self, tokenizer: Any, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _serialize_state(self, state: Any) -> str:
        if isinstance(state, str):
            return state
        return json.dumps(state, ensure_ascii=False, indent=2)

    def _normalize_options(self, q_name: str, q_spec: Dict[str, Any]) -> Tuple[List[Tuple[str, str]], Optional[List[float]]]:
        qtype = q_spec["type"]
        if qtype == "noul":
            # 2-pole contrastive anchors (Clef/GLiDE style) so joint_layers compares No vs Yes symmetrically
            return [
                ("no", "No / False — the statement is not supported by the state"),
                ("yes", "Yes / True — the statement is supported by the state"),
            ], None

        if qtype == "score":
            scale = q_spec.get("scale") or q_spec.get("criteria")
            if isinstance(scale, dict):
                items = [(str(k), str(v)) for k, v in scale.items()]
            elif isinstance(scale, list):
                items = [(str(i + 1), str(v)) for i, v in enumerate(scale)]
            else:
                items = [(str(i), f"Level {i}") for i in range(1, 6)]
            num_vals: List[float] = []
            for idx, (k, _) in enumerate(items):
                try:
                    num_vals.append(float(k))
                except ValueError:
                    num_vals.append(float(idx + 1))
            return items, num_vals

        # choice / multi_choice / rank
        criteria = q_spec.get("criteria") or q_spec.get("options")
        if isinstance(criteria, dict):
            return [(str(k), str(v)) for k, v in criteria.items()], None
        if isinstance(criteria, list):
            return [(str(v), str(v)) for v in criteria], None
        raise ValueError(f"Question '{q_name}' of type '{qtype}' requires 'criteria' or 'options'.")

    def _char_span_to_tok_span(
        self,
        offsets: Sequence[Tuple[int, int]],
        char_start: int,
        char_end: int,
        seq_len: int,
        strict: bool = False,
    ) -> Tuple[int, int]:
        tok_start = None
        tok_end = None
        for i, (s, e) in enumerate(offsets):
            if s == e == 0 and i > 0:
                continue
            if tok_start is None and e > char_start:
                tok_start = i
            if s < char_end:
                tok_end = i + 1
        if tok_start is None or tok_end is None or tok_end <= tok_start:
            if strict:
                raise ValueError(
                    f"Option span [{char_start}, {char_end}) truncated out of max_length={self.max_length}; "
                    "increase max_length or shorten [STATE]."
                )
            # Safe fallback to last valid token for non-strict state spans
            fallback = max(0, seq_len - 1)
            return (fallback, seq_len)
        return (tok_start, min(tok_end, seq_len))

    def _tok_len(self, text: str) -> int:
        try:
            out = self.tokenizer(text, add_special_tokens=False)
            ids = out["input_ids"]
        except TypeError:
            out = self.tokenizer(text, truncation=False)
            ids = out["input_ids"]
        if hasattr(ids, "shape"):
            return int(ids.shape[-1])
        if ids and isinstance(ids[0], list):
            return len(ids[0])
        return len(ids)

    def _truncate_state_to_budget(self, state_str: str, state_budget_toks: int, has_reasoning: bool) -> str:
        cur_toks = self._tok_len(state_str)
        if cur_toks <= state_budget_toks:
            return state_str
        # Approximate char budget proportionally with a safety margin, then verify token budget
        ratio = max(0.05, (state_budget_toks * 0.90) / max(1, cur_toks))
        keep_chars = max(64, int(len(state_str) * ratio))
        for _ in range(6):
            if has_reasoning:
                head_c = max(32, keep_chars // 3)
                tail_c = max(32, keep_chars - head_c)
                cand = state_str[:head_c] + "\n...[truncated]...\n" + state_str[-tail_c:]
            else:
                cand = state_str[:keep_chars] + "\n...[truncated]..."
            if self._tok_len(cand) <= state_budget_toks or keep_chars <= 64:
                return cand
            keep_chars = max(64, int(keep_chars * 0.80))
        return cand

    def encode(
        self,
        record: Dict[str, Any],
        targets: Optional[Dict[str, Any]] = None,
        teacher_soft: Optional[Dict[str, Any]] = None,
    ) -> EncodedRecord:
        questions_dict: Dict[str, Dict[str, Any]] = record["questions"]
        if len(questions_dict) == 0:
            raise ValueError("Record must define at least one question.")

        # 1. Build [SCHEMA] first so we know its exact token footprint and never truncate options
        schema_pieces: List[str] = ["\n[/STATE]\n[SCHEMA]\n"]
        schema_cursor = 0
        opt_char_spans_rel: List[Tuple[int, int]] = []
        option_q_ids: List[int] = []
        option_qtype_ids: List[int] = []
        option_pos_ids: List[int] = []
        q_metas: List[EncodedQuestionMeta] = []

        def s_append(text: str) -> Tuple[int, int]:
            nonlocal schema_cursor
            start = schema_cursor
            schema_pieces.append(text)
            schema_cursor += len(text)
            return (start, schema_cursor)

        schema_cursor = len(schema_pieces[0])
        for q_idx, (q_name, q_spec) in enumerate(questions_dict.items()):
            qtype = q_spec["type"]
            if qtype not in QTYPE_TO_ID:
                raise ValueError(f"Unsupported question type '{qtype}'. Expected one of {QUESTION_TYPES}.")
            qtype_id = QTYPE_TO_ID[qtype]
            instr = q_spec.get("instructions", q_name)
            options, num_vals = self._normalize_options(q_name, q_spec)

            s_append(f"<Q id={q_idx} type={qtype} name={q_name}> ")
            s_append(instr)
            s_append("\n")

            opt_indices: List[int] = []
            opt_keys: List[str] = []

            for pos_idx, (opt_key, opt_desc) in enumerate(options):
                s_append(f"  <OPT key={opt_key}> ")
                o_span = s_append(f"{opt_key}: {opt_desc}" if opt_desc != opt_key else opt_key)
                s_append(" </OPT>\n")
                opt_indices.append(len(opt_char_spans_rel))
                opt_keys.append(opt_key)
                opt_char_spans_rel.append(o_span)
                option_q_ids.append(q_idx)
                option_qtype_ids.append(qtype_id)
                option_pos_ids.append(pos_idx)

            s_append("</Q>\n")
            q_metas.append(
                EncodedQuestionMeta(
                    name=q_name,
                    qtype=qtype,
                    option_keys=opt_keys,
                    option_indices=opt_indices,
                    numeric_values=num_vals,
                )
            )

        s_append("[/SCHEMA]\n<|decide|>")
        schema_text = "".join(schema_pieces)
        schema_tok_len = self._tok_len(schema_text)

        # 2. Serialize & budget-truncate [STATE] only (never [SCHEMA])
        prefix = "<|system1_decision|>\n[STATE]\n"
        raw_state = self._serialize_state(record["state"])
        has_reasoning = isinstance(record["state"], dict) and (
            "reasoning_trace" in record["state"] or "system2_reasoning" in record["state"]
        )
        state_budget = max(32, self.max_length - schema_tok_len - self._tok_len(prefix) - 16)
        state_str = self._truncate_state_to_budget(raw_state, state_budget, has_reasoning=has_reasoning)

        state_start = len(prefix)
        state_end = state_start + len(state_str)
        state_char_span = (state_start, state_end)
        opt_char_spans = [(cs + state_end, ce + state_end) for (cs, ce) in opt_char_spans_rel]
        full_text = prefix + state_str + schema_text

        enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        offsets = enc["offset_mapping"][0].tolist()
        seq_len = int(input_ids.shape[0])

        state_tok_span = self._char_span_to_tok_span(offsets, state_char_span[0], state_char_span[1], seq_len, strict=False)
        opt_tok_spans = [
            self._char_span_to_tok_span(offsets, cs, ce, seq_len, strict=True)
            for (cs, ce) in opt_char_spans
        ]

        return EncodedRecord(
            input_ids=input_ids,
            attention_mask=attention_mask,
            state_span=state_tok_span,
            option_spans=opt_tok_spans,
            option_q_ids=option_q_ids,
            option_qtype_ids=option_qtype_ids,
            option_pos_ids=option_pos_ids,
            questions=q_metas,
            raw_prompt=full_text,
            targets=targets,
            teacher_soft=teacher_soft,
        )


def collate_encoded_records(
    records: List[EncodedRecord],
    pad_token_id: int = 0,
) -> Dict[str, Any]:
    """Pads token sequences into a batch while preserving per-record span metadata."""
    max_len = max(r.input_ids.shape[0] for r in records)
    bsz = len(records)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, r in enumerate(records):
        L = r.input_ids.shape[0]
        input_ids[i, :L] = r.input_ids
        attention_mask[i, :L] = r.attention_mask

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "records": records,
    }


# ---------------------------------------------------------------------------
# 3. Hybrid Loop-Aware JointSchemaHead (Clef + GLiDE + Inkling Loop Fusion)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        norm = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class EvidenceRoutingLayer(nn.Module):
    """Clef-style cross-attention block: option queries pull evidence from state tokens."""

    def __init__(self, width: int, heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q = RMSNorm(width)
        self.norm_kv = RMSNorm(width)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=width,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ff = RMSNorm(width)
        self.ffn = SwiGLUFFN(width, ff_dim, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_out, _ = self.cross_attn(
            query=self.norm_q(q),
            key=self.norm_kv(kv),
            value=self.norm_kv(kv),
            key_padding_mask=kv_key_padding_mask,
            need_weights=False,
        )
        q = q + attn_out
        q = q + self.ffn(self.norm_ff(q))
        return q


class JointFieldLayer(nn.Module):
    """Clef-style bidirectional cross-field transformer block across all schema options."""

    def __init__(self, width: int, heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm_attn = RMSNorm(width)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=width,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ff = RMSNorm(width)
        self.ffn = SwiGLUFFN(width, ff_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm_attn(x)
        attn_out, _ = self.self_attn(
            query=h,
            key=h,
            value=h,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm_ff(x))
        return x


class LoopTrajectoryFusion(nn.Module):
    """
    Fuses hidden states across Inkling 2 Mini's recurrent loop passes
    [B, T_loops, L, W] -> [B, L, W] via learned per-token gated attention
    plus a per-loop positional embedding.
    """

    def __init__(self, width: int, max_loops: int = 4):
        super().__init__()
        self.loop_pos_emb = nn.Embedding(max_loops, width)
        self.gate_proj = nn.Linear(width, 1)
        self.norm = RMSNorm(width)

    def forward(self, loop_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # loop_states: [B, T, L, W]
        B, T, L, W = loop_states.shape
        loop_ids = torch.arange(T, device=loop_states.device).clamp(max=self.loop_pos_emb.num_embeddings - 1)
        pos = self.loop_pos_emb(loop_ids).view(1, T, 1, W)
        enriched = self.norm(loop_states + pos)
        weights = torch.softmax(self.gate_proj(enriched), dim=1)  # [B, T, L, 1]
        fused = (enriched * weights).sum(dim=1)                   # [B, L, W]
        return fused, weights.squeeze(-1)


class AttentionSpanPooler(nn.Module):
    """Attention-weighted pooling over a variable-length token span [span_len, W] -> [W]."""

    def __init__(self, width: int):
        super().__init__()
        self.scorer = nn.Linear(width, 1)

    def forward(self, span_tokens: torch.Tensor) -> torch.Tensor:
        # span_tokens: [S, W]
        if span_tokens.shape[0] == 1:
            return span_tokens[0]
        w = torch.softmax(self.scorer(span_tokens), dim=0)  # [S, 1]
        return (span_tokens * w).sum(dim=0)


class LoopJointSchemaHead(nn.Module):
    """
    Unified Hybrid System 1 Decision Head:
      1. Projects backbone hidden states (hidden_size -> width)
      2. Fuses Inkling loop trajectory (if multi-loop states provided)
      3. Extracts attention-pooled option/question queries + type/group/ordinal embeddings
      4. Runs `routing_layers` cross-attention blocks over state tokens (Clef)
      5. Runs `layers` joint bidirectional cross-field blocks over all options (Clef)
      6. Emits 1 calibrated logit per option + per-loop auxiliary probe logits (Inkling/GLiDE)
    """

    def __init__(self, config: LoopJointHeadConfig):
        super().__init__()
        self.config = config
        W = config.width

        self.in_norm = RMSNorm(config.hidden_size)
        self.in_proj = nn.Linear(config.hidden_size, W, bias=False)

        self.loop_fusion = LoopTrajectoryFusion(W, max_loops=config.max_loops) if config.use_loop_fusion else None
        self.span_pool = AttentionSpanPooler(W)

        self.qtype_emb = nn.Embedding(len(QUESTION_TYPES), W)
        self.qgroup_emb = nn.Embedding(config.max_questions, W)
        self.opt_pos_emb = nn.Embedding(config.max_options_per_q, W)

        self.routing_layers = nn.ModuleList([
            EvidenceRoutingLayer(W, config.heads, config.feedforward, config.dropout)
            for _ in range(config.routing_layers)
        ])
        self.joint_layers = nn.ModuleList([
            JointFieldLayer(W, config.heads, config.feedforward, config.dropout)
            for _ in range(config.layers)
        ])

        self.out_norm = RMSNorm(W)
        self.score_proj = nn.Linear(W, 1)

        # Lightweight shared probe applied to individual loop states for JSD / early-exit
        self.loop_probe = (
            nn.Sequential(RMSNorm(W), nn.Linear(W, W // 2), nn.SiLU(), nn.Linear(W // 2, 1))
            if config.use_loop_probes
            else None
        )

        # Learnable log-temperatures per question type for post-hoc calibration
        self.log_temperatures = nn.Parameter(torch.zeros(len(QUESTION_TYPES)))

    def get_temperature(self, qtype: str) -> torch.Tensor:
        return torch.exp(self.log_temperatures[QTYPE_TO_ID[qtype]]).clamp(0.1, 10.0)

    def _run_head_single_pass(
        self,
        proj_states: torch.Tensor,  # [B, L, W]
        records: List[EncodedRecord],
    ) -> List[torch.Tensor]:
        """Runs routing + joint layers for a batch and returns list of [N_opt_i] logits."""
        device = proj_states.device
        dtype = proj_states.dtype
        B = len(records)

        state_list: List[torch.Tensor] = []
        opt_list: List[torch.Tensor] = []

        L = proj_states.shape[1]
        score_qtype_id = QTYPE_TO_ID["score"]
        for b, rec in enumerate(records):
            s0, s1 = rec.state_span
            s0 = min(max(0, s0), L - 1)
            s1 = max(s0 + 1, min(s1, L))
            state_tokens = proj_states[b, s0:s1, :]  # [S_b, W]
            state_list.append(state_tokens)

            pooled_opts: List[torch.Tensor] = []
            for o_idx, (o0, o1) in enumerate(rec.option_spans):
                o0 = min(max(0, o0), L - 1)
                o1 = max(o0 + 1, min(o1, L))
                span_slice = proj_states[b, o0:o1, :]
                # Combine attention-pooled span + last token (captures causal summary cleanly)
                vec = 0.5 * (self.span_pool(span_slice) + span_slice[-1])
                q_id = min(rec.option_q_ids[o_idx], self.config.max_questions - 1)
                qt_id = rec.option_qtype_ids[o_idx]
                vec = (
                    vec
                    + self.qtype_emb(torch.tensor(qt_id, device=device))
                    + self.qgroup_emb(torch.tensor(q_id, device=device))
                )
                # Apply positional embedding ONLY to ordinal `score` rubrics (preserves AA-Symmetry for choice/rank/multi/noul!)
                if qt_id == score_qtype_id:
                    pos_id = min(rec.option_pos_ids[o_idx], self.config.max_options_per_q - 1)
                    vec = vec + self.opt_pos_emb(torch.tensor(pos_id, device=device))
                pooled_opts.append(vec)
            opt_list.append(torch.stack(pooled_opts, dim=0))  # [N_opt_b, W]

        max_s = max(t.shape[0] for t in state_list)
        max_o = max(t.shape[0] for t in opt_list)
        W = proj_states.shape[-1]

        state_pad = torch.zeros((B, max_s, W), device=device, dtype=dtype)
        state_mask = torch.ones((B, max_s), device=device, dtype=torch.bool)  # True = pad
        opt_pad = torch.zeros((B, max_o, W), device=device, dtype=dtype)
        opt_mask = torch.ones((B, max_o), device=device, dtype=torch.bool)

        for b in range(B):
            ls = state_list[b].shape[0]
            lo = opt_list[b].shape[0]
            state_pad[b, :ls] = state_list[b]
            state_mask[b, :ls] = False
            opt_pad[b, :lo] = opt_list[b]
            opt_mask[b, :lo] = False

        h = opt_pad
        for r_layer in self.routing_layers:
            h = r_layer(h, state_pad, kv_key_padding_mask=state_mask)

        for j_layer in self.joint_layers:
            h = j_layer(h, key_padding_mask=opt_mask)

        logits_pad = self.score_proj(self.out_norm(h)).squeeze(-1)  # [B, max_o]
        return [logits_pad[b, : opt_list[b].shape[0]] for b in range(B)]

    def _run_loop_probes(
        self,
        proj_loops: torch.Tensor,  # [B, T, L, W]
        records: List[EncodedRecord],
    ) -> List[List[torch.Tensor]]:
        """Computes lightweight per-loop option logits: [B][T] -> Tensor[N_opt_b]."""
        if self.loop_probe is None:
            return []
        B, T, L, _ = proj_loops.shape
        all_batch_loops: List[List[torch.Tensor]] = []
        for b, rec in enumerate(records):
            per_loop_logits: List[torch.Tensor] = []
            for t in range(T):
                pooled = []
                for o0, o1 in rec.option_spans:
                    o0 = min(max(0, o0), L - 1)
                    o1 = max(o0 + 1, min(o1, L))
                    pooled.append(self.span_pool(proj_loops[b, t, o0:o1, :]))
                opts_t = torch.stack(pooled, dim=0)  # [N_opt, W]
                per_loop_logits.append(self.loop_probe(opts_t).squeeze(-1))
            all_batch_loops.append(per_loop_logits)
        return all_batch_loops

    def forward(
        self,
        hidden_states: torch.Tensor,
        records: List[EncodedRecord],
        loop_hidden_states: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Args:
            hidden_states: [B, L, D] final backbone hidden states
            records: list of EncodedRecord of length B
            loop_hidden_states: optional [B, T_loops, L, D] intermediate loop states
                                (e.g., Inkling 2 Mini passes 1, 2, 3 + post-coda)
        Returns:
            dict with:
              - option_logits: List[Tensor[N_opt_b]]
              - loop_option_logits: Optional[List[List[Tensor[N_opt_b]]]]
              - loop_weights: Optional[Tensor[B, T, L]]
        """
        loop_weights = None
        loop_option_logits = None
        target_dtype = self.in_proj.weight.dtype

        if loop_hidden_states is not None and self.loop_fusion is not None:
            loop_hidden_states = loop_hidden_states.to(dtype=target_dtype)
            B, T, L, D = loop_hidden_states.shape
            proj_loops = self.in_proj(self.in_norm(loop_hidden_states.reshape(B * T, L, D))).reshape(B, T, L, -1)
            fused, loop_weights = self.loop_fusion(proj_loops)
            if self.loop_probe is not None:
                loop_option_logits = self._run_loop_probes(proj_loops, records)
            proj_states = fused
        else:
            hidden_states = hidden_states.to(dtype=target_dtype)
            proj_states = self.in_proj(self.in_norm(hidden_states))

        option_logits = self._run_head_single_pass(proj_states, records)
        return {
            "option_logits": option_logits,
            "loop_option_logits": loop_option_logits,
            "loop_weights": loop_weights,
        }

    def warm_start_from_clef_safetensors(self, safetensors_path: str) -> Dict[str, List[str]]:
        """
        Loads compatible weights from Cloudflare/clef's joint_head.safetensors
        with non-strict matching, reporting matched vs newly initialized keys.
        """
        from safetensors.torch import load_file

        src_sd = load_file(safetensors_path)
        dst_sd = self.state_dict()
        matched = []
        skipped = []
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k] = v.to(dst_sd[k].dtype)
                matched.append(k)
            else:
                skipped.append(k)
        self.load_state_dict(dst_sd, strict=False)
        return {"matched": matched, "skipped": skipped}


# ---------------------------------------------------------------------------
# 4. Structured Decoding & Uncertainty Metrics (Margin, Entropy, Loop JSD)
# ---------------------------------------------------------------------------

def _binary_entropy(p: float, eps: float = 1e-7) -> float:
    p = min(max(p, eps), 1.0 - eps)
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / math.log(2.0))


def _normalized_entropy(probs: torch.Tensor, eps: float = 1e-7) -> float:
    K = probs.numel()
    if K <= 1:
        return 0.0
    p = probs.clamp(min=eps)
    h = -(p * p.log()).sum().item()
    return float(h / math.log(K))


def _top1_minus_top2(probs: torch.Tensor) -> float:
    if probs.numel() == 1:
        p = float(probs.item())
        return abs(2.0 * p - 1.0)
    vals, _ = torch.topk(probs, k=2)
    return float((vals[0] - vals[1]).item())


def _js_divergence(p: torch.Tensor, q: torch.Tensor, is_binary: bool = False, eps: float = 1e-7) -> float:
    """Bounded Jensen-Shannon divergence in [0, 1] (base-2 log)."""
    if is_binary:
        p_vec = torch.stack([1.0 - p, p], dim=-1)
        q_vec = torch.stack([1.0 - q, q], dim=-1)
    else:
        p_vec, q_vec = p, q
    p_vec = p_vec.clamp(min=eps)
    q_vec = q_vec.clamp(min=eps)
    m = 0.5 * (p_vec + q_vec)
    kl_pm = (p_vec * (p_vec / m).log()).sum(dim=-1)
    kl_qm = (q_vec * (q_vec / m).log()).sum(dim=-1)
    jsd = 0.5 * (kl_pm + kl_qm) / math.log(2.0)
    return float(jsd.mean().item())


def decode_record_predictions(
    option_logits: torch.Tensor,
    record: EncodedRecord,
    head: LoopJointSchemaHead,
    loop_option_logits: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Converts flat option logits into typed System 1 JSON + uncertainty telemetry."""
    decisions: Dict[str, Any] = {}
    margins: List[float] = []
    entropies: List[float] = []
    loop_jsds: List[float] = []

    for q_meta in record.questions:
        idx = torch.tensor(q_meta.option_indices, device=option_logits.device, dtype=torch.long)
        temp = head.get_temperature(q_meta.qtype)
        q_logits = option_logits[idx].float() / temp.float()

        # Optional loop-disagreement between last two loop passes
        q_jsd = 0.0
        if loop_option_logits is not None and len(loop_option_logits) >= 2:
            prev_l = loop_option_logits[-2][idx].float() / temp.float()
            last_l = loop_option_logits[-1][idx].float() / temp.float()
            if q_meta.qtype == "multi_choice":
                q_jsd = _js_divergence(torch.sigmoid(prev_l), torch.sigmoid(last_l), is_binary=True)
            else:
                q_jsd = _js_divergence(torch.softmax(prev_l, dim=-1), torch.softmax(last_l, dim=-1), is_binary=False)
            loop_jsds.append(q_jsd)

        if q_meta.qtype == "noul":
            # 2-pole contrastive softmax: index 0 = no, index 1 = yes
            probs = torch.softmax(q_logits, dim=-1)
            prob = float(probs[1].item())
            conf = abs(2.0 * prob - 1.0)
            ent = _binary_entropy(prob)
            decisions[q_meta.name] = {
                "type": "noul",
                "value": prob >= 0.5,
                "prob": round(prob, 4),
                "confidence": round(conf, 4),
                "entropy": round(ent, 4),
                "loop_jsd": round(q_jsd, 4),
            }
            margins.append(conf)
            entropies.append(ent)

        elif q_meta.qtype == "choice":
            probs = torch.softmax(q_logits, dim=-1)
            best_i = int(probs.argmax().item())
            conf = _top1_minus_top2(probs)
            ent = _normalized_entropy(probs)
            decisions[q_meta.name] = {
                "type": "choice",
                "choice": q_meta.option_keys[best_i],
                "probs": {k: round(float(p), 4) for k, p in zip(q_meta.option_keys, probs.tolist())},
                "confidence": round(conf, 4),
                "entropy": round(ent, 4),
                "loop_jsd": round(q_jsd, 4),
            }
            margins.append(conf)
            entropies.append(ent)

        elif q_meta.qtype == "score":
            probs = torch.softmax(q_logits, dim=-1)
            vals = torch.tensor(q_meta.numeric_values or list(range(1, len(q_meta.option_keys) + 1)), device=probs.device)
            expected = float((probs * vals).sum().item())
            var = float((probs * (vals - expected).pow(2)).sum().item())
            std = math.sqrt(max(var, 0.0))
            val_range = max(1.0, float((vals.max() - vals.min()).item()))
            # Ordinal confidence: 1 - normalized dispersion (far better calibrated than top1-top2 on 5-point scales!)
            ordinal_conf = max(0.0, min(1.0, 1.0 - (2.0 * std / val_range)))
            best_i = int(probs.argmax().item())
            ent = _normalized_entropy(probs)
            decisions[q_meta.name] = {
                "type": "score",
                "expected_score": round(expected, 4),
                "std": round(std, 4),
                "best_level": q_meta.option_keys[best_i],
                "probs": {k: round(float(p), 4) for k, p in zip(q_meta.option_keys, probs.tolist())},
                "confidence": round(ordinal_conf, 4),
                "entropy": round(ent, 4),
                "loop_jsd": round(q_jsd, 4),
            }
            margins.append(ordinal_conf)
            entropies.append(ent)

        elif q_meta.qtype == "multi_choice":
            probs = torch.sigmoid(q_logits)
            selected = [k for k, p in zip(q_meta.option_keys, probs.tolist()) if p >= 0.5]
            confs = [abs(2.0 * float(p) - 1.0) for p in probs.tolist()]
            ents = [_binary_entropy(float(p)) for p in probs.tolist()]
            min_conf = min(confs) if confs else 1.0
            max_ent = max(ents) if ents else 0.0
            decisions[q_meta.name] = {
                "type": "multi_choice",
                "selected": selected,
                "probs": {k: round(float(p), 4) for k, p in zip(q_meta.option_keys, probs.tolist())},
                "confidence": round(min_conf, 4),
                "entropy": round(max_ent, 4),
                "loop_jsd": round(q_jsd, 4),
            }
            margins.append(min_conf)
            entropies.append(max_ent)

        elif q_meta.qtype == "rank":
            probs = torch.softmax(q_logits, dim=-1)
            order = torch.argsort(q_logits, descending=True).tolist()
            conf = _top1_minus_top2(probs)
            ent = _normalized_entropy(probs)
            decisions[q_meta.name] = {
                "type": "rank",
                "ranking": [q_meta.option_keys[i] for i in order],
                "scores": {k: round(float(s), 4) for k, s in zip(q_meta.option_keys, q_logits.tolist())},
                "probs": {k: round(float(p), 4) for k, p in zip(q_meta.option_keys, probs.tolist())},
                "confidence": round(conf, 4),
                "entropy": round(ent, 4),
                "loop_jsd": round(q_jsd, 4),
            }
            margins.append(conf)
            entropies.append(ent)

    return {
        "decisions": decisions,
        "uncertainty": {
            "min_margin_confidence": round(min(margins) if margins else 1.0, 4),
            "max_normalized_entropy": round(max(entropies) if entropies else 0.0, 4),
            "max_loop_jsd": round(max(loop_jsds) if loop_jsds else 0.0, 4),
        },
    }


# ---------------------------------------------------------------------------
# 5. Hybrid GLiDE + Clef Calibration & Distillation Loss
# ---------------------------------------------------------------------------

class System1CalibratedLoss(nn.Module):
    """
    Combines:
      - GLiDE: 0.3 * Hard Task Loss + 0.7 * Teacher Soft-Target KL Distillation
      - Clef : Brier Calibration Loss + Label Smoothing
      - Ordinal EMD penalty for `score` rubrics
      - ListNet / Plackett-Luce loss for `rank`
      - Optional deep supervision across Inkling intermediate loop probes
    """

    def __init__(
        self,
        alpha_hard: float = 0.30,
        beta_kl: float = 0.70,
        gamma_brier: float = 0.25,
        ordinal_emd_weight: float = 0.20,
        loop_aux_weight: float = 0.10,
        label_smoothing: float = 0.03,
        distill_temperature: float = 1.5,
    ):
        super().__init__()
        self.alpha_hard = alpha_hard
        self.beta_kl = beta_kl
        self.gamma_brier = gamma_brier
        self.ordinal_emd_weight = ordinal_emd_weight
        self.loop_aux_weight = loop_aux_weight
        self.label_smoothing = label_smoothing
        self.distill_temperature = distill_temperature

    def _plackett_luce_loss(self, logits: torch.Tensor, target_order: List[int]) -> torch.Tensor:
        """Top-down Plackett-Luce negative log-likelihood for ranking."""
        ordered_logits = logits[torch.tensor(target_order, device=logits.device, dtype=torch.long)]
        # logsumexp of suffix at each position
        n = ordered_logits.shape[0]
        losses = []
        for i in range(n - 1):
            losses.append(torch.logsumexp(ordered_logits[i:], dim=0) - ordered_logits[i])
        return torch.stack(losses).mean() if losses else ordered_logits.sum() * 0.0

    def _question_loss(
        self,
        q_logits: torch.Tensor,
        q_meta: EncodedQuestionMeta,
        target: Any,
        soft_target: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = q_logits.device
        q_logits = q_logits.float()
        qtype = q_meta.qtype
        zero = q_logits.sum() * 0.0
        kl_loss = zero
        brier_loss = zero

        if qtype == "noul":
            # 2-pole contrastive softmax: index 0 = no, index 1 = yes
            y_idx = 1 if bool(target) else 0
            y_tensor = torch.tensor(y_idx, device=device, dtype=torch.long)
            hard_loss = F.cross_entropy(q_logits.unsqueeze(0), y_tensor.unsqueeze(0), label_smoothing=self.label_smoothing)
            probs = torch.softmax(q_logits, dim=-1)
            one_hot = F.one_hot(y_tensor, num_classes=2).float()
            brier_loss = (probs - one_hot).pow(2).sum()
            if soft_target is not None:
                p_yes = float(soft_target)
                p_t = torch.tensor([1.0 - p_yes, p_yes], device=device).clamp(1e-5, 1.0 - 1e-5)
                if self.distill_temperature != 1.0:
                    p_t = p_t.pow(1.0 / self.distill_temperature)
                    p_t = p_t / p_t.sum().clamp(min=1e-6)
                log_p_s = F.log_softmax(q_logits / self.distill_temperature, dim=-1)
                kl_loss = F.kl_div(log_p_s, p_t, reduction="sum") * (self.distill_temperature ** 2)

        elif qtype == "multi_choice":
            if isinstance(target, dict):
                y_vec = torch.tensor([float(bool(target.get(k, False))) for k in q_meta.option_keys], device=device)
            else:
                target_set = set(target)
                y_vec = torch.tensor([1.0 if k in target_set else 0.0 for k in q_meta.option_keys], device=device)
            y_smooth = y_vec * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            hard_loss = F.binary_cross_entropy_with_logits(q_logits, y_smooth)
            probs = torch.sigmoid(q_logits)
            brier_loss = (probs - y_vec).pow(2).mean()
            if soft_target is not None:
                p_t = torch.tensor([float(soft_target.get(k, 0.5)) for k in q_meta.option_keys], device=device).clamp(1e-5, 1.0 - 1e-5)
                p_s = torch.sigmoid(q_logits / self.distill_temperature).clamp(1e-5, 1.0 - 1e-5)
                kl_loss = (
                    p_t * (p_t / p_s).log() + (1.0 - p_t) * ((1.0 - p_t) / (1.0 - p_s)).log()
                ).mean() * (self.distill_temperature ** 2)

        elif qtype in ("choice", "score"):
            if isinstance(target, int):
                y_idx = target
            else:
                y_idx = q_meta.option_keys.index(str(target))
            y_tensor = torch.tensor(y_idx, device=device, dtype=torch.long)
            hard_loss = F.cross_entropy(q_logits.unsqueeze(0), y_tensor.unsqueeze(0), label_smoothing=self.label_smoothing)
            probs = torch.softmax(q_logits, dim=-1)
            one_hot = F.one_hot(y_tensor, num_classes=q_logits.shape[0]).float()
            brier_loss = (probs - one_hot).pow(2).sum()

            if qtype == "score" and self.ordinal_emd_weight > 0:
                cdf_pred = torch.cumsum(probs, dim=-1)
                cdf_true = torch.cumsum(one_hot, dim=-1)
                hard_loss = hard_loss + self.ordinal_emd_weight * (cdf_pred - cdf_true).pow(2).mean()

            if soft_target is not None:
                if isinstance(soft_target, dict):
                    p_t = torch.tensor([float(soft_target.get(k, 0.0)) for k in q_meta.option_keys], device=device)
                else:
                    p_t = torch.tensor(soft_target, device=device, dtype=torch.float32)
                p_t = (p_t / p_t.sum().clamp(min=1e-6)).clamp(min=1e-6)
                if self.distill_temperature != 1.0:
                    p_t = p_t.pow(1.0 / self.distill_temperature)
                    p_t = p_t / p_t.sum().clamp(min=1e-6)
                log_p_s = F.log_softmax(q_logits / self.distill_temperature, dim=-1)
                kl_loss = F.kl_div(log_p_s, p_t, reduction="sum") * (self.distill_temperature ** 2)

        elif qtype == "rank":
            # target: ordered list of option keys (best -> worst)
            order_indices = [q_meta.option_keys.index(str(k)) for k in target]
            hard_loss = self._plackett_luce_loss(q_logits, order_indices)
            probs = torch.softmax(q_logits, dim=-1)
            # Proper multiclass sum-Brier on top-1 probability
            top1 = F.one_hot(torch.tensor(order_indices[0], device=device), num_classes=q_logits.shape[0]).float()
            brier_loss = (probs - top1).pow(2).sum()
            if soft_target is not None:
                p_t = torch.tensor([float(soft_target.get(k, 0.0)) for k in q_meta.option_keys], device=device)
                p_t = (p_t / p_t.sum().clamp(min=1e-6)).clamp(min=1e-6)
                if self.distill_temperature != 1.0:
                    p_t = p_t.pow(1.0 / self.distill_temperature)
                    p_t = p_t / p_t.sum().clamp(min=1e-6)
                log_p_s = F.log_softmax(q_logits / self.distill_temperature, dim=-1)
                kl_loss = F.kl_div(log_p_s, p_t, reduction="sum") * (self.distill_temperature ** 2)
        else:
            raise ValueError(f"Unknown question type: {qtype}")

        return hard_loss, kl_loss, brier_loss

    def forward(
        self,
        head_out: Dict[str, Any],
        records: List[EncodedRecord],
    ) -> Dict[str, torch.Tensor]:
        option_logits_list = head_out["option_logits"]
        loop_logits_list = head_out.get("loop_option_logits")

        primary_terms, hard_terms, kl_terms, brier_terms, loop_terms = [], [], [], [], []

        for b, rec in enumerate(records):
            if not rec.targets:
                continue
            logits_b = option_logits_list[b]
            soft_map = rec.teacher_soft or {}

            for q_meta in rec.questions:
                if q_meta.name not in rec.targets:
                    continue
                idx = torch.tensor(q_meta.option_indices, device=logits_b.device, dtype=torch.long)
                q_logits = logits_b[idx]
                q_soft = soft_map.get(q_meta.name)
                h_l, k_l, br_l = self._question_loss(
                    q_logits, q_meta, rec.targets[q_meta.name], q_soft
                )
                hard_terms.append(h_l)
                kl_terms.append(k_l)
                brier_terms.append(br_l)
                # Apply 0.3 CE + 0.7 KL per question so hard-only items in a mixed batch keep 1.0x gradient!
                primary_terms.append((self.alpha_hard * h_l + self.beta_kl * k_l) if q_soft is not None else h_l)

                # Deep supervision on intermediate Inkling loop probes (increasing weights per loop)
                if loop_logits_list is not None and len(loop_logits_list) > b and self.loop_aux_weight > 0:
                    T = len(loop_logits_list[b])
                    for t_idx, l_logits in enumerate(loop_logits_list[b]):
                        weight_t = (t_idx + 1) / sum(range(1, T + 1))
                        lh, lk, lbr = self._question_loss(
                            l_logits[idx], q_meta, rec.targets[q_meta.name], q_soft
                        )
                        loop_total = (self.alpha_hard * lh + self.beta_kl * lk if q_soft is not None else lh) + self.gamma_brier * lbr
                        loop_terms.append(weight_t * loop_total)

        device = option_logits_list[0].device
        zero = torch.tensor(0.0, device=device)
        hard_mean = torch.stack(hard_terms).mean() if hard_terms else zero
        kl_mean = torch.stack(kl_terms).mean() if kl_terms else zero
        brier_mean = torch.stack(brier_terms).mean() if brier_terms else zero
        loop_mean = torch.stack(loop_terms).mean() if loop_terms else zero
        primary = torch.stack(primary_terms).mean() if primary_terms else zero
        total = primary + self.gamma_brier * brier_mean + self.loop_aux_weight * loop_mean

        return {
            "loss": total,
            "hard_loss": hard_mean.detach(),
            "kl_loss": kl_mean.detach(),
            "brier_loss": brier_mean.detach(),
            "loop_aux_loss": loop_mean.detach(),
        }


# ---------------------------------------------------------------------------
# 6. Post-Hoc Calibration (ECE + Temperature Scaling) & System 1 -> 2 Router
# ---------------------------------------------------------------------------

def compute_ece(confidences: Sequence[float], accuracies: Sequence[float], n_bins: int = 10) -> Dict[str, Any]:
    """Computes Expected Calibration Error (ECE) and reliability bin statistics."""
    n = len(confidences)
    if n == 0:
        return {"ece": 0.0, "bins": []}
    ece = 0.0
    bins_out = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idxs:
            bins_out.append({"bin": (lo, hi), "count": 0, "avg_conf": 0.0, "avg_acc": 0.0})
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(accuracies[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_conf - avg_acc)
        bins_out.append({
            "bin": (round(lo, 2), round(hi, 2)),
            "count": len(idxs),
            "avg_conf": round(avg_conf, 4),
            "avg_acc": round(avg_acc, 4),
        })
    return {"ece": round(ece, 4), "bins": bins_out}


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Computes average ranks (1-indexed) with exact tie handling (matches scipy.stats.rankdata)."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_r
        i = j
    return ranks


def compute_aurc_and_auroc(margins: Sequence[float], corrects: Sequence[float]) -> Tuple[float, float, float]:
    """
    Canonical tie-aware AURC, exact discrete oracle E-AURC, and tie-averaged error-detection AUROC.
    Handles tied confidence margins deterministically without inflation.
    """
    n = len(margins)
    if n == 0:
        return 0.0, 0.0, 0.5
    # Group by descending margin to compute tie-averaged expected risk at each coverage point
    pairs = sorted(zip(margins, corrects), key=lambda x: -float(x[0]))
    cum_err = 0.0
    risks: List[float] = []
    idx = 0
    while idx < n:
        j = idx + 1
        while j < n and pairs[j][0] == pairs[idx][0]:
            j += 1
        group_err = sum(1.0 - float(pairs[k][1]) for k in range(idx, j))
        group_len = j - idx
        for m_step in range(1, group_len + 1):
            expected_err = cum_err + (group_err * m_step / group_len)
            risks.append(expected_err / (idx + m_step))
        cum_err += group_err
        idx = j

    aurc = sum(risks) / n
    n_err = int(round(sum(1.0 - float(c) for c in corrects)))
    n_cor = n - n_err
    # Exact discrete oracle AURC (all n_cor correct items first, then n_err errors)
    oracle_risks = [
        (0.0 if k <= n_cor else (k - n_cor) / k)
        for k in range(1, n + 1)
    ]
    opt_aurc = sum(oracle_risks) / n
    e_aurc = aurc - opt_aurc

    # Error-detection AUROC using uncertainty = 1 - margin with exact average-rank tie handling
    errs = [1.0 - float(c) for c in corrects]
    uncs = [1.0 - float(m) for m in margins]
    n_pos = sum(1 for e in errs if e >= 0.5)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        auroc = 0.5
    else:
        ranks = _average_ranks(uncs)
        pos_rank_sum = sum(r for r, e in zip(ranks, errs) if e >= 0.5)
        auroc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(aurc), float(e_aurc), float(auroc)


def fit_temperature_scaling_nll(
    head: LoopJointSchemaHead,
    val_pairs: List[Tuple[EncodedRecord, torch.Tensor]],
    max_iter: int = 50,
    lr: float = 0.1,
) -> Dict[str, float]:
    """
    Fits per-type temperature scaling strictly against pure, unsmoothed NLL
    (zero label smoothing, zero Brier) on a dedicated calibration split.
    """
    head.eval()
    opt = torch.optim.LBFGS([head.log_temperatures], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        nll_terms: List[torch.Tensor] = []
        for rec, raw_logits in val_pairs:
            if not rec.targets:
                continue
            for q_meta in rec.questions:
                if q_meta.name not in rec.targets:
                    continue
                idx = torch.tensor(q_meta.option_indices, device=raw_logits.device, dtype=torch.long)
                scaled = raw_logits[idx].float() / head.get_temperature(q_meta.qtype)
                target = rec.targets[q_meta.name]
                if q_meta.qtype == "noul":
                    y = torch.tensor([1 if bool(target) else 0], device=scaled.device, dtype=torch.long)
                    nll_terms.append(F.cross_entropy(scaled.unsqueeze(0), y))
                elif q_meta.qtype in ("choice", "score"):
                    y_idx = target if isinstance(target, int) else q_meta.option_keys.index(str(target))
                    y = torch.tensor([y_idx], device=scaled.device, dtype=torch.long)
                    nll_terms.append(F.cross_entropy(scaled.unsqueeze(0), y))
                elif q_meta.qtype == "multi_choice":
                    if isinstance(target, dict):
                        y_vec = torch.tensor([float(bool(target.get(k, False))) for k in q_meta.option_keys], device=scaled.device)
                    else:
                        tset = set(target)
                        y_vec = torch.tensor([1.0 if k in tset else 0.0 for k in q_meta.option_keys], device=scaled.device)
                    nll_terms.append(F.binary_cross_entropy_with_logits(scaled, y_vec))
        tot = torch.stack(nll_terms).mean() if nll_terms else (head.log_temperatures.sum() * 0.0)
        tot.backward()
        return tot

    opt.step(_closure)
    return {qt: round(float(head.get_temperature(qt).item()), 4) for qt in QUESTION_TYPES}


@dataclass
class UncertaintyGateConfig:
    """Thresholds controlling System 1 acceptance vs System 2 (<think>) escalation."""

    min_margin_threshold: float = 0.35      # Escalate if question confidence < threshold
    max_entropy_threshold: float = 0.72     # Escalate if normalized entropy > threshold
    max_loop_jsd_threshold: float = 0.12    # Escalate if true Inkling loops disagree (JSD > threshold)
    enable_loop_jsd_gate: bool = True       # Set True for true looped backbones (Inkling 2 Mini)


class System1To2Router:
    """
    Executes single-pass System 1 decision inference and selectively escalates
    only uncertain or loop-unconverged questions to System 2 (<think> reasoning)
    while reusing the backbone's prefill KV cache when supported.
    """

    def __init__(
        self,
        backbone_adapter: Any,
        head: LoopJointSchemaHead,
        encoder: SchemaRecordEncoder,
        gate_config: Optional[UncertaintyGateConfig] = None,
    ):
        self.backbone = backbone_adapter
        self.head = head
        self.encoder = encoder
        self.gate = gate_config or UncertaintyGateConfig()

    def evaluate_gate(self, decisions: Dict[str, Any]) -> Tuple[bool, List[str], List[str], List[str]]:
        """
        Per-question selective gating:
          Returns (should_escalate, accepted_q_names, escalated_q_names, reasons)
        """
        accepted: List[str] = []
        escalated: List[str] = []
        reasons: List[str] = []

        for q_name, d in decisions.items():
            q_reasons: List[str] = []
            conf = float(d.get("confidence", 1.0))
            ent = float(d.get("entropy", 0.0))
            jsd = float(d.get("loop_jsd", 0.0))

            # Ordinal `score` and multi-label `multi_choice` naturally have slightly higher entropy
            eff_margin = self.gate.min_margin_threshold * (0.7 if d["type"] in ("score", "multi_choice") else 1.0)
            eff_entropy = min(0.95, self.gate.max_entropy_threshold + (0.15 if d["type"] in ("score", "multi_choice") else 0.0))

            if conf < eff_margin:
                q_reasons.append(f"{q_name}:low_conf({conf:.3f}<{eff_margin:.2f})")
            if ent > eff_entropy:
                q_reasons.append(f"{q_name}:high_ent({ent:.3f}>{eff_entropy:.2f})")
            if self.gate.enable_loop_jsd_gate and jsd > self.gate.max_loop_jsd_threshold:
                q_reasons.append(f"{q_name}:loop_jsd({jsd:.3f}>{self.gate.max_loop_jsd_threshold:.2f})")

            if q_reasons:
                escalated.append(q_name)
                reasons.extend(q_reasons)
            else:
                accepted.append(q_name)

        return (len(escalated) > 0, accepted, escalated, reasons)

    @staticmethod
    def _extract_distillation_soft(decisions: Dict[str, Any]) -> Dict[str, Any]:
        """Extracts GLiDE-compatible soft probability targets from calibrated decisions."""
        soft: Dict[str, Any] = {}
        for q_name, d in decisions.items():
            if d["type"] == "noul":
                soft[q_name] = float(d["prob"])
            elif "probs" in d:
                soft[q_name] = {str(k): float(v) for k, v in d["probs"].items()}
        return soft

    @torch.no_grad()
    def decide(
        self,
        record: Dict[str, Any],
        allow_system2_fallback: bool = True,
        system2_max_new_tokens: int = 256,
        think_then_head: bool = True,
    ) -> Dict[str, Any]:
        self.head.eval()
        enc_rec = self.encoder.encode(record)
        head_device = next(self.head.parameters()).device
        bb_device = getattr(self.backbone, "input_device", head_device)
        input_ids = enc_rec.input_ids.unsqueeze(0).to(bb_device)
        attention_mask = enc_rec.attention_mask.unsqueeze(0).to(bb_device)

        bb_out = self.backbone.prefill(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_cache=(allow_system2_fallback and not think_then_head),
        )
        head_out = self.head(
            hidden_states=bb_out["hidden_states"].to(head_device),
            records=[enc_rec],
            loop_hidden_states=bb_out["loop_hidden_states"].to(head_device) if bb_out.get("loop_hidden_states") is not None else None,
        )
        loop_logits = head_out["loop_option_logits"][0] if head_out.get("loop_option_logits") else None
        sys1 = decode_record_predictions(head_out["option_logits"][0], enc_rec, self.head, loop_logits)

        escalate, accepted_qs, escalated_qs, reasons = self.evaluate_gate(sys1["decisions"])
        final_decisions: Dict[str, Any] = {
            q_name: {**d, "source": "system_1"}
            for q_name, d in sys1["decisions"].items()
        }

        result: Dict[str, Any] = {
            "route": "system_1",
            "escalated": False,
            "accepted_by_system1": accepted_qs,
            "escalated_questions": escalated_qs,
            "escalation_reasons": reasons,
            "final_decisions": final_decisions,
            "system1": sys1,
            "system2_typed": None,
            "system2_trace": None,
            "distillation_soft_targets": None,
        }

        if escalate and allow_system2_fallback:
            think_trace = self.backbone.continue_system2(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=bb_out.get("past_key_values"),
                max_new_tokens=system2_max_new_tokens,
                escalated_questions=escalated_qs,
                record=record,
                stop_at_think_end=think_then_head,
            )
            result["route"] = "hybrid_think_then_head" if (think_then_head and accepted_qs) else (
                "system_2_think_then_head" if think_then_head else "system_2_fallback"
            )
            result["escalated"] = True
            result["system2_trace"] = think_trace

            if think_then_head:
                # Feed (Original State + <think> trace) back into LoopJointSchemaHead for 100% typed & calibrated System 2 output!
                orig_state = record["state"]
                if isinstance(orig_state, dict):
                    enriched_state = {**orig_state, "system2_reasoning": think_trace}
                else:
                    enriched_state = f"{orig_state}\n\n[SYSTEM2_REASONING]\n{think_trace}"

                enriched_record = {
                    "state": enriched_state,
                    "questions": {k: record["questions"][k] for k in escalated_qs},
                }
                enc_s2 = self.encoder.encode(enriched_record)
                s2_ids = enc_s2.input_ids.unsqueeze(0).to(bb_device)
                s2_mask = enc_s2.attention_mask.unsqueeze(0).to(bb_device)
                bb_s2 = self.backbone.prefill(input_ids=s2_ids, attention_mask=s2_mask, return_cache=False)
                head_s2 = self.head(
                    hidden_states=bb_s2["hidden_states"].to(head_device),
                    records=[enc_s2],
                    loop_hidden_states=bb_s2["loop_hidden_states"].to(head_device) if bb_s2.get("loop_hidden_states") is not None else None,
                )
                s2_loop_logits = head_s2["loop_option_logits"][0] if head_s2.get("loop_option_logits") else None
                sys2_typed = decode_record_predictions(head_s2["option_logits"][0], enc_s2, self.head, s2_loop_logits)
                result["system2_typed"] = sys2_typed

                # Merge post-think typed predictions into unified `final_decisions` with confidence deltas
                for q_name, s2_d in sys2_typed["decisions"].items():
                    pre_conf = sys1["decisions"][q_name]["confidence"]
                    final_decisions[q_name] = {
                        **s2_d,
                        "source": "system_2_think_then_head",
                        "pre_think_confidence": pre_conf,
                        "confidence_delta": round(s2_d["confidence"] - pre_conf, 4),
                    }
                # Free self-distillation flywheel payload (calibrated post-think soft targets!)
                result["distillation_soft_targets"] = self._extract_distillation_soft(final_decisions)

        return result


# ---------------------------------------------------------------------------
# 7. Unified Backbone Adapters (Inkling 2 Mini / Ternary Bonsai 2.5 / Dev Proxy)
# ---------------------------------------------------------------------------

def unmask_full_attention_bidirectional(model: nn.Module) -> int:
    """
    GLiDE-style helper: flips `is_causal = False` on full-attention layers so
    state, questions, and candidate options interact bidirectionally in prefill.
    Returns number of modified attention modules.
    """
    modified = 0
    for mod in model.modules():
        cls_name = mod.__class__.__name__.lower()
        # Skip linear-attention / Gated DeltaNet recurrent layers; only unmask full attention
        if "attention" in cls_name and "linear" not in cls_name and "deltanet" not in cls_name:
            if hasattr(mod, "is_causal"):
                mod.is_causal = False
                modified += 1
    return modified


class LoopCaptureHook:
    """
    Non-invasively captures Inkling 2 Mini's per-loop hidden states by attaching
    a forward hook to the final layer of the recurrent core (layer 17 in Inkling 2 Mini,
    which executes 3 times per forward pass!).
    Preserves gradients when `torch.is_grad_enabled()` is True (for Stage B LoRA) and
    caps captures at `max_captures` to guard against gradient-checkpoint recomputation.
    """

    def __init__(self, target_layer: nn.Module, max_captures: int = 3):
        self.captured: List[torch.Tensor] = []
        self.max_captures = max_captures
        self._handle = target_layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module: nn.Module, inp: Any, out: Any) -> None:
        if len(self.captured) >= self.max_captures:
            return
        h = out[0] if isinstance(out, tuple) else out
        self.captured.append(h if torch.is_grad_enabled() else h.detach())

    def reset(self) -> None:
        self.captured.clear()

    def pop_stacked(self, final_hidden: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        if not self.captured:
            return None
        target_dev = final_hidden.device if final_hidden is not None else self.captured[-1].device
        states = [s.to(target_dev) for s in self.captured]
        if final_hidden is not None:
            fh = final_hidden if torch.is_grad_enabled() else final_hidden.detach()
            states.append(fh.to(target_dev))
        self.captured.clear()
        return torch.stack(states, dim=1)  # [B, T_loops(+1), L, D]

    def close(self) -> None:
        self._handle.remove()


class HFBackboneAdapter:
    """
    Unified Hugging Face backbone adapter supporting:
      - `inkling2_mini`    : thinkingmachines/Inkling-2-Mini (captures 3x loop trajectory!)
      - `bonsai_qwen_lora` : Qwen3.8 / Qwen3.5 4-bit sharded on 2x T4 + Clef warm-start
      - `qwen_dev`         : Fast small Qwen model (1.5B-3B) for rapid 2x T4 iteration
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        mode: str = "qwen_dev",
        loop_core_end_layer: int = 17,
        simulate_loops_in_dev: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.mode = mode
        self.simulate_loops_in_dev = simulate_loops_in_dev
        self.input_device = next(model.parameters()).device
        self.hidden_size = int(getattr(model.config, "hidden_size", getattr(getattr(model.config, "text_config", None), "hidden_size", 2048)))
        self.loop_hook: Optional[LoopCaptureHook] = None

        # Attach Inkling loop capture hook on the last layer of the looped core (layer 17)
        if mode == "inkling2_mini":
            layers = self._find_decoder_layers(model)
            if layers is not None and len(layers) > loop_core_end_layer:
                self.loop_hook = LoopCaptureHook(layers[loop_core_end_layer])

    @staticmethod
    def _unwrap_peft(model: nn.Module) -> nn.Module:
        if hasattr(model, "get_base_model"):
            try:
                return model.get_base_model()
            except Exception:
                pass
        return getattr(model, "base_model", model)

    @classmethod
    def _find_decoder_layers(cls, model: nn.Module) -> Optional[nn.ModuleList]:
        root = cls._unwrap_peft(model)
        for cand in (model, root):
            for path in ("model.layers", "model.language_model.layers", "language_model.model.layers", "transformer.h"):
                cur: Any = cand
                ok = True
                for attr in path.split("."):
                    if hasattr(cur, attr):
                        cur = getattr(cur, attr)
                    else:
                        ok = False
                        break
                if ok and isinstance(cur, nn.ModuleList):
                    return cur
        return None

    def prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_cache: bool = False,
    ) -> Dict[str, Any]:
        if self.loop_hook is not None:
            self.loop_hook.reset()

        # Unwrap PeftModel + multimodal wrappers cleanly while preserving LoRA forward pass
        base = self._unwrap_peft(self.model)
        for attr_path in ("model.language_model", "language_model.model", "language_model", "model"):
            cur: Any = base
            ok = True
            for attr in attr_path.split("."):
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, nn.Module):
                base = cur
                break

        out = base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=return_cache,
            output_hidden_states=(self.simulate_loops_in_dev and self.loop_hook is None),
            return_dict=True,
        )
        final_h = out.last_hidden_state  # [B, L, D]
        loop_h = None

        if self.loop_hook is not None:
            loop_h = self.loop_hook.pop_stacked(final_hidden=final_h)
        elif self.simulate_loops_in_dev and getattr(out, "hidden_states", None) is not None:
            # Extract 3 depth checkpoints + final state, aligning across 2x T4 sharded devices
            hs = out.hidden_states
            n = len(hs)
            idxs = [max(1, n // 3), max(2, (2 * n) // 3), n - 1]
            target_dev = final_h.device
            loop_h = torch.stack([hs[i].to(target_dev) for i in idxs], dim=1)

        return {
            "hidden_states": final_h,
            "loop_hidden_states": loop_h,
            "past_key_values": getattr(out, "past_key_values", None) if return_cache else None,
        }

    def build_system2_chat_prompt(
        self,
        record: Dict[str, Any],
        escalated_questions: Optional[List[str]] = None,
        stop_at_think_end: bool = True,
    ) -> Tuple[str, bool, List[str]]:
        """
        Builds a backbone-aware System 2 prompt and returns
        `(chat_text, is_native_inkling_tags, stop_strings)`.
        """
        sub_qs = {
            k: v for k, v in record["questions"].items()
            if not escalated_questions or k in escalated_questions
        }
        if stop_at_think_end:
            sys_prompt = (
                "Think concisely in 2-4 sentences about the evidence only and state your clear conclusion "
                "for each uncertain question. Do not discuss JSON formatting or schema syntax."
            )
        else:
            sys_prompt = (
                "You are a careful System 2 analytical reasoner. Reason step by step, "
                "then output ONLY a valid JSON object answering each requested question. "
                "Schema types: noul = boolean true/false; choice = single option key string; "
                "score = single scale key string; multi_choice = list of matching option keys; "
                "rank = ordered list of option keys from best to worst."
            )
        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": f"State:\n{json.dumps(record['state'], indent=2)}\n\nResolve these uncertain questions:\n{json.dumps(sub_qs, indent=2)}",
            },
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            rendered = f"<|message_system|>{sys_prompt}<|end_message|><|message_user|>{messages[1]['content']}<|end_message|><|message_model|><|content_thought|>"

        is_inkling = (self.mode == "inkling2_mini") or ("<|content_thought|>" in rendered) or ("<|message_model|>" in rendered)
        if is_inkling:
            if "<|content_thought|>" not in rendered and "<think>" not in rendered:
                rendered = rendered + "<|content_thought|>"
            return rendered, True, ["<|content_text|>", "</content_thought>", "</think>"]

        if "<think>" not in rendered:
            rendered = rendered + "<think>\n"
        return rendered, False, ["</think>"]

    @torch.no_grad()
    def continue_system2(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values: Any = None,
        max_new_tokens: int = 256,
        escalated_questions: Optional[List[str]] = None,
        record: Optional[Dict[str, Any]] = None,
        stop_at_think_end: bool = True,
    ) -> str:
        """
        Generates explicit System 2 reasoning for ONLY the uncertain questions.
        When `stop_at_think_end=True` (Think-Then-Head mode), stops cleanly at
        Inkling's `<|content_text|>` (or `</think>`) so `LoopJointSchemaHead`
        produces the final typed & calibrated output without JSON chatter.
        """
        q_list = ", ".join(escalated_questions) if escalated_questions else "all questions"

        if record is not None and (hasattr(self.tokenizer, "apply_chat_template") or self.mode == "inkling2_mini"):
            chat_text, is_inkling, stop_strs = self.build_system2_chat_prompt(
                record, escalated_questions=escalated_questions, stop_at_think_end=stop_at_think_end
            )
            chat_inp = self.tokenizer(chat_text, return_tensors="pt").to(self.input_device)
            gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": False}
            if stop_at_think_end:
                gen_kwargs["stop_strings"] = stop_strs
                gen_kwargs["tokenizer"] = self.tokenizer
            # Ensure causal attention during autoregressive <think> generation if bidirectional unmasking was active
            saved_causal = []
            for mod in self.model.modules():
                if hasattr(mod, "is_causal"):
                    saved_causal.append((mod, mod.is_causal))
                    mod.is_causal = True
            try:
                try:
                    gen_out = self.model.generate(**chat_inp, **gen_kwargs)
                except TypeError:
                    gen_kwargs.pop("stop_strings", None)
                    gen_kwargs.pop("tokenizer", None)
                    gen_out = self.model.generate(**chat_inp, **gen_kwargs)
            finally:
                for mod, prev_causal in saved_causal:
                    mod.is_causal = prev_causal
            new_tokens = gen_out[0, chat_inp["input_ids"].shape[1] :]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=not is_inkling)
            if stop_at_think_end:
                for tok in stop_strs + ["<|end_message|>"]:
                    if tok in text:
                        text = text.split(tok, 1)[0]
                return text.strip()
            return text.strip()

        prompt_suffix = f"\n\nResolve uncertain questions ({q_list}) step by step:\n<think>\n"
        suffix_ids = self.tokenizer(prompt_suffix, add_special_tokens=False, return_tensors="pt")["input_ids"].to(input_ids.device)
        full_ids = torch.cat([input_ids, suffix_ids], dim=1)
        full_mask = torch.cat([attention_mask, torch.ones_like(suffix_ids)], dim=1)

        gen_kwargs = {
            "input_ids": full_ids,
            "attention_mask": full_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if past_key_values is not None:
            gen_kwargs["past_key_values"] = past_key_values

        try:
            gen_out = self.model.generate(**gen_kwargs)
        except Exception:
            gen_kwargs.pop("past_key_values", None)
            gen_out = self.model.generate(**gen_kwargs)

        new_tokens = gen_out[0, input_ids.shape[1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        if stop_at_think_end and "</think>" in text:
            text = text.split("</think>")[0] + "</think>"
        return text


class LlamaCppHiddenStateAdapter:
    """
    Lightweight adapter for Ternary Bonsai 2.5 27B GGUF (~5.93 GB PTQ1_0 / Q2_0)
    or Unsloth Inkling-2-Mini GGUF on Kaggle T4 via `llama-cpp-python` (with
    per-token embedding/hidden-state extraction enabled: `embedding=True, pooling_type=0`).
    """

    def __init__(self, gguf_path: str, n_ctx: int = 4096, n_gpu_layers: int = -1):
        from llama_cpp import Llama, LLAMA_POOLING_TYPE_NONE

        self.llm = Llama(
            model_path=gguf_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            embedding=True,
            pooling_type=LLAMA_POOLING_TYPE_NONE,
            verbose=False,
        )
        self.hidden_size = int(self.llm.n_embd())

    def extract_text_hidden_states(self, text: str) -> torch.Tensor:
        """Returns [1, L, D] float16 tensor of per-token final hidden states."""
        emb = self.llm.embed(text)
        tensor = torch.tensor(emb, dtype=torch.float16)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        return tensor.unsqueeze(0)

    def continue_system2_text(self, raw_prompt: str, max_tokens: int = 256) -> str:
        prompt = raw_prompt + "\n<think>\nLet's reason carefully step by step.\n"
        res = self.llm(prompt, max_tokens=max_tokens, temperature=0.0)
        return res["choices"][0]["text"]
