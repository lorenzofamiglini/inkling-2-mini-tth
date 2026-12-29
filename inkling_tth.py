"""
Standalone inference wrapper for Inkling-2-Mini-TTH-Decision (Think-Then-Head).

Supports five operating modes over all 5 typed decision modalities
(`noul`, `choice`, `score`, `multi_choice`, `rank`) and packed multi-question schemas:
  - `loop2`: Native Loop-2 early exit (30L, -40% latency, 0 generated tokens).
  - `s1`: Single bidirectional L17 prefill (Loop 2+3, 42L, 0 generated tokens).
  - `tth_per_question`: Lock confident sub-questions (`margin >= tau`) at 0 tokens;
    generate bounded `<think>` only for ambiguous sub-questions (`margin < tau`),
    re-prefill L17, and merge.
  - `tth_record`: Escalate the entire record if `min(margin) < tau`.
  - `tth_full`: Unconditionally generate `<think>` and re-prefill L17.
"""

from __future__ import annotations

import copy
import json
import re
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from system1_lab import (
        HFBackboneAdapter,
        LoopJointHeadConfig,
        LoopJointSchemaHead,
        RMSNorm,
        SchemaRecordEncoder,
        decode_record_predictions,
        unmask_full_attention_bidirectional,
    )
except ImportError:
    from src.system1_lab import (  # type: ignore
        HFBackboneAdapter,
        LoopJointHeadConfig,
        LoopJointSchemaHead,
        RMSNorm,
        SchemaRecordEncoder,
        decode_record_predictions,
        unmask_full_attention_bidirectional,
    )


class ConfounderControlledHead(LoopJointSchemaHead):
    """LoopJointSchemaHead with post-projection RMSNorm matching TTH-v1 training."""

    def __init__(self, config: LoopJointHeadConfig):
        super().__init__(config)
        self.post_proj_norm = RMSNorm(config.width)

    def forward(self, hidden_states, records, loop_hidden_states=None):
        target_dtype = self.in_proj.weight.dtype
        loop_weights = None
        if loop_hidden_states is not None and self.loop_fusion is not None:
            lh = loop_hidden_states.to(dtype=target_dtype)
            B, T, L, D = lh.shape
            proj_loops = self.in_proj(self.in_norm(lh.reshape(B * T, L, D))).reshape(B, T, L, -1)
            proj_states, loop_weights = self.loop_fusion(proj_loops)
        else:
            hs = hidden_states.to(dtype=target_dtype)
            proj_states = self.in_proj(self.in_norm(hs))
        proj_states = self.post_proj_norm(proj_states)
        option_logits = self._run_head_single_pass(proj_states, records)
        return {
            "option_logits": option_logits,
            "loop_option_logits": None,
            "loop_weights": loop_weights,
        }


def _set_full_attn_causal(model: torch.nn.Module, causal: bool) -> None:
    """Toggle `is_causal` on full-attention layers while leaving DeltaNet/linear layers untouched."""
    for mod in model.modules():
        cls_name = mod.__class__.__name__.lower()
        if "attention" in cls_name and "linear" not in cls_name and "deltanet" not in cls_name:
            if hasattr(mod, "is_causal"):
                mod.is_causal = causal


class ChunkedAttnState:
    """Runtime switches for Q-chunked exact attention, FlexAttention inference fast path, and true bidir full attention."""

    def __init__(
        self,
        chunk_q: int = 256,
        min_len: int = 1024,
        enabled: bool = True,
        full_attention_bidirectional: bool = False,
        use_flex_attention: bool = False,
    ):
        self.chunk_q = int(chunk_q)
        self.min_len = int(min_len)
        self.enabled = bool(enabled)
        self.full_attention_bidirectional = bool(full_attention_bidirectional)
        self.use_flex_attention = bool(use_flex_attention)
        self._flex_failed = False


def build_bidirectional_full_mask(
    attention_mask: Optional[torch.Tensor],
    bsz: int,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build additive [B, 1, L, L] bidirectional mask (0 on valid keys, min_dtype on pad)."""
    if attention_mask is None:
        return None
    if attention_mask.ndim == 4:
        return attention_mask
    if attention_mask.ndim == 2:
        if bool(attention_mask.all().item()):
            return None
        key_valid = attention_mask.to(device=device, dtype=torch.bool)[:, None, None, :]  # [B,1,1,L]
        mask = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
        return mask.masked_fill(~key_valid, torch.finfo(dtype).min)
    return None


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, slen, head_dim)
        .reshape(batch, num_kv_heads * n_rep, slen, head_dim)
    )


def chunked_attention_core(
    hidden_states: torch.Tensor,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    num_key_value_groups: int,
    scaling: float,
    sink_proj: torch.nn.Module,
    relative_position_bias: torch.nn.Module,
    is_causal: bool,
    is_sliding: bool,
    sliding_window: Optional[int],
    chunk_q: int = 256,
) -> torch.Tensor:
    """Exact Q-chunked Inkling2Loop attention (supports sinks, relative bias, sliding window, causal/bidir)."""
    B, H, Q, D = query_states.shape
    device = query_states.device
    dtype = query_states.dtype
    K = _repeat_kv(key_states, num_key_value_groups)
    V = _repeat_kv(value_states, num_key_value_groups)
    sinks = sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)  # [B, H, Q, 1]
    pos_1d = position_ids[0]  # [Q]
    neg_inf = torch.finfo(dtype).min

    out = torch.empty((B, Q, H, D), device=device, dtype=dtype)
    cq = max(1, int(chunk_q))
    for q0 in range(0, Q, cq):
        q1 = min(q0 + cq, Q)
        if is_sliding and sliding_window is not None:
            k0 = max(0, q0 - sliding_window + 1)
            k1 = q1 if is_causal else min(Q, q1 + sliding_window - 1)
        else:
            k0 = 0
            k1 = q1 if is_causal else Q

        q_pos = pos_1d[q0:q1]
        k_pos = pos_1d[k0:k1]
        rel_dist = q_pos[:, None] - k_pos[None, :]  # [cq, ck]

        q_chunk = query_states[:, :, q0:q1, :]
        k_chunk = K[:, :, k0:k1, :]
        v_chunk = V[:, :, k0:k1, :]

        pos_bias = relative_position_bias(hidden_states[:, q0:q1, :], rel_dist, position_ids[:, q0:q1])
        attn_w = torch.matmul(q_chunk, k_chunk.transpose(2, 3)) * scaling + pos_bias

        invalid = None
        if is_causal:
            invalid = rel_dist < 0
        if is_sliding and sliding_window is not None:
            sw_inv = (rel_dist >= sliding_window) if is_causal else ((rel_dist >= sliding_window) | (rel_dist <= -sliding_window))
            invalid = sw_inv if invalid is None else (invalid | sw_inv)
        if invalid is not None:
            attn_w = attn_w.masked_fill(invalid[None, None, :, :], neg_inf)

        combined = torch.cat([attn_w, sinks[:, :, q0:q1, :]], dim=-1).float()
        probs = F.softmax(combined, dim=-1)[..., :-1].to(dtype)
        out[:, q0:q1, :, :] = torch.matmul(probs, v_chunk).transpose(1, 2)
    return out


_COMPILED_FLEX_FN = None
_FLEX_BLOCK_MASK_CACHE: Dict[Tuple[Any, ...], Any] = {}


def flex_attention_core(
    hidden_states: torch.Tensor,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    num_key_value_groups: int,
    scaling: float,
    sink_proj: torch.nn.Module,
    relative_position_bias: torch.nn.Module,
    is_causal: bool,
    is_sliding: bool,
    sliding_window: Optional[int],
) -> torch.Tensor:
    """Exact fused FlexAttention kernel with Inkling2Loop relative position bias & return_lse sink gate.

    Note: inference fast path (no grad). Uses exact identity:
      out_sink = out_flash * sigmoid(lse - sink)
    and finite-extent relative bias lookup `rel_logits[b, h, q_idx, dist]` for `0 <= dist < rel_extent`.
    """
    global _COMPILED_FLEX_FN
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    if _COMPILED_FLEX_FN is None:
        _COMPILED_FLEX_FN = torch.compile(flex_attention)

    B, H, Q, D = query_states.shape
    device = query_states.device
    dtype = query_states.dtype
    rel_extent = int(relative_position_bias.rel_extent)

    # Precompute exact finite-extent relative position bias table [B, H, Q, rel_extent]
    rel_states = relative_position_bias.linear(hidden_states).view(*hidden_states.shape[:-1], relative_position_bias.num_heads, -1)
    rel_states = relative_position_bias.norm(rel_states, position_ids)
    rel_logits = (rel_states @ relative_position_bias.proj).transpose(1, 2).contiguous()

    # Bucket Q_pad to multiple of 1024 to limit compiled Triton kernels (~16 shapes up to 16k)
    Q_pad = max(1024, ((Q + 1023) // 1024) * 1024)
    if Q_pad > Q:
        pad_len = Q_pad - Q
        q_p = F.pad(query_states, (0, 0, 0, pad_len))
        k_p = F.pad(key_states, (0, 0, 0, pad_len))
        v_p = F.pad(value_states, (0, 0, 0, pad_len))
        rel_logits_p = F.pad(rel_logits, (0, 0, 0, pad_len))
    else:
        q_p, k_p, v_p, rel_logits_p = query_states, key_states, value_states, rel_logits

    sw_val = int(sliding_window) if (is_sliding and sliding_window is not None) else None
    block_mask = None
    if sw_val is not None or is_causal or Q_pad > Q:
        bm_key = (B, Q_pad, Q, bool(is_causal), sw_val, str(device))
        block_mask = _FLEX_BLOCK_MASK_CACHE.get(bm_key)
        if block_mask is None:
            if sw_val is not None and is_causal:
                def _mask_mod(b, h, q_idx, kv_idx):
                    dist = q_idx - kv_idx
                    return (dist >= 0) & (dist < sw_val) & (kv_idx < Q)
            elif sw_val is not None:
                def _mask_mod(b, h, q_idx, kv_idx):
                    dist = q_idx - kv_idx
                    return (dist > -sw_val) & (dist < sw_val) & (kv_idx < Q)
            elif is_causal:
                def _mask_mod(b, h, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & (kv_idx < Q)
            else:
                def _mask_mod(b, h, q_idx, kv_idx):
                    return kv_idx < Q
            block_mask = create_block_mask(_mask_mod, B=B, H=None, Q_LEN=Q_pad, KV_LEN=Q_pad, device=device)
            if len(_FLEX_BLOCK_MASK_CACHE) > 64:
                _FLEX_BLOCK_MASK_CACHE.clear()
            _FLEX_BLOCK_MASK_CACHE[bm_key] = block_mask

    def score_mod(score, b, h, q_idx, kv_idx):
        dist = q_idx - kv_idx
        valid = (dist >= 0) & (dist < rel_extent)
        idx = torch.clamp(dist, 0, rel_extent - 1)
        bias = rel_logits_p[b, h, q_idx, idx]
        return score + torch.where(valid, bias.to(score.dtype), 0.0)

    out_bhqd, lse_bhq = _COMPILED_FLEX_FN(
        q_p,
        k_p,
        v_p,
        score_mod=score_mod,
        block_mask=block_mask,
        enable_gqa=(num_key_value_groups > 1),
        scale=scaling,
        return_lse=True,
    )
    if Q_pad > Q:
        out_bhqd = out_bhqd[:, :, :Q, :]
        lse_bhq = lse_bhq[:, :, :Q]
    sinks = sink_proj(hidden_states).transpose(1, 2)  # [B, H, Q]
    gate = torch.sigmoid(lse_bhq.float() - sinks.float()).unsqueeze(-1).to(dtype)
    return (out_bhqd * gate).transpose(1, 2).contiguous()


def prune_unused_heads(model: torch.nn.Module) -> List[str]:
    """Delete unused vision tower / MTP / lm_head modules to maximize VRAM for long contexts."""
    removed: List[str] = []
    candidates = [model]
    if hasattr(model, "get_base_model"):
        try:
            candidates.append(model.get_base_model())
        except Exception:
            pass
    for obj in candidates:
        for attr in ("vision_tower", "multi_modal_projector", "mtp", "mtp_head", "lm_head"):
            if hasattr(obj, attr) and getattr(obj, attr) is not None:
                try:
                    delattr(obj, attr)
                    removed.append(attr)
                except Exception:
                    try:
                        setattr(obj, attr, None)
                        removed.append(f"{attr}=None")
                    except Exception:
                        pass
        if hasattr(obj, "model"):
            inner = getattr(obj, "model")
            for attr in ("vision_tower", "multi_modal_projector", "mtp"):
                if hasattr(inner, attr) and getattr(inner, attr) is not None:
                    try:
                        setattr(inner, attr, None)
                        removed.append(f"model.{attr}=None")
                    except Exception:
                        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return removed


def patch_inkling2_chunked_attention(model: torch.nn.Module, state: ChunkedAttnState) -> Dict[str, int]:
    """Patch Inkling2LoopTextModel + Sliding/Full attention with Q-chunked exact attention & true bidir support."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m

    def _effective_is_causal(attn_mod: torch.nn.Module, is_full_cls: bool) -> bool:
        if is_full_cls and state.full_attention_bidirectional:
            return False
        return bool(getattr(attn_mod.config, "is_causal", True))

    def _wrap_attn_forward(mod: torch.nn.Module, is_full_cls: bool) -> None:
        orig_fwd = mod.forward

        if not is_full_cls:
            def wrapped_fwd(
                self,
                hidden_states,
                attention_mask,
                relative_distance,
                conv_mask=None,
                cache=None,
                key_hidden_states=None,
                value_hidden_states=None,
                cache_offset=0,
                **kwargs,
            ):
                if (
                    state.enabled
                    and cache is None
                    and attention_mask is None
                    and hidden_states.shape[0] == 1
                    and hidden_states.shape[1] > state.min_len
                ):
                    k_hs = hidden_states if key_hidden_states is None else key_hidden_states
                    v_hs = hidden_states if value_hidden_states is None else value_hidden_states
                    input_shape = hidden_states.shape[:-1]
                    pos_ids = kwargs["position_ids"]
                    q = self.q_proj(hidden_states, pos_ids)
                    k = self.k_proj(k_hs, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
                    v = self.v_proj(v_hs, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
                    eff_causal = _effective_is_causal(self, is_full_cls=False)
                    eff_sliding = bool(getattr(self, "is_sliding", False))
                    eff_sw = getattr(self, "sliding_window", None)
                    if state.use_flex_attention and not state._flex_failed and not torch.is_grad_enabled():
                        try:
                            attn_out = flex_attention_core(
                                hidden_states,
                                q,
                                k,
                                v,
                                pos_ids,
                                num_key_value_groups=self.num_key_value_groups,
                                scaling=self.scaling,
                                sink_proj=self.sink_proj,
                                relative_position_bias=self.relative_position_bias,
                                is_causal=eff_causal,
                                is_sliding=eff_sliding,
                                sliding_window=eff_sw,
                            )
                        except Exception:
                            state._flex_failed = True
                            attn_out = chunked_attention_core(
                                hidden_states,
                                q,
                                k,
                                v,
                                pos_ids,
                                num_key_value_groups=self.num_key_value_groups,
                                scaling=self.scaling,
                                sink_proj=self.sink_proj,
                                relative_position_bias=self.relative_position_bias,
                                is_causal=eff_causal,
                                is_sliding=eff_sliding,
                                sliding_window=eff_sw,
                                chunk_q=state.chunk_q,
                            )
                    else:
                        attn_out = chunked_attention_core(
                            hidden_states,
                            q,
                            k,
                            v,
                            pos_ids,
                            num_key_value_groups=self.num_key_value_groups,
                            scaling=self.scaling,
                            sink_proj=self.sink_proj,
                            relative_position_bias=self.relative_position_bias,
                            is_causal=eff_causal,
                            is_sliding=eff_sliding,
                            sliding_window=eff_sw,
                            chunk_q=state.chunk_q,
                        )
                    attn_out = attn_out.reshape(*input_shape, -1).contiguous()
                    attn_out = self.o_proj(attn_out, hidden_states)
                    return attn_out, None
                return orig_fwd(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    relative_distance=relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    key_hidden_states=key_hidden_states,
                    value_hidden_states=value_hidden_states,
                    cache_offset=cache_offset,
                    **kwargs,
                )
        else:
            def wrapped_fwd(
                self,
                hidden_states,
                key_hidden_states,
                value_hidden_states,
                attention_mask,
                relative_distance,
                conv_mask=None,
                cache=None,
                cache_offset=0,
                **kwargs,
            ):
                if (
                    state.enabled
                    and cache is None
                    and attention_mask is None
                    and hidden_states.shape[0] == 1
                    and hidden_states.shape[1] > state.min_len
                ):
                    input_shape = hidden_states.shape[:-1]
                    pos_ids = kwargs["position_ids"]
                    q = self.q_proj(hidden_states, pos_ids)
                    k = self.k_proj(key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
                    v = self.v_proj(value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
                    eff_causal = _effective_is_causal(self, is_full_cls=True)
                    eff_sliding = bool(getattr(self, "is_sliding", False))
                    eff_sw = getattr(self, "sliding_window", None)
                    if state.use_flex_attention and not state._flex_failed and not torch.is_grad_enabled():
                        try:
                            attn_out = flex_attention_core(
                                hidden_states,
                                q,
                                k,
                                v,
                                pos_ids,
                                num_key_value_groups=self.num_key_value_groups,
                                scaling=self.scaling,
                                sink_proj=self.sink_proj,
                                relative_position_bias=self.relative_position_bias,
                                is_causal=eff_causal,
                                is_sliding=eff_sliding,
                                sliding_window=eff_sw,
                            )
                        except Exception:
                            state._flex_failed = True
                            attn_out = chunked_attention_core(
                                hidden_states,
                                q,
                                k,
                                v,
                                pos_ids,
                                num_key_value_groups=self.num_key_value_groups,
                                scaling=self.scaling,
                                sink_proj=self.sink_proj,
                                relative_position_bias=self.relative_position_bias,
                                is_causal=eff_causal,
                                is_sliding=eff_sliding,
                                sliding_window=eff_sw,
                                chunk_q=state.chunk_q,
                            )
                    else:
                        attn_out = chunked_attention_core(
                            hidden_states,
                            q,
                            k,
                            v,
                            pos_ids,
                            num_key_value_groups=self.num_key_value_groups,
                            scaling=self.scaling,
                            sink_proj=self.sink_proj,
                            relative_position_bias=self.relative_position_bias,
                            is_causal=eff_causal,
                            is_sliding=eff_sliding,
                            sliding_window=eff_sw,
                            chunk_q=state.chunk_q,
                        )
                    attn_out = attn_out.reshape(*input_shape, -1).contiguous()
                    attn_out = self.o_proj(attn_out, hidden_states)
                    return attn_out, None
                return orig_fwd(
                    hidden_states=hidden_states,
                    key_hidden_states=key_hidden_states,
                    value_hidden_states=value_hidden_states,
                    attention_mask=attention_mask,
                    relative_distance=relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    cache_offset=cache_offset,
                    **kwargs,
                )

        mod.forward = types.MethodType(wrapped_fwd, mod)

    counts = {"attn": 0, "full_attn": 0, "text_model": 0}
    for mod in model.modules():
        if isinstance(mod, m.Inkling2LoopFullAttention):
            _wrap_attn_forward(mod, is_full_cls=True)
            counts["full_attn"] += 1
        elif isinstance(mod, m.Inkling2LoopSlidingAttention):
            _wrap_attn_forward(mod, is_full_cls=False)
            counts["attn"] += 1
        elif isinstance(mod, m.Inkling2LoopTextModel):
            orig_tm_fwd = mod.forward

            def wrapped_tm_fwd(
                self,
                input_ids=None,
                attention_mask=None,
                position_ids=None,
                cache=None,
                inputs_embeds=None,
                use_cache=None,
                **kwargs,
            ):
                src = input_ids if input_ids is not None else inputs_embeds
                seq_len = src.shape[1]
                bs = src.shape[0]
                all_ones = attention_mask is None or (
                    isinstance(attention_mask, torch.Tensor) and bool(attention_mask.all().item())
                )
                if state.enabled and cache is None and bs == 1 and seq_len > state.min_len and all_ones:
                    mask_dict = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
                    saved_grd = m.get_relative_distance
                    m.get_relative_distance = lambda *a, **kw: None
                    try:
                        return orig_tm_fwd(
                            input_ids=input_ids,
                            attention_mask=mask_dict,
                            position_ids=position_ids,
                            cache=None,
                            inputs_embeds=inputs_embeds,
                            use_cache=False,
                            **kwargs,
                        )
                    finally:
                        m.get_relative_distance = saved_grd

                if (
                    state.full_attention_bidirectional
                    and cache is None
                    and not isinstance(attention_mask, dict)
                ):
                    emb_tmp = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
                    pos_tmp = position_ids
                    if pos_tmp is None:
                        pos_tmp = torch.arange(seq_len, device=emb_tmp.device).unsqueeze(0)
                    mask_kwargs = {
                        "config": self.config,
                        "inputs_embeds": emb_tmp,
                        "attention_mask": attention_mask,
                        "cache": None,
                        "position_ids": pos_tmp,
                    }
                    bidir_full = build_bidirectional_full_mask(
                        attention_mask, bs, seq_len, emb_tmp.dtype, emb_tmp.device
                    )
                    mask_dict = {
                        "full_attention": bidir_full,
                        "sliding_attention": m.create_sliding_window_causal_mask(**mask_kwargs),
                        "linear_attention": m.create_recurrent_attention_mask(**mask_kwargs),
                    }
                    return orig_tm_fwd(
                        input_ids=None,
                        attention_mask=mask_dict,
                        position_ids=pos_tmp,
                        cache=None,
                        inputs_embeds=emb_tmp,
                        use_cache=use_cache,
                        **kwargs,
                    )

                return orig_tm_fwd(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **kwargs,
                )

            mod.forward = types.MethodType(wrapped_tm_fwd, mod)
            counts["text_model"] += 1
    return counts


def _sanitize_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    r_cp = copy.deepcopy(rec)
    if not isinstance(r_cp.get("state"), dict):
        r_cp["state"] = {"context": str(r_cp.get("state", ""))}
    for _, qs in r_cp.get("questions", {}).items():
        if isinstance(qs.get("instructions"), dict):
            qs["instructions"] = json.dumps(qs["instructions"], ensure_ascii=False)
    return r_cp


class InklingTTH:
    """Calibrated System-1 + Margin-Gated Think-Then-Head inference engine."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        backbone: HFBackboneAdapter,
        head: ConfounderControlledHead,
        max_length: int = 16384,
        device: Optional[torch.device] = None,
        chunk_state: Optional[ChunkedAttnState] = None,
        full_attention_bidirectional: bool = True,
        calibration: Optional[Dict[str, Any]] = None,
        s1_adapter_names: Optional[List[str]] = None,
        has_think_adapter: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.head = head
        self.encoder = SchemaRecordEncoder(tokenizer, max_length=max_length)
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.chunk_state = chunk_state
        self.full_attention_bidirectional = bool(full_attention_bidirectional)
        self.calibration = calibration
        self._s1_adapter_names: List[str] = list(s1_adapter_names or [])
        self._has_think_adapter: bool = bool(has_think_adapter)
        # Locate text_model for bit-exact Layer-17 early-stop
        self._text_model = None
        base_unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
        for path in ("model.language_model", "language_model.model", "language_model", "model"):
            cur = base_unwrapped
            ok = True
            for attr in path.split("."):
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and hasattr(cur, "layers") and len(cur.layers) > 17:
                self._text_model = cur
                break

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | Path = "lollofam/Inkling-2-Mini-TTH-Decision",
        *,
        adapter_dir: Optional[str | Path] = None,
        think_adapter_dir: Optional[str | Path] = None,
        head_ckpt: Optional[str | Path] = None,
        base_model_id: str = "thinkingmachines/Inkling-2-Mini",
        max_seq_length: int = 16384,
        load_in_4bit: bool = False,
        full_attention_bidirectional: Optional[bool] = True,
        enable_chunked_attention: bool = True,
        use_flex_attention: bool = True,
        chunk_q: int = 512,
        chunk_min_len: int = 1024,
        device: Optional[str] = None,
    ) -> "InklingTTH":
        adapter_dirs: List[Path] = []
        cal_path: Optional[Path] = None
        if adapter_dir is None or head_ckpt is None:
            local_root = Path(repo_id_or_dir)
            if not local_root.exists():
                from huggingface_hub import snapshot_download

                local_root = Path(
                    snapshot_download(
                        repo_id=str(repo_id_or_dir),
                        allow_patterns=[
                            "adapters/*",
                            "adapters/*/*",
                            "adapter/*",
                            "lora_l6_17/*",
                            "lora_l0_17/*",
                            "think_adapter/*",
                            "decision_head.pt",
                            "head.pt",
                            "tth_v2_head.pt",
                            "calibration_v40.json",
                            "calibration.json",
                            "calibration_v36.json",
                        ],
                    )
                )
            if adapter_dir is None:
                adapters_root = local_root / "adapters"
                if adapters_root.is_dir():
                    adapter_dirs = sorted(p for p in adapters_root.iterdir() if p.is_dir() and (p / "adapter_config.json").exists())
                if not adapter_dirs:
                    for cand_a in ("lora_l0_17", "lora_l6_17", "adapter"):
                        if (local_root / cand_a).exists():
                            adapter_dirs = [local_root / cand_a]
                            break
                    else:
                        adapter_dirs = [local_root / "lora_l6_17"]
            else:
                adapter_dirs = [Path(adapter_dir)]
            if head_ckpt is None:
                for cand_h in ("head.pt", "tth_v2_head.pt", "decision_head.pt"):
                    if (local_root / cand_h).exists():
                        head_ckpt = local_root / cand_h
                        break
                else:
                    head_ckpt = local_root / "head.pt"
            for cand_c in ("calibration_v40.json", "calibration.json", "calibration_v36.json"):
                if (local_root / cand_c).exists():
                    cal_path = local_root / cand_c
                    break
            if think_adapter_dir is None:
                cand_think = local_root / "think_adapter"
                if (cand_think / "adapter_config.json").exists():
                    think_adapter_dir = cand_think
        else:
            adapter_dirs = [Path(adapter_dir)]

        dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

        if load_in_4bit:
            try:
                from unsloth import FastModel  # type: ignore

                base_model, proc = FastModel.from_pretrained(
                    model_name=base_model_id,
                    max_seq_length=max_seq_length,
                    dtype=dtype,
                    load_in_4bit=True,
                )
                tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
            except ImportError:
                from transformers import AutoModelForImageTextToText, AutoTokenizer

                tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
                base_model = AutoModelForImageTextToText.from_pretrained(
                    base_model_id,
                    dtype=dtype,
                    trust_remote_code=True,
                    device_map={"": dev} if torch.cuda.is_available() else None,
                )
        else:
            from transformers import AutoModelForImageTextToText, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
            base_model = AutoModelForImageTextToText.from_pretrained(
                base_model_id,
                dtype=dtype,
                trust_remote_code=True,
                device_map={"": dev} if torch.cuda.is_available() else None,
            )

        from peft import PeftModel

        if getattr(tok, "pad_token_id", None) is None:
            tok.pad_token = tok.eos_token

        # Non-destructive multi-adapter loading keeps base_model clean for Stage-2 think_adapter switching
        s1_names = [f"s1_{i}" for i in range(len(adapter_dirs))]
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dirs[0]), adapter_name=s1_names[0], is_trainable=False)
        for i, next_dir in enumerate(adapter_dirs[1:], start=1):
            peft_model.load_adapter(str(next_dir), adapter_name=s1_names[i], is_trainable=False)
        has_think = False
        if think_adapter_dir is not None and (Path(think_adapter_dir) / "adapter_config.json").exists():
            peft_model.load_adapter(str(think_adapter_dir), adapter_name="think", is_trainable=False)
            has_think = True
        if hasattr(peft_model, "base_model") and hasattr(peft_model.base_model, "set_adapter"):
            peft_model.base_model.set_adapter(s1_names)
        unmask_full_attention_bidirectional(peft_model)
        peft_model.eval()

        backbone = HFBackboneAdapter(
            model=peft_model,
            tokenizer=tok,
            mode="inkling2_mini",
            loop_core_end_layer=17,
        )
        head_cfg = LoopJointHeadConfig(
            hidden_size=backbone.hidden_size,
            width=768,
            routing_layers=2,
            layers=3,
            heads=12,
            feedforward=3072,
            dropout=0.25,
            max_loops=2,
            use_loop_fusion=True,
            use_loop_probes=False,
        )
        head = ConfounderControlledHead(head_cfg).to(device=dev, dtype=torch.float32)
        ckpt = torch.load(str(head_ckpt), map_location=dev, weights_only=False)
        state_dict = ckpt["head_state_dict"] if "head_state_dict" in ckpt else ckpt
        head.load_state_dict(state_dict, strict=True)
        head.eval()

        if full_attention_bidirectional is None:
            bidir = bool(ckpt.get("full_attention_bidirectional", True)) if isinstance(ckpt, dict) else True
        else:
            bidir = bool(full_attention_bidirectional)

        chunk_state: Optional[ChunkedAttnState] = None
        if enable_chunked_attention or bidir or use_flex_attention:
            chunk_state = ChunkedAttnState(
                chunk_q=chunk_q,
                min_len=chunk_min_len,
                enabled=bool(enable_chunked_attention),
                full_attention_bidirectional=bidir,
                use_flex_attention=bool(use_flex_attention),
            )
            patch_inkling2_chunked_attention(peft_model, chunk_state)

        calibration = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path is not None else None
        return cls(
            peft_model,
            tok,
            backbone,
            head,
            max_length=max_seq_length,
            device=dev,
            chunk_state=chunk_state,
            full_attention_bidirectional=bidir,
            calibration=calibration,
            s1_adapter_names=s1_names,
            has_think_adapter=has_think,
        )

    def _set_active_adapters(self, names: List[str] | str) -> None:
        if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "set_adapter"):
            self.model.base_model.set_adapter(names)
        elif hasattr(self.model, "set_adapter"):
            self.model.set_adapter(names)

    def _run_prefill_l17(self, ids: torch.Tensor, msk: torch.Tensor, stop_pass: int = 3) -> torch.Tensor:
        if self._text_model is None:
            return self.backbone.prefill(input_ids=ids, attention_mask=msk, return_cache=False)["loop_hidden_states"]

        class _StopAfterL17(Exception):
            pass

        self.backbone.loop_hook.reset()
        seen = {"n": 0}

        def _stopper(_m, _i, _o):
            seen["n"] += 1
            if seen["n"] >= stop_pass:
                raise _StopAfterL17()

        h_stop = self._text_model.layers[17].register_forward_hook(_stopper)
        try:
            self._text_model(input_ids=ids, attention_mask=msk, use_cache=False, return_dict=True)
        except _StopAfterL17:
            pass
        finally:
            h_stop.remove()
        return self.backbone.loop_hook.pop_stacked(final_hidden=None)

    def _apply_calibration(self, option_logits: torch.Tensor, enc: Any, is_on: bool = False) -> torch.Tensor:
        if not self.calibration:
            return option_logits
        import math

        logits = option_logits.clone().float()
        none_off = float(self.calibration.get("none_logit_offset", 0.0))
        kt = self.calibration.get(
            "k_aware_temps_on" if is_on else "k_aware_temps",
            self.calibration.get("k_aware_temps", {}),
        )
        st = self.calibration.get(
            "scalar_temps_on" if is_on else "scalar_temps",
            self.calibration.get("scalar_temps", {}),
        )
        ood = self.calibration.get("max_logit_ood_gate")

        def _get_t(qt: str, k_eff: int) -> float:
            if qt in kt:
                p = kt[qt]
                return max(0.5, min(5.0, float(p["a"]) + float(p["b"]) * math.log(max(2, k_eff))))
            return max(1e-4, float(st.get(qt, 1.0)))

        for qm in enc.questions:
            keys = list(qm.option_keys)
            idxs = qm.option_indices
            if not idxs:
                continue
            if qm.qtype == "choice" and ood is not None and "NONE" in keys and len(keys) >= 2:
                ni_local = keys.index("NONE")
                real_idxs = [idx for j, idx in enumerate(idxs) if j != ni_local]
                real_logits = logits[real_idxs]
                t_real = _get_t(qm.qtype, len(real_idxs))
                pr_real = torch.softmax(real_logits / t_real, dim=-1)
                tau_ood = float(ood["tau"])
                scale_ood = max(float(ood["scale"]), 1e-4)
                p_none = torch.sigmoid((tau_ood - real_logits.max()) / scale_ood).clamp(1e-6, 1.0 - 1e-6)
                logits[idxs[ni_local]] = torch.log(p_none)
                logits[real_idxs] = torch.log(((1.0 - p_none) * pr_real).clamp(min=1e-9))
                continue
            if qm.qtype == "choice" and none_off != 0.0 and "NONE" in keys:
                ni = idxs[keys.index("NONE")]
                logits[ni] = logits[ni] - none_off
            t_val = _get_t(qm.qtype, len(keys))
            logits[idxs] = logits[idxs] / t_val
        return logits

    @torch.no_grad()
    def _prefill_score(self, rec: Dict[str, Any], use_loop2: bool = False, is_on: bool = False) -> Dict[str, Any]:
        if self._s1_adapter_names:
            self._set_active_adapters(self._s1_adapter_names)
        _set_full_attn_causal(self.model, False)
        enc = self.encoder.encode(rec)
        n_tokens = int(enc.input_ids.numel())
        ids = enc.input_ids.unsqueeze(0).to(self.backbone.input_device)
        msk = enc.attention_mask.unsqueeze(0).to(self.backbone.input_device)
        stop_pass = 2 if use_loop2 else 3
        lh = None
        if self.chunk_state is not None and self.chunk_state.enabled:
            orig_cq = self.chunk_state.chunk_q
            last_oom = None
            for cq in (orig_cq, 64, 16):
                self.chunk_state.chunk_q = cq
                try:
                    lh = self._run_prefill_l17(ids, msk, stop_pass=stop_pass)
                    break
                except torch.cuda.OutOfMemoryError as exc:
                    last_oom = exc
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            self.chunk_state.chunk_q = orig_cq
            if lh is None and last_oom is not None:
                raise last_oom
        else:
            lh = self._run_prefill_l17(ids, msk, stop_pass=stop_pass)
        if use_loop2:
            st_22 = torch.stack([lh[:, 1], lh[:, 1]], dim=1).to(device=self.device, dtype=torch.float32)
            out = self.head(st_22[:, 1], [enc], loop_hidden_states=st_22)
        else:
            st_23 = lh[:, 1:3, :, :].to(device=self.device, dtype=torch.float32)
            out = self.head(st_23[:, 1], [enc], loop_hidden_states=st_23)
        cal_logits = self._apply_calibration(out["option_logits"][0], enc, is_on=is_on)
        res = decode_record_predictions(cal_logits, enc, self.head)
        res["n_tokens"] = n_tokens
        return res

    @staticmethod
    def _resolve_think_prefix(rec: Dict[str, Any], think_prefix: str = "auto") -> Tuple[str, str]:
        """Deterministic 0-param schema-structural prefix router matching eval_di03_full_v40.py.

        Returns `(system_prompt, prefix_text)`.
        """
        prefixes = {
            "stem_mcq": "Key eq/fact: ",
            "dialogue": "Active svc: ",
            "text_chain": "Clue -> ",
        }
        sys_zero_shot = {
            "stem_mcq": (
                "Write concise symbolic/technical notes only. No preamble, no full sentences. "
                "Use equations, numbers, and arrows (->, =>). Stop immediately once the best option key is found."
            ),
            "dialogue": (
                "Identify the active conversation service/intent in terse shorthand only. No preamble, no full sentences. "
                "Keep the active service even after a polite closing. Stop immediately once the best option key is found."
            ),
            "text_chain": (
                "Write a minimal conceptual chain only using arrows (->, =>). No preamble, no full sentences. "
                "Stop immediately once the best option key is found."
            ),
        }
        state = rec.get("state", {})
        if isinstance(state, dict) and "history" in state:
            paradigm = "dialogue"
        elif isinstance(state, dict) and any(
            k in state for k in ("category", "math_problem", "task_description", "question", "problem")
        ):
            paradigm = "stem_mcq"
        else:
            paradigm = "text_chain"

        sys_msg = sys_zero_shot[paradigm]
        if think_prefix == "auto":
            return sys_msg, prefixes[paradigm]
        if think_prefix == "none" or not think_prefix:
            return sys_msg, ""
        return sys_msg, str(think_prefix)

    @torch.no_grad()
    def _generate_think_trace(
        self,
        rec: Dict[str, Any],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        think_prefix: str = "auto",
    ) -> str:
        sys_msg, pfx = self._resolve_think_prefix(rec, think_prefix=think_prefix)
        msgs = [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": f"State: {json.dumps(rec['state'], ensure_ascii=False)}\nQuestions: {json.dumps(rec['questions'], ensure_ascii=False)}",
            },
        ]
        try:
            prompt = self.tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        if "<|content_thought|>" not in prompt[-120:]:
            prompt = prompt + "<|content_thought|>"
        if pfx:
            prompt = prompt + pfx

        toks = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.backbone.input_device)

        _set_full_attn_causal(self.model, True)
        try:
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": (temperature > 0.0),
                "use_cache": True,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            if self._has_think_adapter:
                self._set_active_adapters("think")
                gen = self.model.generate(**toks, **gen_kwargs)
            else:
                with self.model.disable_adapter():
                    gen = self.model.generate(**toks, **gen_kwargs)
            txt = self.tokenizer.decode(gen[0, toks["input_ids"].shape[1] :], skip_special_tokens=False)
            m = re.search(r"(.*?)(?:<\|content_text\|>|<\|end_of_thought\|>|<\|end_message\|>|<\|im_end\|>|$)", txt, flags=re.S)
            body = (m.group(1) if m else txt).replace("<|content_thought|>", "").strip()
            return (pfx + body).strip() if pfx else body
        finally:
            if self._has_think_adapter and self._s1_adapter_names:
                self._set_active_adapters(self._s1_adapter_names)
            _set_full_attn_causal(self.model, False)

    @staticmethod
    def _blend_decision_probs(d_s1: Dict[str, Any], d_tth: Dict[str, Any], alpha: float) -> Dict[str, Any]:
        """Log-pool probability blend: (1-alpha)*log(p_S1) + alpha*log(p_TTH)."""
        import math

        if alpha >= 1.0 or "probs" not in d_s1 or "probs" not in d_tth:
            return d_tth
        p1 = d_s1["probs"]
        p2 = d_tth["probs"]
        keys = [k for k in p2 if k in p1]
        if len(keys) < 2:
            return d_tth
        lps = {k: (1.0 - alpha) * math.log(max(float(p1[k]), 1e-9)) + alpha * math.log(max(float(p2[k]), 1e-9)) for k in keys}
        mx = max(lps.values())
        ex = {k: math.exp(v - mx) for k, v in lps.items()}
        sm = sum(ex.values())
        bp = {k: v / sm for k, v in ex.items()}
        top_k = max(bp, key=bp.__getitem__)
        vals = sorted(bp.values(), reverse=True)
        out = dict(d_tth)
        out["probs"] = bp
        out["choice"] = top_k
        out["confidence"] = vals[0] - vals[1] if len(vals) >= 2 else vals[0]
        return out

    def predict(
        self,
        record: Dict[str, Any],
        mode: str = "tth_per_question",
        tau: float = 0.85,
        max_think_tokens: int = 128,
        min_think_tokens: int = 12,
        think_blend_alpha: Optional[float] = None,
        think_prefix: str = "auto",
        long_context_s1_threshold: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Dict[str, Any]:
        """Run Loop-2, System-1, or selective Think-Then-Head inference on a schema record."""
        if mode not in ("loop2", "s1", "tth_per_question", "tth_record", "tth_full"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'loop2', 's1', 'tth_per_question', 'tth_record', or 'tth_full'")

        rec = _sanitize_record(record)
        s1_res = self._prefill_score(rec, use_loop2=(mode == "loop2"), is_on=False)
        s1_dec = s1_res["decisions"]

        if mode in ("loop2", "s1"):
            return {
                "mode": mode,
                "answers": s1_dec,
                "escalated_questions": [],
                "think_trace": None,
                "uncertainty": s1_res.get("uncertainty", {}),
            }

        if mode != "tth_full" and s1_res.get("n_tokens", 0) > long_context_s1_threshold:
            return {
                "mode": mode,
                "answers": s1_dec,
                "escalated_questions": [],
                "think_trace": None,
                "uncertainty": s1_res.get("uncertainty", {}),
            }

        if mode == "tth_full":
            ambig_qns = list(rec["questions"].keys())
        elif mode == "tth_record":
            min_m = min(float(d["confidence"]) for d in s1_dec.values())
            ambig_qns = list(rec["questions"].keys()) if min_m < tau else []
        else:  # tth_per_question
            ambig_qns = [qn for qn, d in s1_dec.items() if float(d["confidence"]) < tau]

        if not ambig_qns:
            return {
                "mode": mode,
                "answers": s1_dec,
                "escalated_questions": [],
                "think_trace": None,
                "uncertainty": s1_res.get("uncertainty", {}),
            }

        sub_rec = copy.deepcopy(rec)
        if mode == "tth_per_question" and len(ambig_qns) < len(rec["questions"]):
            sub_rec["questions"] = {qn: rec["questions"][qn] for qn in ambig_qns}

        trace = self._generate_think_trace(
            sub_rec,
            max_new_tokens=max_think_tokens,
            temperature=temperature,
            top_p=top_p,
            think_prefix=think_prefix,
        )
        n_trace_tok = len(self.tokenizer.encode(trace, add_special_tokens=False)) if trace else 0
        if n_trace_tok < min_think_tokens:
            return {
                "mode": mode,
                "answers": s1_dec,
                "escalated_questions": [],
                "think_trace": trace,
                "uncertainty": s1_res.get("uncertainty", {}),
            }

        alpha = (
            float(self.calibration.get("alpha_on", 0.4533))
            if think_blend_alpha is None and self.calibration
            else (0.4533 if think_blend_alpha is None else float(think_blend_alpha))
        )
        sub_rec["state"]["reasoning_trace"] = trace
        tth_res = self._prefill_score(sub_rec, is_on=True)
        tth_dec = tth_res["decisions"]

        merged: Dict[str, Any] = {}
        for qn in rec["questions"]:
            if qn in ambig_qns and qn in tth_dec:
                merged[qn] = self._blend_decision_probs(s1_dec[qn], tth_dec[qn], alpha=alpha)
            else:
                merged[qn] = s1_dec[qn]

        return {
            "mode": mode,
            "answers": merged,
            "escalated_questions": ambig_qns,
            "think_trace": trace,
            "uncertainty": s1_res.get("uncertainty", {}),
        }
