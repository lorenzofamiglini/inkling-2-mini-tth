"""
Standalone inference wrapper for Inkling-2-Mini-TTH-v1 (Think-Then-Head).

Supports four operating modes over all 5 typed decision modalities
(`noul`, `choice`, `score`, `multi_choice`, `rank`) and packed multi-question schemas:
  - `s1`: Single bidirectional L17 prefill (0 generated tokens).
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
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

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
    """LoopJointSchemaHead with post-projection RMSNorm matching Phase 6/7 training."""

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
        max_length: int = 4096,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.head = head
        self.encoder = SchemaRecordEncoder(tokenizer, max_length=max_length)
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | Path = "lollofam/Inkling-2-Mini-TTH-v1",
        *,
        adapter_dir: Optional[str | Path] = None,
        head_ckpt: Optional[str | Path] = None,
        base_model_id: str = "unsloth/Inkling-2-Mini-unsloth-bnb-4bit",
        max_seq_length: int = 4096,
        load_in_4bit: bool = True,
        device: Optional[str] = None,
    ) -> "InklingTTH":
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if adapter_dir is None or head_ckpt is None:
            local_root = Path(repo_id_or_dir)
            if not local_root.exists():
                from huggingface_hub import snapshot_download

                local_root = Path(
                    snapshot_download(
                        repo_id=str(repo_id_or_dir),
                        allow_patterns=["adapter/*", "decision_head.pt", "lora_l6_17/*", "phase7_v3_head.pt"],
                    )
                )
            if adapter_dir is None:
                adapter_dir = local_root / "adapter" if (local_root / "adapter").exists() else local_root / "lora_l6_17"
            if head_ckpt is None:
                head_ckpt = (
                    local_root / "decision_head.pt"
                    if (local_root / "decision_head.pt").exists()
                    else local_root / "phase7_v3_head.pt"
                )

        dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

        try:
            from unsloth import FastModel  # type: ignore

            base_model, proc = FastModel.from_pretrained(
                model_name=base_model_id,
                max_seq_length=max_seq_length,
                dtype=dtype,
                load_in_4bit=load_in_4bit,
            )
            tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
        except ImportError:
            tok = AutoTokenizer.from_pretrained(base_model_id)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )

        if getattr(tok, "pad_token_id", None) is None:
            tok.pad_token = tok.eos_token

        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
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
        ckpt = torch.load(str(head_ckpt), map_location=dev)
        state_dict = ckpt["head_state_dict"] if "head_state_dict" in ckpt else ckpt
        head.load_state_dict(state_dict, strict=True)
        head.eval()

        return cls(peft_model, tok, backbone, head, max_length=max_seq_length, device=dev)

    @torch.no_grad()
    def _prefill_score(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        _set_full_attn_causal(self.model, False)
        enc = self.encoder.encode(rec)
        ids = enc.input_ids.unsqueeze(0).to(self.backbone.input_device)
        msk = enc.attention_mask.unsqueeze(0).to(self.backbone.input_device)
        st_23 = self.backbone.prefill(
            input_ids=ids,
            attention_mask=msk,
            return_cache=False,
        )["loop_hidden_states"][:, 1:3, :, :].to(device=self.device, dtype=torch.float32)
        out = self.head(st_23[:, 1], [enc], loop_hidden_states=st_23)
        return decode_record_predictions(out["option_logits"][0], enc, self.head)

    @torch.no_grad()
    def _generate_think_trace(self, rec: Dict[str, Any], max_new_tokens: int = 1024) -> str:
        prompt = self.tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": "Analyze the state and schema carefully. Think step-by-step concisely inside thought tags before answering.",
                },
                {
                    "role": "user",
                    "content": f"State: {json.dumps(rec['state'], ensure_ascii=False)}\nQuestions: {json.dumps(rec['questions'], ensure_ascii=False)}",
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        if "<|content_thought|>" not in prompt:
            prompt = prompt + "<|content_thought|>"

        toks = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.backbone.input_device)

        _set_full_attn_causal(self.model, True)
        try:
            with self.model.disable_adapter():
                gen = self.model.generate(
                    **toks,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            txt = self.tokenizer.decode(gen[0, toks["input_ids"].shape[1] :], skip_special_tokens=False)
            m = re.search(r"(.*?)(?:<\|content_text\|>|<\|end_of_thought\|>|<\|im_end\|>|$)", txt, flags=re.S)
            return (m.group(1) if m else txt).strip()
        finally:
            _set_full_attn_causal(self.model, False)

    def predict(
        self,
        record: Dict[str, Any],
        mode: str = "tth_per_question",
        tau: float = 0.8503,
        max_think_tokens: int = 1024,
    ) -> Dict[str, Any]:
        """Run System-1 or selective Think-Then-Head inference on a schema record."""
        if mode not in ("s1", "tth_per_question", "tth_record", "tth_full"):
            raise ValueError(f"Unknown mode {mode!r}; expected 's1', 'tth_per_question', 'tth_record', or 'tth_full'")

        rec = _sanitize_record(record)
        s1_res = self._prefill_score(rec)
        s1_dec = s1_res["decisions"]

        if mode == "s1":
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

        trace = self._generate_think_trace(sub_rec, max_new_tokens=max_think_tokens)
        sub_rec["state"]["reasoning_trace"] = trace
        tth_res = self._prefill_score(sub_rec)
        tth_dec = tth_res["decisions"]

        merged: Dict[str, Any] = {}
        for qn in rec["questions"]:
            merged[qn] = tth_dec[qn] if qn in ambig_qns and qn in tth_dec else s1_dec[qn]

        return {
            "mode": mode,
            "answers": merged,
            "escalated_questions": ambig_qns,
            "think_trace": trace,
            "uncertainty": s1_res.get("uncertainty", {}),
        }
