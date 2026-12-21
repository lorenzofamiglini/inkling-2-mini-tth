"""
High-throughput production Engine for Inkling-2-Mini-TTH-v2 (`FastTTHEngine`).

Combines:
  1. Native Loop-2 (30L) 0-token gate + optional offline LoRA merge (`bf16`)
     + compiled DeltaNet kernels (`causal-conv1d` / `flash-linear-attention`).
  2. Streaming SSE `<think>` client for `llama-server` (`--lookup` n-gram
     speculative decoding + flash-attn + q8_0 KV cache) with:
       - Guard 1: Live 8-gram (2x) loop-breaker
       - Guard 2: Adaptive 256-token (~190-word) prefix early-stop using
         TTH-v2's calibrated L17 margin head (`tau_stop`).
"""

from __future__ import annotations

import copy
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

try:
    from decision_index.engines import Engine, Unsupported  # type: ignore
except ImportError:
    class Engine:  # type: ignore
        def __init__(self, **options: Any):
            self.options = options

    class Unsupported(RuntimeError):  # type: ignore
        pass

from decision_index_engine import TTHv2DecisionIndexEngine
from inkling_tth import InklingTTH, _sanitize_record


class FastTTHEngine(Engine):
    """Optimized System-1 + Streaming Guarded Think-Then-Head Engine."""

    name = "inkling-2-mini-fast-tth-v2"
    latency = (
        "In-process wall time including schema encoding, Loop-2 gate, and "
        "selective streaming <think> + L17 readout; excludes model loading."
    )

    def __init__(
        self,
        model: str = "lollofam/Inkling-2-Mini-TTH-v2",
        *,
        base_model_id: str = "thinkingmachines/Inkling-2-Mini",
        mode: str = "fast_hybrid",
        use_loop2_gate: bool = True,
        tau: float = 0.40,
        early_stop_words: int = 190,
        tau_stop: float = 0.85,
        max_think_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_seq_length: int = 8192,
        think_server_url: Optional[str] = "http://127.0.0.1:8080",
        think_model: str = "inkling-2-mini",
        merge_lora: bool = True,
        loop_ngram_n: int = 8,
        loop_ngram_max_repeats: int = 2,
        adapter_dir: Optional[str | Path] = None,
        head_ckpt: Optional[str | Path] = None,
        device: Optional[str] = None,
        **options: Any,
    ):
        super().__init__(**options)
        if mode not in ("loop2", "s1", "fast_hybrid"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'loop2', 's1', or 'fast_hybrid'")

        self.model_name = model
        self.base_model_id = base_model_id
        self.mode = mode
        self.use_loop2_gate = bool(use_loop2_gate)
        self.tau = float(tau)
        self.early_stop_words = int(early_stop_words)
        self.tau_stop = float(tau_stop)
        self.max_think_tokens = int(max_think_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_seq_length = int(max_seq_length)
        self.think_server_url = think_server_url.rstrip("/") if think_server_url else None
        self.think_model = think_model
        self.loop_ngram_n = int(loop_ngram_n)
        self.loop_ngram_max_repeats = int(loop_ngram_max_repeats)

        is_bnb_4bit = "4bit" in base_model_id.lower() or "bnb" in base_model_id.lower()
        self.engine = InklingTTH.from_pretrained(
            model,
            adapter_dir=adapter_dir,
            head_ckpt=head_ckpt,
            base_model_id=base_model_id,
            max_seq_length=self.max_seq_length,
            load_in_4bit=is_bnb_4bit,
            device=device,
        )

        # Merge LoRA into base weights for zero PEFT overhead in S1/Loop2 or when <think> runs on external server
        self.lora_merged = False
        if merge_lora and (self.think_server_url or mode in ("s1", "loop2")) and not is_bnb_4bit:
            if hasattr(self.engine.model, "merge_and_unload"):
                self.engine.model = self.engine.model.merge_and_unload()
                self.engine.model.eval()
                self.engine.backbone.model = self.engine.model
                self.lora_merged = True

        self.provenance = {
            "kind": "custom_fast_engine",
            "model": model,
            "base_model": base_model_id,
            "mode": mode,
            "use_loop2_gate": self.use_loop2_gate,
            "tau": self.tau,
            "early_stop_words": self.early_stop_words,
            "tau_stop": self.tau_stop,
            "lora_merged": self.lora_merged,
            "policy": (
                "Unmodified state and questions encoded into [STATE]/[SCHEMA]; "
                "Loop-2/S1 gate with streaming guarded <think> and bidirectional L17 readout."
            ),
        }

    def synchronize(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def runtime(self) -> Dict[str, Any]:
        return {
            "device": str(self.engine.device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "lora_merged": self.lora_merged,
        }

    def _check_context_budget(self, rec: Dict[str, Any]) -> int:
        state_txt = self.engine.encoder._serialize_state(rec["state"])
        txt = state_txt + "\n" + json.dumps(rec["questions"], ensure_ascii=False)
        n_tok = len(self.engine.tokenizer(txt, add_special_tokens=False)["input_ids"])
        if n_tok + 64 > self.max_seq_length:
            raise Unsupported(f"maximum context length ({self.max_seq_length}) exceeded: {n_tok} tokens")
        return n_tok

    def _build_think_payload(self, rec: Dict[str, Any], stream: bool = True) -> bytes:
        return json.dumps(
            {
                "model": self.think_model,
                "stream": stream,
                "messages": [
                    {"role": "system", "content": "Analyze the state and question carefully before deciding."},
                    {
                        "role": "user",
                        "content": (
                            f"State: {json.dumps(rec['state'], ensure_ascii=False)}\n"
                            f"Questions: {json.dumps(rec['questions'], ensure_ascii=False)}"
                        ),
                    },
                ],
                "max_tokens": self.max_think_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
            }
        ).encode("utf-8")

    def _stream_think_with_guards(
        self,
        sub_rec: Dict[str, Any],
        esc_qns: List[str],
    ) -> Tuple[str, Dict[str, Any], str]:
        if not self.think_server_url:
            trace = self.engine._generate_think_trace(
                sub_rec,
                max_new_tokens=self.max_think_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
            )
            scored = copy.deepcopy(sub_rec)
            scored["state"]["reasoning_trace"] = trace
            dec = self.engine._prefill_score(scored, use_loop2=False)["decisions"]
            return trace, dec, "local_eos"

        req = urllib.request.Request(
            f"{self.think_server_url}/v1/chat/completions",
            data=self._build_think_payload(sub_rec, stream=True),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        chunks: List[str] = []
        ngram_counts: Dict[Tuple[str, ...], int] = {}
        seen_words_len = 0
        early_checked = False
        stop_reason = "eos"

        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        ev = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choice = (ev.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    piece = delta.get("reasoning_content") or delta.get("reasoning") or delta.get("content") or ""
                    if piece:
                        chunks.append(piece)
                        full_text = "".join(chunks)
                        words = full_text.split()

                        # Guard 1: 8-gram loop-breaker
                        if len(words) >= self.loop_ngram_n and len(words) > seen_words_len:
                            start_idx = max(self.loop_ngram_n - 1, seen_words_len)
                            loop_hit = False
                            for i in range(start_idx, len(words)):
                                ng = tuple(words[i - self.loop_ngram_n + 1 : i + 1])
                                cnt = ngram_counts.get(ng, 0) + 1
                                ngram_counts[ng] = cnt
                                if cnt >= self.loop_ngram_max_repeats:
                                    chunks = [" ".join(words[: i - self.loop_ngram_n + 1])]
                                    stop_reason = "loop_break"
                                    loop_hit = True
                                    break
                            seen_words_len = len(words)
                            if loop_hit:
                                break

                        # Guard 2: Adaptive 256-tok prefix early-stop via calibrated L17 margin
                        if (
                            not early_checked
                            and self.early_stop_words > 0
                            and len(words) >= self.early_stop_words
                        ):
                            early_checked = True
                            partial_rec = copy.deepcopy(sub_rec)
                            partial_rec["state"]["reasoning_trace"] = full_text.strip()
                            partial_dec = self.engine._prefill_score(partial_rec, use_loop2=False)["decisions"]
                            min_conf = min(
                                float(d["confidence"])
                                for qn, d in partial_dec.items()
                                if qn in esc_qns
                            )
                            if min_conf >= self.tau_stop:
                                return full_text.strip(), partial_dec, "early_stop_256"

                    if choice.get("finish_reason") is not None:
                        stop_reason = str(choice["finish_reason"])
                        break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
            return "", {}, "server_fallback_s1"

        trace = "".join(chunks).strip()
        final_rec = copy.deepcopy(sub_rec)
        final_rec["state"]["reasoning_trace"] = trace
        final_dec = self.engine._prefill_score(final_rec, use_loop2=False)["decisions"]
        return trace, final_dec, stop_reason

    def __call__(self, state: Any, questions: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        rec = _sanitize_record({"state": state, "questions": questions})
        n_tok = self._check_context_budget(rec)

        gate_loop2 = True if self.mode == "loop2" else (self.use_loop2_gate if self.mode == "fast_hybrid" else False)
        s1_res = self.engine._prefill_score(rec, use_loop2=gate_loop2)
        s1_dec = s1_res["decisions"]

        final_dec = dict(s1_dec)
        esc_qns: List[str] = []
        stop_reason = "s1_0tok"
        trace: Optional[str] = None

        if self.mode == "fast_hybrid":
            esc_qns = [qn for qn, d in s1_dec.items() if float(d["confidence"]) < self.tau]
            if esc_qns:
                sub_rec = copy.deepcopy(rec)
                if len(esc_qns) < len(rec["questions"]):
                    sub_rec["questions"] = {qn: rec["questions"][qn] for qn in esc_qns}
                trace, tth_dec, stop_reason = self._stream_think_with_guards(sub_rec, esc_qns)
                for qn in esc_qns:
                    if qn in tth_dec:
                        final_dec[qn] = tth_dec[qn]

        answers = {
            qn: TTHv2DecisionIndexEngine._format_answer(questions[qn], final_dec[qn])
            for qn in questions
        }
        resp = {
            "model": self.model_name,
            "answers": answers,
            "usage": {"input_tokens": n_tok},
        }
        raw_meta = {
            "mode": self.mode,
            "escalated_questions": esc_qns,
            "stop_reason": stop_reason,
            "has_trace": trace is not None,
        }
        return resp, raw_meta
