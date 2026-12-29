"""
Official `apolinario/decision-index` Engine & `/v1/systemone` Server for Inkling-2-Mini-TTH-Decision (TTH-v4.0).

Supports four operating modes:
  - `loop2`: Native Loop-2 early exit (30L, 0 tokens, fastest).
  - `s1`: Full System-1 bidirectional L17 prefill with fused FlexAttention (<= 16,384 tok, 0 tokens).
  - `tth_per_question`: Default selective Think-Then-Head. Locks confident questions (`margin >= tau`)
    and long contexts (`> long_context_s1_threshold`) at 0 tokens; runs budgeted `<think>`
    (`max_think_tokens=128`, `think_prefix="auto"`, `timeout=0.90s`) only on short uncertain
    sub-questions for `< 1,000 ms` RTX PRO 6000 target latency, with graceful S1 fallback on timeout.
  - `fast_hybrid` / `fast_hybrid_1024`: Aliases for `tth_per_question`.
"""

from __future__ import annotations

import argparse
import copy
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    from decision_index.engines import Engine, Unsupported  # type: ignore
except ImportError:
    class Engine:  # type: ignore
        pass

    class Unsupported(RuntimeError):  # type: ignore
        pass

from inkling_tth import InklingTTH, _sanitize_record


class TTHDecisionIndexEngine(Engine):
    """`apolinario/decision-index` Engine subclass for Inkling-2-Mini-TTH-Decision (TTH-v4.0)."""

    name = "inkling-2-mini-tth-decision"
    latency = (
        "In-process request wall time including schema encoding, bidirectional L17 FlexAttention prefill, "
        "and optional budgeted <think> escalation; excludes model loading."
    )

    def __init__(
        self,
        model: str = "lollofam/Inkling-2-Mini-TTH-Decision",
        *,
        mode: str = "tth_per_question",
        tau: float = 0.85,
        max_think_tokens: int = 128,
        min_think_tokens: int = 12,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_seq_length: int = 16384,
        think_prefix: str = "auto",
        long_context_s1_threshold: int = 2048,
        think_blend_alpha: Optional[float] = None,
        think_timeout_s: float = 0.90,
        think_server_url: Optional[str] = None,
        think_model: str = "inkling-2-mini",
        adapter_dir: Optional[str | Path] = None,
        head_ckpt: Optional[str | Path] = None,
        base_model_id: str = "thinkingmachines/Inkling-2-Mini",
        full_attention_bidirectional: Optional[bool] = True,
        enable_chunked_attention: bool = True,
        use_flex_attention: bool = True,
        chunk_q: int = 512,
        chunk_min_len: int = 1024,
        device: Optional[str] = None,
        **options: Any,
    ):
        super().__init__(**options)
        if mode not in ("loop2", "s1", "tth_per_question", "fast_hybrid", "fast_hybrid_1024"):
            raise ValueError(
                f"Unsupported mode {mode!r}; expected 'loop2', 's1', 'tth_per_question', 'fast_hybrid', or 'fast_hybrid_1024'"
            )
        self.model_name = model
        self.base_model_id = base_model_id
        self.mode = mode
        self.tau = float(tau)
        self.max_think_tokens = int(max_think_tokens)
        self.min_think_tokens = int(min_think_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_seq_length = int(max_seq_length)
        self.think_prefix = str(think_prefix)
        self.long_context_s1_threshold = int(long_context_s1_threshold)
        self.think_blend_alpha = float(think_blend_alpha) if think_blend_alpha is not None else None
        self.think_timeout_s = float(think_timeout_s)
        self.think_server_url = think_server_url.rstrip("/") if think_server_url else None
        self.think_model = think_model
        self.provenance = {
            "kind": "custom_engine",
            "model": model,
            "base_model": base_model_id,
            "mode": mode,
            "policy": (
                "Unmodified state and questions encoded into [STATE]/[SCHEMA] and scored via "
                "bidirectional L17 FlexAttention readout; prompts exceeding max_seq_length raise "
                "Unsupported without truncation. Inputs > long_context_s1_threshold stay on 0-tok S1."
            ),
        }

        self.engine = InklingTTH.from_pretrained(
            model,
            adapter_dir=adapter_dir,
            head_ckpt=head_ckpt,
            base_model_id=base_model_id,
            max_seq_length=self.max_seq_length,
            full_attention_bidirectional=full_attention_bidirectional,
            enable_chunked_attention=enable_chunked_attention,
            use_flex_attention=use_flex_attention,
            chunk_q=chunk_q,
            chunk_min_len=chunk_min_len,
            device=device,
        )

    def synchronize(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def runtime(self) -> Dict[str, Any]:
        import torch

        return {
            "device": str(self.engine.device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
        }

    def _check_context_budget(self, rec: Dict[str, Any]) -> int:
        # Strict no-truncation rule: fail loudly with Unsupported if prompt exceeds max_seq_length
        state_txt = self.engine.encoder._serialize_state(rec["state"])
        txt = state_txt + "\n" + json.dumps(rec["questions"], ensure_ascii=False)
        n_tok = len(self.engine.tokenizer(txt, add_special_tokens=False)["input_ids"])
        if n_tok + 64 > self.max_seq_length:
            raise Unsupported(f"maximum context length ({self.max_seq_length}) exceeded: {n_tok} tokens")
        return n_tok

    def _call_fast_think_server(self, rec: Dict[str, Any]) -> str:
        if not self.think_server_url:
            return self.engine._generate_think_trace(
                rec,
                max_new_tokens=self.max_think_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                think_prefix=self.think_prefix,
            )
        sys_msg, pfx = InklingTTH._resolve_think_prefix(rec, think_prefix=self.think_prefix)
        messages = [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": (
                    f"State: {json.dumps(rec['state'], ensure_ascii=False)}\n"
                    f"Questions: {json.dumps(rec['questions'], ensure_ascii=False)}"
                ),
            },
        ]
        if pfx:
            messages.append({"role": "assistant", "content": pfx})
        payload = json.dumps(
            {
                "model": self.think_model,
                "messages": messages,
                "reasoning_effort": "low",
                "max_tokens": self.max_think_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.think_server_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.think_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            body = (msg.get("reasoning_content") or msg.get("reasoning") or msg.get("content") or "").strip()
            return (pfx + body).strip() if (pfx and body) else body
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, ValueError):
            # Graceful S1 fallback to preserve latency floor and availability
            return ""

    @staticmethod
    def _format_answer(q_spec: Dict[str, Any], dec: Dict[str, Any]) -> Dict[str, Any]:
        qt = q_spec["type"]
        if qt == "noul":
            p_yes = min(max(float(dec["prob"]), 0.0), 1.0)
            return {"type": "noul", "noul": p_yes}
        if qt in ("choice", "score"):
            raw_opts = q_spec.get("criteria") or q_spec.get("scale") or {}
            keys = list(raw_opts.keys()) if isinstance(raw_opts, dict) else [str(x) for x in raw_opts]
            raw_probs = dec.get("probs", {})
            probs = {k: max(0.0, float(raw_probs.get(k, 0.0))) for k in keys}
            s = sum(probs.values())
            if s <= 0.0 and keys:
                probs = {k: 1.0 / len(keys) for k in keys}
            elif s > 0.0:
                probs = {k: v / s for k, v in probs.items()}
            chosen = str(dec.get("choice", dec.get("best_level")))
            if chosen not in probs and probs:
                chosen = max(probs, key=probs.__getitem__)
            return {"type": qt, "choice": chosen, "probabilities": probs}
        if qt == "multi_choice":
            return {"type": "multi_choice", "selected": list(dec["selected"]), "probabilities": dec["probs"]}
        return {"type": "rank", "ranking": list(dec["ranking"]), "probabilities": dec["probs"]}

    def __call__(self, state: Any, questions: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        rec = _sanitize_record({"state": state, "questions": questions})
        n_input_tok = self._check_context_budget(rec)

        use_loop2 = self.mode == "loop2"
        s1_res = self.engine._prefill_score(rec, use_loop2=use_loop2, is_on=False)
        s1_dec = s1_res["decisions"]

        final_dec = dict(s1_dec)
        esc_qns = []
        trace = None
        n_trace_tok = 0

        is_hybrid = self.mode in ("tth_per_question", "fast_hybrid", "fast_hybrid_1024")
        if is_hybrid and n_input_tok <= self.long_context_s1_threshold:
            esc_qns = [qn for qn, d in s1_dec.items() if float(d["confidence"]) < self.tau]
            if esc_qns:
                sub_rec = copy.deepcopy(rec)
                if len(esc_qns) < len(rec["questions"]):
                    sub_rec["questions"] = {qn: rec["questions"][qn] for qn in esc_qns}
                trace = self._call_fast_think_server(sub_rec)
                n_trace_tok = len(self.engine.tokenizer.encode(trace, add_special_tokens=False)) if trace else 0
                if n_trace_tok >= self.min_think_tokens:
                    cal = getattr(self.engine, "calibration", None) or {}
                    alpha = self.think_blend_alpha if self.think_blend_alpha is not None else float(cal.get("alpha_on", 0.4533))
                    sub_rec["state"]["reasoning_trace"] = trace
                    tth_dec = self.engine._prefill_score(sub_rec, use_loop2=False, is_on=True)["decisions"]
                    for qn in esc_qns:
                        if qn in tth_dec:
                            final_dec[qn] = self.engine._blend_decision_probs(s1_dec[qn], tth_dec[qn], alpha=alpha)
                else:
                    esc_qns = []

        answers = {qn: self._format_answer(questions[qn], final_dec[qn]) for qn in questions}
        resp = {
            "model": self.model_name,
            "answers": answers,
            "usage": {"input_tokens": n_input_tok},
        }
        raw_meta = {
            "mode": self.mode,
            "escalated_questions": esc_qns,
            "has_trace": trace is not None and n_trace_tok >= self.min_think_tokens,
            "n_trace_tokens": n_trace_tok,
        }
        return resp, raw_meta


# Backward-compatible alias
TTHv2DecisionIndexEngine = TTHDecisionIndexEngine


def serve_http(args: argparse.Namespace) -> None:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn

    engine = TTHDecisionIndexEngine(
        model=args.model,
        mode=args.mode,
        tau=args.tau,
        max_think_tokens=args.max_think_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        max_seq_length=args.max_seq_length,
        think_prefix=args.think_prefix,
        long_context_s1_threshold=args.long_context_s1_threshold,
        think_blend_alpha=args.think_blend_alpha,
        think_timeout_s=args.think_timeout_s,
        use_flex_attention=not args.no_flex_attention,
        think_server_url=args.think_server_url,
        think_model=args.think_model,
    )
    app = FastAPI(title="Inkling-2-Mini-TTH-Decision SystemOne Server")

    class Req(BaseModel):
        model: Optional[str] = None
        state: Any = ""
        questions: Dict[str, Any]

    @app.post("/v1/systemone")
    def systemone(req: Req):
        try:
            resp, _ = engine(req.state, req.questions)
            return resp
        except Unsupported as ex:
            raise HTTPException(status_code=413, detail=str(ex))

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--serve", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="lollofam/Inkling-2-Mini-TTH-Decision")
    p.add_argument(
        "--mode",
        default="tth_per_question",
        choices=["loop2", "s1", "tth_per_question", "fast_hybrid", "fast_hybrid_1024"],
    )
    p.add_argument("--tau", type=float, default=0.85)
    p.add_argument("--max-think-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-seq-length", type=int, default=16384)
    p.add_argument("--think-prefix", default="auto")
    p.add_argument("--long-context-s1-threshold", type=int, default=2048)
    p.add_argument("--think-blend-alpha", type=float, default=None)
    p.add_argument("--think-timeout-s", type=float, default=0.90)
    p.add_argument("--no-flex-attention", action="store_true")
    p.add_argument("--think-server-url", default=None)
    p.add_argument("--think-model", default="inkling-2-mini")
    ns = p.parse_args()
    if ns.serve:
        serve_http(ns)
