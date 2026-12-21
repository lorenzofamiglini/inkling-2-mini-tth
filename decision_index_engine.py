"""
Official `apolinario/decision-index` Engine & `/v1/systemone` Server for Inkling-2-Mini-TTH-v2.

Supports three operating modes:
  - `loop2`: Native Loop-2 early exit (30L, 0 tokens, fastest)
  - `s1`: Full System-1 bidirectional L17 prefill (42L, 0 tokens)
  - `fast_hybrid_1024`: 0-tok S1 prefill, escalating only uncertain sub-questions
    (`margin < tau`) to a fast local `llama-server`/`vLLM` OpenAI endpoint with
    N-gram prompt lookup (recommended `tau=0.55` for <=1000ms RTX PRO 6000 p80).
"""

from __future__ import annotations

import argparse
import copy
import json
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


class TTHv2DecisionIndexEngine(Engine):
    """`apolinario/decision-index` Engine subclass for Inkling-2-Mini-TTH-v2."""

    name = "inkling-2-mini-tth-v2-s1"
    latency = "In-process request wall time including schema encoding and bidirectional L17 prefill; excludes model loading."

    def __init__(
        self,
        model: str = "lollofam/Inkling-2-Mini-TTH-v2",
        *,
        mode: str = "s1",
        tau: float = 0.55,
        max_think_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_seq_length: int = 8192,
        think_server_url: Optional[str] = None,
        think_model: str = "inkling-2-mini",
        adapter_dir: Optional[str | Path] = None,
        head_ckpt: Optional[str | Path] = None,
        base_model_id: str = "unsloth/Inkling-2-Mini-unsloth-bnb-4bit",
        device: Optional[str] = None,
        **options: Any,
    ):
        super().__init__(**options)
        if mode not in ("loop2", "s1", "fast_hybrid_1024"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'loop2', 's1', or 'fast_hybrid_1024'")
        self.model_name = model
        self.base_model_id = base_model_id
        self.mode = mode
        self.tau = float(tau)
        self.max_think_tokens = int(max_think_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_seq_length = int(max_seq_length)
        self.think_server_url = think_server_url.rstrip("/") if think_server_url else None
        self.think_model = think_model
        self.provenance = {
            "kind": "custom_engine",
            "model": model,
            "base_model": base_model_id,
            "mode": mode,
            "policy": (
                "Unmodified state and questions encoded into [STATE]/[SCHEMA] and scored via "
                "bidirectional L17 loop readout; prompts exceeding max_seq_length raise Unsupported without truncation."
            ),
        }

        self.engine = InklingTTH.from_pretrained(
            model,
            adapter_dir=adapter_dir,
            head_ckpt=head_ckpt,
            base_model_id=base_model_id,
            max_seq_length=self.max_seq_length,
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
            )
        payload = json.dumps(
            {
                "model": self.think_model,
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
        req = urllib.request.Request(
            f"{self.think_server_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        return (msg.get("reasoning_content") or msg.get("reasoning") or msg.get("content") or "").strip()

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
        n_tok = self._check_context_budget(rec)

        use_loop2 = self.mode == "loop2"
        s1_res = self.engine._prefill_score(rec, use_loop2=use_loop2)
        s1_dec = s1_res["decisions"]

        final_dec = dict(s1_dec)
        esc_qns = []
        trace = None

        if self.mode == "fast_hybrid_1024":
            esc_qns = [qn for qn, d in s1_dec.items() if float(d["confidence"]) < self.tau]
            if esc_qns:
                sub_rec = copy.deepcopy(rec)
                if len(esc_qns) < len(rec["questions"]):
                    sub_rec["questions"] = {qn: rec["questions"][qn] for qn in esc_qns}
                trace = self._call_fast_think_server(sub_rec)
                sub_rec["state"]["reasoning_trace"] = trace
                tth_dec = self.engine._prefill_score(sub_rec, use_loop2=False)["decisions"]
                for qn in esc_qns:
                    if qn in tth_dec:
                        final_dec[qn] = tth_dec[qn]

        answers = {qn: self._format_answer(questions[qn], final_dec[qn]) for qn in questions}
        resp = {
            "model": self.model_name,
            "answers": answers,
            "usage": {"input_tokens": n_tok},
        }
        raw_meta = {"mode": self.mode, "escalated_questions": esc_qns, "has_trace": trace is not None}
        return resp, raw_meta


def serve_http(args: argparse.Namespace) -> None:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn

    engine = TTHv2DecisionIndexEngine(
        model=args.model,
        mode=args.mode,
        tau=args.tau,
        max_think_tokens=args.max_think_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        max_seq_length=args.max_seq_length,
        think_server_url=args.think_server_url,
        think_model=args.think_model,
    )
    app = FastAPI(title="Inkling-2-Mini-TTH-v2 SystemOne Server")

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
    p.add_argument("--model", default="lollofam/Inkling-2-Mini-TTH-v2")
    p.add_argument("--mode", default="fast_hybrid_1024", choices=["loop2", "s1", "fast_hybrid_1024"])
    p.add_argument("--tau", type=float, default=0.55)
    p.add_argument("--max-think-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--think-server-url", default=None)
    p.add_argument("--think-model", default="inkling-2-mini")
    ns = p.parse_args()
    if ns.serve:
        serve_http(ns)
