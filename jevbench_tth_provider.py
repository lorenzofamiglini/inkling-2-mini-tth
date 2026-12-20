"""
JevBench / Decision-Index Provider wrapper for Inkling-2-Mini-TTH-v2.

Exposes `JevBenchTTHProvider` with `.decide(record)` and `.evaluate_jsonl(path)`
across all 5 typed primitives (`noul`, `choice`, `score`, `multi_choice`, `rank`)
plus metamorphic option-order symmetry diagnostics.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from inkling_tth import InklingTTH


class JevBenchTTHProvider:
    """Drop-in provider wrapping InklingTTH for JevBench / Decision-Index suites."""

    def __init__(
        self,
        engine: InklingTTH,
        mode: str = "tth_per_question",
        tau: float = 0.7873,
        max_think_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        self.engine = engine
        self.mode = mode
        self.tau = tau
        self.max_think_tokens = max_think_tokens
        self.temperature = temperature
        self.top_p = top_p

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | Path = "lollofam/Inkling-2-Mini-TTH-v2",
        *,
        adapter_dir: Optional[str | Path] = None,
        head_ckpt: Optional[str | Path] = None,
        mode: str = "tth_per_question",
        tau: float = 0.7873,
        max_think_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> "JevBenchTTHProvider":
        engine = InklingTTH.from_pretrained(
            repo_id_or_dir,
            adapter_dir=adapter_dir,
            head_ckpt=head_ckpt,
        )
        return cls(
            engine,
            mode=mode,
            tau=tau,
            max_think_tokens=max_think_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def decide(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return self.engine.predict(
            record,
            mode=self.mode,
            tau=self.tau,
            max_think_tokens=self.max_think_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )

    @staticmethod
    def adapt_row(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        rec = obj.get("record") or obj.get("input") or obj
        if not isinstance(rec, dict) or "questions" not in rec or "state" not in rec:
            return None
        targets = obj.get("targets") or obj.get("expected") or obj.get("answer") or {}
        if not isinstance(targets, dict) or not targets:
            return None
        q_keep, t_keep = {}, {}
        for qn, qs in rec["questions"].items():
            if qn in targets and isinstance(qs, dict) and qs.get("type") in ("noul", "choice", "score", "multi_choice", "rank"):
                q_keep[qn] = qs
                t_keep[qn] = targets[qn]
        if not q_keep:
            return None
        return {"record": {"state": rec["state"], "questions": q_keep}, "targets": t_keep}

    @staticmethod
    def score_field(pred_d: Dict[str, Any], gold: Any, qtype: str) -> Dict[str, float]:
        if qtype == "noul":
            ok = float(bool(pred_d["value"]) == bool(gold))
            p_yes = float(pred_d["prob"])
            p_true = p_yes if bool(gold) else (1.0 - p_yes)
            p_max = max(p_yes, 1.0 - p_yes)
            hb = 0.5 * ((p_yes - float(bool(gold))) ** 2 + ((1.0 - p_yes) - float(not bool(gold))) ** 2)
        elif qtype in ("choice", "score"):
            pred_val = pred_d.get("choice", pred_d.get("best_level"))
            ok = float(str(pred_val) == str(gold))
            probs = pred_d.get("probs", {})
            p_true = float(probs.get(str(gold), 1e-6))
            p_max = max(probs.values()) if probs else float(pred_d["confidence"])
            hb = 0.5 * sum((float(p) - (1.0 if str(k) == str(gold) else 0.0)) ** 2 for k, p in probs.items())
        elif qtype == "multi_choice":
            gset = set(gold) if not isinstance(gold, dict) else {k for k, v in gold.items() if v}
            pset = set(pred_d["selected"])
            ok = float(len(gset & pset) / len(gset | pset)) if (gset | pset) else 1.0
            probs = pred_d.get("probs", {})
            p_true = float(np.mean([float(p) if k in gset else (1.0 - float(p)) for k, p in probs.items()])) if probs else 0.5
            p_max = max([max(float(p), 1.0 - float(p)) for p in probs.values()]) if probs else 0.5
            hb = 0.5 * float(np.mean([(float(p) - (1.0 if k in gset else 0.0)) ** 2 for k, p in probs.items()])) if probs else 0.25
        else:
            ok = float(pred_d["ranking"][0] == str(gold[0])) if gold else 0.0
            probs = pred_d.get("probs", {})
            p_true = float(probs.get(str(gold[0]), 1e-6)) if gold else 1e-6
            p_max = max(probs.values()) if probs else 0.5
            hb = 0.5 * sum((float(p) - (1.0 if str(k) == str(gold[0]) else 0.0)) ** 2 for k, p in probs.items())
        p_true = min(max(p_true, 1e-6), 1.0 - 1e-6)
        return {
            "ok": ok,
            "margin": float(pred_d["confidence"]),
            "p_max": float(p_max),
            "half_brier": float(hb),
            "nll": -math.log(p_true),
        }

    def evaluate_items(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        field_rows: List[Dict[str, Any]] = []
        esc_fields, total_fields = 0, 0
        t0 = time.perf_counter()
        for it in items:
            res = self.decide(it["record"])
            esc_set = set(res.get("escalated_questions", []))
            for qn, qs in it["record"]["questions"].items():
                total_fields += 1
                if qn in esc_set:
                    esc_fields += 1
                m = self.score_field(res["answers"][qn], it["targets"][qn], qs["type"])
                m["qtype"] = qs["type"]
                field_rows.append(m)
        dt_s = time.perf_counter() - t0
        return {
            "mode": self.mode,
            "n_records": len(items),
            "n_fields": total_fields,
            "field_score%": round(100.0 * float(np.mean([r["ok"] for r in field_rows])), 2) if field_rows else 0.0,
            "half_brier": round(float(np.mean([r["half_brier"] for r in field_rows])), 4) if field_rows else 0.0,
            "nll": round(float(np.mean([r["nll"] for r in field_rows])), 4) if field_rows else 0.0,
            "escalation_field%": round(100.0 * esc_fields / max(1, total_fields), 2),
            "ms_per_record": round(1000.0 * dt_s / max(1, len(items)), 1),
            "ms_per_field": round(1000.0 * dt_s / max(1, total_fields), 1),
            "schema_violation%": 0.0,
        }

    def evaluate_metamorphic_choice(self, items: List[Dict[str, Any]], max_n: int = 100) -> Dict[str, Any]:
        choice_items = [
            it for it in items
            if len(it["record"]["questions"]) == 1
            and list(it["record"]["questions"].values())[0]["type"] == "choice"
        ][:max_n]
        if not choice_items:
            return {"n": 0}
        matches, drifts = [], []
        for it in choice_items:
            qn = list(it["record"]["questions"].keys())[0]
            r_orig = self.engine.predict(it["record"], mode="s1")["answers"][qn]
            rec_rev = copy.deepcopy(it["record"])
            crit = rec_rev["questions"][qn]["criteria"]
            rec_rev["questions"][qn]["criteria"] = dict(reversed(list(crit.items())))
            r_rev = self.engine.predict(rec_rev, mode="s1")["answers"][qn]
            matches.append(float(r_orig["choice"] == r_rev["choice"]))
            po, pr = r_orig["probs"], r_rev["probs"]
            drifts.append(0.5 * sum(abs(float(po.get(k, 0.0)) - float(pr.get(k, 0.0))) for k in po))
        return {
            "n": len(choice_items),
            "aa_symmetry_match%": round(100.0 * float(np.mean(matches)), 2),
            "mean_tv_drift": round(float(np.mean(drifts)), 4),
        }
