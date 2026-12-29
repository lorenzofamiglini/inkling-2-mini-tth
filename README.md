---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: transformers
tags:
  - decision-model
  - think-then-head
  - calibrated-classification
  - system-1
  - long-context
  - lora
pipeline_tag: text-classification
---

# Inkling-2-Mini-TTH-Decision

**Author:** Lorenzo Famiglini · [GitHub Code](https://github.com/lorenzofamiglini/inkling-2-mini-tth)

`Inkling-2-Mini-TTH-Decision` adds a calibrated decision head and selective reasoning (`Think-Then-Head`) on top of `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `3.4B` active). In Pass 1, a single bidirectional prefill stopped at layer 17 scores `1–64` parallel typed questions with zero generated tokens, up to `16,384` tokens using exact fused `FlexAttention`. In Pass 2, only short uncertain questions (`margin < tau`, `<= 2,048` tokens) trigger a brief native `<think>` trace (`median 83` tokens) before re-scoring through the same head.

![Think-Then-Head Dual-Mode Architecture](assets/tth_architecture_hero.jpg)

## One Prefill, Five Modalities

Every request shares a single `[STATE]` encoding across any mix of `noul`, `choice`, `score`, `multi_choice`, and `rank` questions, locking high-confidence answers at `0` tokens.

![One Prefill Five Modalities](assets/one_prefill_five_modalities.jpg)

## Results

Evaluated on the full Decision Index `0.3` suite (`49/49` families, `144,058` rows, `503,665` questions, `99.18%` coverage). Both DI `0.3` and `Blind-5` were excluded from training and calibration.

| Mode | Macro Skill | Micro Acc | Macro Acc | ECE10 | `EC_g` | Public Rank (`pub`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Thinking OFF** (`0-tok S1`) | `54.41` | `86.69%` | `65.81%` | `0.0357` | `0.9460` | `#222 / 407` |
| **Thinking ON** (`SoT-TokenSkip`) | **`56.88`** | **`87.54%`** | **`68.69%`** | **`0.0314`** | **`0.9538`** | **`#210 / 407`** |

![Decision Index 0.3 Leaderboard](assets/di03_leaderboard.png)

*Exact 1-to-1 comparison on the Public Decision Index (`pub`, `407` models, `2026-12-21`). `TTH-v4.0 ON` (`56.88`) matches `Vega 27B` (`56.97`) and edges out `Kev 27B` (`56.69`), `Cloudflare clef-omni 30B-A3B` (`56.54`), and `Cloudflare clef-flash` (`56.15`). Private splits (`same_skills`, `new_domains`) are not evaluated locally.*

![Thinking ON Gains](assets/thinking_on_gains.png)

*Across `51,999` generated traces (`50,905` rescored after the `>= 12` token filter), median length is `83` tokens (`6.03%` truncated, `0.0%` lazy `< 12` tok). Long-context families stay on `0-tok S1` (e.g. `BFCL 97.8%`, `ToolRet 92.5%`, `ContractNLI 80.1%`, `SGD 67.9%`, `API-Bank 67.5%`).*

![Progression and Calibration](assets/progression_calibration.png)

*On separate held-out checks (`0-tok S1`), `v4.0` reaches `82.50%` on `Blind-5` (`n=800`, `EC_g 0.9562`), `76.25%` on `OOD-Dev` (`n=240`), `75.50%` on `SGD` (`n=200`), and `77.52%` on `v40_long_idval` (`n=1,050`, `2k–8k` tokens).*

## Quickstart

```python
from inkling_tth import InklingTTH

engine = InklingTTH.from_pretrained(
    "lollofam/Inkling-2-Mini-TTH-Decision",
    base_model_id="thinkingmachines/Inkling-2-Mini",
    max_seq_length=16384,
    use_flex_attention=True,
    full_attention_bidirectional=True,
)

record = {
    "state": {"customer_query": "I was charged twice for my subscription."},
    "questions": {
        "intent": {
            "type": "choice",
            "instructions": "Select the matching intent or NONE.",
            "criteria": {
                "duplicate_charge": "Duplicate billing charge",
                "cancel": "Cancel subscription",
                "NONE": "None of the listed intents",
            },
        }
    },
}

print(engine.predict(record, mode="s1"))                # 0-tok System-1
print(engine.predict(record, mode="tth_per_question"))  # selective <think> + log-pool blend
```

## Modes & Reasoning Budget

| Mode | Behavior |
| :--- | :--- |
| `loop2` | Fast early exit at Loop 2 (30L), `0` generated tokens. |
| `s1` | Full bidirectional Loop 2+3 prefill at layer 17, `0` generated tokens. |
| `tth_per_question` | Default. Locks confident questions at `0` tokens; runs `<think>` only on questions with `margin < tau` (inputs `<= 2,048` tok). |
| `tth_record` | Runs `<think>` for the whole record if `min(margin) < tau` (inputs `<= 2,048` tok). |
| `tth_full` | Always runs `<think>` and re-scores, including on inputs longer than `2,048` tokens. |

`think_prefix` controls the optional 0-parameter prompt prefix used before `<think>`: `"auto"` picks a short hint from the keys in `state` (`history` -> `"Active svc: "`, question/math keys -> `"Key eq/fact: "`, otherwise `"Clue -> "`), `"none"` turns it off, and any other string is passed verbatim. When `think_blend_alpha=None`, `predict()` reads `alpha_on` (`0.4533`) from `calibration_v40.json`.

**Short vs longer thinking:** The Thinking ON results above (`56.88`, `ECE10 0.0314`) use short budgeted thinking (`median 83` tokens, default `max_think_tokens=128` to stay under `1,000 ms` on `RTX PRO 6000`). That short pass already delivers most of the gain on math and logic with only small dips on a few verification tasks (`RAGTruth`, `HoVer`). Because the base `<think>` channel is preserved, you can raise `max_think_tokens` (e.g. `256–1024`) when latency is less constrained to give harder multi-step questions more room to reason.

## Notes & Limitations

This release consolidates the earlier `v1` and `v2` prototypes into one repo. Main changes over previous checkpoints: true bidirectional full-attention patching, exact fused `FlexAttention` with sink gating up to `16,384` tokens (`2.8×–5.0×` faster than `chunk_q=256`), a calibrated `max_logit_ood_gate` replacing the fixed `"NONE"` offset (`SGD` `67.5% → 75.5%`), real `2k–8k` long-context training (`8,500` train / `1,050` disjoint `id_val`), and the `v3.9 SoT-TokenSkip` generator with an optional deterministic prefix router. A `SimPO` RL generator was tested and excluded (`-6.0 pp` on `MMLU-Pro`), and a `ToolRet`/`BRIGHT` scorer bug (`str(None)` treated as `"None"`) was fixed before this evaluation.

- Weakest DI `0.3` families (ON): `POP909-chord-pitch-class` (`10.70%`), `HLE-text-MC` (`10.92%`), `RouterBench-5shot` (`11.76%`), `ChessBench-legal-move` (`13.22%`), `RouterBench-0shot` (`17.78%`). Small Thinking ON drops on `RAGTruth` (`-1.85 pp`), `HoVer` (`-0.88 pp`), and `FinEntity` (`-0.84 pp`).
- `max_seq_length=16384` covers `99.56%` of DI `0.3`; the remaining `0.44%` of rows (up to `76,038` tokens) were not evaluated.
- Eval timings were measured on `B200`; on `RTX PRO 6000`, keep `max_think_tokens <= 128` to stay under `1,000 ms` per escalated call. `FlexAttention` is inference-only (`chunked_attention_core` is used for training backward on PyTorch 2.8 Blackwell).

## References

- **Base model:** `thinkingmachines/Inkling-2-Mini` — [huggingface.co/thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **Evaluation suite:** Jev Decision Index `0.3` — [huggingface.co/spaces/multimodalart/jev-decision-index](https://huggingface.co/spaces/multimodalart/jev-decision-index)
- L. Famiglini, A. Campagner, F. Cabitza. *Towards a Rigorous Calibration Assessment Framework: Advancements in Metrics, Methods, and Use*. ECAI — [github.com/lorenzofamiglini/CalFram](https://github.com/lorenzofamiglini/CalFram)
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks*. ICML 2017 — [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- D. Hendrycks, S. Basart, M. Mazeika, A. Zou, J. Kwon, M. Mostajabi, J. Steinhardt, D. Song. *Scaling Out-of-Distribution Detection for Real-World Settings*. ICML 2022 — [arXiv:1911.11132](https://arxiv.org/abs/1911.11132)
- D. Kalajdzievski. *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA*. 2023 — [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)
- J. Dong, B. Feng, D. Guessous, Y. Liang, H. He. *Flex Attention: A Programming Model for Generating Optimized Attention Kernels*. 2024 — [arXiv:2412.05496](https://arxiv.org/abs/2412.05496)
- H. Xia, C. T. Leong, W. Wang, Y. Li, W. Li. *TokenSkip: Controllable Chain-of-Thought Compression in LLMs*. EMNLP 2025 — [arXiv:2502.12067](https://arxiv.org/abs/2502.12067)
- S. A. Aytes, J. Baek, S. J. Hwang. *Sketch-of-Thought: Efficient LLM Reasoning with Adaptive Cognitive-Inspired Sketching*. 2025 — [arXiv:2503.05179](https://arxiv.org/abs/2503.05179)
