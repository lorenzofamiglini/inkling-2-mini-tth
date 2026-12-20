---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: transformers
tags:
  - decision-engine
  - think-then-head
  - selective-compute
  - calibration
  - system-one
  - inkling
  - lora
---

# `Inkling-2-Mini-TTH-v2` — Calibrated Anytime Decision Net + Selective Reasoning Engine

[Hugging Face Weights (`v2`)](https://huggingface.co/lollofam/Inkling-2-Mini-TTH-v2) · [Previous Release (`v1`)](https://huggingface.co/lollofam/Inkling-2-Mini-TTH-v1) · [GitHub Code](https://github.com/lorenzofamiglini/inkling-2-mini-tth)

**Author:** Lorenzo Famiglini

**`Inkling-2-Mini-TTH-v2`** upgrades Think-Then-Head from a two-mode (`0`-token / `1024`-token) hybrid decision engine into a **calibrated anytime decision net** inside a single frozen `Inkling-2-Mini` backbone (`26.4B` total / `3.4B` active MoE parameters). With a toggleable `L6–17` `rsLoRA` adapter and runtime causal/bidirectional mask switching, one model supports **native `Loop 2` early exit (`30L`, `-40%` latency)**, **`0`-token 5-modality scoring (`Loop 2+3`, `42L`, `0%` schema violations)**, and **prefix-calibrated selective `<think>` verification**.

---

## What's New in `TTH-v2` (vs. `v1` / `Phase 5` Baseline)

Warm-started from our zero-external-teacher `Phase 5` checkpoint (`48.4k` ID pool, strictly zero-leakage with `exclude_decision_index_tasks=True`) and fine-tuned for `8,000` micro-steps using **`10,000` on-policy `Inkling-2-Mini` `T=1.0` traces** (`2,000` per modality, `\$1.19` total on OpenRouter):

1. **S2 → S1 Soft-Probability Self-Distillation (`0.50 * L_gold + 0.50 * L_KL`)** across all 5 primitives:
   - `S1 (0-tok)` accuracy jumps **`+6.83` pts** on `OOD-Dev` (`72.67% → 79.50%`, `-38%` AURC) and **`+8.12` pts** on unseen `Blind-5` (`64.38% → 72.50%`, cutting ECE by `-49%` from `0.1490` to `0.0767` and AURC by `-39%`).
2. **5-Modality On-Policy `T=1.0` Trace Supervision (`noul`, `choice`, `score`, `rank`, `multi_choice`)**:
   - Fixes `v1`'s `noul`/`choice`-only trace bias and aligns trace verification with `Inkling-2-Mini`'s official `T=1.0` sampling.
   - `id_val` (`0-tok`) improves across modalities: `noul` `81.5% → 86.39%`, `choice` `84.0% → 85.50%` (`0.8889` AUROC), `score` `62.5% → 64.37%`, and `multi_choice` Half-Brier `0.0748 → 0.0396` (`NLL 0.1657 → 0.1594`).
3. **Prefix-Augmented Streaming Calibration (`128 / 256 / 512 / full` tokens)**:
   - Eliminates partial-trace overconfidence: at `T=1.0`, even a **`128`-token prefix** achieves **`ECE = 0.0328`** and **`AUROC = 0.8689`**, allowing adaptive early stopping on easy queries (`QNLI 100%`, `CLINC 93.3%`, `MRPC 80.0%`) while letting multi-step queries (`MMLU-Pro`) run up to `1024` tokens (`81.7%`).
4. **Calibrated Native `Loop 2` (`30L`, `-40%` latency) Early Exit (`+0.25 * L_loop2`)**:
   - `Loop 2` (`0-tok`) jumps **`+14.16` pts** on `OOD-Dev` (`63.67% → 77.83%`, `AUROC 0.6809 → 0.8219`, `ECE 0.0400`) and reaches **`69.75%`** (`AUROC 0.7612`) on `Blind-5` — beating `Phase 5` full `Loop 2+3` (`64.38%`) at `-40%` compute.

> **Provenance & Zero-Leakage Note:** Unlike `TTH-v1` (which scaled to `235k` records and distilled from `Inkling-2-Small 594B`), `TTH-v2` uses **zero external 594B teacher** — only the `48.4k` zero-leakage `Phase 5` ID pool plus `10k` on-policy `Inkling-2-Mini` `T=1.0` traces strictly from `splits["train"]`. All OOD, Blind-5, and Decision Index / JevBench tasks remain 100% unseen.

---

## Verified Benchmark Results (`TTH-v2` vs. `Phase 5` Baseline & `lm_head`)

### 1. `OOD-Dev` (`n = 600`: `ARC-Challenge`, `CLINC150+OOS`, `MRPC-Neg50`, `QNLI`, `MMLU-Pro`)

| Method & Mode | Accuracy | **ECE** ↓ | **NLL** ↓ | **AURC** ↓ | **AUROC (`1-m`)** ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base lm_head` (`0-tok`) | `84.67%` | `0.0755` | `0.5382` | `0.0411` | `0.8676` |
| `Base lm_head` (`1024-tok`) | `87.50%` | `0.1154` | `1.2181` | `0.0697` | `0.6991` |
| `Phase 5 S1` (`Loop 2+3`, `0-tok`) | `72.67%` | `0.0559` | `0.7276` | `0.1103` | `0.7951` |
| **`TTH-v2 S1 Loop 2` (`30L`, `-40%` lat, `0-tok`)** | **`77.83%`** | `0.0400` | `0.6560` | `0.0821` | `0.8219` |
| **`TTH-v2 S1 Loop 2+3` (`42L`, `0-tok`)** | **`79.50%`** | `0.0423` | `0.6038` | `0.0682` | `0.8278` |
| `Phase 5 TTH` (`1024-tok`, `T=0.0`) | `87.17%` | **`0.0154`** | `0.3922` | `0.0362` | `0.8393` |
| **`TTH-v2` (`1024-tok`, `T=0.0`)** | **`89.00%`** | `0.0168` | **`0.3476`** | **`0.0272`** | **`0.8568`** |

### 2. Official Sampling `T=1.0` & Prefix Calibration (`OOD-Dev slice_300`, `n = 300`)

| Budget / Prefix (`T=1.0`) | Accuracy | **ECE** ↓ | **ECI\_g** ↑ | **NLL** ↓ | **AURC** ↓ | **AUROC** ↑ | `MMLU-Pro` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TTH-v2 Prefix 128-tok` | `83.67%` | `0.0328` | `0.9528` | `0.5139` | `0.0420` | **`0.8689`** | `58.3%` |
| `TTH-v2 Prefix 256-tok` | `84.67%` | `0.0289` | `0.9392` | `0.4650` | `0.0437` | `0.8590` | `63.3%` |
| `TTH-v2 Prefix 512-tok` | `86.00%` | `0.0411` | `0.9425` | `0.4295` | **`0.0396`** | `0.8521` | `71.7%` |
| **`TTH-v2 Full 1024-tok`** | **`87.33%`** | **`0.0269`** | **`0.9671`** | **`0.4003`** | `0.0426` | `0.8114` | **`81.7%`** |

### 3. Unseen External `Blind-5` (`n = 800`: `BANKING77`, `TruthfulQA-MC1`, `HellaSwag`, `WinoGrande`, `SciTail-NLI`)

| Method & Mode | Accuracy | **ECE** ↓ | **ECI\_g** ↑ | **NLL** ↓ | **AURC** ↓ | **AUROC** ↑ | Mean Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phase 5 S1` (`Loop 2+3`, `0-tok`) | `64.38%` | `0.1490` | — | `0.9870` | `0.2325` | `0.6726` | `0.0` |
| **`TTH-v2 S1 Loop 2` (`30L`, `0-tok`)** | **`69.75%`** | `0.1003` | `0.8822` | `0.8269` | `0.1576` | **`0.7612`** | `0.0` |
| **`TTH-v2 S1 Loop 2+3` (`42L`, `0-tok`)** | **`72.50%`** | **`0.0767`** | `0.9026` | `0.7732` | `0.1429` | `0.7455` | `0.0` |
| **`TTH-v2 Selective 25%`** | **`79.75%`** | `0.0803` | `0.9194` | `0.6380` | `0.1190` | `0.6937` | `127.8` |
| **`TTH-v2 Selective 50%`** | **`84.62%`** | `0.0491` | `0.9514` | `0.5383` | `0.0992` | `0.6659` | `242.7` |
| **`TTH-v2` (`100% 1024-tok`)** | `86.62%` | **`0.0193`** | **`0.9773`** | **`0.4506`** | **`0.0620`** | `0.7504` | `383.7` |

### 4. Held-Out ID 5-Modality Verification (`id_val`, `0-tok`)

| Modality | `n` | Primary Score | **Half-Brier** ↓ | **NLL** ↓ | **AUROC (`1-m`)** ↑ | Schema Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `noul` | `147` | **`86.39%`** Acc | `0.1034` | `0.3340` | `0.7878` | **`0.0%`** |
| `choice` | `200` | **`85.50%`** Acc | `0.0995` | `0.3851` | **`0.8889`** | **`0.0%`** |
| `score` | `87` | **`64.37%`** Acc | `0.2538` | `0.8857` | `0.5945` | **`0.0%`** |
| `rank` | `95` | **`54.74%`** Top-1 | `0.2591` | `0.7518` | `0.5666` | **`0.0%`** |
| `multi_choice` | `170` | `51.86%` Jaccard | **`0.0396`** | **`0.1594`** | `0.6944` | **`0.0%`** |

---

## Quickstart

```bash
pip install -r requirements.txt
pip install --no-deps "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" "unsloth @ git+https://github.com/unslothai/unsloth"
```

```python
from inkling_tth import InklingTTH

engine = InklingTTH.from_pretrained("lollofam/Inkling-2-Mini-TTH-v2")

record = {
    "state": {"ticket": "Unrecognized $420 wire transfer from Tokyo IP while user is in Milan."},
    "questions": {
        "is_fraud": {"type": "noul", "instructions": "Is this likely unauthorized fraud?"},
        "route_team": {
            "type": "choice",
            "instructions": "Select owning team.",
            "criteria": {"fraud_ops": "Fraud Ops", "billing": "Billing", "support": "Support"},
        },
    },
}

# Fast 0-token System 1
s1_out = engine.predict(record, mode="s1")

# Selective Think-Then-Head (per-question locking + bounded <think> on uncertain fields)
tth_out = engine.predict(record, mode="tth_per_question", tau=0.7873, max_think_tokens=1024)
```

---

## Citation

If you use `Inkling-2-Mini-TTH-v2` in your research or production pipelines, please cite this repository (`lorenzofamiglini/inkling-2-mini-tth`).
