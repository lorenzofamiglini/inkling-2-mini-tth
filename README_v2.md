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

[Hugging Face (`v2`)](https://huggingface.co/lollofam/Inkling-2-Mini-TTH-v2) · [Previous (`v1`)](https://huggingface.co/lollofam/Inkling-2-Mini-TTH-v1) · [GitHub](https://github.com/lorenzofamiglini/inkling-2-mini-tth)

**Author:** Lorenzo Famiglini

**`Inkling-2-Mini-TTH-v2`** turns a single frozen `Inkling-2-Mini` (`26.4B` total / `3.4B` active MoE) into a **calibrated anytime decision net** and **selective `<think>` verifier**. Using a toggleable `L6–17` `rsLoRA` adapter and runtime causal/bidirectional mask switching, one backbone handles **`Loop 2` early exit** (`30L`, `-40%` latency), **`0`-token 5-modality scoring** (`1–64` parallel questions in one prefill, `0%` syntax violations), and **calibrated post-`<think>` verification** without duplicating weights in VRAM.

---

## Pre → Post: What Changed in `v2`

Warm-started from our zero-external-teacher `Phase 5` checkpoint (`48.4k` ID records) with **`10,000` on-policy `Inkling-2-Mini` `T=1.0` traces** (`2,000` per modality, `\$1.19` on OpenRouter; zero overlap with OOD, Blind-5, or JevBench/Decision Index):

- **S2 → S1 Soft-Teacher Self-Distillation (`0.50·L_gold + 0.50·L_KL`):** transfers calibrated post-`<think>` uncertainty into `0`-token System 1.
- **5-Modality On-Policy `T=1.0` Traces (`noul`, `choice`, `score`, `rank`, `multi_choice`):** closes the non-binary trace gap and aligns with `Inkling-2-Mini`'s native sampling.
- **Prefix-Augmented Calibration (`128 / 256 / 512 / full`):** removes partial-trace overconfidence for adaptive early stopping (`MMLU-Pro` still runs to `1024`).
- **Calibrated Native `Loop 2` (`30L`, `+0.25·L_loop2`):** turns `Loop 2` into a real `-40%` latency anytime tier.

---

## Pre (`v1` Zero-Teacher Base) vs. Post (`TTH-v2`)

| Benchmark & Operating Mode | Pre (`v1` Base) | **Post (`TTH-v2`)** | Key Gain |
| :--- | :---: | :---: | :--- |
| **`OOD-Dev (600)` · `S1 Loop 2` (`30L`, `0-tok`, `-40%` lat)** | `63.67%` (`AUROC 0.681`) | **`77.83%`** (`ECE 0.0400`, `AUROC 0.8219`) | **`+14.2 pt Acc`**, `+14.1 pt AUROC` |
| **`OOD-Dev (600)` · `S1 Loop 2+3` (`42L`, `0-tok`)** | `72.67%` (`ECE 0.0559`, `AURC 0.1103`) | **`79.50%`** (`ECE 0.0423`, `AURC 0.0682`) | **`+6.8 pt Acc`**, **`-38% AURC`** |
| **`OOD-Dev (600)` · `TTH` (`1024-tok`)** | `87.17%` (`ECE 0.0154`, `NLL 0.3922`) | **`89.00%`** (`ECE 0.0168`, **`NLL 0.3476`**, **`AUROC 0.8568`**) | **`+1.8 pt Acc`** (beats `lm_head` on all metrics) |
| **`OOD-Dev (T=1.0)` · `Prefix 128-tok`** | *(overconfident)* | **`83.67%`** (**`ECE 0.0328`**, **`AUROC 0.8689`**) | Calibrated early-stop readiness |
| **`Blind-5 (800)` · `S1 Loop 2+3` (`0-tok`)** | `64.38%` (`ECE 0.1490`, `AUROC 0.6726`) | **`72.50%`** (`ECE 0.0767`, `AUROC 0.7455`) | **`+8.1 pt Acc`**, **`ECE -49%`**, `+7.3 pt AUROC` |
| **`Blind-5 (800)` · `Selective 25%` (`~128 tok`)** | `71.50%` (`ECE 0.1524`, `AURC 0.1799`) | **`79.75%`** (`ECE 0.0803`, `AURC 0.1190`) | **`+8.3 pt Acc`**, **`-34% AURC`** |
| **`Blind-5 (800)` · `TTH` (`1024-tok`)** | `87.62%` (`ECE 0.0362`, `AUROC 0.7211`) | `86.62%` (**`ECE 0.0193`**, **`ECI_g 0.9773`**, **`AUROC 0.7504`**) | **`ECE -47%`**, `+2.9 pt AUROC` |

---

## Quickstart

```bash
pip install -r requirements.txt
pip install --no-deps "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" "unsloth @ git+https://github.com/unslothai/unsloth"
```

```python
from inkling_tth import InklingTTH

engine = InklingTTH.from_pretrained("lollofam/Inkling-2-Mini-TTH-v2")

# 1. Fastest 0-token anytime exit (Loop 2, 30L, -40% latency)
fast = engine.predict(record, mode="loop2")

# 2. Full 0-token System 1 (Loop 2+3, 42L)
s1 = engine.predict(record, mode="s1")

# 3. Selective Think-Then-Head (locks confident fields at 0-tok, T=1.0 <think> on ambiguous ones)
tth = engine.predict(record, mode="tth_per_question", tau=0.7873, max_think_tokens=1024, temperature=1.0)
```
