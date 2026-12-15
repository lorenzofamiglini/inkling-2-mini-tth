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

# `Inkling-2-Mini-TTH-v1` — Unified Hybrid Decision Net + Selective Reasoning Engine

[Hugging Face Weights](https://huggingface.co/lollofam/Inkling-2-Mini-TTH-v1) · [GitHub Code](https://github.com/lorenzofamiglini/inkling-2-mini-tth)

**Author:** Lorenzo Famiglini

Existing single-pass decision models (`Clef`, `GLiDE`) either permanently disable text generation by removing causal masks across full fine-tuning or defer uncertain queries to a separate external LLM. Conversely, autoregressive LLMs cannot compute single-pass calibrated marginals across structured multi-modality schemas and suffer post-CoT calibration collapse (`CDUR`). **`Inkling-2-Mini-TTH-v1`** keeps the base backbone and `lm_head` frozen under a toggleable `L6–17` `rsLoRA` adapter with runtime causal/bidirectional mask switching — turning **one single model** into both a `0`-token 5-modality decision net (`1–64` parallel questions, `0%` schema violations) and a calibrated post-`<think>` self-verifier.

![Think-Then-Head Dual-Mode Architecture](assets/tth_v1_architecture_hero.png)

### Why Think-Then-Head? (Decision Net + Reasoning in One Model)

| Capability | Autoregressive LLM (`lm_head`) | Single-Pass Decision Models (`Clef` / `GLiDE`) | **`Inkling-2-Mini-TTH-v1` (Ours)** |
| :--- | :---: | :---: | :---: |
| **Preserves native `<think>` generation** | Yes | No (`GLiDE` disables text gen) | **Yes** *(toggleable `rsLoRA` + `is_causal=True`)* |
| **Single-pass calibrated marginals (5 types)** | No *(prefix oracle only)* | 3–5 types | **Yes** *(all 5 primitives in 1 prefill)* |
| **Shared-context multi-Q (`1–64` Qs, `0%` err)** | No | `Clef` only (`GLiDE` repeats context $M\times$) | **Yes** *(single shared `[STATE]` prefill)* |
| **Post-`<think>` calibration recovery** | No *(CDUR collapse)* | N/A (`0`-tok only) | **Yes** *(`L17` re-prefill over `[STATE]+trace`)* |
| **Per-question selective locking (`tth_per_question`)** | No | No | **Yes** *(locks `39.0%` of multi-Q at `0` tok)* |
| **Native intermediate-loop early exit** | No | No | **Yes** *(`Loop 2`, `-40.2%` batched latency)* |

### TL;DR
- **Calibrated System-1 (`0` tokens) + Selective `<think>`:** `81.00%` OOD-Dev at `0` tokens (`AUROC 0.8351`), rising to **`88.50%`** while escalating only **`40.33%`** of inputs at ID-calibrated Clopper–Pearson threshold $\tau = 0.8503$ ($\alpha = 0.10$), and **`88.17%`** / **`0.8805` AUROC** at 100% TTH.
- **S2 → S1 Soft-Label Distillation (`594B → L17`):** Distilled `45,000` reasoning traces from `Inkling-2-Small (594B)` into the `L17` LoRA (`L6–17`) + `49M` head on a **single A100** (`32k` examples, `~$11` teacher traces), strictly **zero-leakage** across all evaluation suites.
- **Decision Index `0.3` Paired (`n = 2,132`):** **`S1 (0-tok)` = `60.58%` Raw / `41.01` Skill** (already beating Phase 6 v2 full TTH `37.05`), jumping to **`68.81%` Raw / `53.92` Skill** (`+16.87` Skill over v2) with `1024`-token TTH.

> **Checkpoint Provenance Note:** `Inkling-2-Mini-TTH-v1` is our scaled `Phase 7` public release (`235k`-record pool + `Inkling-2-Small` teacher distillation, $\tau = 0.8503$). The companion paper reports controlled, zero-teacher-overlap `Phase 5/6` ablations (`48k–58k` records, $\tau = 0.7873$) to isolate each architectural and calibration mechanism without external teacher confounds.

> **Install (`unsloth` + `transformers==5.24.0`):** `pip install -r requirements.txt && pip install --no-deps "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" "unsloth @ git+https://github.com/unslothai/unsloth"`

---

## One Prefill · Five Typed Modalities · Parallel Selective Compute

A single record packs **one shared `state`** with **$Q$ parallel typed questions** across all 5 decision primitives:

![One Prefill Five Modalities](assets/one_prefill_five_modalities.jpg)

| Modality | Output | Training Loss | Example Use Case |
| :--- | :--- | :--- | :--- |
| `noul` | Calibrated `P(true)` + margin | BCE + `0.25` Flip-KL | Guardrails, RAG grounding, abstention |
| `choice` | Softmax over `2–150+` options + margin | CE + `0.35` Sym-KL | Tool routing (`BFCL`, `API-Bank`), intent (`CLINC150`) |
| `score` | Ordinal distribution + expected score | CE + Ordinal EMD | Severity / quality scales (`1..5`) |
| `multi_choice` | Independent per-option probabilities | Multi-label BCE | Policy flags, multi-intent tagging |
| `rank` | Listwise permutation + scores | Plackett-Luce | Candidate reranking, tool prioritization |

*(Note on supervision balance: `noul` and `choice` received the `45k` `594B → L17` soft-label distillation and Phase 7 28-domain scaling; `score`, `multi_choice`, and `rank` are supervised via the base `heavy_p5_50k` multi-task pool.)*

### Parallel Selective Locking (`mode="tth_per_question"`)
When a packed schema contains $Q > 1$ questions over one shared state, `S1` scores all $Q$ questions in one bidirectional `L17` prefill (`0` tokens). In `tth_per_question` mode:
1. Any sub-question clearing `margin >= tau` is **locked at `0` tokens** immediately.
2. Only the remaining ambiguous sub-questions (`margin < tau`) trigger `<think>` + `L17` re-prefill.
3. **Measured on Decision Index `0.3` (`n = 2,132`):** Per-question locking saves **`39.0%` (`1,536 / 3,935`)** of all multi-Q sub-questions at `0` tokens (`37.4%` saved from overwrite inside escalated rows) with virtually identical accuracy (`68.73%` Raw / `53.73` Skill vs. `68.81%` / `53.92` record-level).

<details>
<summary>Example packed 5-modality JSON schema</summary>

```json
{
  "state": {
    "ticket": "User reports unrecognized $420 wire transfer from Tokyo IP while traveling in Milan."
  },
  "questions": {
    "is_fraud": {"type": "noul", "instructions": "Is this likely unauthorized fraud?"},
    "route_team": {
      "type": "choice",
      "instructions": "Select owning team.",
      "criteria": {"fraud_ops": "Fraud Ops", "billing": "Billing", "support": "General Support"}
    },
    "severity": {
      "type": "score",
      "instructions": "Rate urgency 1 (low) to 5 (critical).",
      "scale": {"1": "Low", "2": "Moderate", "3": "Elevated", "4": "High", "5": "Critical"}
    },
    "risk_flags": {
      "type": "multi_choice",
      "instructions": "Select all applicable risk flags.",
      "criteria": {"geo_anomaly": "Geo anomaly", "high_value": "High value", "pii_leak": "PII leak"}
    },
    "action_order": {
      "type": "rank",
      "instructions": "Rank immediate actions from most to least urgent.",
      "criteria": {"freeze_card": "Freeze card", "sms_verify": "SMS verify", "refund": "Issue refund"}
    }
  }
}
```

</details>

---

## Verified Benchmark Results

### 1. OOD-Dev (`600`), Blind `core_800` (`800`), & Metamorphic Symmetry (`n = 100`)

| Suite & Mode | Accuracy | **ECE** ↓ | **AURC** ↓ | **AUROC (`1-m`)** ↑ | Escalation Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`OOD-Dev (600)` — `S1 (0-tok)`** | **`81.00%`** | `0.0487` | `0.0594` | `0.8351` | `0.0%` |
| **`OOD-Dev (600)` — `Selective 25%`** | `88.33%` | **`0.0244`** | — | — | `25.0%` |
| **`OOD-Dev (600)` — `CP (α=0.10, τ=0.8503)`** | **`88.50%`** | — | — | — | **`40.33%`** *(−13.0 vs v2)* |
| **`OOD-Dev (600)` — `TTH (100%)`** | `88.17%` | `0.0513` | **`0.0268`** | **`0.8805`** | `100.0%` |
| **`core_800 (800)` — `S1 (0-tok)`** | `76.12%` | — | `0.1155` | `0.7861` | `0.0%` |
| **`core_800 (800)` — `CP (α=0.10, τ=0.8503)`** | `84.38%` | — | — | — | **`48.12%`** *(−12.0 vs v2)* |
| **`core_800 (800)` — `TTH (100%)`** | **`86.38%`** | **`0.0302`** | — | **`0.7953`** | `100.0%` |

- **Metamorphic Option-Order Symmetry (`n = 100`):** **`97.0%`** AA-Symmetry (`+3.0` pts vs Phase 6 v2 `94.0%`), **`0.0741`** mean TV drift (`-26.4%` vs `0.1007`).
- **Per-Domain `S1 (0-tok)` Highlights:** `ARC 93.3%`, `QNLI 91.7%`, `CLINC150 90.0%`, `SciTail 89.3%`, `BANKING77 86.5%`, `HellaSwag 84.7%`.

### 2. Decision Index `0.3` Paired (`n = 2,132` matched rows, `1,858` within `6,144` tok)

| Model / Mode | Balanced Raw | **Balanced Skill** | Notes |
| :--- | :---: | :---: | :--- |
| `Phase 6 v2 (paired TTH 384-tok)` | `59.23%` | `37.05` | Prior self-distilled baseline |
| **`Inkling-2-Mini-TTH-v1` — `S1 (0-tok)`** | **`60.58%`** | **`41.01`** | Beats Phase 6 v2 TTH at **0 tokens** |
| `Inkling-2-Mini-TTH-v1` — `TTH (384-tok)` | `62.48%` | `44.23` | Clipped 384-tok traces (`τ=0.8503`, `72.5%` esc) |
| **`Inkling-2-Mini-TTH-v1` — `TTH (1024-tok, record)`** | **`68.81%`** | **`53.92`** | **`+9.69` Skill** vs 384-tok · **`+16.87` Skill** vs v2 |
| `Inkling-2-Mini-TTH-v1` — `TTH (1024-tok, per-Q)` | `68.73%` | `53.73` | Locks **`39.0%`** of multi-Q sub-questions at `0` tok |

<details>
<summary>Standout Decision Index 0.3 per-benchmark scores (1024-tok TTH)</summary>

| Benchmark | `S1 (0-tok)` | `TTH (1024-tok)` | Gain |
| :--- | :---: | :---: | :---: |
| `ARC-Easy` | `96.0%` | **`100.0%`** | `+4.0` |
| `BFCL-tool-selection` (packed) | **`97.2%`** | **`98.4%`** | `+1.1` |
| `Home-Appliance` (packed) | `93.3%` | **`98.3%`** | `+5.0` |
| `ARC-Challenge` | **`96.0%`** | **`96.0%`** | `+0.0` |
| `HellaSwag` | `82.0%` | **`94.0%`** | `+12.0` |
| `ACOS-category-sentiment` | `89.6%` | **`94.0%`** | `+4.4` |
| `CRUXEval-output-choice` | `58.0%` | **`90.0%`** | **`+32.0`** |
| `CLINC150+OOS` (151-way) | `76.5%` | **`86.3%`** | `+9.8` |
| `MMLU` | `68.0%` | **`82.0%`** | `+14.0` |
| `API-Bank-tool-selection` (53-way) | `71.4%` | **`81.6%`** | `+10.2` |
| `CLadder` (causal) | `64.0%` | **`76.0%`** | `+12.0` |
| `GPQA-Diamond` | `34.0%` | **`74.0%`** | **`+40.0`** |
| `SimpleBench` | `0.0%` | **`40.0%`** | **`+40.0`** |

</details>

---

## Training Pipeline & Compute Budget

![S2 to S1 Distillation Pipeline](assets/s2_s1_distillation_pipeline.png)

- **Backbone & Adapters:** `unsloth/Inkling-2-Mini-unsloth-bnb-4bit` + **LoRA on layers `6–17`** + **`49M` `ConfounderControlledHead`** (`Loop 2+3` fusion at `L17`).
- **Data (`235k` pool, 28 domains, Zero-Leakage):** Excludes all Decision Index & eval tasks (`banking77`, `gsm8k`, `BFCL`, `API-Bank`, `CLINC150`, `CRUXEval`, `CLadder`, `ToolRet`, `RouterBench`, `ChessBench`, `SimpleBench`, `GPQA`, `HLE`).
- **Distillation:** `45,000` `Inkling-2-Small (594B)` traces → `37,983` calibrated `TTH→S1` soft targets + `7,017` wrong traces (anti-sycophancy).
- **Compute:** `1× NVIDIA A100 80GB`, `32,000` examples (`bs=4, grad_accum=2`), `~11.5h` training + `~$11` OpenRouter teacher traces.

---

## Quickstart

```python
from inkling_tth import InklingTTH

engine = InklingTTH.from_pretrained("lollofam/Inkling-2-Mini-TTH-v1")

record = {
    "state": {"context": "Customer asks: Can I freeze my virtual card while abroad?"},
    "questions": {
        "intent": {
            "type": "choice",
            "instructions": "Select the matching intent.",
            "criteria": {"freeze_card": "Freeze card", "lost_card": "Report lost card", "fx_fee": "FX fee"},
        },
        "urgent_fraud": {"type": "noul", "instructions": "Does the user report unauthorized fraud?"},
    },
}

# Modes: "s1" (0-tok), "tth_per_question" (default), "tth_record", "tth_full"
out = engine.predict(record, mode="tth_per_question", tau=0.8503, max_think_tokens=1024)
print(out["answers"])
print("Escalated sub-questions:", out["escalated_questions"])
```

---

## Honest Limitations & Scaling Path
- **Domain Blind Spots:** `RouterBench` (`3.0–8.8%`) and `ChessBench-legal-move` (`4.0–12.0%`) are outside the 28-domain training distribution and pull down the 37-benchmark macro average.
- **4-Bit Mini Ceiling vs. `27B–31B` Full Fine-Tunes:** On `Decision Index 0.4.1`, the Top 10 (`72.1–74.8` private `Full score`) are `26B–89B` dense/MoE models (`Gemma-4-31B`, `Qwen3.8-27B`) full fine-tuned on large decision corpora. Our Public `0.3` `n=2,132` score (`53.92` Skill) is not directly on the `0.4.1` private split, though strict zero-leakage avoids the `15–35` pt public-to-private drop seen in overfitted models.
- **Next (Open to Collaboration & Compute Support):** Looking to collaborate and partner on compute to scale Think-Then-Head + `S2 → S1` soft-label distillation to a full-precision `27B–31B` backbone with uncapped reasoning traces and full `Decision Index 0.4.1` evaluation.

---

## Acknowledgments & Inspirations

This work builds directly on ideas from the open decision-modeling ecosystem:
- **Cloudflare Clef:** Inspired the typed cross-attention decision head formulation across `noul`, `choice`, `score`, `multi_choice`, and `rank` primitives.
- **Fastino GLiDE:** Inspired bidirectional full-attention prefill unmasking and reasoning-teacher `S2 → S1` distillation.
- **TypeSafe Jev & Decision Index (`apolinario/decision-index`):** Catalyzed the typed single-pass decision engine paradigm and open evaluation harness.
- **Thinking Machines (`Inkling-2-Mini` / `Inkling-2-Small`) & Unsloth:** Provided the natively looped MoE backbone, reasoning teacher, and 4-bit training/inference tooling.

---

## Author & Citation

- **Author:** Lorenzo Famiglini
- **Hugging Face:** [https://huggingface.co/lollofam](https://huggingface.co/lollofam)
- **GitHub:** [https://github.com/lorenzofamiglini](https://github.com/lorenzofamiglini)

```bibtex
@misc{famiglini2026inklingtth,
  title={Inkling-2-Mini-TTH-v1: Calibrated Think-Then-Head Decision Engine with ID-Calibrated Margin-Gated Selective Compute},
  author={Famiglini, Lorenzo},
  year={2026},
  url={https://huggingface.co/lollofam/Inkling-2-Mini-TTH-v1}
}
```
