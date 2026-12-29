# Roadmap (`v5` Candidates)

Concrete follow-up improvements to evaluate on top of `TTH-v4.0` (`lollofam/Inkling-2-Mini-TTH-Decision`) when new compute budget is available.

- **Learned `ValueOfThinkingMLP` router (`~1–2M` params, `< 0.1 ms`):** Train on `(h_L17, top2_margin, norm_entropy, p_max)` to predict whether `<think>` beats `S1` (`ΔNLL < 0`), replacing the scalar-only `margin < tau` gate. Goal: keep math/logic gains while removing overthinking regressions on verification tasks (`RAGTruth -1.85 pp`, `HoVer -0.88 pp`, `FinEntity -0.84 pp`).
- **Post-draft acceptance filter (`should_accept_draft`):** Reject the `<think>` re-score and fall back to `S1` when a repetition loop is detected, the post-`<think>` margin stays low (`< 0.60`), or the trace conclusion disagrees with the re-score.
- **Zero-token permutation `cross-check` (`margin < 0.20`):** Run one extra prefill with rotated option order (and optional top-2 pairwise check) before spending decode tokens on `<think>`.
- **Longer context & scale:** Extend inference beyond `16,384` tokens (covers the remaining `0.44%` of DI `0.3` rows up to `76k`), evaluate larger active backbones (`> 3.4B`), and optionally open a companion PR on `apolinario/decision-index`.
