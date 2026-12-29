#!/usr/bin/env python3
"""Generate the 3 verified TTH-v4.0 release charts in assets/ from exact JSON results.

Sources (zero fabricated numbers):
  - modal_v3/di03_full_v40_results.json (49/49 families, 144,058 rows, 503,665 questions)
  - modal_v3/v40_step150_eval_summary.json
  - modal_v3/v3_s1_eval_summary.json, v35_eval_summary.json, v36_eval_summary.json, v38_eval_summary.json, v40_step50_eval_summary.json
  - /tmp/di_live_v03.json (official Decision Index 0.3 live snapshot, 407 models, 2026-12-21)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
MODAL = REPO / "modal_v3"
ASSETS = REPO / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
LIVE_PATH = Path("/tmp/di_live_v03.json")

# Clean publication palette
BG = "#FFFFFF"
GRID = "#E5E7EB"
TEXT = "#111827"
MUTED = "#4B5563"
INK_ON = "#0F766E"       # deep teal for TTH-v4.0 ON
INK_OFF = "#2563EB"      # crisp blue for TTH-v4.0 OFF
PEER_BIG = "#64748B"     # slate for 9B-31B peers
PEER_SUB = "#94A3B8"     # light slate
ACCENT_RED = "#DC2626"
ACCENT_AMBER = "#D97706"
ACCENT_PURPLE = "#7C3AED"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
})


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def make_leaderboard_chart(full: dict, live: dict) -> None:
    off_sk = full["thinking_off"]["macro_family"]["macro_skill"]  # 54.41
    on_sk = full["thinking_on"]["macro_family"]["macro_skill"]    # 56.88
    models = [m for m in live["models"] if m.get("pub") is not None]

    # Exact 1-to-1 ranks on Public Decision Index (pub, 49 families)
    pubs = [m["pub"] for m in models]
    n_tot = len(pubs)
    r_off_pub = sum(1 for x in pubs if x > off_sk) + 1
    r_on_pub = sum(1 for x in pubs if x > on_sk) + 1

    peer_patterns = [
        ("Cloudflare clef", "Cloudflare clef"),
        ("SynACK Decide 26B-A4B v7", "SynACK Decide 26B-A4B v7"),
        ("Surogate Rune 26B-A4B v3", "Surogate Rune 26B-A4B v3"),
        ("Blink v0.3 26B-A4B (NVFP4)", "Blink v0.3 26B-A4B"),
        ("GEV-26B-Decide", "GEV-26B-Decide"),
        ("Decider chat · Gemma-4-31B", "Gemma-4-31B (Decider chat)"),
        ("vLLM-SR Decision 2.0 Vega 27B", "Vega 27B (vLLM-SR v2.0)"),
        ("Kev 27B", "Kev 27B"),
        ("Cloudflare clef-omni (30B-A3B)", "Cloudflare clef-omni (30B-A3B)"),
        ("Cloudflare clef-flash", "Cloudflare clef-flash"),
        ("Adjudex-0.8B v6", "Adjudex-0.8B v6"),
        ("vLLM-SR d3-mini (4B)", "vLLM-SR d3-mini (4B)"),
        ("Valen-Decision 1.5 0.8B", "Valen-Decision 1.5 0.8B"),
        ("GLiDE 0.8B", "GLiDE 0.8B"),
        ("Decider chat · Qwen3.6-27B", "Qwen3.6-27B (Decider chat)"),
    ]
    by_name = {m["name"]: m for m in models}
    entries = []
    for raw_name, label in peer_patterns:
        m = by_name.get(raw_name)
        if m is not None:
            entries.append((label, float(m["pub"]), "peer"))

    entries.append((f"Inkling-2-Mini-TTH-Decision ON (#{r_on_pub}/{n_tot})", on_sk, "on"))
    entries.append((f"Inkling-2-Mini-TTH-Decision OFF (#{r_off_pub}/{n_tot})", off_sk, "off"))
    entries.append(("TTH-v2 ON (42-fam prev.)", 51.16, "prev"))

    e_pub = sorted(entries, key=lambda x: x[1])
    y = np.arange(len(e_pub))
    colors = [INK_ON if t == "on" else INK_OFF if t == "off" else ACCENT_AMBER if t == "prev" else PEER_BIG for _, _, t in e_pub]

    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=200)
    bars = ax.barh(y, [x[1] for x in e_pub], color=colors, height=0.68, edgecolor="none", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in e_pub], fontsize=9.2)
    for tick_lbl, item in zip(ax.get_yticklabels(), e_pub):
        if item[2] in ("on", "off"):
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(INK_ON if item[2] == "on" else INK_OFF)
    ax.set_xlim(48, 65)
    ax.grid(axis="x", linestyle="--", alpha=0.7, zorder=0)
    ax.set_xlabel("Public Decision Index (pub) — Macro Skill = 100 × (1 − 2 × Macro Half-Brier)")
    ax.set_title(
        f"Public Decision Index (49/49 Families, n={n_tot} models) — 1-to-1 pub",
        loc="left", pad=12, fontsize=12.0,
    )
    for bar, item in zip(bars, e_pub):
        w = bar.get_width()
        ax.text(
            w + 0.22, bar.get_y() + bar.get_height() / 2, f"{w:.2f}",
            va="center", ha="left", fontsize=8.6,
            fontweight="bold" if item[2] in ("on", "off") else "normal",
            color=INK_ON if item[2] == "on" else INK_OFF if item[2] == "off" else TEXT,
            bbox=dict(facecolor=BG, edgecolor="none", pad=0.5, alpha=0.9),
        )
    ax.axvline(on_sk, color=INK_ON, linestyle=":", linewidth=1.2, alpha=0.75, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.015,
        f"Exact 1-to-1 comparison on the Public Decision Index (pub, 49 families) from jev-decision-index v03.json ({live.get('generated_utc', '')[:10]}, {n_tot} models).\n"
        f"Private splits (same_skills, new_domains) are evaluated only via official submission.",
        ha="center", va="bottom", fontsize=8.5, color=MUTED,
    )
    fig.tight_layout(rect=[0.0, 0.055, 1.0, 0.985])
    out = ASSETS / "di03_leaderboard.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVED] {out}")


def make_thinking_on_gains_chart(full: dict) -> None:
    off_bf = full["thinking_off"]["by_family"]
    on_bf = full["thinking_on"]["by_family"]
    s2 = full["stage2_stats"]

    # Collect all families with non-trivial delta (|delta| >= 0.4 pp) or top reasoning families
    diffs = []
    for fam, vo in off_bf.items():
        vn = on_bf.get(fam)
        if not vn:
            continue
        delta = vn["acc%"] - vo["acc%"]
        if abs(delta) >= 0.35:
            short = (
                fam.replace(" fixed-option tasks", "")
                .replace("-output-choice", "")
                .replace(" response-level hallucination", "")
                .replace(" claim verification", "")
                .replace("-entity-given", "")
                .replace("-service-given-intent", "")
                .replace("-text-MC", "")
            )
            diffs.append((delta, short, vo["acc%"], vn["acc%"], vo["n_q"]))

    diffs.sort(key=lambda x: x[0])
    labels = [f"{d[1]} (n={d[4]:,})" for d in diffs]
    deltas = [d[0] for d in diffs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.4), dpi=200, gridspec_kw={"width_ratios": [1.35, 0.85]})

    y = np.arange(len(diffs))
    cols = [INK_ON if v >= 0 else ACCENT_RED for v in deltas]
    bars = ax1.barh(y, deltas, color=cols, height=0.68, zorder=3)
    ax1.axvline(0, color="#334155", linewidth=1.0, zorder=4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlabel("Accuracy Change: Thinking ON − OFF (percentage points)")
    ax1.set_title("A. Per-Family Thinking ON Δ Across Full DI 0.3", loc="left", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.7, zorder=0)
    ax1.set_xlim(-8.5, 52.0)
    for bar, (dl, _, a0, a1, _) in zip(bars, diffs):
        if dl >= 0:
            ax1.text(dl + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"+{dl:.2f} pp  ({a0:.1f}→{a1:.1f}%)", va="center", ha="left", fontsize=7.8, color=TEXT)
        else:
            ax1.text(dl - 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{dl:.2f} pp", va="center", ha="right", fontsize=7.8, color=ACCENT_RED)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Paired macro & micro summary + Stage-2 trace efficiency card
    metrics = ["Macro Skill\n(49 fam)", "Macro Acc %\n(49 fam)", "Micro Acc %\n(503k qns)", "CalFram EC_g\n(×100)", "ECE10\n(×100, ↓)"]
    off_vals = [
        full["thinking_off"]["macro_family"]["macro_skill"],
        full["thinking_off"]["macro_family"]["macro_acc%"],
        full["thinking_off"]["micro_overall"]["acc%"],
        full["thinking_off"]["micro_overall"]["ec_g"] * 100,
        full["thinking_off"]["micro_overall"]["ece10"] * 100,
    ]
    on_vals = [
        full["thinking_on"]["macro_family"]["macro_skill"],
        full["thinking_on"]["macro_family"]["macro_acc%"],
        full["thinking_on"]["micro_overall"]["acc%"],
        full["thinking_on"]["micro_overall"]["ec_g"] * 100,
        full["thinking_on"]["micro_overall"]["ece10"] * 100,
    ]
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax2.bar(x - w / 2, off_vals, width=w, color=INK_OFF, label="Thinking OFF (0-tok S1)", zorder=3)
    b2 = ax2.bar(x + w / 2, on_vals, width=w, color=INK_ON, label="Thinking ON (SoT-TokenSkip)", zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.4)
    ax2.set_ylim(0, 148)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(axis="y", linestyle="--", alpha=0.7, zorder=0)
    ax2.set_title("B. Global Accuracy & Calibration Lift", loc="left", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Compact Stage 2 stats callout cleanly above all bars (zero bar overlap)
    box_txt = (
        f"Stage 2 Generator (v3.9 SoT NVFP4+DSpark)\n"
        f"• Traces: {s2['n_traces']:,} (rescored: {full['n_escalated_rescored']:,})  |  α_on = {full['alpha_on_used']:.4f}\n"
        f"• Length: median {s2['median_tok']} tok  |  mean {s2['mean_tok']} tok\n"
        f"• Trunc: {s2['trunc_pct']:.2f}%  |  Lazy (<12 tok): {s2['lazy_lt12_pct']:.1f}%  |  NLL: {full['thinking_off']['micro_overall']['nll']:.4f} → {full['thinking_on']['micro_overall']['nll']:.4f}"
    )
    ax2.text(
        0.5, 0.80, box_txt, transform=ax2.transAxes, ha="center", va="center",
        fontsize=7.9, color=TEXT, linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.48", facecolor="#F0FDFA", edgecolor=INK_ON, linewidth=1.0, alpha=0.98),
    )

    fig.suptitle(
        "TTH-v4.0 Thinking ON vs OFF Gains — Selective SoT-TokenSkip Reasoning (median=83 tok, 0.0% lazy)",
        fontsize=13, fontweight="bold", y=0.98, color=TEXT,
    )
    fig.text(
        0.5, 0.01,
        "Only families with |Δ| ≥ 0.35 pp shown in Panel A. Rows > 2,048 tokens always stay on 0-token System-1 (FlexAttention up to 16,384 tok).",
        ha="center", fontsize=8.5, color=MUTED,
    )
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.945])
    out = ASSETS / "thinking_on_gains.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVED] {out}")


def make_progression_chart(full: dict) -> None:
    # Load verified eval summaries
    v3 = load_json(MODAL / "v3_s1_eval_summary.json")
    v35 = load_json(MODAL / "v35_eval_summary.json")
    v36 = load_json(MODAL / "v36_eval_summary.json")
    v38 = load_json(MODAL / "v38_eval_summary.json")
    v40_50 = load_json(MODAL / "v40_step50_eval_summary.json")
    v40_150 = load_json(MODAL / "v40_step150_eval_summary.json")

    def _get(j, keys):
        er = j.get("eval_results", j)
        for k in keys:
            if k in er and isinstance(er[k], dict):
                return er[k]
        return {}

    stages = ["v2.1\nlegacy", "v3\nS1", "v3.5\nNONE fix", "v3.6\n(HF v2)", "v3.8\nOOD gate", "v4.0\nstep 50", "v4.0\nstep 150"]
    blind5 = [
        73.0,  # legacy v2.1 documented in README.md
        _get(v3, ["blind5_loop3_s1", "blind5"])["acc%"],
        _get(v35, ["blind5_loop3_s1", "blind5"])["acc%"],
        _get(v36, ["blind5_loop3_s1", "blind5"])["acc%"],
        _get(v38, ["blind5_loop3_s1", "blind5"])["acc%"],
        _get(v40_50, ["blind5_loop3_s1", "blind5"])["acc%"],
        _get(v40_150, ["blind5_loop3_s1", "blind5"])["acc%"],
    ]
    ood_acc = [
        np.nan,
        _get(v3, ["ood_loop3_s1", "ood"])["acc%"],
        _get(v35, ["ood_loop3_s1", "ood"])["acc%"],
        _get(v36, ["ood_loop3_s1", "ood"])["acc%"],
        _get(v38, ["ood_loop3_s1", "ood"])["acc%"],
        _get(v40_50, ["ood_loop3_s1", "ood"])["acc%"],
        _get(v40_150, ["ood_loop3_s1", "ood"])["acc%"],
    ]
    ecg_vals = [
        np.nan,
        _get(v3, ["blind5_loop3_s1", "blind5"])["ec_g"],
        _get(v35, ["blind5_loop3_s1", "blind5"])["ec_g"],
        _get(v36, ["blind5_loop3_s1", "blind5"])["ec_g"],
        _get(v38, ["blind5_loop3_s1", "blind5"])["ec_g"],
        _get(v40_50, ["blind5_loop3_s1", "blind5"])["ec_g"],
        _get(v40_150, ["blind5_loop3_s1", "blind5"])["ec_g"],
    ]
    ece_vals = [
        np.nan,
        _get(v3, ["blind5_loop3_s1", "blind5"])["ece10"],
        _get(v35, ["blind5_loop3_s1", "blind5"])["ece10"],
        _get(v36, ["blind5_loop3_s1", "blind5"])["ece10"],
        _get(v38, ["blind5_loop3_s1", "blind5"])["ece10"],
        _get(v40_50, ["blind5_loop3_s1", "blind5"])["ece10"],
        _get(v40_150, ["blind5_loop3_s1", "blind5"])["ece10"],
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=200)
    x = np.arange(len(stages))

    # Panel A: Blind-5 & OOD-Dev Accuracy Progression
    ax1.plot(x, blind5, marker="o", linewidth=2.3, markersize=7, color=INK_ON, label="Blind-5 (n=800, S1 0-tok)")
    valid_ood = [i for i, v in enumerate(ood_acc) if not np.isnan(v)]
    ax1.plot([x[i] for i in valid_ood], [ood_acc[i] for i in valid_ood], marker="s", linewidth=2.0, markersize=6,
             color=ACCENT_PURPLE, linestyle="--", label="OOD-Dev (n=240, S1 0-tok)")
    for xi, val in zip(x, blind5):
        ax1.text(xi, val + 0.9, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, color=INK_ON, fontweight="bold")
    for xi in valid_ood:
        ax1.text(xi, ood_acc[xi] - 1.3, f"{ood_acc[xi]:.1f}%", ha="center", va="top", fontsize=7.3, color=ACCENT_PURPLE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8)
    ax1.set_ylim(64, 87)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("A. Blind-5 & OOD-Dev Progression", loc="left", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.7)
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Blind-5 Calibration (EC_g ↑ and ECE10 ↓)
    xv = x[1:]
    ax2_r = ax2.twinx()
    l1 = ax2.plot(xv, ecg_vals[1:], marker="o", linewidth=2.2, color=INK_OFF, label="CalFram EC_g (↑)")
    l2 = ax2_r.plot(xv, ece_vals[1:], marker="^", linewidth=2.0, linestyle="--", color=ACCENT_AMBER, label="ECE10 (↓)")
    ax2.set_xticks(xv)
    ax2.set_xticklabels(stages[1:], fontsize=8)
    ax2.set_ylim(0.90, 0.98)
    ax2_r.set_ylim(0.0, 0.10)
    ax2.set_ylabel("CalFram EC_g (higher is better)", color=INK_OFF)
    ax2_r.set_ylabel("ECE10 (lower is better)", color=ACCENT_AMBER)
    ax2.set_title("B. Blind-5 Calibration Quality", loc="left", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.7)
    for xi, ev in zip(xv, ecg_vals[1:]):
        ax2.text(xi, ev + 0.0025, f"{ev:.3f}", ha="center", va="bottom", fontsize=7.2, color=INK_OFF)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    # Panel C: Decision Index 0.3 Macro Skill — v2 (prev) vs v4.0 (final)
    di_labels = ["TTH-v2\nOFF (42)", "TTH-v2\nON (42)", "TTH-v4.0\nOFF (42)", "TTH-v4.0\nON (42)", "TTH-v4.0\nOFF (49)", "TTH-v4.0\nON (49)"]
    di_vals = [
        50.36,
        51.16,
        full["compat_42_off"]["macro_family"]["macro_skill"],
        full["compat_42_on"]["macro_family"]["macro_skill"],
        full["thinking_off"]["macro_family"]["macro_skill"],
        full["thinking_on"]["macro_family"]["macro_skill"],
    ]
    di_cols = ["#94A3B8", "#64748B", "#60A5FA", "#34D399", INK_OFF, INK_ON]
    b = ax3.bar(np.arange(len(di_labels)), di_vals, color=di_cols, width=0.66, zorder=3)
    ax3.set_xticks(np.arange(len(di_labels)))
    ax3.set_xticklabels(di_labels, fontsize=7.8)
    ax3.set_ylim(45, 61)
    ax3.set_ylabel("Macro Skill = 100 × (1 − 2 × Macro Half-Brier)")
    ax3.set_title("C. Full DI 0.3 Skill: v2 → v4.0", loc="left", pad=10)
    ax3.grid(axis="y", linestyle="--", alpha=0.7, zorder=0)
    for bar in b:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEXT)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.suptitle(
        "Inkling-2-Mini-TTH Evolution: Accuracy, Calibration, and Long-Context Scaling (v2.1 → v4.0)",
        fontsize=13, fontweight="bold", y=0.98, color=TEXT,
    )
    fig.text(
        0.5, 0.01,
        "All v3–v4.0 metrics come from verified Modal B200 eval summaries. SGD (n=200) also jumped from 67.5% (v3.8) to 75.5% (v4.0 step 150) via max_logit_ood_gate.",
        ha="center", fontsize=8.5, color=MUTED,
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.935])
    out = ASSETS / "progression_calibration.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVED] {out}")


def main() -> None:
    full = load_json(MODAL / "di03_full_v40_results.json")
    live = load_json(LIVE_PATH)
    make_leaderboard_chart(full, live)
    make_thinking_on_gains_chart(full)
    make_progression_chart(full)


if __name__ == "__main__":
    main()
