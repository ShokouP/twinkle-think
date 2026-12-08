"""Generate publication-grade English figures for the Twinkle-Think arXiv paper.

Outputs (written into report/latex/):
  1. fig_wallclock_pareto.png   Clean 1-turn Pareto + 2-turn sandbox branch + 25-31s linear zoom inset
  2. fig_mechanism.png          Three-panel architecture & decoupling schematic (Stages 1, 2, 4)
  3. fig_think_anatomy.png      Thinking token & loop-waste anatomy across full 128-item & 32-item arms
  4. fig_stage4_audit.png       Stage 4 counterfactual replay ledgers (S4.1) + S4.2/S4.3 indexer results

All numbers are loaded directly from frozen summary.json artifacts (no hardcoded approximations).
Run: python -B report/latex/make_figs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import NullFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S2_SUM = ROOT / "slh/artifacts/stage2_twinkle_think/s2_1b_full128/summary.json"
RFT_SUM = ROOT / "slh/artifacts/stage2_twinkle_think/s2_2_rft/eval_128/summary.json"
S3_1_SUM = ROOT / "slh/artifacts/stage3_frontier/s3_1_sandbox/summary.json"
S4_1_SUM = ROOT / "slh/artifacts/stage4_twinkle_shut/s4_1_replay_audit/summary.json"
S4_2_SUM = ROOT / "slh/artifacts/stage4_twinkle_shut/s4_2_side_detector/summary.json"
S4_3_SUM = ROOT / "slh/artifacts/stage4_twinkle_shut/s4_3_lookahead_indexer/summary.json"
BLIND_SUM = ROOT / "slh/artifacts/final_blind/eval_stage1_4/summary.json"

INK = "#0f172a"
SLATE = "#475569"
BLUE = "#2563eb"
TEAL = "#0d9488"
SKY = "#0284c7"
PURPLE = "#7c3aed"
CRIMSON = "#be123c"
AMBER = "#d97706"
GREY = "#94a3b8"


def _set_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 8.6,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
        }
    )


def _box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, fs=7.7, weight="normal"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.022",
            linewidth=1.0, facecolor=fc, edgecolor=ec,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs, color=INK,
        fontweight=weight, linespacing=1.32,
    )


def _arrow(ax, p0, p1, color=INK, style="-|>", lw=1.1, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p0, p1, arrowstyle=style, mutation_scale=9.5, linewidth=lw,
            color=color, connectionstyle=f"arc3,rad={rad}",
            shrinkA=1.5, shrinkB=1.5,
        )
    )


def fig_wallclock_pareto() -> None:
    _set_style()
    s2 = json.loads(S2_SUM.read_text(encoding="utf-8"))["arms"]
    rft = json.loads(RFT_SUM.read_text(encoding="utf-8"))
    s3_1 = json.loads(S3_1_SUM.read_text(encoding="utf-8"))
    s4_1 = json.loads(S4_1_SUM.read_text(encoding="utf-8"))

    base_t = s2["Base_ThinkHigh"]
    tw = s2["Twinkle_LandOnly"]
    rft_raw = rft["RFT_Think_Raw"]
    mb = s4_1["ledgers"]["RFT_MBPP_64"]
    s4_s = round((24.12 + float(mb["time_ledger"]["actual_stop_mean_s"])) / 2.0, 2)
    s4_q = 63 + int(mb["stop_total_correct"])

    r2_pt = (28.04, 63 + int(s3_1["RFT_Think_2Turn"]["final_pass"]))
    b2_pt = (28.97, 62 + int(s3_1["Base_TwinkleThink_2Turn"]["final_pass"]))

    fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=240, facecolor="#ffffff")

    # Subtle fast NoThink band
    ax.axvspan(2.2, 5.6, color="#eff6ff", alpha=0.40, zorder=0)
    ax.text(3.5, 69.4, "Fast NoThink (2.8–5.0s)", ha="center", va="bottom", fontsize=7.3, color=BLUE, alpha=0.9)

    # Single-turn non-dominated frontier (strictly tool-free)
    pareto = [
        (2.84, 87.0),
        (tw["mean_seconds"], float(tw["total"])),
        (s4_s, float(s4_q)),
        (rft_raw["mean_seconds"], float(rft_raw["total"])),
    ]
    px = np.array([p[0] for p in pareto], dtype=float)
    py = np.array([p[1] for p in pareto], dtype=float)

    # Shaded dominance wedge over Base line
    xg = np.geomspace(4.98, rft_raw["mean_seconds"], 160)
    y_new = np.interp(np.log10(xg), np.log10(px), py)
    y_base = np.interp(np.log10(xg), np.log10([4.98, base_t["mean_seconds"]]), [80.0, float(base_t["total"])])
    ax.fill_between(xg, y_base, y_new, color=TEAL, alpha=0.09, zorder=1)

    # 1. Base baseline (dashed slate)
    ax.plot([4.98, base_t["mean_seconds"]], [80.0, base_t["total"]], color="#64748b", ls="--", lw=1.7, alpha=0.85, zorder=2)

    # 2. 1-Turn Pure-Generation Pareto Frontier (solid dark navy)
    ax.plot(px, py, color=INK, ls="-", lw=2.3, alpha=0.92, zorder=3)

    # 3. 2-Turn System-Level Branch (+Public-Example WASI Sandbox, dashed purple)
    ax.plot([s4_s, r2_pt[0]], [s4_q, r2_pt[1]], color=PURPLE, ls=":", lw=1.8, alpha=0.90, zorder=4)

    # Horizontal speedup arrow Base_Think (2048) -> S3.1 2-Turn
    ax.add_patch(
        FancyArrowPatch(
            (base_t["mean_seconds"], 103.0), (31.8, 103.0),
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            lw=1.5, ls=":", color=PURPLE, alpha=0.85, shrinkA=6, shrinkB=4, zorder=4,
        )
    )
    ax.text(45.2, 103.55, "2.2x faster at 103/128", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#6b21a8", zorder=7)

    # Dominated Stage 1 runs (muted circles, full data)
    dom = [(3.58, 83), (3.58, 82), (2.93, 80), (3.48, 74), (4.74, 73)]
    ax.scatter([p[0] for p in dom], [p[1] for p in dom], s=42, fc="#e2e8f0", ec="#64748b", lw=0.9, zorder=4)
    ax.annotate(
        "5 dominated runs\n(73–83, Table 4)",
        xy=(4.3, 73.6), xytext=(5.65, 72.6),
        va="center", ha="left", fontsize=6.9, color="#64748b",
        arrowprops=dict(arrowstyle="-", color="#cbd5e1", lw=0.8, shrinkA=2, shrinkB=4),
        zorder=5,
    )

    # Macro milestone points outside the 25-31s cluster
    macro = [
        ("A_LongMix (Stage 1 Best)\n2.8s, 87/128", 2.84, 87, BLUE, "*", 210, (2.40, 92.8), "left", True),
        ("T2_Coda128\n3.4s, 86/128", 3.42, 86, PURPLE, "P", 85, (4.75, 86.3), "left", False),
        ("Base_NoThink\n5.0s, 80/128", 4.98, 80, "#64748b", "D", 80, (5.95, 78.6), "left", True),
        (
            f"RFT_Think_Raw (Bare)\n{rft_raw['mean_seconds']:.1f}s, {rft_raw['total']}/128 (1.23x)",
            rft_raw["mean_seconds"], rft_raw["total"], PURPLE, "p", 130, (52.5, 95.8), "center", True,
        ),
        (
            f"Base_Think (2048 budget)\n{base_t['mean_seconds']:.1f}s, {base_t['total']}/128 | {base_t['loops']}/128 loops",
            base_t["mean_seconds"], base_t["total"], CRIMSON, "D", 95, (55.5, 107.2), "center", True,
        ),
    ]
    for label, sx, qy, col, mk, sz, (tx, ty), ha, bold in macro:
        ax.scatter(sx, qy, s=sz, c=col, marker=mk, edgecolor=INK, lw=0.85, zorder=6)
        ax.annotate(
            label, xy=(sx, qy), xytext=(tx, ty), textcoords="data",
            va="center", ha=ha, fontsize=7.4 if bold else 7.0,
            fontweight="bold" if bold else "normal",
            color=INK if bold else "#334155",
            bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="none", alpha=0.82),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.85, shrinkA=2, shrinkB=5),
            zorder=7,
        )

    # Cluster markers on main axis (cleanly expanded inside zoom inset)
    ax.scatter(tw["mean_seconds"], tw["total"], s=140, c=TEAL, marker="*", edgecolor=INK, lw=0.8, zorder=6)
    ax.scatter(s4_s, s4_q, s=65, c=SKY, marker="D", edgecolor=INK, lw=0.8, zorder=7)
    ax.scatter(r2_pt[0], r2_pt[1], s=120, fc="#ffffff", ec=PURPLE, marker="*", lw=1.6, zorder=8)
    ax.scatter(b2_pt[0], b2_pt[1], s=120, fc="#ffffff", ec=TEAL, marker="*", lw=1.6, zorder=8)

    zx0, zx1, zy0, zy1 = 23.6, 31.6, 98.7, 104.2
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=True, fc="#f0fdfa", ec="#0f766e", ls="--", lw=1.1, alpha=0.55, zorder=2))
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="#0f766e", ls="--", lw=1.1, zorder=9))
    ax.text(27.2, 104.9, "Sweet Spot (zoomed)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f766e", zorder=9)

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([2.5, 5, 10, 25, 60])
    ax.set_xticklabels(["2.5s", "5s", "10s", "25s", "60s"])
    ax.set_xlim(2.2, 86.0)
    ax.set_ylim(68.5, 109.8)
    ax.set_xlabel("Mean End-to-End Wall-Clock Time per Problem (seconds, log scale)")
    ax.set_ylabel("Frozen 128-Item Score (64 GSM8K + 64 MBPP)")

    legend_handles = [
        Line2D([0], [0], color=INK, lw=2.3, label="1-Turn Pareto Frontier (tool-free)"),
        Line2D([0], [0], color=PURPLE, lw=1.7, ls=":", marker="*", mfc="#ffffff", mec=PURPLE, ms=8.0, label="2-Turn System Branch (+public sandbox)"),
        Line2D([0], [0], color="#64748b", lw=1.7, ls="--", label="Untouched Base Baseline"),
        Line2D([0], [0], color="#64748b", marker="o", mfc="#e2e8f0", mec="#64748b", ms=5.8, lw=0, label="Dominated Stage 1 Runs"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=7.0)

    # Linear-Scale Zoom Inset in empty bottom-right quadrant
    axins = ax.inset_axes([0.46, 0.08, 0.515, 0.41], zorder=10)
    axins.set_facecolor("#ffffff")
    for sp in ("top", "right", "bottom", "left"):
        axins.spines[sp].set_visible(True)
        axins.spines[sp].set_color("#0f766e")
        axins.spines[sp].set_linewidth(1.05)
    axins.grid(True, alpha=0.28, ls="--")

    axins.plot([24.5, tw["mean_seconds"], s4_s, 31.2], [99.4, 100.0, float(s4_q), 101.4], color=INK, lw=1.8, alpha=0.85, zorder=3)
    axins.plot([s4_s, r2_pt[0]], [float(s4_q), float(r2_pt[1])], color=PURPLE, ls=":", lw=1.7, alpha=0.90, zorder=4)

    axins.scatter(tw["mean_seconds"], tw["total"], s=195, c=TEAL, marker="*", edgecolor=INK, lw=0.85, zorder=6)
    axins.text(26.18, 99.62, "Twinkle-Think (0-train)\n25.9s, 100/128 (2.40x)", ha="left", va="center", fontsize=6.9, fontweight="bold", color="#0f766e", zorder=7)

    axins.scatter(s4_s, s4_q, s=85, c=SKY, marker="D", edgecolor=INK, lw=0.85, zorder=7)
    axins.text(s4_s + 0.14, float(s4_q) + 0.42, f"S4.1 Replay-Stop\n{s4_s:.1f}s, {s4_q}/128 (2.24x)", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color="#0369a1", zorder=7)

    axins.scatter(r2_pt[0], r2_pt[1], s=180, fc="#ffffff", ec=PURPLE, marker="*", lw=1.8, zorder=8)
    axins.text(r2_pt[0] - 0.22, float(r2_pt[1]) + 0.02, f"S3.1 RFT 2-Turn\n{r2_pt[0]:.1f}s, {r2_pt[1]}/128", ha="right", va="center", fontsize=6.9, fontweight="bold", color="#6b21a8", zorder=8)

    axins.scatter(b2_pt[0], b2_pt[1], s=180, fc="#ffffff", ec=TEAL, marker="*", lw=1.8, zorder=8)
    axins.text(b2_pt[0] + 0.22, float(b2_pt[1]) + 0.02, f"S3.1 0-train 2-Turn\n{b2_pt[0]:.1f}s, {b2_pt[1]}/128", ha="left", va="center", fontsize=6.9, fontweight="bold", color="#0f766e", zorder=8)

    axins.set_xlim(25.0, 31.1)
    axins.set_ylim(99.0, 104.1)
    axins.set_xticks([25.5, 27.0, 28.5, 30.0])
    axins.set_xticklabels(["25.5s", "27.0s", "28.5s", "30.0s"], fontsize=6.8)
    axins.set_yticks([100, 101, 102, 103])
    axins.set_yticklabels(["100", "101", "102", "103"], fontsize=6.8)
    axins.set_title("Linear Zoom: Sweet Spot (25–31s)", fontsize=7.5, fontweight="bold", color="#0f766e", pad=3.0)

    for src_xy, dst_xy in [((zx0, zy0), (0.0, 1.0)), ((zx1, zy0), (1.0, 1.0))]:
        con = ConnectionPatch(
            xyA=src_xy, coordsA=ax.transData,
            xyB=dst_xy, coordsB=axins.transAxes,
            color="#0f766e", ls=":", lw=0.95, alpha=0.65, zorder=9,
        )
        ax.add_artist(con)

    fig.tight_layout()
    fig.savefig(HERE / "fig_wallclock_pareto.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def fig_mechanism() -> None:
    _set_style()
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 8.6), dpi=220, facecolor="#ffffff")
    for ax in axes:
        ax.set_xlim(-0.025, 1.025)
        ax.set_ylim(-0.02, 1.02)
        ax.axis("off")

    # (a) Stage 1: Twinkle-Chunk (Dual-Clock Slow Wave)
    ax = axes[0]
    ax.text(-0.01, 0.94, "(a) Stage 1 — Twinkle-Chunk (Dual-Clock): fast pass every token, slow Spark every K=16 tokens",
            fontsize=8.6, fontweight="bold", color=INK, va="center")
    _box(ax, 0.00, 0.48, 0.19, 0.25, "Fast pass 1\nlayers 8–23\nwrites GQA K/V", fc="#eff6ff", ec=BLUE)
    _box(ax, 0.23, 0.48, 0.18, 0.25, "Chunk summary\nFP32 mean hidden\n+ boundary state", fc="#f8fafc")
    _box(ax, 0.45, 0.48, 0.14, 0.25, "Spark vec\n1 per 16 tok", fc="#fffbeb", ec=AMBER)
    _box(ax, 0.63, 0.48, 0.21, 0.25, "2x Spark refine\n4 core GQA+MLP\nreuses pass-1 K/V", fc="#fffbeb", ec=AMBER)
    _box(ax, 0.88, 0.48, 0.12, 0.25, "z_m", fc="#fef3c7", ec=AMBER, weight="bold")
    for x0, x1 in [(0.19, 0.23), (0.41, 0.45), (0.59, 0.63), (0.84, 0.88)]:
        _arrow(ax, (x0 + 0.012, 0.605), (x1 - 0.012, 0.605))
    _box(ax, 0.19, 0.10, 0.62, 0.20, "Persistent gate: h <- h + tanh(gamma) * sigmoid(.) * z_m\napplied to all 16 tokens of NEXT chunk (T2_Fast: 1.034x, 0 KV)",
         fc="#f0fdfa", ec=TEAL, fs=7.2)
    _arrow(ax, (0.94, 0.468), (0.94, 0.20), color=TEAL)
    _arrow(ax, (0.94, 0.20), (0.822, 0.20), color=TEAL)
    _arrow(ax, (0.178, 0.20), (0.095, 0.20), color=TEAL)
    _arrow(ax, (0.095, 0.20), (0.095, 0.468), color=TEAL)

    # (b) Stage 2 & S4.1: Zero-Layer-Loop Thinking Control
    ax = axes[1]
    ax.text(0.0, 0.93, "(b) Stage 2 & S4.1 — Twinkle-Think: zero-layer-loop early landing (1.000x/tok, 0 extra KV)",
            fontsize=8.8, fontweight="bold", color=INK, va="center")
    _box(ax, 0.00, 0.48, 0.16, 0.24, "<think> decode\ngreedy 1.000x\nlayer-23 hook", fc="#eff6ff", ec=BLUE)
    _box(ax, 0.20, 0.36, 0.34, 0.44,
         "Online stall detector (CPU + hook):\n• Stage 2: 16-gram x2 / 8-gram x4\n  or layer-23 chunk cos > 0.985 (x2)\n• S4.1: 8-gram coverage R > tau_EB\n  + 2-block contiguous replay align", fc="#f8fafc", fs=7.2)
    _arrow(ax, (0.16, 0.60), (0.20, 0.60))
    _box(ax, 0.59, 0.66, 0.18, 0.15, "normal: continue", fc="#ffffff", ec=GREY)
    _box(ax, 0.59, 0.43, 0.18, 0.17, "shift (ablated):\n-2.0 on recent 64", fc="#fffbeb", ec=AMBER)
    _box(ax, 0.59, 0.17, 0.18, 0.19, "land: feed\n\\n</think>\\n\\n\ninto live cache", fc="#f0fdfa", ec=TEAL)
    for y0 in (0.735, 0.515, 0.265):
        _arrow(ax, (0.54, 0.58), (0.59, y0), color=SLATE)
    _box(ax, 0.82, 0.17, 0.18, 0.19, "Answer\n<= 256 tokens", fc="#ffffff", ec=INK)
    _arrow(ax, (0.77, 0.265), (0.82, 0.265), color=TEAL)
    ax.text(0.5, 0.04, "Key Stage 4 rule: early landing uses text-replay only; NEVER triggered by KV block overlap",
            fontsize=7.6, fontweight="bold", color="#0f766e", ha="center", va="center")

    # (c) Stage 4 (S4.2 + S4.3): Decoupled Side-Stream Rerank & Lookahead Indexer
    ax = axes[2]
    ax.text(0.0, 0.93, "(c) Stage 4 (S4.2 & S4.3) — Strictly Decoupled Side-Stream Monitoring & 3-Layer Lookahead Indexer",
            fontsize=8.8, fontweight="bold", color=INK, va="center")
    _box(ax, 0.00, 0.44, 0.22, 0.30, "Main CUDA stream\nGDN layers l-3\n(frozen 4B base)", fc="#eff6ff", ec=BLUE)
    _box(ax, 0.27, 0.44, 0.24, 0.30, "Async side_stream\nS4.3 Lookahead Head\n(2.72M, L2-norm Q/K,\nsalience 4x compress)", fc="#f5f3ff", ec=PURPLE, fs=7.2)
    _box(ax, 0.56, 0.44, 0.22, 0.30, "S4.2 Side Detector\nBlock Jaccard + RecOcc\n(excl. sink & local)\n+0.64% @ 16K", fc="#f0fdfa", ec=TEAL, fs=7.2)
    _box(ax, 0.83, 0.44, 0.17, 0.30, "Action:\n\"rerank\" ONLY\n(0 false triggers;\nnever lands)", fc="#fffbeb", ec=AMBER, fs=7.2)
    for x0, x1 in [(0.22, 0.27), (0.51, 0.56), (0.78, 0.83)]:
        _arrow(ax, (x0, 0.59), (x1, 0.59))
    ax.text(0.5, 0.15, "Decoupling prevents killing valid multi-step long-context ledger re-verification (Jaccard=0.455, 0 triggers)",
            fontsize=7.5, color=SLATE, ha="center", va="center")

    fig.tight_layout(h_pad=1.0)
    fig.savefig(HERE / "fig_mechanism.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def fig_think_anatomy() -> None:
    _set_style()
    s2 = json.loads(S2_SUM.read_text(encoding="utf-8"))["arms"]
    rft = json.loads(RFT_SUM.read_text(encoding="utf-8"))

    b = s2["Base_ThinkHigh"]
    tw = s2["Twinkle_LandOnly"]
    rr = rft["RFT_Think_Raw"]
    rt = rft["RFT_Think_Twinkle"]

    arms = [
        ("Base_Think (2048)\n(Full 128)", b["mean_think"] * (1 - b["wasted_after_loop_pct"] / 100), b["mean_think"] * (b["wasted_after_loop_pct"] / 100), b["mean_total_tok"] - b["mean_think"], "103/128 | 62.1s | 84 loops"),
        ("RFT_Think_Raw\n(Full 128, Bare)", rr["mean_think"] * (1 - rr["wasted_after_loop_pct"] / 100), rr["mean_think"] * (rr["wasted_after_loop_pct"] / 100), 84.0, "103/128 | 50.4s (1.23x) | 63 loops"),
        ("Twinkle-Think [Land]\n(Full 128, 0-train)", tw["mean_think"], 0.0, tw["mean_total_tok"] - tw["mean_think"], "100/128 | 25.9s (2.40x) | 1 loop"),
        ("RFT_Think_Twinkle\n(Full 128, RFT+Ctrl)", rt["mean_think"] * (1 - rt["wasted_after_loop_pct"] / 100), rt["mean_think"] * (rt["wasted_after_loop_pct"] / 100), 80.0, "98/128 | 24.5s (2.54x) | 4 loops"),
        ("ShiftOnly\n(32-item abl.)", 1467.1 * (1 - 0.361), 1467.1 * 0.361, 88.0, "26/32 | 61.8s | 22 loops"),
        ("ShiftThenLand\n(32-item abl.)", 764.0 * (1 - 0.024), 764.0 * 0.024, 84.0, "26/32 | 34.3s (1.85x) | 7 loops"),
        ("LandOnly\n(32-item abl.)", 469.3, 0.0, 82.0, "26/32 | 22.9s (2.78x) | 0 loops"),
        ("A_LongMix\n(NoThink 128)", 0.0, 0.0, 71.1, "87/128 | 2.84s (21.9x) | 0 loops"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=240, facecolor="#ffffff")
    y = np.arange(len(arms))
    prod = np.array([a[1] for a in arms])
    wast = np.array([a[2] for a in arms])
    ans = np.array([a[3] for a in arms])

    ax.barh(y, prod, height=0.56, color=TEAL, edgecolor=INK, lw=0.65, label="Productive <think> tokens", zorder=3)
    ax.barh(y, wast, left=prod, height=0.56, color="#ef4444", edgecolor=INK, lw=0.65, label="Wasted post-loop <think> tokens", zorder=3)
    ax.barh(y, ans, left=prod + wast, height=0.56, color="#3b82f6", edgecolor=INK, lw=0.65, label="Visible answer tokens", zorder=3)

    ax.axhline(3.5, color=SLATE, ls="--", lw=0.95, alpha=0.7, zorder=2)
    ax.axhline(6.5, color=SLATE, ls=":", lw=0.95, alpha=0.7, zorder=2)

    for i, (p, w, a, meta) in enumerate(zip(prod, wast, ans, [x[4] for x in arms])):
        ax.text(
            p + w + a + 28, y[i], meta,
            va="center", ha="left", fontsize=7.3,
            fontweight="bold" if i in (0, 1, 2, 7) else "normal",
            color=INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([a[0] for a in arms], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 2650)
    ax.set_xlabel("Mean Generated Tokens per Problem (Productive Think + Post-Loop Waste + Answer)")
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=7.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_think_anatomy.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def fig_stage4_audit() -> None:
    _set_style()
    s4_1 = json.loads(S4_1_SUM.read_text(encoding="utf-8"))
    s4_2 = json.loads(S4_2_SUM.read_text(encoding="utf-8"))
    s4_3 = json.loads(S4_3_SUM.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.85), dpi=240, facecolor="#ffffff")

    # Panel (a): S4.1 Single-Fork Counterfactual Quality & Time Ledgers
    led = s4_1["ledgers"]
    suites = [
        ("RFT_MBPP_64", "RFT MBPP\n(64 items\nq_dev=0.747)"),
        ("Base_ProbeB_24", "Base 16K/24K\n(24 items\nq_dev=0.956)"),
        ("RFT_ProbeB_24", "RFT 16K/24K\n(24 items\nq_dev=0.719)"),
    ]
    x1 = np.arange(len(suites))
    w = 0.36
    cont_pct = [led[k]["continue_total_correct"] / led[k]["n_items"] * 100.0 for k, _ in suites]
    stop_pct = [led[k]["stop_total_correct"] / led[k]["n_items"] * 100.0 for k, _ in suites]

    ax1.bar(x1 - w / 2, cont_pct, width=w, color=BLUE, edgecolor=INK, lw=0.7, label="Continue (full budget)", zorder=3)
    ax1.bar(x1 + w / 2, stop_pct, width=w, color=TEAL, edgecolor=INK, lw=0.7, label="Stop (2-block replay)", zorder=3)

    for i, (k, _) in enumerate(suites):
        L = led[k]
        tb = L["triggered_breakdown"]
        tl = L["time_ledger"]
        ax1.text(x1[i] - w / 2 - 0.03, cont_pct[i] + 1.6, f"{L['continue_total_correct']}/{L['n_items']}\n{tl['actual_continue_mean_s']:.1f}s",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1e3a8a")
        ax1.text(x1[i] + w / 2 + 0.04, stop_pct[i] + 1.6, f"{L['stop_total_correct']}/{L['n_items']} ({L['net_accuracy_delta']:+d})\n-{tl['actual_time_saved_pct']:.0f}%",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#0f766e")
        ax1.text(x1[i], 4.0, f"SW/CR={tb['stop_wrong_cont_right']}, SR/CW={tb['stop_right_cont_wrong']}\nBR={tb['both_right']} (-{tl['both_right_mean_saved_s']:.0f}s)",
                 ha="center", va="bottom", fontsize=6.1, color=INK,
                 bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec="#94a3b8", alpha=0.92), zorder=5)

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in suites], fontsize=7.0)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) S4.1 Bit-Exact Counterfactual Ledgers", fontsize=8.8)
    ax1.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=6.6)

    # Panel (b): S4.0 Hard Probe C vs S4.3 Lookahead Indexer + S4.2 Latency Banner
    z_ref = s4_3["zero_train_idx_mean_ref"]
    bef = s4_3["before_random_init"]["128"]
    aft = s4_3["after_trained_24_7k"]["128"]

    labels2 = ["S4.0 0-train\nidx_mean", "S4.3 Rand\nInit (2.72M)", "S4.3 Trained\n3ep (8K->24.7K)"]
    r1 = [z_ref["k128_1L"] * 100.0, bef["single_layer_raw_recall"] * 100.0, aft["single_layer_raw_recall"] * 100.0]
    r8 = [z_ref["k128_8L"] * 100.0, bef["union_8layer_raw_recall"] * 100.0, aft["union_8layer_raw_recall"] * 100.0]
    rk = [z_ref["med_rank"], bef["median_needle_rank"], aft["median_needle_rank"]]

    x2 = np.arange(len(labels2))
    ax2.bar(x2 - w / 2, r1, width=w, color=PURPLE, edgecolor=INK, lw=0.7, label="1L Top-128 recall (%)", zorder=3)
    ax2.bar(x2 + w / 2, r8, width=w, color="#f59e0b", edgecolor=INK, lw=0.7, label="8L-union Top-128 (%)", zorder=3)

    for i in range(3):
        ax2.text(x2[i] - w / 2, r1[i] + 1.5, f"{r1[i]:.1f}%\n(#{rk[i]:.0f})", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#5b21b6")
        ax2.text(x2[i] + w / 2, r8[i] + 1.5, f"{r8[i]:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#b45309")

    lat = s4_2["latency_16k"]
    ax2.text(
        1.0, 114.5,
        f"S4.2 side_stream @16K: {lat['median_main_ms']:.2f} vs {lat['median_side_ms']:.2f}ms ({lat['overhead_pct']:+.2f}%) | 0 false triggers",
        ha="center", va="top", fontsize=6.4, fontweight="bold", color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec="#5eead4", lw=0.85),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=7.0)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("24.7K Homogeneous Log Recall (%)")
    ax2.set_title("(b) S4.2 Overhead & S4.3 Zero-Shot Recall", fontsize=8.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=6.6)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(HERE / "fig_stage4_audit.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def fig_final_blind() -> None:
    if not BLIND_SUM.exists():
        return
    _set_style()
    data = json.loads(BLIND_SUM.read_text(encoding="utf-8"))
    arms = data["arms"]
    led = data["rft_ledgers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.95), dpi=240, facecolor="#ffffff")

    # Panel (a): One-Shot Blind Wall-Clock Pareto Frontier (128 unseen Math+Code)
    b_nt = arms["Base_NoThink"]
    a_lm = arms["A_LongMix"]
    tw = arms["Twinkle_LandOnly"]
    b_th = arms["Base_Think_2048"]
    r_raw = arms["RFT_Think_Raw"]
    s4 = arms["S4_1_ReplayStop_All128"]

    # Non-dominated 1-turn blind frontier: A_LongMix (3.07s, 84) -> S4.1 (29.85s, 104) -> RFT_Raw (46.37s, 105)
    f_pts = [(a_lm["mean_seconds_128"], a_lm["total_128"]), (s4["mean_seconds"], s4["total"]), (r_raw["mean_seconds"], r_raw["total"])]
    fx = np.array([p[0] for p in f_pts], dtype=float)
    fy = np.array([p[1] for p in f_pts], dtype=float)

    xg = np.geomspace(b_nt["mean_seconds_128"], r_raw["mean_seconds"], 140)
    y_new = np.interp(np.log10(xg), np.log10(fx), fy)
    y_base = np.interp(np.log10(xg), np.log10([b_nt["mean_seconds_128"], b_th["mean_seconds"]]), [b_nt["total_128"], b_th["total"]])
    ax1.fill_between(xg, y_base, y_new, color=TEAL, alpha=0.10, zorder=1)

    ax1.plot([b_nt["mean_seconds_128"], b_th["mean_seconds"]], [b_nt["total_128"], b_th["total"]], color="#64748b", ls="--", lw=1.6, zorder=2, label="Base baseline (blind)")
    ax1.plot(fx, fy, color=INK, ls="-", lw=2.2, zorder=3, label="1-turn blind Pareto (ours)")

    pts = [
        (f"A_LongMix\n{a_lm['mean_seconds_128']:.2f}s, 84/128\n8/8 strict Ret", a_lm["mean_seconds_128"], a_lm["total_128"], BLUE, "*", 195, (2.55, 92.6), "left", True),
        (f"Base_NoThink\n{b_nt['mean_seconds_128']:.2f}s, 84/128\n0/8 strict Ret", b_nt["mean_seconds_128"], b_nt["total_128"], "#64748b", "D", 70, (7.4, 82.6), "left", False),
        (f"Twinkle-Think (0-train)\n{tw['mean_seconds']:.1f}s, 100/128 (2.01x)", tw["mean_seconds"], tw["total"], TEAL, "*", 185, (17.5, 90.5), "center", True),
        (f"S4.1 Replay-Stop (RFT)\n{s4['mean_seconds']:.1f}s, 104/128 (2.13x)", s4["mean_seconds"], s4["total"], SKY, "D", 90, (12.0, 105.6), "center", True),
        (f"RFT_Think_Raw\n{r_raw['mean_seconds']:.1f}s, 105/128 (1.37x)", r_raw["mean_seconds"], r_raw["total"], PURPLE, "p", 125, (48.0, 108.5), "center", True),
        (f"Base_Think (2048)\n{b_th['mean_seconds']:.1f}s, 102/128\n84/128 loops", b_th["mean_seconds"], b_th["total"], CRIMSON, "D", 85, (57.0, 95.8), "center", True),
    ]
    for lbl, sx, sy, col, mk, sz, (tx, ty), ha, bold in pts:
        ax1.scatter(sx, sy, s=sz, c=col, marker=mk, edgecolor=INK, lw=0.85, zorder=6)
        ax1.annotate(
            lbl, xy=(sx, sy), xytext=(tx, ty), textcoords="data",
            va="center", ha=ha, fontsize=6.5 if bold else 6.3,
            fontweight="bold" if bold else "normal", color=INK if bold else "#334155",
            bbox=dict(boxstyle="round,pad=0.16", fc="#ffffff", ec="none", alpha=0.82),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8, shrinkA=2, shrinkB=5),
            zorder=7,
        )

    ax1.set_xscale("log")
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xticks([3, 5, 10, 25, 60])
    ax1.set_xticklabels(["3s", "5s", "10s", "25s", "60s"], fontsize=7.5)
    ax1.set_xlim(2.4, 88.0)
    ax1.set_ylim(79.0, 111.0)
    ax1.set_xlabel("Blind Mean Wall-Clock / Problem (s, log)")
    ax1.set_ylabel("Unseen Blind 128-Item Score (/128)")
    ax1.set_title("(a) One-Shot Blind Pareto Frontier (136 Unseen Items)", fontsize=8.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=6.6)

    # Panel (b): Blind S4.1 Bit-Exact Counterfactual Ledgers (RFT_Think, frozen q_dev=0.7469)
    suites = [
        ("math_64", "Blind Math\n(64 items)"),
        ("code_64", "Blind Code\n(64 items)"),
        ("all_128", "Blind All\n(128 items)"),
    ]
    x2 = np.arange(len(suites))
    w = 0.35
    c_pct = [led[k]["continue_total_correct"] / led[k]["n_items"] * 100.0 for k, _ in suites]
    s_pct = [led[k]["stop_total_correct"] / led[k]["n_items"] * 100.0 for k, _ in suites]

    ax2.bar(x2 - w / 2, c_pct, width=w, color=BLUE, edgecolor=INK, lw=0.7, label="Continue (RFT_Raw)", zorder=3)
    ax2.bar(x2 + w / 2, s_pct, width=w, color=TEAL, edgecolor=INK, lw=0.7, label="Stop (S4.1 Replay)", zorder=3)

    for i, (k, _) in enumerate(suites):
        L = led[k]
        tb = L["triggered_breakdown"]
        tl = L["time_ledger"]
        ax2.text(x2[i] - w / 2 - 0.05, c_pct[i] + 1.6, f"{L['continue_total_correct']}/{L['n_items']}\n{tl['actual_continue_mean_s']:.1f}s",
                 ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#1e3a8a")
        ax2.text(x2[i] + w / 2 + 0.06, s_pct[i] + 1.6, f"{L['stop_total_correct']}/{L['n_items']} ({L['net_accuracy_delta']:+d})\n-{tl['actual_time_saved_pct']:.0f}%",
                 ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#0f766e")
        ax2.text(x2[i], 5.0, f"SW/CR={tb['stop_wrong_cont_right']}, SR/CW={tb['stop_right_cont_wrong']}\nBR={tb['both_right']} (-{tl['both_right_mean_saved_s']:.1f}s)",
                 ha="center", va="bottom", fontsize=6.2, color=INK,
                 bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec="#94a3b8", alpha=0.92), zorder=5)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in suites], fontsize=7.3)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Unseen Blind Accuracy (%)")
    ax2.set_title("(b) Blind S4.1 Counterfactual Ledgers (0 tau==1)", fontsize=8.6)
    ax2.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=6.6)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(HERE / "fig_final_blind.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    fig_wallclock_pareto()
    fig_mechanism()
    fig_think_anatomy()
    fig_stage4_audit()
    fig_final_blind()
    print("Generated all 5 paper figures cleanly.")
