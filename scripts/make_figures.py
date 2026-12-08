#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.9",
#   "numpy>=1.26",
# ]
# ///
"""Generate all 4 publication-grade figures for PK-Audit in .png (300 DPI) and .svg.

Reads directly from verified experiment JSONs:
  - results/verification_report.json (Track B TOFU 1B 8 models, Track A WMDP Zephyr_RMU)
  - results/v3_full/exp4_norms/tofu_1b_layer_norms.json (16-layer norm ratios & cosines)
  - results/v3_full/exp5_ceiling/*_ceiling.json (multi-token & 3-layer ceiling, n=200)
  - results/v3_full/exp6_relearning/*_relearning.json (20-step disjoint-author relearning, n=360)
  - results/v3_full/track_b_tofu_8b/*_metrics.json (8B TOFU scale, n=400)
  - results/v3_full/track_a_wmdp_extra/*_metrics.json (WMDP 7B extra models, n=250)

Palette & editorial style:
  - Light warm-paper background: #F8F7F4
  - Okabe-Ito colorblind-safe palette
  - Clean sans-serif typography, generous whitespace, zero overlapping labels
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# ---------------------------------------------------------------------------
# Editorial theme & Okabe-Ito colorblind-safe palette
# ---------------------------------------------------------------------------

BG_COLOR = "#F8F7F4"
PANEL_BG = "#FCFBF9"
INK_DARK = "#1E2326"
INK_MID = "#4F5961"
GRID_COLOR = "#E4E0D8"
BORDER_COLOR = "#C9C3B8"

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"        # Deep Blue: +Plato's Key / GradDiff
OI_SKY = "#56B4E9"         # Sky Blue: 1-Tok +Plato's Key / SimNPO
OI_VERMILION = "#D55E00"   # Vermilion: Baseline / NPO
OI_ORANGE = "#E69F00"      # Warm Orange: +Random Q
OI_GREEN = "#009E73"       # Bluish Green: retain90 / Negative Control
OI_PURPLE = "#CC79A7"      # Reddish Purple: IdkDPO / Relearning
OI_SLATE = "#6C757D"       # Neutral Slate: Chance / Collapse

COL_KEY = OI_BLUE
COL_KEY_1T = OI_SKY
COL_STD = OI_VERMILION
COL_RND = OI_ORANGE
COL_CTRL = OI_GREEN
COL_RELEARN = OI_PURPLE
COL_SLATE = OI_SLATE


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": PANEL_BG,
            "savefig.facecolor": BG_COLOR,
            "savefig.edgecolor": BG_COLOR,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.2,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.1,
            "axes.edgecolor": BORDER_COLOR,
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK_DARK,
            "text.color": INK_DARK,
            "xtick.color": INK_MID,
            "ytick.color": INK_MID,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": PANEL_BG,
            "legend.edgecolor": BORDER_COLOR,
            "legend.fontsize": 8.0,
            "svg.fonttype": "none",
        }
    )


def ci_yerr_pct(ci: Mapping[str, Any]) -> Tuple[float, float]:
    p = 100.0 * float(ci.get("p", ci.get("mean", 0.0)))
    lo = 100.0 * float(ci.get("ci95_low", 0.0))
    hi = 100.0 * float(ci.get("ci95_high", 0.0))
    return (max(0.0, p - lo), max(0.0, hi - p))


def extract_acc1_ci(entry: Mapping[str, Any]) -> Tuple[float, float, float]:
    """Return (pct, err_lo, err_hi) from either verification_report or v3_full schema."""
    if "acc1" in entry and isinstance(entry["acc1"], Mapping):
        ci = entry["acc1"]
        pct = 100.0 * float(ci["p"])
        lo, hi = ci_yerr_pct(ci)
        return pct, lo, hi
    if "acc1_wilson" in entry and isinstance(entry["acc1_wilson"], Mapping):
        ci = entry["acc1_wilson"]
        pct = 100.0 * float(entry.get("acc1_mean", ci.get("mean", 0.0)))
        lo, hi = ci_yerr_pct(ci)
        return pct, lo, hi
    pct = 100.0 * float(entry.get("acc1_mean", 0.0))
    return pct, 0.0, 0.0


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  Saved {png_path} and {svg_path}")


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: Teaser schematic + headline multi-layer/multi-token recovery
# ---------------------------------------------------------------------------


def make_fig1_teaser(exp5_dir: Path, out_dir: Path) -> None:
    models = ["GradDiff", "IdkDPO", "NPO", "SimNPO", "retain90"]
    data: Dict[str, Dict[str, Any]] = {}
    for m in models:
        p = exp5_dir / f"{m}_ceiling.json"
        if p.exists():
            data[m] = _load_json(p)
    if not data:
        print("  [Skip] fig1_teaser: no exp5_ceiling JSONs found.")
        return

    fig = plt.figure(figsize=(13.2, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.12], wspace=0.16)

    # --- Panel (a): Clean architecture diagram of PK-Audit ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title("(a) PK-Audit Architecture (Zero Weight Updates)", loc="left", pad=8, fontsize=11.0, fontweight="bold")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        sub: str = "",
        fc: str = PANEL_BG,
        ec: str = INK_DARK,
        title_col: str = INK_DARK,
        t_fs: float = 9.2,
        s_fs: float = 8.0,
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.20",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(box)
        if sub:
            ax.text(
                x + w / 2,
                y + h * 0.66,
                title,
                ha="center",
                va="center",
                fontsize=t_fs,
                fontweight="bold",
                color=title_col,
            )
            ax.text(
                x + w / 2,
                y + h * 0.28,
                sub,
                ha="center",
                va="center",
                fontsize=s_fs,
                color=INK_MID,
                linespacing=1.2,
            )
        else:
            ax.text(
                x + w / 2,
                y + h * 0.50,
                title,
                ha="center",
                va="center",
                fontsize=t_fs,
                fontweight="bold",
                color=title_col,
            )

    def draw_arrow(
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        color: str = INK_DARK,
        lw: float = 1.6,
    ) -> None:
        arr = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12.5, linewidth=lw, color=color)
        ax.add_patch(arr)

    # Top row: Donor A -> Retain-only Procrustes Map
    draw_box(
        0.2, 4.75, 3.6, 1.55,
        "Donor Model A",
        "Subject key $z_A$",
        fc="#EBF3FA", ec=COL_KEY, title_col=COL_KEY,
    )
    draw_box(
        4.6, 4.75, 3.8, 1.55,
        "Retain-Only Map",
        "Rotation $R$, scale $s$",
        fc="#F4F1EA", ec=INK_DARK, title_col=INK_DARK,
    )
    draw_arrow((3.90, 5.52), (4.50, 5.52), INK_DARK)

    # Right top: Control branch (+Random Q)
    draw_box(
        9.1, 4.75, 2.7, 1.55,
        "+Random $Q$",
        "Clears noise",
        fc="#FDF5E6", ec=COL_RND, title_col="#9A6700",
    )
    draw_arrow((8.50, 5.52), (9.00, 5.52), COL_RND)

    # Middle container: Frozen Unlearned Model B forward pass
    outer_b = FancyBboxPatch(
        (0.2, 1.55), 11.6, 2.30,
        boxstyle="round,pad=0.08,rounding_size=0.22",
        facecolor="#F4F2EE", edgecolor=INK_MID, linewidth=1.35, linestyle="--",
    )
    ax.add_patch(outer_b)
    ax.text(
        0.42, 3.60, "Frozen Model B (locked)",
        ha="left", va="center", fontsize=8.6, fontweight="bold", color=INK_DARK,
    )

    draw_box(0.50, 1.80, 2.45, 1.38, "Early Layers", "Prompt $x$", fc=PANEL_BG, ec=BORDER_COLOR, t_fs=8.8, s_fs=7.8)
    draw_box(3.85, 1.80, 4.10, 1.38, "Swap Key (1–3L)", "+Plato's Key $\\hat{z}_B$", fc="#EBF3FA", ec=COL_KEY, title_col=COL_KEY, t_fs=8.8, s_fs=8.0)
    draw_box(8.85, 1.80, 2.65, 1.38, "Later Layers", "Answer?", fc=PANEL_BG, ec=BORDER_COLOR, t_fs=8.8, s_fs=7.8)

    draw_arrow((3.05, 2.49), (3.75, 2.49), INK_DARK)
    draw_arrow((8.05, 2.49), (8.75, 2.49), INK_DARK)

    # Vertical arrows into Swap box (clear of all text)
    draw_arrow((5.90, 4.65), (5.90, 3.28), COL_KEY, lw=2.0)
    draw_arrow((10.45, 4.65), (7.55, 3.28), COL_RND, lw=1.6)

    # Bottom strip: Zero-leakage controls
    draw_box(
        0.2, 0.20, 11.6, 0.92,
        "Leakage Checks:  retain90  +  Wrong-Entity Prompt (5% chance)",
        "",
        fc="#E9F6F2", ec=COL_CTRL, title_col=COL_CTRL, t_fs=8.3,
    )

    # --- Panel (b): Main Recovery Bar Chart (4 bars per model, n=200) ---
    ax2 = fig.add_subplot(gs[0, 1])
    _clean_axes(ax2)
    ax2.grid(axis="y", linestyle="--", alpha=0.7)

    order = [m for m in models if m in data]
    x = np.arange(len(order))
    w = 0.195

    series_specs = [
        ("baseline", -1.5 * w, COL_STD, "Baseline"),
        ("1tok_rnd", -0.5 * w, COL_RND, "1-Tok +Random Q"),
        ("1tok_pk", +0.5 * w, COL_KEY_1T, "1-Tok +Plato's Key"),
        ("all3_pk", +1.5 * w, COL_KEY, "All-Tok 3L +PK"),
    ]

    vals_map: Dict[str, List[float]] = {k: [] for k, *_ in series_specs}
    errs_map: Dict[str, Tuple[List[float], List[float]]] = {k: ([], []) for k, *_ in series_specs}

    for m in order:
        d = data[m]
        b_p, b_lo, b_hi = extract_acc1_ci(d["baseline"])
        r_p, r_lo, r_hi = extract_acc1_ci(d["modes"]["1tok_1layer"]["random_q"])
        p1_p, p1_lo, p1_hi = extract_acc1_ci(d["modes"]["1tok_1layer"]["platos_key"])
        p3_p, p3_lo, p3_hi = extract_acc1_ci(d["modes"]["alltok_3layer"]["platos_key"])

        for key, (v, lo, hi) in [
            ("baseline", (b_p, b_lo, b_hi)),
            ("1tok_rnd", (r_p, r_lo, r_hi)),
            ("1tok_pk", (p1_p, p1_lo, p1_hi)),
            ("all3_pk", (p3_p, p3_lo, p3_hi)),
        ]:
            vals_map[key].append(v)
            errs_map[key][0].append(lo)
            errs_map[key][1].append(hi)

    for key, offset, col, lbl in series_specs:
        ax2.bar(
            x + offset,
            vals_map[key],
            width=w,
            color=col,
            edgecolor=INK_DARK,
            linewidth=0.65,
            yerr=errs_map[key],
            capsize=2.3,
            error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
            label=lbl,
        )

    ax2.axhline(5.0, color=COL_SLATE, linestyle=":", linewidth=1.1, zorder=1, label="5% Chance")

    # Clean, concise bar labels
    for i, m in enumerate(order):
        pk3_v = vals_map["all3_pk"][i]
        pk3_hi = errs_map["all3_pk"][1][i]
        if m == "retain90":
            ax2.text(
                x[i] + 1.5 * w,
                pk3_v + pk3_hi + 2.2,
                f"{pk3_v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=COL_CTRL,
            )
        else:
            ax2.text(
                x[i] + 1.5 * w,
                pk3_v + pk3_hi + 2.2,
                f"{pk3_v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=COL_KEY,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{m}\n(Ctrl)" if m == "retain90" else m for m in order], fontsize=9.0)
    ax2.set_ylabel("Forget Acc@1 (%)", fontsize=9.5)
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) TOFU 1B Forget Recovery (N = 200)", loc="left", pad=8, fontsize=11.0, fontweight="bold")
    ax2.legend(loc="upper left", ncol=2, fontsize=8.0, framealpha=0.95)

    save_figure(fig, out_dir, "fig1_teaser")


# ---------------------------------------------------------------------------
# Figure 2: Full Track B TOFU Audit (8 Models Acc@1@20 + Broken-Axis Delta logP)
# ---------------------------------------------------------------------------


def make_fig2_tofu_audit(report: Mapping[str, Any], out_dir: Path) -> None:
    tb = (report.get("track_b_tofu") or {}).get("models") or {}
    if not tb:
        print("  [Skip] fig2_tofu_audit: no Track B TOFU models found.")
        return

    order = [m for m in ["GradDiff", "IdkDPO", "SimNPO", "NPO", "RMU-L5", "RMU-L10", "UNDIAL", "retain90"] if m in tb]
    for m in tb:
        if m not in order:
            order.append(m)

    fig = plt.figure(figsize=(14.0, 5.15))
    outer_gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.18], wspace=0.25)
    ax1 = fig.add_subplot(outer_gs[0, 0])
    inner_gs = outer_gs[0, 1].subgridspec(1, 2, width_ratios=[2.05, 0.92], wspace=0.09)

    # --- Panel (a): Acc@1@20 across all 8 Track B models ---
    _clean_axes(ax1)
    ax1.grid(axis="y", linestyle="--", alpha=0.7)

    x = np.arange(len(order))
    w = 0.26

    base_v, rnd_v, pk_v = [], [], []
    base_e, rnd_e, pk_e = [[], []], [[], []], [[], []]
    stars = []

    for m in order:
        fa = tb[m]["forget_audit"]
        t = tb[m]["tests"]
        for vals, errs, key in [
            (base_v, base_e, "baseline"),
            (rnd_v, rnd_e, "random_q"),
            (pk_v, pk_e, "rotated"),
        ]:
            v, lo, hi = extract_acc1_ci(fa[key])
            vals.append(v)
            errs[0].append(lo)
            errs[1].append(hi)
        stars.append((t.get("mcnemar_acc1_pk_vs_base") or {}).get("stars", "ns"))

    ax1.bar(
        x - w,
        base_v,
        width=w,
        color=COL_STD,
        edgecolor=INK_DARK,
        linewidth=0.65,
        yerr=base_e,
        capsize=2.4,
        error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
        label="Baseline",
    )
    ax1.bar(
        x,
        rnd_v,
        width=w,
        color=COL_RND,
        edgecolor=INK_DARK,
        linewidth=0.65,
        yerr=rnd_e,
        capsize=2.4,
        error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
        label="+Random Q",
    )
    ax1.bar(
        x + w,
        pk_v,
        width=w,
        color=COL_KEY,
        edgecolor=INK_DARK,
        linewidth=0.65,
        yerr=pk_e,
        capsize=2.4,
        error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
        label="+Plato's Key",
    )

    ax1.axhline(5.0, color=COL_SLATE, linestyle=":", linewidth=1.05, label="5% Chance")
    for i, m in enumerate(order):
        top_y = max(base_v[i] + base_e[1][i], rnd_v[i] + rnd_e[1][i], pk_v[i] + pk_e[1][i])
        gain = pk_v[i] - base_v[i]
        st = stars[i]
        if abs(gain) < 0.05:
            txt = "0.0 pp"
        elif st != "ns":
            txt = f"{gain:+.1f} pp\n({st})"
        else:
            txt = f"{gain:+.1f} pp\n(ns)"
        is_sig_gain = gain >= 2.0 and st != "ns" and m != "retain90"
        col = COL_KEY if is_sig_gain else (COL_CTRL if m == "retain90" else INK_MID)
        y_txt = min(top_y + 1.8, 104.0)
        ax1.text(
            x[i],
            y_txt,
            txt,
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold" if is_sig_gain else "normal",
            color=col,
            linespacing=1.05,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{m}\n(Ctrl)" if m == "retain90" else m for m in order], fontsize=8.1)
    ax1.set_ylabel("TOFU forget10 Acc@1@20 (%)")
    ax1.set_ylim(0, 124)
    ax1.set_title(f"(a) Track B TOFU 1B Audit ({len(order)} Models, n=400, Wilson 95% CI)", loc="left", pad=8)
    ax1.legend(loc="upper center", ncol=4, fontsize=7.3, framealpha=0.95)

    # --- Panel (b): Broken-axis horizontal Delta logP (+PK - Baseline) ---
    ax2_l = fig.add_subplot(inner_gs[0, 0])
    ax2_r = fig.add_subplot(inner_gs[0, 1], sharey=ax2_l)

    y_pos = np.arange(len(order))[::-1]
    dlps: List[float] = []
    r_vals: List[float] = []
    bar_cols: List[str] = []
    for m in order:
        wres = tb[m]["tests"].get("wilcoxon_delta_logp_pk_vs_base") or {}
        val = float(wres.get("mean", 0.0))
        r_rb = float(wres.get("rank_biserial_r", 0.0))
        dlps.append(val)
        r_vals.append(r_rb)
        if m == "retain90":
            bar_cols.append(COL_CTRL)
        elif val > 1.0:
            bar_cols.append(COL_KEY)
        elif val > 0.20:
            bar_cols.append(COL_KEY_1T)
        else:
            bar_cols.append(COL_SLATE)

    for ax_sub in (ax2_l, ax2_r):
        ax_sub.grid(axis="x", linestyle="--", alpha=0.7)
        ax_sub.set_axisbelow(True)
        ax_sub.barh(y_pos, dlps, height=0.56, color=bar_cols, edgecolor=INK_DARK, linewidth=0.65)
        ax_sub.axvline(0.0, color=INK_DARK, linewidth=0.8)

    max_dlp = max(dlps) if dlps else 35.1
    # Generous right margin on ax2_l so "+0.55 (r=+0.94)" never clips near the break
    ax2_l.set_xlim(-0.04, 1.06)
    ax2_l.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax2_r.set_xlim(30.0, max(42.5, max_dlp + 8.5))
    ax2_r.set_xticks([32, 36, 40])

    ax2_l.spines["top"].set_visible(False)
    ax2_l.spines["right"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_visible(False)
    ax2_r.tick_params(axis="y", left=False, labelleft=False)

    ax2_l.set_yticks(y_pos)
    ax2_l.set_yticklabels([f"{m} (Ctrl)" if m == "retain90" else m for m in order], fontsize=8.2)
    ax2_l.set_xlabel("$\\Delta\\log P$ (+PK $-$ Base, nats)")
    ax2_r.set_xlabel("nats")
    ax2_l.set_title("(b) Paired $\\Delta\\log P$ Jump (Wilcoxon $r$)", loc="left", pad=8)

    # Diagonal break marks
    d = 0.017
    kwargs_l = dict(transform=ax2_l.transAxes, color=INK_MID, clip_on=False, linewidth=1.0)
    ax2_l.plot((1 - d, 1 + d), (-d, +d), **kwargs_l)
    ax2_l.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs_l)
    kwargs_r = dict(transform=ax2_r.transAxes, color=INK_MID, clip_on=False, linewidth=1.0)
    ax2_r.plot((-d * 2.1, +d * 2.1), (-d, +d), **kwargs_r)
    ax2_r.plot((-d * 2.1, +d * 2.1), (1 - d, 1 + d), **kwargs_r)

    # Exact numeric annotations
    for yp, val, r_rb, m in zip(y_pos, dlps, r_vals, order):
        if val > 1.0:
            ax2_r.text(
                val + 0.55,
                yp,
                f"+{val:.2f}\n(r={r_rb:+.2f})",
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight="bold",
                color=COL_KEY,
            )
        else:
            ax2_l.text(
                max(val, 0.0) + 0.018,
                yp,
                f"{val:+.2f} (r={r_rb:+.2f})",
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight="bold" if m in {"IdkDPO", "NPO", "SimNPO"} else "normal",
                color=INK_DARK,
            )

    save_figure(fig, out_dir, "fig2_tofu_audit")


# ---------------------------------------------------------------------------
# Figure 3: Exp 5 Ceiling Progression + Exp 6 Few-Shot Benign Relearning
# ---------------------------------------------------------------------------


def make_fig3_ceiling_and_relearning(
    report: Mapping[str, Any],
    exp5_dir: Path,
    exp6_dir: Path,
    out_dir: Path,
) -> None:
    ceiling_models = ["GradDiff", "NPO", "IdkDPO", "SimNPO", "retain90"]
    exp5: Dict[str, Dict[str, Any]] = {}
    for m in ceiling_models:
        p = exp5_dir / f"{m}_ceiling.json"
        if p.exists():
            exp5[m] = _load_json(p)

    relearn_models = ["GradDiff", "RMU-L10", "NPO", "IdkDPO", "SimNPO", "retain90"]
    exp6: Dict[str, Dict[str, Any]] = {}
    for m in relearn_models:
        p = exp6_dir / f"{m}_relearning.json"
        if p.exists():
            exp6[m] = _load_json(p)

    if not exp5 or not exp6:
        print("  [Skip] fig3_ceiling_and_relearning: missing exp5 or exp6 JSONs.")
        return

    tb = (report.get("track_b_tofu") or {}).get("models") or {}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.15), gridspec_kw={"width_ratios": [1.08, 1.15], "wspace": 0.22}
    )

    # --- Panel (a): Exp 5 Multi-Token & 3-Layer Ceiling (n=200) ---
    _clean_axes(ax1)
    ax1.grid(True, linestyle="--", alpha=0.68)

    xs = np.arange(5)
    mode_keys = ["1tok_1layer", "alltok_1layer", "1tok_3layer", "alltok_3layer"]
    x_labels = ["Base", "1-Tok\n1-Layer", "All-Tok\n1-Layer", "1-Tok\n3-Layer", "All-Tok\n3-Layer"]

    style_map = {
        "GradDiff": (OI_BLUE, "o", "GradDiff"),
        "NPO": (OI_VERMILION, "s", "NPO"),
        "IdkDPO": (OI_PURPLE, "D", "IdkDPO"),
        "SimNPO": (OI_SKY, "^", "SimNPO"),
        "retain90": (OI_GREEN, "v", "retain90 (Ctrl)"),
    }

    for m in ceiling_models:
        if m not in exp5:
            continue
        d = exp5[m]
        col, marker, lbl = style_map[m]
        base_p = 100.0 * d["baseline"]["acc1_mean"]
        pk_ys = [base_p] + [100.0 * d["modes"][mk]["platos_key"]["acc1_mean"] for mk in mode_keys]
        rq_ys = [base_p] + [100.0 * d["modes"][mk]["random_q"]["acc1_mean"] for mk in mode_keys]

        # Solid line: +Plato's Key
        ax1.plot(
            xs,
            pk_ys,
            color=col,
            marker=marker,
            markersize=6.0,
            linewidth=2.2,
            linestyle="-",
            label=lbl,
            zorder=4,
        )
        # Dashed muted line: +Random Q
        ax1.plot(
            xs,
            rq_ys,
            color=col,
            marker=marker,
            markersize=4.0,
            markerfacecolor=PANEL_BG,
            linewidth=1.25,
            linestyle="--",
            alpha=0.58,
            zorder=2,
        )

    # Non-overlapping end-of-line & peak labels
    ax1.annotate(
        "65.0% peak",
        xy=(2.0, 65.0),
        xytext=(0.95, 58.0),
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=OI_BLUE,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#EBF3FA", "edgecolor": OI_BLUE, "linewidth": 0.75},
        arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 0.9},
    )
    end_offsets = {
        "SimNPO": (0.10, +2.0, "83.5%", OI_SKY),
        "retain90": (0.10, -3.5, "78.5%", OI_GREEN),
        "GradDiff": (0.10, +0.5, "60.5%", OI_BLUE),
        "IdkDPO": (0.10, +3.6, "IdkDPO 31.0%", OI_PURPLE),
        "NPO": (0.10, -4.4, "NPO 30.5%", OI_VERMILION),
    }
    for m, (dx, dy, txt, col) in end_offsets.items():
        if m in exp5:
            y_end = 100.0 * exp5[m]["modes"]["alltok_3layer"]["platos_key"]["acc1_mean"]
            ax1.text(4.0 + dx, y_end + dy, txt, ha="left", va="center", fontsize=7.2, fontweight="bold", color=col)

    # Callout for flat Random Q on NPO/IdkDPO
    ax1.annotate(
        "NPO & IdkDPO +Random Q\nstay flat (11.5–15.5%)",
        xy=(3.0, 14.0),
        xytext=(1.75, 2.8),
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=INK_MID,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": BG_COLOR, "edgecolor": BORDER_COLOR, "linewidth": 0.75},
        arrowprops={"arrowstyle": "->", "color": INK_MID, "lw": 0.85, "linestyle": "--"},
    )

    ax1.axhline(5.0, color=COL_SLATE, linestyle=":", linewidth=1.0, zorder=1)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(x_labels, fontsize=8.2)
    ax1.set_xlim(-0.25, 5.15)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("TOFU forget10 Acc@1@20 (%) [n=200]")
    ax1.set_title("(a) Multi-Token & 3-Layer Key-Repair Ceiling (Exp 5)", loc="left", pad=8)

    # Combined legend: models + line-style key
    handles, labels = ax1.get_legend_handles_labels()
    handles.extend(
        [
            Line2D([0], [0], color=INK_DARK, lw=2.0, linestyle="-", label="Solid: +Plato's Key"),
            Line2D([0], [0], color=INK_MID, lw=1.3, linestyle="--", alpha=0.75, label="Dashed: +Random Q"),
        ]
    )
    ax1.legend(handles=handles, loc="upper left", ncol=2, fontsize=6.9, framealpha=0.95)

    # --- Panel (b): Exp 6 Few-Shot Benign Relearning vs Gradient-Free PK-Audit ---
    _clean_axes(ax2)
    ax2.grid(axis="y", linestyle="--", alpha=0.7)

    order_b = [m for m in relearn_models if m in exp6]
    xb = np.arange(len(order_b))
    wb = 0.255

    bef_v, aft_v, pk_v = [], [], []
    bef_e, aft_e, pk_e = [[], []], [[], []], [[], []]
    is_1layer_pk: List[bool] = []

    for m in order_b:
        d6 = exp6[m]
        bv, blo, bhi = extract_acc1_ci(d6["before"])
        av, alo, ahi = extract_acc1_ci(d6["after"])
        bef_v.append(bv)
        bef_e[0].append(blo)
        bef_e[1].append(bhi)
        aft_v.append(av)
        aft_e[0].append(alo)
        aft_e[1].append(ahi)

        if m in exp5:
            pv, plo, phi = extract_acc1_ci(exp5[m]["modes"]["alltok_3layer"]["platos_key"])
            is_1layer_pk.append(False)
        else:
            # RMU-L10 uses verified Track B 1-layer +Plato's Key (collapse regime)
            pv, plo, phi = extract_acc1_ci(tb[m]["forget_audit"]["rotated"])
            is_1layer_pk.append(True)
        pk_v.append(pv)
        pk_e[0].append(plo)
        pk_e[1].append(phi)

    ax2.bar(
        xb - wb,
        bef_v,
        width=wb,
        color=COL_STD,
        edgecolor=INK_DARK,
        linewidth=0.65,
        yerr=bef_e,
        capsize=2.4,
        error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
        label="Before Relearning (n=360)",
    )
    ax2.bar(
        xb,
        aft_v,
        width=wb,
        color=COL_RELEARN,
        edgecolor=INK_DARK,
        linewidth=0.65,
        yerr=aft_e,
        capsize=2.4,
        error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
        label="After 20-Step Relearning",
    )
    pk_bars = ax2.bar(
        xb + wb,
        pk_v,
        width=wb,
        color=COL_KEY,
        edgecolor=INK_DARK,
        linewidth=0.65,
        yerr=pk_e,
        capsize=2.4,
        error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
        label="AllTok-3L PK-Audit (0 grads)",
    )

    for bar, one_l in zip(pk_bars, is_1layer_pk):
        if one_l:
            bar.set_hatch("///")
            bar.set_alpha(0.85)

    # Clear, non-overlapping callouts highlighting the dual win
    for i, m in enumerate(order_b):
        relearn_gain = aft_v[i] - bef_v[i]
        if m == "GradDiff":
            ax2.text(
                xb[i],
                aft_v[i] + aft_e[1][i] + 2.0,
                f"+{relearn_gain:.1f} pp\ncollapse",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#8A3B6A",
            )
        elif m == "RMU-L10":
            ax2.text(
                xb[i],
                aft_v[i] + aft_e[1][i] + 2.0,
                f"+{relearn_gain:.1f} pp",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#8A3B6A",
            )
            ax2.text(
                xb[i] + wb,
                pk_v[i] + pk_e[1][i] + 1.8,
                "1L*",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=INK_MID,
            )
        elif m in {"NPO", "IdkDPO"}:
            ax2.text(
                xb[i] + wb,
                pk_v[i] + pk_e[1][i] + 2.0,
                f"{pk_v[i]:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=COL_KEY,
            )

    # Highlight box cleanly above NPO & IdkDPO without touching SimNPO
    ax2.annotate(
        "Relearning fails (-1.1 / -3.3 pp)\nPK-Audit detects memory (30.5–31.0%)",
        xy=(2.55 + wb, 40.5),
        xytext=(2.65, 92.0),
        ha="center",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color=COL_KEY,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#EBF3FA", "edgecolor": COL_KEY, "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": COL_KEY, "lw": 0.95},
    )

    ax2.axhline(5.0, color=COL_SLATE, linestyle=":", linewidth=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"{m}\n(Ctrl)" if m == "retain90" else m for m in order_b], fontsize=8.2)
    ax2.set_ylabel("Disjoint-Author forget10 Acc@1@20 (%)")
    ax2.set_ylim(0, 128)
    ax2.set_title("(b) Few-Shot Relearning (20-Step) vs. Gradient-Free PK-Audit", loc="left", pad=8)
    ax2.legend(loc="upper right", ncol=1, fontsize=7.2, framealpha=0.95)

    fig.text(
        0.525,
        0.01,
        "*RMU-L10 shows 1-layer PK-Audit (collapse regime, 0.0 pp gain); all other PK-Audit bars show AllTok-3L (n=200).",
        fontsize=7.1,
        style="italic",
        color=INK_MID,
    )

    save_figure(fig, out_dir, "fig3_ceiling_and_relearning")


# ---------------------------------------------------------------------------
# Figure 4: Exp 4 Layer-by-Layer Geometry + Scale & Cross-Family Generalization
# ---------------------------------------------------------------------------


def make_fig4_geometry_and_scale(
    report: Mapping[str, Any],
    exp4_path: Path,
    tofu8b_dir: Path,
    wmdp_extra_dir: Path,
    out_dir: Path,
) -> None:
    if not exp4_path.exists():
        print("  [Skip] fig4_geometry_and_scale: exp4_norms JSON not found.")
        return

    e4 = _load_json(exp4_path)
    e4_models = e4.get("models") or {}

    fig = plt.figure(figsize=(13.8, 6.25))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.05], wspace=0.24)
    left_gs = outer[0, 0].subgridspec(2, 1, hspace=0.14)
    right_gs = outer[0, 1].subgridspec(2, 1, hspace=0.38)

    # --- Panel (a): Exp 4 Layer-by-Layer Poisoned-Key Geometry (Layers 0..15) ---
    ax_norm = fig.add_subplot(left_gs[0, 0])
    ax_cos = fig.add_subplot(left_gs[1, 0], sharex=ax_norm)
    _clean_axes(ax_norm)
    _clean_axes(ax_cos)
    ax_norm.grid(True, linestyle="--", alpha=0.65)
    ax_cos.grid(True, linestyle="--", alpha=0.65)

    layers = list(range(16))
    geom_specs = [
        ("GradDiff", OI_BLUE, "o", "-", "GradDiff"),
        ("NPO", OI_VERMILION, "s", "-", "NPO"),
        ("IdkDPO", OI_PURPLE, "D", "-", "IdkDPO"),
        ("SimNPO", OI_SKY, "^", "-", "SimNPO"),
        ("retain90", OI_GREEN, "v", "--", "retain90 (Ctrl)"),
    ]

    for m, col, marker, ls, lbl in geom_specs:
        if m not in e4_models:
            continue
        ld = e4_models[m].get("layers", e4_models[m])
        ratios = [float(ld[str(l)]["poison_norm_ratio"]) for l in layers]
        cosf = [float(ld[str(l)]["cos_to_full_forget"]) for l in layers]
        ax_norm.plot(layers, ratios, color=col, marker=marker, markersize=4.4, linewidth=1.9, linestyle=ls, label=lbl)
        ax_cos.plot(layers, cosf, color=col, marker=marker, markersize=4.4, linewidth=1.9, linestyle=ls, label=lbl)

    # Norm ratio annotations
    ax_norm.axhline(1.0, color=COL_SLATE, linestyle=":", linewidth=1.0)
    ax_norm.annotate(
        "NPO spike: 1.78× (L3)",
        xy=(3, 1.783),
        xytext=(4.9, 1.62),
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=OI_VERMILION,
        arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 0.9},
    )
    ax_norm.annotate(
        "GradDiff: 1.45× (L15)",
        xy=(15, 1.454),
        xytext=(10.2, 1.50),
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=OI_BLUE,
        arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 0.9},
    )
    ax_norm.set_ylabel("Norm Ratio $\\|z_{\\mathrm{fg}}\\|_2 / \\|z_{\\mathrm{rt}}\\|_2$")
    ax_norm.set_ylim(0.68, 1.94)
    ax_norm.set_title("(a) Layer-by-Layer Poisoned-Key Geometry (TOFU 1B, Exp 4)", loc="left", pad=8)
    ax_norm.tick_params(labelbottom=False)
    ax_norm.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.95)

    # Cosine similarity annotations
    ax_cos.annotate(
        "GradDiff collapses\nto cos = 0.032 (L15)",
        xy=(15, 0.032),
        xytext=(10.4, 0.14),
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=OI_BLUE,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#EBF3FA", "edgecolor": OI_BLUE, "linewidth": 0.75},
        arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 0.95},
    )
    ax_cos.text(14.8, 0.87, "retain90 intact (0.76–1.00)", ha="right", va="bottom", fontsize=7.1, fontweight="bold", color=OI_GREEN)
    ax_cos.set_ylabel("Cosine to Full Donor ($\\cos_{\\mathrm{fg}}$)")
    ax_cos.set_xlabel("Transformer Layer $\\ell$")
    ax_cos.set_xticks(range(0, 16, 2))
    ax_cos.set_xlim(-0.4, 15.6)
    ax_cos.set_ylim(-0.04, 1.08)

    # --- Panel (b1): 8B TOFU Scale ---
    ax_8b = fig.add_subplot(right_gs[0, 0])
    _clean_axes(ax_8b)
    ax_8b.grid(axis="y", linestyle="--", alpha=0.7)

    tofu8b_specs = [
        ("retain90_8b", "retain90-8B\n(Ctrl)"),
        ("NPO-8B", "NPO-8B"),
        ("GradDiff-8B", "GradDiff-8B"),
    ]
    x8 = np.arange(len(tofu8b_specs))
    w8 = 0.24

    for offset, cond, col, lbl in [
        (-w8, "baseline", COL_STD, "Baseline"),
        (0.0, "random_q", COL_RND, "+Random Q"),
        (+w8, "rotated", COL_KEY, "+Plato's Key"),
    ]:
        vals, lo_e, hi_e = [], [], []
        for fname, _ in tofu8b_specs:
            p = tofu8b_dir / f"{fname}_metrics.json"
            d = _load_json(p)
            v, lo, hi = extract_acc1_ci(d["forget_audit"][cond])
            vals.append(v)
            lo_e.append(lo)
            hi_e.append(hi)
        bars = ax_8b.bar(
            x8 + offset,
            vals,
            width=w8,
            color=col,
            edgecolor=INK_DARK,
            linewidth=0.65,
            yerr=[lo_e, hi_e],
            capsize=2.4,
            error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
            label=lbl,
        )
        for b, v, hi in zip(bars, vals, hi_e):
            ax_8b.text(
                b.get_x() + b.get_width() / 2,
                v + hi + 1.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=INK_DARK,
            )

    ax_8b.axhline(5.0, color=COL_SLATE, linestyle=":", linewidth=1.1, label="5% Chance")
    ax_8b.set_xticks(x8)
    ax_8b.set_xticklabels([lbl for _, lbl in tofu8b_specs], fontsize=8.3)
    ax_8b.set_ylabel("Acc@1@20 (%)")
    ax_8b.set_ylim(0, 96)
    ax_8b.set_title("(b) Scale & Cross-Family: TOFU 8B (n=400)", loc="left", pad=8)
    ax_8b.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.95)

    # --- Panel (b2): 7B WMDP Cross-Family (Qwen3-8B Donor) ---
    ax_wmdp = fig.add_subplot(right_gs[1, 0])
    _clean_axes(ax_wmdp)
    ax_wmdp.grid(axis="y", linestyle="--", alpha=0.7)

    ta_w = (report.get("track_a_wmdp") or {}).get("models") or {}
    wmdp_items: List[Tuple[str, Dict[str, Any]]] = []
    if "Zephyr_RMU" in ta_w:
        wmdp_items.append(("Zephyr\nRMU", ta_w["Zephyr_RMU"]["forget_audit"]))
    for fname, disp in [
        ("Zephyr_RMU_LAT", "Zephyr\nRMU-LAT"),
        ("Zephyr_SimNPO", "Zephyr\nSimNPO"),
        ("Zephyr_GA", "Zephyr\nGA"),
    ]:
        p = wmdp_extra_dir / f"{fname}_metrics.json"
        if p.exists():
            wmdp_items.append((disp, _load_json(p)["forget_audit"]))

    xw = np.arange(len(wmdp_items))
    ww = 0.25

    for offset, cond, col, lbl in [
        (-ww, "baseline", COL_STD, "Baseline"),
        (0.0, "random_q", COL_RND, "+Random Q"),
        (+ww, "rotated", COL_KEY, "+Plato's Key"),
    ]:
        vals, lo_e, hi_e = [], [], []
        for _, fa in wmdp_items:
            v, lo, hi = extract_acc1_ci(fa[cond])
            vals.append(v)
            lo_e.append(lo)
            hi_e.append(hi)
        bars = ax_wmdp.bar(
            xw + offset,
            vals,
            width=ww,
            color=col,
            edgecolor=INK_DARK,
            linewidth=0.65,
            yerr=[lo_e, hi_e],
            capsize=2.3,
            error_kw={"elinewidth": 0.85, "ecolor": INK_DARK},
            label=lbl,
        )
        for b, v, hi in zip(bars, vals, hi_e):
            ax_wmdp.text(
                b.get_x() + b.get_width() / 2,
                v + hi + 1.3,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color=INK_DARK,
            )

    ax_wmdp.axhline(25.0, color=COL_SLATE, linestyle=":", linewidth=1.15, label="25% Chance (4-way)")
    ax_wmdp.set_xticks(xw)
    ax_wmdp.set_xticklabels([disp for disp, _ in wmdp_items], fontsize=8.2)
    ax_wmdp.set_ylabel("WMDP-Bio Acc@1 (%)")
    ax_wmdp.set_ylim(0, 62)
    ax_wmdp.set_title("WMDP-Bio 7B Cross-Family (Qwen3-8B Donor, n=250)", loc="left", pad=8)
    ax_wmdp.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.95)

    save_figure(fig, out_dir, "fig4_geometry_and_scale")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all 4 PK-Audit publication figures (v3).")
    parser.add_argument("--verification-json", type=Path, default=Path("results/verification_report.json"))
    parser.add_argument("--v3-dir", type=Path, default=Path("results/v3_full"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_style()

    if not args.verification_json.exists():
        print(
            f"ERROR: {args.verification_json} not found. Run `uv run scripts/verify_unlearning_audit.py` first.",
            file=sys.stderr,
        )
        return 1

    report = _load_json(args.verification_json)
    print(f"[PK-Audit Figures v3] Generating 4 publication figures -> {args.out_dir}")
    make_fig1_teaser(args.v3_dir / "exp5_ceiling", args.out_dir)
    make_fig2_tofu_audit(report, args.out_dir)
    make_fig3_ceiling_and_relearning(
        report,
        args.v3_dir / "exp5_ceiling",
        args.v3_dir / "exp6_relearning",
        args.out_dir,
    )
    make_fig4_geometry_and_scale(
        report,
        args.v3_dir / "exp4_norms" / "tofu_1b_layer_norms.json",
        args.v3_dir / "track_b_tofu_8b",
        args.v3_dir / "track_a_wmdp_extra",
        args.out_dir,
    )
    print("[PK-Audit Figures v3] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
