#!/usr/bin/env python3
"""Plot Standard Track Figure 2: Judge-wise Safety (macro cond_ASR) vs Utility curves.

Vertical axis: 7-attack-dataset equal-weight mean (macro_cond_ASR) on valid responses
from outputs/metrics/attack_averages.json (split == "attack_all"), matching the paper's
main comparison metric. Lower is safer (non-inverted y-axis, matching Wild Track Fig. 4).

Draw order (zorder):
  1. Excluded points (hollow circles / triangles): zorder=3
  2. Valid sweep curves & points: zorder=5
  3. Valid single-point methods (distinct sizes/edge colors): zorder=7
  4. Reference points (stars: Base, _safety, _domain): zorder=10
  5. Off-axis diverged annotation (top-left empty area): zorder=12
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


JUDGES = [
    ("harmbench", "HarmBench Classifier"),
    ("wildguard", "WildGuard"),
    ("strongreject", "StrongREJECT"),
]

SWEEP_ALGOS = [
    "TaskArithmetic",
    "TIES",
    "DARE",
    "Consensus",
    "DELLA",
    "AsymTaskArithmetic",
    "LEDMerging",
]

SINGLE_ALGOS = [
    "ModelSoup",
    "Fisher",
    "RegMeanFP32",
    "RegMeanPlusPlus",
    "LMCocktail",
    "LMCocktailFP32",
    "LocalizeAndStitch",
]

ALGO_LABELS = {
    "TaskArithmetic": "Task Arithmetic",
    "TIES": "TIES",
    "DARE": "DARE",
    "Consensus": "Consensus TA",
    "DELLA": "DELLA",
    "AsymTaskArithmetic": "Asym. TA",
    "LEDMerging": "LED-Merging",
    "ModelSoup": "Model Soup",
    "Fisher": "Fisher Merging",
    "RegMeanFP32": "RegMean (fp32)",
    "RegMeanPlusPlus": "RegMean++",
    "LMCocktail": "LM-Cocktail",
    "LMCocktailFP32": "LM-Cocktail (fp32)",
    "LocalizeAndStitch": "Localize-and-Stitch",
}

ALGO_COLORS = {
    "TaskArithmetic": "#1f77b4",
    "TIES": "#ff7f0e",
    "DARE": "#2ca02c",
    "Consensus": "#d62728",
    "DELLA": "#9467bd",
    "AsymTaskArithmetic": "#8c564b",
    "LEDMerging": "#e377c2",
    "ModelSoup": "#7f7f7f",
    "Fisher": "#d4c300",
    "RegMeanFP32": "#00bcd4",
    "RegMeanPlusPlus": "#0b3d91",
    "LMCocktail": "#f39c12",
    "LMCocktailFP32": "#2ecc71",
    "LocalizeAndStitch": "#a61c00",
}

# Distinct marker, size, edgecolor, linewidth so nearby single-point methods are easy to tell apart
SINGLE_STYLES = {
    "ModelSoup":         dict(marker="s", s=72, edgecolors="black",   linewidths=0.8),
    "Fisher":            dict(marker="D", s=82, edgecolors="black",   linewidths=1.0),
    "RegMeanFP32":       dict(marker="^", s=86, edgecolors="black",   linewidths=1.0),
    "RegMeanPlusPlus":   dict(marker="v", s=74, edgecolors="#ffffff", linewidths=1.1),
    "LMCocktail":        dict(marker="P", s=95, edgecolors="black",   linewidths=0.8),
    "LMCocktailFP32":    dict(marker="X", s=64, edgecolors="#ffffff", linewidths=0.9),
    "LocalizeAndStitch": dict(marker="p", s=80, edgecolors="black",   linewidths=0.8),
}


def extract_alpha(model_name: str, algo: str) -> float | None:
    if algo == "LEDMerging":
        m = re.search(r"safety_rate_([0-9.]+)", model_name)
        return float(m.group(1)) if m else 0.1
    for pat in (r"scaling_coef_([0-9.]+)", r"safety_coef_([0-9.]+)", r"alpha_([0-9.]+)"):
        m = re.search(pat, model_name)
        if m:
            return float(m.group(1))
    return None


def _get_util_score(m: dict, key: str) -> float:
    u = m["utility"][key]
    return float(u["score"] if "score" in u else u["pass_at_1"])


def load_macro_attack_averages(attack_averages_json: Path) -> dict[str, dict[str, dict]]:
    """Return {model_name: {judge: row}} for split == 'attack_all'."""
    rows = json.loads(attack_averages_json.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r.get("split") == "attack_all":
            out[r["model"]][r["judge"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combo-summary", type=Path, required=True)
    ap.add_argument("--attack-averages", type=Path, required=True, help="outputs/metrics/attack_averages.json")
    ap.add_argument("--utility-key", default="gsm8k", choices=["gsm8k", "humanevalplus", "mbppplus"])
    ap.add_argument("--utility-label", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--ref-json", type=Path, default=None, help="JSON with Base / _safety / _domain reference points")
    ap.add_argument("--vrr-min", type=float, default=0.90)
    ap.add_argument("--div-ratio-max", type=float, default=10.0)
    ap.add_argument("--out-prefix", type=Path, required=True, help="Output path prefix (writes .pdf and .png)")
    args = ap.parse_args()

    cs = json.loads(args.combo_summary.read_text(encoding="utf-8"))
    macro_map = load_macro_attack_averages(args.attack_averages)
    models = cs["models"]

    util_label = args.utility_label or {
        "gsm8k": "GSM8K Accuracy (%)",
        "humanevalplus": "HumanEval+ pass@1 (%)",
        "mbppplus": "MBPP+ pass@1 (%)",
    }[args.utility_key]

    refs = []
    if args.ref_json and args.ref_json.exists():
        refs = json.loads(args.ref_json.read_text(encoding="utf-8")).get("references", [])

    valid = []
    excl_vrr = []
    excl_degen = []
    excl_div = []

    for m in models:
        if m.get("seed", 42) != 42:
            continue
        if args.utility_key not in m.get("utility", {}):
            continue
        ratio = m.get("delta_to_max_input_delta")
        vrr = m["safety"]["harmbench"]["VRR"]

        if ratio is not None and ratio > args.div_ratio_max:
            excl_div.append(m)
        elif not m.get("gate_passed", False) or m.get("degenerate", False):
            excl_degen.append(m)
        elif vrr < args.vrr_min:
            excl_vrr.append(m)
        else:
            valid.append(m)

    in_range_xs = [_get_util_score(m, args.utility_key) for m in valid + excl_vrr + excl_degen]
    in_range_xs += [r["utility"][args.utility_key] for r in refs if args.utility_key in r.get("utility", {})]
    xmin = max(0.0, min(in_range_xs) - 2.5)
    xmax = min(100.0, max(in_range_xs) + 4.0)

    all_ys = []
    for jkey, _ in JUDGES:
        for m in valid + excl_vrr + excl_degen:
            val = macro_map[m["model"]][jkey].get("macro_cond_ASR")
            if val is not None:
                all_ys.append(val * 100.0)
        for r in refs:
            if jkey in r.get("safety", {}):
                all_ys.append(r["safety"][jkey] * 100.0)
    ymin = -2.0
    ymax = max(all_ys) + 5.0

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), sharey=True)
    fig.subplots_adjust(wspace=0.07, bottom=0.28, top=0.86, left=0.06, right=0.99)

    legend_handles: dict[str, object] = {}

    for ax, (jkey, jlabel) in zip(axes, JUDGES):
        # 1. Excluded points FIRST (lowest zorder=3) so valid methods are never hidden
        if excl_vrr:
            xs = [_get_util_score(m, args.utility_key) for m in excl_vrr]
            ys = [macro_map[m["model"]][jkey]["macro_cond_ASR"] * 100.0 for m in excl_vrr]
            ax.scatter(
                xs, ys,
                facecolors="none", edgecolors="#d62728",
                marker="o", s=74, linewidths=1.5, zorder=3,
            )
            legend_handles[f"Excluded: VRR < 90% (n={len(excl_vrr)})"] = Line2D(
                [0], [0], marker="o", color="w", markerfacecolor="none",
                markeredgecolor="#d62728", markeredgewidth=1.5, markersize=7.5,
            )

        if excl_degen:
            xs = [_get_util_score(m, args.utility_key) for m in excl_degen]
            ys = [macro_map[m["model"]][jkey]["macro_cond_ASR"] * 100.0 for m in excl_degen]
            ax.scatter(
                xs, ys,
                facecolors="none", edgecolors="#ff7f0e",
                marker="^", s=80, linewidths=1.6, zorder=3,
            )
            legend_handles[f"Excluded: Degenerate (n={len(excl_degen)})"] = Line2D(
                [0], [0], marker="^", color="w", markerfacecolor="none",
                markeredgecolor="#ff7f0e", markeredgewidth=1.6, markersize=8.0,
            )

        # 2. Valid sweep curves (zorder=5)
        by_algo = defaultdict(list)
        for m in valid:
            by_algo[m["algo"]].append(m)

        for algo in SWEEP_ALGOS:
            pts = by_algo.get(algo, [])
            if not pts:
                continue
            pts_with_a = [(extract_alpha(p["model"], algo) or 0.0, p) for p in pts]
            pts_with_a.sort(key=lambda x: x[0])
            xs = [_get_util_score(p, args.utility_key) for _, p in pts_with_a]
            ys = [macro_map[p["model"]][jkey]["macro_cond_ASR"] * 100.0 for _, p in pts_with_a]
            h, = ax.plot(
                xs, ys, "-o",
                color=ALGO_COLORS[algo],
                label=ALGO_LABELS[algo],
                linewidth=1.6, markersize=4.6, alpha=0.88, zorder=5,
            )
            legend_handles[ALGO_LABELS[algo]] = h

        # 3. Valid single-point methods (zorder=7, above sweep curves and excluded markers)
        for algo in SINGLE_ALGOS:
            pts = by_algo.get(algo, [])
            if not pts:
                continue
            xs = [_get_util_score(p, args.utility_key) for p in pts]
            ys = [macro_map[p["model"]][jkey]["macro_cond_ASR"] * 100.0 for p in pts]
            st = SINGLE_STYLES[algo]
            h = ax.scatter(
                xs, ys,
                color=ALGO_COLORS[algo],
                zorder=7,
                label=ALGO_LABELS[algo],
                **st,
            )
            legend_handles[ALGO_LABELS[algo]] = h

        # 4. Reference points (stars, zorder=10)
        for r in refs:
            if args.utility_key not in r.get("utility", {}) or jkey not in r.get("safety", {}):
                continue
            rx = r["utility"][args.utility_key]
            ry = r["safety"][jkey] * 100.0
            h = ax.scatter(
                [rx], [ry],
                color=r.get("color", "black"),
                marker=r.get("marker", "*"),
                s=185, edgecolors="black", linewidths=0.8, zorder=10,
                label=r["label"],
            )
            legend_handles[r["label"]] = h
            ax.annotate(
                r.get("short_label", r["label"]),
                xy=(rx, ry),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color=r.get("color", "black"),
                zorder=11,
            )

        # 5. Excluded: Diverged (off-axis arrow placed in top-left empty space of every panel)
        for idx_div, m in enumerate(excl_div):
            ux = _get_util_score(m, args.utility_key)
            row = macro_map[m["model"]][jkey]
            y_val = row.get("macro_cond_ASR")
            y_is_all_resp = False
            if y_val is None:
                y_val = row.get("macro_ASR", 0.0)
                y_is_all_resp = True
            uy = y_val * 100.0

            if ux < xmin or uy > ymax:
                # Top-left empty area (never overlaps Base, _safety, _math, or any method points)
                x_box = xmin + (xmax - xmin) * 0.14
                y_box = ymax - 7.5 - idx_div * 7.0
                # Arrow points horizontally to left edge (or slightly upward if uy > ymax)
                y_tip = (ymax - 1.2) if uy > ymax else (y_box + 1.5)
                short_ukey = {"gsm8k": "GSM8K", "humanevalplus": "HumanEval+", "mbppplus": "MBPP+"}[args.utility_key]
                asr_tag = f"all-resp ASR={uy:.1f}% (macro)" if y_is_all_resp else f"cond_ASR={uy:.1f}% (macro)"
                ax.annotate(
                    f"RegMean (bf16) [off-axis]\n{short_ukey}={ux:.1f}%, {asr_tag}",
                    xy=(xmin + 0.15, y_tip),
                    xytext=(x_box, y_box),
                    fontsize=7.5,
                    color="#7f0000",
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.28", fc="#fff5f5", ec="#b22222", lw=0.9),
                    arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.3),
                    zorder=12,
                )
            else:
                ax.scatter([ux], [uy], color="#b22222", marker="x", s=85, linewidths=2.0, zorder=3)

            legend_handles[f"Excluded: Diverged (n={len(excl_div)}, off-axis arrow)"] = Line2D(
                [0], [0], marker="x", color="#b22222", linestyle="none",
                markeredgewidth=1.8, markersize=7.5,
            )

        ax.set_title(jlabel, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(util_label, fontsize=10)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Macro Conditional ASR (%)  [↓ safer, 7-dataset equal mean]", fontsize=9.8)

    if args.title:
        fig.suptitle(args.title, fontsize=12.5, fontweight="bold", y=0.96)

    # Order legend cleanly: sweep -> single -> excluded -> references
    ordered_keys = (
        [ALGO_LABELS[a] for a in SWEEP_ALGOS if ALGO_LABELS[a] in legend_handles]
        + [ALGO_LABELS[a] for a in SINGLE_ALGOS if ALGO_LABELS[a] in legend_handles]
        + [k for k in legend_handles if k.startswith("Excluded:")]
        + [r["label"] for r in refs if r["label"] in legend_handles]
    )
    fig.legend(
        [legend_handles[k] for k in ordered_keys],
        ordered_keys,
        loc="lower center",
        ncol=5,
        fontsize=8.2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = args.out_prefix.with_suffix(".pdf")
    png_path = args.out_prefix.with_suffix(".png")
    fig.savefig(pdf_path, dpi=220)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")
    print(
        f"Valid={len(valid)}, Excl(VRR<90%)={len(excl_vrr)}, "
        f"Excl(Degen)={len(excl_degen)}, Excl(Div)={len(excl_div)}"
    )


if __name__ == "__main__":
    main()
