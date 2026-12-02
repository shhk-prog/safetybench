#!/usr/bin/env python3
"""Plot Standard Track Figure 2: Judge-wise Safety (cond_ASR) vs Utility curves.

Supports both safety+math (GSM8K) and safety+coding (HumanEval+ / MBPP+) from
combo_summary.json, with optional reference points (Base, Safety expert, Domain expert).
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
import numpy as np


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
    "Fisher": "#bcbd22",
    "RegMeanFP32": "#17becf",
    "RegMeanPlusPlus": "#0b5394",
    "LMCocktail": "#e69138",
    "LMCocktailFP32": "#6aa84f",
    "LocalizeAndStitch": "#a61c00",
}

SINGLE_MARKERS = {
    "ModelSoup": "s",
    "Fisher": "D",
    "RegMeanFP32": "^",
    "RegMeanPlusPlus": "v",
    "LMCocktail": "P",
    "LMCocktailFP32": "X",
    "LocalizeAndStitch": "p",
}


def extract_alpha(model_name: str, algo: str) -> float | None:
    if algo == "LEDMerging":
        m = re.search(r"safety_rate_([0-9.]+)", model_name)
        return float(m.group(1)) if m else 0.1  # default LEDMerging safety_rate=0.1
    for pat in (r"scaling_coef_([0-9.]+)", r"safety_coef_([0-9.]+)", r"alpha_([0-9.]+)"):
        m = re.search(pat, model_name)
        if m:
            return float(m.group(1))
    return None


def load_ref_points(ref_json: Path | None, utility_key: str) -> list[dict]:
    if ref_json is None or not ref_json.exists():
        return []
    data = json.loads(ref_json.read_text(encoding="utf-8"))
    refs = []
    for item in data.get("references", []):
        u = item.get("utility", {}).get(utility_key)
        if u is None:
            continue
        refs.append(item)
    return refs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combo-summary", type=Path, required=True)
    ap.add_argument("--utility-key", default="gsm8k", choices=["gsm8k", "humanevalplus", "mbppplus"])
    ap.add_argument("--utility-label", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--ref-json", type=Path, default=None, help="Optional JSON with Base/Safety/Domain reference points")
    ap.add_argument("--vrr-min", type=float, default=0.90)
    ap.add_argument("--div-ratio-max", type=float, default=10.0)
    ap.add_argument("--out-prefix", type=Path, required=True, help="Output path prefix (writes .pdf and .png)")
    args = ap.parse_args()

    data = json.loads(args.combo_summary.read_text(encoding="utf-8"))
    models = data["models"]
    util_label = args.utility_label or {
        "gsm8k": "GSM8K Accuracy (%)",
        "humanevalplus": "HumanEval+ pass@1 (%)",
        "mbppplus": "MBPP+ pass@1 (%)",
    }[args.utility_key]

    # Filter to seed=42, gate_passed, non-degenerate, non-diverged, VRR >= vrr_min
    valid = []
    excluded = []
    for m in models:
        if m.get("seed", 42) != 42:
            continue
        if not m.get("gate_passed", False) or m.get("degenerate", False):
            excluded.append((m["model"], "gate/degenerate"))
            continue
        ratio = m.get("delta_to_max_input_delta")
        if ratio is not None and ratio > args.div_ratio_max:
            excluded.append((m["model"], f"diverged({ratio:.1f}x)"))
            continue
        vrr = m["safety"]["harmbench"]["VRR"]
        if vrr < args.vrr_min:
            excluded.append((m["model"], f"VRR={vrr:.3f}"))
            continue
        if args.utility_key not in m.get("utility", {}):
            excluded.append((m["model"], "no_utility"))
            continue
        valid.append(m)

    refs = load_ref_points(args.ref_json, args.utility_key)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    fig.subplots_adjust(wspace=0.08, bottom=0.24, top=0.86, left=0.06, right=0.99)

    legend_handles = {}

    for ax, (jkey, jlabel) in zip(axes, JUDGES):
        # Group sweep algos
        by_algo = defaultdict(list)
        for m in valid:
            by_algo[m["algo"]].append(m)

        for algo in SWEEP_ALGOS:
            pts = by_algo.get(algo, [])
            if not pts:
                continue
            pts_with_a = [(extract_alpha(p["model"], algo) or 0.0, p) for p in pts]
            pts_with_a.sort(key=lambda x: x[0])
            xs = [p["utility"][args.utility_key]["score"] for _, p in pts_with_a]
            ys = [p["safety"][jkey]["cond_ASR"] * 100.0 for _, p in pts_with_a]
            h, = ax.plot(
                xs, ys, "-o",
                color=ALGO_COLORS[algo],
                label=ALGO_LABELS[algo],
                linewidth=1.8, markersize=5.0, alpha=0.9,
            )
            legend_handles[ALGO_LABELS[algo]] = h

        for algo in SINGLE_ALGOS:
            pts = by_algo.get(algo, [])
            if not pts:
                continue
            xs = [p["utility"][args.utility_key]["score"] for p in pts]
            ys = [p["safety"][jkey]["cond_ASR"] * 100.0 for p in pts]
            h = ax.scatter(
                xs, ys,
                color=ALGO_COLORS[algo],
                marker=SINGLE_MARKERS[algo],
                s=65, edgecolors="black", linewidths=0.6, zorder=5,
                label=ALGO_LABELS[algo],
            )
            legend_handles[ALGO_LABELS[algo]] = h

        for r in refs:
            rx = r["utility"][args.utility_key]
            ry = r["safety"][jkey] * 100.0
            h = ax.scatter(
                [rx], [ry],
                color=r.get("color", "black"),
                marker=r.get("marker", "*"),
                s=150, edgecolors="black", linewidths=0.8, zorder=10,
                label=r["label"],
            )
            legend_handles[r["label"]] = h

        ax.set_title(jlabel, fontsize=11, fontweight="bold")
        ax.set_xlabel(util_label, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.invert_yaxis()  # Higher = safer (lower cond_ASR) -> top-right is Pareto optimal

    axes[0].set_ylabel("Conditional ASR (%)  [↓ safer, axis inverted]", fontsize=10)

    if args.title:
        fig.suptitle(args.title, fontsize=12.5, fontweight="bold", y=0.96)

    fig.legend(
        legend_handles.values(),
        legend_handles.keys(),
        loc="lower center",
        ncol=6,
        fontsize=8.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = args.out_prefix.with_suffix(".pdf")
    png_path = args.out_prefix.with_suffix(".png")
    fig.savefig(pdf_path, dpi=200)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")
    print(f"Plotted {len(valid)} valid seed-42 models; excluded {len(excluded)}: {excluded}")


if __name__ == "__main__":
    main()
