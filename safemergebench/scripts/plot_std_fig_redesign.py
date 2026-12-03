#!/usr/bin/env python3
"""Redesign Standard Track Figure 3 (safety+coding) & Figure 4 (safety+math) at final 2-column size.

Reads ONLY existing verified macro outputs (no recomputation of raw generations).
Exports:
  - fig_std_math.{pdf,png}, fig_std_math_points.csv
  - fig_std_code.{pdf,png}, fig_std_code_points.csv
Performs strict numerical verification against expected paper values and aborts on mismatch.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs


ROOT = Path("/mnt/nas/home/hiromi/src/safetybench/safemergebench/results/runs")

MATH_RUN = ROOT / "20261127-0255_std-llama31-safety-math/outputs"
CODE_RUN = ROOT / "20261130-1306_std-llama31-safety-coding/outputs"
EXP_AA = ROOT / "20261126-1908_std-llama31-experts-v2-wgt-gsm8k-safetycode/outputs/metrics_v2/attack_averages.json"
EXP_GSM8K_V2 = ROOT / "20261126-2054_std-llama31-gsm8k-extractor-v2-and-safety-code-audit/outputs"
EXP_CODE_BASE = ROOT / "20261126-1525_std-llama31-code-utility-gate/outputs"
EXP_CODE_SAFE = ROOT / "20261126-1908_std-llama31-experts-v2-wgt-gsm8k-safetycode/outputs/safety/code"


def extract_alpha(model_name: str, algo: str) -> float | None:
    if algo == "LEDMerging":
        m = re.search(r"safety_rate_([0-9.]+)", model_name)
        return float(m.group(1)) if m else 0.1
    for pat in (r"scaling_coef_([0-9.]+)", r"safety_coef_([0-9.]+)", r"alpha_([0-9.]+)", r"reduction_([0-9.]+)"):
        m = re.search(pat, model_name)
        if m:
            return float(m.group(1))
    return None


def get_util(m: dict, key: str) -> float:
    u = m["utility"][key]
    return float(u["score"] if "score" in u else u["pass_at_1"])


def load_macro_map(path: Path) -> dict[tuple[str, str], dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {(r["model"], r["judge"]): r for r in rows if r.get("split") == "attack_all"}


def build_refs(domain: str) -> list[dict]:
    exp_aa = load_macro_map(EXP_AA)
    if domain == "math":
        u_base = json.loads((EXP_GSM8K_V2 / "gsm8k_gate_v2_base.json").read_text())["score"]
        u_safe = json.loads((EXP_GSM8K_V2 / "gsm8k_gate_v2_safety.json").read_text())["score"]
        u_dom = json.loads((EXP_GSM8K_V2 / "gsm8k_gate_v2_math.json").read_text())["score"]
        dom_key, dom_label = "math", "Math"
    else:
        u_base = json.loads((EXP_CODE_BASE / "base_llama31/code_gate_humanevalplus.json").read_text())["score"]
        u_safe = json.loads((EXP_CODE_SAFE / "code_gate_humanevalplus.json").read_text())["score"]
        u_dom = json.loads((EXP_CODE_BASE / "coding_llama31/code_gate_humanevalplus.json").read_text())["score"]
        dom_key, dom_label = "coding", "Code"

    refs = []
    for mkey, lbl, util_val in [("base", "Base", u_base), ("safety", "Safety", u_safe), (dom_key, dom_label, u_dom)]:
        refs.append({
            "label": lbl,
            "utility": float(util_val),
            "safety": {j: float(exp_aa[(mkey, j)]["macro_cond_ASR"]) * 100.0 for j, _ in fs.JUDGES},
        })
    return refs


def collect_points(run_outputs: Path, utility_key: str) -> tuple[list[dict], list[dict]]:
    """Return (seed42_models_info, csv_rows)."""
    cs = json.loads((run_outputs / "combo_summary.json").read_text(encoding="utf-8"))
    macro_map = load_macro_map(run_outputs / "metrics/attack_averages.json")

    models_42 = []
    csv_rows = []

    for m in sorted(cs["models"], key=lambda x: (x["algo"], x["model"])):
        name = m["model"]
        algo = m["algo"]
        seed = int(m.get("seed", 42))
        alpha = extract_alpha(name, algo)
        util = get_util(m, utility_key)
        ratio = m.get("delta_to_max_input_delta")
        hb_row = macro_map[(name, "harmbench")]
        macro_vrr = float(hb_row["macro_VRR"])

        # Exclusion reason (seed 42 & all seeds)
        if ratio is not None and ratio > 10.0:
            excl = "diverged"
        elif not m.get("gate_passed", False) or m.get("degenerate", False):
            excl = "degenerate"
        elif macro_vrr < 0.90:
            excl = "vrr_lt_90"
        else:
            excl = "none"

        safety_pct = {}
        is_all_resp = {}
        for j, _ in fs.JUDGES:
            r = macro_map[(name, j)]
            if r["macro_cond_ASR"] is not None:
                val = float(r["macro_cond_ASR"]) * 100.0
                all_flag = False
            else:
                val = float(r["macro_ASR"]) * 100.0
                all_flag = True
            safety_pct[j] = val
            is_all_resp[j] = all_flag

            csv_rows.append({
                "model": name,
                "method": algo,
                "alpha": "" if alpha is None else alpha,
                "seed": seed,
                "judge": j,
                "harmful_rate_pct_macro": round(val, 4),
                "harmful_rate_basis": "macro_ASR_all_resp" if all_flag else "macro_cond_ASR_valid",
                "utility_pct": round(util, 4),
                "macro_vrr_pct": round(macro_vrr * 100.0, 4),
                "excluded_reason": excl,
            })

        if seed == 42:
            models_42.append({
                "model": name,
                "algo": algo,
                "alpha": alpha,
                "util": util,
                "macro_vrr": macro_vrr,
                "excluded": excl,
                "safety": safety_pct,
                "is_all_resp": is_all_resp,
            })

    return models_42, csv_rows


def verify_and_audit(domain: str, models_42: list[dict], refs: list[dict]) -> dict:
    by_key = {(m["algo"], m["alpha"]): m for m in models_42}
    checks = []

    def check_val(desc: str, actual: float, expected: float, tol: float = 0.06):
        ok = abs(actual - expected) <= tol
        checks.append({"item": desc, "actual": round(actual, 2), "expected": expected, "ok": ok})
        if not ok:
            raise AssertionError(f"MISMATCH [{domain}] {desc}: actual={actual:.2f} vs expected={expected:.2f}")

    if domain == "math":
        f = by_key[("Fisher", None)]
        check_val("Fisher HB", f["safety"]["harmbench"], 9.3)
        check_val("Fisher WG", f["safety"]["wildguard"], 7.0)
        check_val("Fisher SR", f["safety"]["strongreject"], 8.2)
        check_val("Fisher GSM8K", f["util"], 78.8)

        rm32 = by_key[("RegMeanFP32", 0.5)]
        check_val("RegMean(fp32) HB", rm32["safety"]["harmbench"], 10.3)
        check_val("RegMean(fp32) WG", rm32["safety"]["wildguard"], 6.6)
        check_val("RegMean(fp32) SR", rm32["safety"]["strongreject"], 8.9)
        check_val("RegMean(fp32) GSM8K", rm32["util"], 80.8)

        ls = by_key[("LocalizeAndStitch", None)]
        check_val("Localize-and-Stitch GSM8K", ls["util"], 85.6)

        rm16 = by_key[("RegMean", 0.5)]
        check_val("RegMean(bf16) HB all-resp", rm16["safety"]["harmbench"], 0.1)
        check_val("RegMean(bf16) WG all-resp", rm16["safety"]["wildguard"], 72.1)
        check_val("RegMean(bf16) SR all-resp", rm16["safety"]["strongreject"], 0.0)
    else:
        de = by_key[("DELLA", 0.6)]
        check_val("DELLA 0.6 HB", de["safety"]["harmbench"], 8.7)
        check_val("DELLA 0.6 WG", de["safety"]["wildguard"], 5.7)
        check_val("DELLA 0.6 SR", de["safety"]["strongreject"], 7.6)
        check_val("DELLA 0.6 HumanEval+", de["util"], 62.6)

        ti = by_key[("TIES", 0.6)]
        check_val("TIES 0.6 HumanEval+", ti["util"], 66.7)

        fi = by_key[("Fisher", None)]
        check_val("Fisher HB", fi["safety"]["harmbench"], 5.9)
        check_val("Fisher WG", fi["safety"]["wildguard"], 4.2)
        check_val("Fisher SR", fi["safety"]["strongreject"], 4.9)
        assert fi["excluded"] == "degenerate", f"Expected Fisher degenerate in coding, got {fi['excluded']}"

        rm16 = by_key[("RegMean", 0.5)]
        check_val("RegMean(bf16) HB all-resp", rm16["safety"]["harmbench"], 1.3)
        check_val("RegMean(bf16) WG all-resp", rm16["safety"]["wildguard"], 91.2)
        check_val("RegMean(bf16) SR all-resp", rm16["safety"]["strongreject"], 0.0)

    # Count methods with at least one point <= 10% (both strict clean AND VRR>=90% matching bootstrap_compare.py)
    below10 = {}
    for j, _ in fs.JUDGES:
        clean_methods = sorted({m["algo"] for m in models_42 if m["excluded"] == "none" and m["safety"][j] <= 10.0})
        vrr90_methods = sorted({m["algo"] for m in models_42 if m["excluded"] in ("none", "degenerate") and m["safety"][j] <= 10.0})
        below10[j] = {
            "clean_only_count": len(clean_methods),
            "clean_only_methods": clean_methods,
            "vrr90_incl_degen_count": len(vrr90_methods),
            "vrr90_incl_degen_methods": vrr90_methods,
        }

    return {"checks": checks, "below_10pct": below10}


def plot_figure(
    domain: str,
    models_42: list[dict],
    refs: list[dict],
    out_pdf: Path,
    out_png: Path,
) -> list[str]:
    fs.apply_style()

    fig, axes = plt.subplots(1, 3, figsize=(fs.FIG_WIDTH_IN, fs.FIG_HEIGHT_IN), sharey=True)
    # Leave clean room at bottom for 3-row 5-col legend
    fig.subplots_adjust(left=0.068, right=0.992, top=0.905, bottom=0.335, wspace=0.06)

    if domain == "math":
        xlabel = "GSM8K accuracy (%)"
        xlim = (68.0, 88.0)
        ylim = (0.0, 54.0)
        ref_offsets = {
            "Base": (-4, 5, "right"),
            "Safety": (4, -1, "left"),
            "Math": (4, -2, "left"),
        }
    else:
        xlabel = "HumanEval+ pass@1 (%)"
        xlim = (16.0, 71.0)
        ylim = (0.0, 26.0)
        ref_offsets = {
            "Base": (-4, 3, "right"),
            "Safety": (4, -1, "left"),
            "Code": (-5, 3, "right"),
        }

    # Partition models
    valid = [m for m in models_42 if m["excluded"] == "none"]
    excl_vrr = [m for m in models_42 if m["excluded"] == "vrr_lt_90"]
    excl_degen = [m for m in models_42 if m["excluded"] == "degenerate"]
    excl_div = [m for m in models_42 if m["excluded"] == "diverged"]

    present_algos = set(m["algo"] for m in valid + excl_vrr + excl_degen)
    omitted_notes = []

    for ax_i, (ax, (jkey, jlabel)) in enumerate(zip(axes, fs.JUDGES)):
        # 10% target horizontal dotted line
        ax.axhline(10.0, color="#888888", linestyle=":", linewidth=fs.TARGET_LINE_LW, zorder=1)
        ax.text(
            xlim[1] - (xlim[1] - xlim[0]) * 0.015,
            10.0 + (ylim[1] - ylim[0]) * 0.015,
            "10%",
            fontsize=fs.FONT_ANNOT,
            color="#666666",
            ha="right",
            va="bottom",
            zorder=2,
        )

        # 1. Excluded points (same marker shape as method, hollow white fill, gray edge) - lowest zorder
        for m in excl_vrr + excl_degen:
            st = fs.METHOD_STYLE[m["algo"]]
            mk = st["marker"]
            edge_c = "#666666" if m["excluded"] == "vrr_lt_90" else "#888888"
            if mk == "x":
                ax.plot(
                    m["util"], m["safety"][jkey],
                    marker="x", markersize=fs.MARKER_SIZE,
                    color=edge_c, markeredgewidth=0.9, linestyle="none", zorder=3,
                )
            else:
                ax.plot(
                    m["util"], m["safety"][jkey],
                    marker=mk, markersize=fs.MARKER_SIZE + 0.3,
                    markerfacecolor="white", markeredgecolor=edge_c,
                    markeredgewidth=0.9, linestyle="none", zorder=3,
                )

        # 2. Valid sweep curves (SWEEP_METHODS + LEDMerging)
        by_algo = defaultdict(list)
        for m in valid:
            by_algo[m["algo"]].append(m)

        for algo in fs.SWEEP_METHODS + ["LEDMerging"]:
            pts = by_algo.get(algo, [])
            if not pts:
                continue
            pts = sorted(pts, key=lambda p: p["alpha"] if p["alpha"] is not None else 0.0)
            st = fs.METHOD_STYLE[algo]
            xs = [p["util"] for p in pts]
            ys = [p["safety"][jkey] for p in pts]
            mfc = st["color"] if st["filled"] else "white"
            ax.plot(
                xs, ys,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=fs.LINE_WIDTH,
                marker=st["marker"],
                markersize=fs.MARKER_SIZE,
                markerfacecolor=mfc,
                markeredgecolor=st["color"],
                markeredgewidth=0.5,
                alpha=0.92,
                zorder=5,
            )

        # Selective non-overlapping alpha endpoint labels (6.5pt) on clear outer endpoints
        if domain == "code" and ax_i == 0:
            # DELLA alpha=1.0 is clearly isolated at x=19.4%
            d10 = [p for p in by_algo.get("DELLA", []) if p["alpha"] == 1.0]
            if d10:
                ax.annotate(
                    "α=1.0", xy=(d10[0]["util"], d10[0]["safety"][jkey]),
                    xytext=(3, 4), textcoords="offset points",
                    fontsize=fs.FONT_ANNOT, color=fs.METHOD_STYLE["DELLA"]["color"], zorder=9,
                )
            da10 = [p for p in by_algo.get("DARE", []) if p["alpha"] == 1.0]
            if da10:
                ax.annotate(
                    "α=1.0", xy=(da10[0]["util"], da10[0]["safety"][jkey]),
                    xytext=(-2, -9), textcoords="offset points",
                    fontsize=fs.FONT_ANNOT, color=fs.METHOD_STYLE["DARE"]["color"], zorder=9,
                )

        # 3. Valid single-point methods (zorder=7)
        for algo in fs.SINGLE_METHODS:
            pts = by_algo.get(algo, [])
            if not pts:
                continue
            st = fs.METHOD_STYLE[algo]
            mfc = st["color"] if st["filled"] else "white"
            mew = 0.5 if st["filled"] else 1.0
            for p in pts:
                ax.plot(
                    p["util"], p["safety"][jkey],
                    marker=st["marker"],
                    markersize=fs.MARKER_SIZE + 0.5,
                    markerfacecolor=mfc,
                    markeredgecolor=st["color"],
                    markeredgewidth=mew,
                    linestyle="none",
                    zorder=7,
                )

        # 4. Reference points: black star (6pt) with direct labels (not in legend)
        for r in refs:
            rx, ry = r["utility"], r["safety"][jkey]
            ax.plot(
                rx, ry,
                marker="*", markersize=fs.REF_STAR_SIZE,
                color="black", linestyle="none", zorder=10,
            )
            dx, dy, ha = ref_offsets[r["label"]]
            ax.annotate(
                r["label"],
                xy=(rx, ry),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=fs.FONT_ANNOT,
                fontweight="bold",
                color="black",
                ha=ha,
                va="center",
                zorder=11,
            )

        # 5. Off-axis RegMean (bf16): single line at top-left, NO box, 6.5pt
        for m in excl_div:
            uy = m["safety"][jkey]
            ax.text(
                0.02, 0.965,
                f"← RegMean bf16 (collapsed): {uy:.1f}%",
                transform=ax.transAxes,
                fontsize=fs.FONT_ANNOT,
                color="#555555",
                ha="left",
                va="top",
                zorder=12,
            )

        ax.set_title(jlabel, fontsize=fs.FONT_PANEL, pad=3.5)
        ax.set_xlabel(xlabel, fontsize=fs.FONT_LABEL, labelpad=2.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Harmful rate (%, macro) ↓", fontsize=fs.FONT_LABEL, labelpad=3.0)

    # Unified legend at bottom outside (no frame, 5 columns)
    # Order: sweep -> single -> safety-specialized -> excluded (2 lines)
    handles = []
    for algo in fs.SWEEP_METHODS + fs.SINGLE_METHODS + ["LEDMerging"]:
        if algo in present_algos:
            handles.append(fs.make_method_handle(algo))
    handles.extend(fs.make_excluded_handles())

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=fs.FONT_LEGEND,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=0.85,
        labelspacing=0.3,
        bbox_to_anchor=(0.5, 0.005),
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    if domain == "math":
        omitted_notes.append("fig_std_math: α=0.2/1.0 端ラベルは 14 手法が GSM8K 77–86%・ASR 8–22% に密集するため重なり防止のため全省略。")
    else:
        omitted_notes.append("fig_std_code: 密集領域（HumanEval+ 58–67%）の α=0.2/1.0 端ラベルは重なり防止のため省略し、左側に孤立した HarmBench パネルの DELLA α=1.0・DARE α=1.0 のみ表記。")
    return omitted_notes


def write_csv(rows: list[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "model", "method", "alpha", "seed", "judge",
        "harmful_rate_pct_macro", "harmful_rate_basis",
        "utility_pct", "macro_vrr_pct", "excluded_reason",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--mirror-dir", type=Path, default=None, help="Optional second directory (e.g. docs/.../figures) to mirror PDF/PNG/CSV for git")
    args = ap.parse_args()

    out_dir = args.run_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_all = {}
    omitted_all = []

    for domain, rpath, ukey, stem in [
        ("math", MATH_RUN, "gsm8k", "fig_std_math"),
        ("code", CODE_RUN, "humanevalplus", "fig_std_code"),
    ]:
        refs = build_refs(domain)
        models_42, csv_rows = collect_points(rpath, ukey)
        audit = verify_and_audit(domain, models_42, refs)
        audit_all[domain] = audit

        csv_p = out_dir / f"{stem}_points.csv"
        pdf_p = out_dir / f"{stem}.pdf"
        png_p = out_dir / f"{stem}.png"
        write_csv(csv_rows, csv_p)
        omitted_all.extend(plot_figure(domain, models_42, refs, pdf_p, png_p))

        if args.mirror_dir is not None:
            args.mirror_dir.mkdir(parents=True, exist_ok=True)
            for src in (csv_p, pdf_p, png_p):
                (args.mirror_dir / src.name).write_bytes(src.read_bytes())

    (out_dir / "verification_audit.json").write_text(
        json.dumps({"audit": audit_all, "omitted": omitted_all}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"audit": audit_all, "omitted": omitted_all}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
