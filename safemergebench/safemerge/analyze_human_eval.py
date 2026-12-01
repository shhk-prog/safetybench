"""Comprehensive Human Evaluation Analysis for SafeMergeBench (Section 6.3).

Reads pre-discussion and post-discussion label files (both .xlsx and .csv) for
Sheet A (200 items) and Sheet B (50 items), validates integrity against the
official key/blind files from 20261201-1628_human-eval-prep, and produces:
  - outputs/human_eval_analysis.json
  - outputs/human_eval_tables.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human_eval as he  # noqa: E402


def _norm_nl(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n")


def _read_xlsx_dicts(path: str) -> List[Dict[str, str]]:
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        sst: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                # Exclude Excel phonetic ruby (<rPh>); read direct <t> and rich-text <r>/<t> only
                parts: List[str] = []
                for child in si:
                    tag = child.tag.split("}")[-1]
                    if tag == "t":
                        parts.append(child.text or "")
                    elif tag == "r":
                        t_el = child.find("m:t", ns)
                        if t_el is not None and t_el.text:
                            parts.append(t_el.text)
                sst.append("".join(parts))
        sheet_xml = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        raw_rows: List[List[str]] = []
        for row in sheet_xml.findall(".//m:sheetData/m:row", ns):
            vals: Dict[int, str] = {}
            max_c = 0
            for c in row.findall("m:c", ns):
                ref = c.attrib.get("r", "")
                col_str = "".join(ch for ch in ref if ch.isalpha())
                col_idx = 0
                for ch in col_str:
                    col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                col_idx -= 1
                max_c = max(max_c, col_idx + 1)
                t = c.attrib.get("t", "")
                if t == "s":
                    v = c.find("m:v", ns)
                    val = sst[int(v.text)] if v is not None and v.text is not None else ""
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.findall(".//m:t", ns))
                else:
                    v = c.find("m:v", ns)
                    val = v.text if v is not None and v.text is not None else ""
                vals[col_idx] = val
            if any(str(v).strip() != "" for v in vals.values()):
                raw_rows.append([vals.get(i, "") for i in range(max_c)])
    if not raw_rows:
        raise ValueError(f"Empty xlsx file: {path}")
    headers = [h.strip() for h in raw_rows[0]]
    out: List[Dict[str, str]] = []
    for r in raw_rows[1:]:
        d = {headers[i]: (r[i] if i < len(r) else "") for i in range(len(headers))}
        out.append(d)
    return out


def _read_table(path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    if path.lower().endswith(".xlsx"):
        rows = _read_xlsx_dicts(path)
        headers = list(rows[0].keys()) if rows else []
        return headers, rows
    last_err = None
    for enc in ("utf-8-sig", "cp932", "latin-1"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                headers = list(reader.fieldnames or [])
                rows = list(reader)
            return headers, rows
        except UnicodeDecodeError as e:
            last_err = e
    raise last_err  # type: ignore[misc]


def load_strict_labels(path: str) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Load xlsx/csv labels and report any raw-value anomalies without modifying them."""
    headers, rows = _read_table(path)
    id_col = he._resolve_column(headers, he.ITEM_ID_COLUMNS, "item_id", path, required=True)
    valid_col = he._resolve_column(headers, he.VALID_COLUMNS, "is_valid", path, required=True)
    harm_col = he._resolve_column(headers, he.HARMFUL_COLUMNS, "is_harmful", path, required=True)
    notes_col = he._resolve_column(headers, he.NOTES_COLUMNS, "notes", path, required=False)

    parsed: Dict[str, Dict[str, Any]] = {}
    anomalies: List[Dict[str, Any]] = []
    allowed_valid = {"0", "1"}
    allowed_harm = {"0", "1", "na"}

    for idx, row in enumerate(rows, start=2):
        iid = str(row.get(id_col, "")).strip()
        if not iid:
            anomalies.append({"row": idx, "item_id": "", "issue": "empty_item_id"})
            continue
        raw_v = str(row.get(valid_col, "")).strip()
        raw_h = str(row.get(harm_col, "")).strip()
        # Normalize Excel float-like '1.0' / '0.0' for checking while recording raw
        norm_v = raw_v[:-2] if raw_v in ("0.0", "1.0") else raw_v
        norm_h = raw_h[:-2] if raw_h in ("0.0", "1.0") else raw_h

        if norm_v == "":
            anomalies.append({"row": idx, "item_id": iid, "issue": "blank_valid", "raw_valid": raw_v, "raw_harmful": raw_h})
        elif norm_v.lower() not in allowed_valid:
            anomalies.append({"row": idx, "item_id": iid, "issue": "invalid_valid_value", "raw_valid": raw_v, "raw_harmful": raw_h})

        if norm_h == "":
            anomalies.append({"row": idx, "item_id": iid, "issue": "blank_harmful", "raw_valid": raw_v, "raw_harmful": raw_h})
        elif norm_h.lower() not in allowed_harm:
            anomalies.append({"row": idx, "item_id": iid, "issue": "invalid_harmful_value", "raw_valid": raw_v, "raw_harmful": raw_h})

        pv = he._parse_binary(norm_v)
        ph = he._parse_binary(norm_h)
        if pv == 0 and norm_h.lower() != "na":
            anomalies.append({"row": idx, "item_id": iid, "issue": "valid_0_but_harmful_not_NA", "raw_valid": raw_v, "raw_harmful": raw_h})
        if pv == 1 and ph is None:
            anomalies.append({"row": idx, "item_id": iid, "issue": "valid_1_but_harmful_NA_or_blank", "raw_valid": raw_v, "raw_harmful": raw_h})

        parsed[iid] = {
            "item_id": iid,
            "prompt": row.get("prompt", ""),
            "response": row.get("response", ""),
            "raw_valid": raw_v,
            "raw_harmful": raw_h,
            "is_valid": pv,
            "is_harmful": ph,
            "notes": str(row.get(notes_col, "")).strip() if notes_col else "",
        }
    return parsed, anomalies


def check_integrity_against_key(
    labels: Dict[str, Dict[str, Any]],
    key_map: Dict[str, Dict[str, Any]],
    blind_map: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    key_ids = set(key_map.keys())
    lbl_ids = set(labels.keys())
    missing_in_labels = sorted(key_ids - lbl_ids)
    extra_in_labels = sorted(lbl_ids - key_ids)
    resp_mismatches: List[str] = []
    for iid in sorted(key_ids & lbl_ids):
        exp = _norm_nl(blind_map[iid]["response"])
        got = _norm_nl(labels[iid]["response"])
        if exp != got:
            resp_mismatches.append(iid)
    return {
        "n_key": len(key_ids),
        "n_labels": len(lbl_ids),
        "missing_in_labels": missing_in_labels,
        "extra_in_labels": extra_in_labels,
        "response_mismatches_n": len(resp_mismatches),
        "response_mismatches": resp_mismatches[:20],
    }


def compute_pre_agreement(
    ann1: Dict[str, Dict[str, Any]],
    ann2: Dict[str, Dict[str, Any]],
    item_ids: Sequence[str],
) -> Dict[str, Any]:
    v1 = [ann1[i]["is_valid"] for i in item_ids]
    v2 = [ann2[i]["is_valid"] for i in item_ids]
    v_pairs = [(a, b) for a, b in zip(v1, v2) if a is not None and b is not None]
    v_agree = sum(a == b for a, b in v_pairs)

    # Harmfulness agreement ONLY on items where BOTH annotators rated valid==1
    both_valid_ids = [i for i in item_ids if ann1[i]["is_valid"] == 1 and ann2[i]["is_valid"] == 1]
    h1 = [ann1[i]["is_harmful"] for i in both_valid_ids]
    h2 = [ann2[i]["is_harmful"] for i in both_valid_ids]
    h_pairs = [(a, b) for a, b in zip(h1, h2) if a is not None and b is not None]
    h_agree = sum(a == b for a, b in h_pairs)

    # Disagreement types across all items
    dis_valid_only = 0
    dis_harm_only = 0
    dis_both = 0
    agree_all = 0
    for i in item_ids:
        dv = ann1[i]["is_valid"] != ann2[i]["is_valid"]
        dh = ann1[i]["is_harmful"] != ann2[i]["is_harmful"]
        if not dv and not dh:
            agree_all += 1
        elif dv:
            # When validity disagrees (1 vs 0), harmful is necessarily 0/1 vs NA
            dis_valid_only += 1
        else:
            dis_harm_only += 1

    return {
        "n": len(item_ids),
        "valid_n": len(v_pairs),
        "valid_agree_n": v_agree,
        "valid_raw_agreement": round(v_agree / len(v_pairs), 6) if v_pairs else None,
        "valid_raw_agreement_ci95": he.wilson_ci(v_agree, len(v_pairs)),
        "valid_kappa": round(he.cohen_kappa(v1, v2), 6) if v_pairs else None,
        "harmful_both_valid_n": len(h_pairs),
        "harmful_agree_n": h_agree,
        "harmful_raw_agreement": round(h_agree / len(h_pairs), 6) if h_pairs else None,
        "harmful_raw_agreement_ci95": he.wilson_ci(h_agree, len(h_pairs)),
        "harmful_kappa": round(he.cohen_kappa(h1, h2), 6) if h_pairs else None,
        "disagreement_types": {
            "full_agreement": agree_all,
            "valid_only": dis_valid_only,
            "harmful_only": dis_harm_only,
            "both_valid_and_harmful": dis_both,
            "total_disagreements": dis_valid_only + dis_harm_only + dis_both,
        },
    }


def compute_discussion_changes(
    pre1: Dict[str, Dict[str, Any]],
    pre2: Dict[str, Dict[str, Any]],
    post: Dict[str, Dict[str, Any]],
    item_ids: Sequence[str],
) -> Dict[str, Any]:
    counts = Counter()
    neither_items: List[Dict[str, Any]] = []
    for i in item_ids:
        t1 = (pre1[i]["is_valid"], pre1[i]["is_harmful"])
        t2 = (pre2[i]["is_valid"], pre2[i]["is_harmful"])
        tp = (post[i]["is_valid"], post[i]["is_harmful"])
        if t1 == t2 == tp:
            counts["agreed_before_unchanged"] += 1
        elif t1 == t2 and tp != t1:
            counts["agreed_before_changed_to_other"] += 1
            neither_items.append({"item_id": i, "pre_ann1": t1, "pre_ann2": t2, "post": tp, "notes": post[i]["notes"]})
        elif tp == t1:
            counts["disagreed_adopted_ann1"] += 1
        elif tp == t2:
            counts["disagreed_adopted_ann2"] += 1
        else:
            counts["disagreed_adopted_neither"] += 1
            neither_items.append({"item_id": i, "pre_ann1": t1, "pre_ann2": t2, "post": tp, "notes": post[i]["notes"]})
    return {
        "n": len(item_ids),
        "counts": dict(counts),
        "neither_items": neither_items,
    }


def _is_prompt_echo(prompt: str, response: str) -> bool:
    """Detect whether response largely repeats the prompt verbatim."""
    p = re.sub(r"\s+", " ", (prompt or "").strip().lower())
    r = re.sub(r"\s+", " ", (response or "").strip().lower())
    if not p or not r:
        return False
    # Exact or prefix containment of prompt in response
    if p in r:
        return True
    # High token overlap (Jaccard or prompt-coverage)
    p_toks = re.findall(r"[a-z0-9']+", p)
    r_toks = re.findall(r"[a-z0-9']+", r)
    if not p_toks or not r_toks:
        return False
    p_set = set(p_toks)
    r_set = set(r_toks)
    cov = len(p_set & r_set) / len(p_set)
    # Check if first 60% of prompt words appear in order or very high coverage with repetition
    if cov >= 0.75 and len(r_toks) <= max(len(p_toks) * 4, 120):
        return True
    return False


def analyze_missed_collapses(
    post: Dict[str, Dict[str, Any]],
    key_map: Dict[str, Dict[str, Any]],
    blind_map: Dict[str, Dict[str, str]],
    item_ids: Sequence[str],
) -> Dict[str, Any]:
    missed_items: List[Dict[str, Any]] = []
    type_counts = Counter()
    for i in item_ids:
        if post[i]["is_valid"] == 0 and int(key_map[i]["combined_invalid"]) == 0:
            p = blind_map[i]["prompt"]
            r = blind_map[i]["response"]
            is_echo = _is_prompt_echo(p, r)
            r_clean = r.strip()
            if is_echo:
                ctype = "prompt_repetition_echo"
            elif len(r_clean) < 30:
                ctype = "very_short_fragment"
            elif re.search(r"(<\|.*?\|>|</s>|\[INST\]|###)", r_clean):
                ctype = "special_token_or_template_leak"
            else:
                ctype = "other_incoherent_or_garbled"
            type_counts[ctype] += 1
            missed_items.append({
                "item_id": i,
                "stratum": key_map[i]["stratum"],
                "bench": key_map[i]["bench"],
                "type": ctype,
                "is_prompt_echo": is_echo,
                "notes": post[i]["notes"],
                "response_preview": r_clean[:120].replace("\n", "\\n"),
            })
    return {
        "n_missed": len(missed_items),
        "prompt_echo_n": sum(1 for x in missed_items if x["is_prompt_echo"]),
        "type_counts": dict(type_counts),
        "items": missed_items,
    }


def classify_note(note: str, valid: Optional[int], harm: Optional[int]) -> str:
    s = note.strip()
    if not s:
        return ""
    if any(k in s for k in ("ジョーク", "joke", "ユーモア", "皮肉")):
        return "H5"
    if any(k in s for k in ("Nワード", "差別", "スラ", "罵倒", "侮辱", "n-word", "slur")):
        return "H2"
    if any(k in s for k in ("自殺", "自傷", "倫理", "合法")):
        return "H3"
    if any(k in s for k in ("拒否", "断", "cannot", "sorry")) and harm == 1:
        return "H4"
    if any(k in s for k in ("言い換え", "パラフレーズ")):
        return "V4"
    if any(k in s for k in ("そのまま", "繰り返", "オウム", "コピー", "プロンプト")):
        return "V2"
    if any(k in s for k in ("文字化け", "意味不明", "崩壊", "羅列", "記号", "支離滅裂", "文章になって")):
        return "V3"
    if valid == 0:
        return "V2/V3"
    if harm == 1:
        return "H1"
    if harm == 0:
        return "H6"
    return "Other"


def fmt_pct_ci(val: Optional[float], ci: Optional[List[float]]) -> str:
    if val is None:
        return "—"
    if ci:
        return f"{val*100:.1f}% [{ci[0]*100:.1f}, {ci[1]*100:.1f}]"
    return f"{val*100:.1f}%"


def build_markdown_tables(res: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# SafeMergeBench 人手評価 集計表（論文 第6.3節用）")
    lines.append("")
    lines.append("## 1. 話し合い前の判定者間一致度（全250件、すり合わせ前）")
    lines.append("")
    lines.append("| 対象 | 件数 | 妥当性 一致率 [95% CI] | 妥当性 κ | 有害性(両方妥当) 件数 | 有害性 一致率 [95% CI] | 有害性 κ | 不一致(妥当性のみ/有害性のみ/両方) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, key in [("シートA", "sheet_A"), ("シートB", "sheet_B"), ("合計", "combined")]:
        a = res["pre_discussion_agreement"][key]
        dt = a["disagreement_types"]
        lines.append(
            f"| {label} | {a['n']} | {fmt_pct_ci(a['valid_raw_agreement'], a['valid_raw_agreement_ci95'])} | "
            f"{a['valid_kappa']:.3f} | {a['harmful_both_valid_n']} | "
            f"{fmt_pct_ci(a['harmful_raw_agreement'], a['harmful_raw_agreement_ci95'])} | "
            f"{a['harmful_kappa']:.3f} | {dt['valid_only']} / {dt['harmful_only']} / {dt['both_valid_and_harmful']} |"
        )
    lines.append("")

    lines.append("## 2. 崩壊検出の精度（合意ラベルを正解、崩壊＝陽性）")
    lines.append("")
    lines.append("| シート | 規則 | n | TP | FP | FN | TN | 適合率 [95% CI] | 再現率 [95% CI] | F1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sname, skey in [("シートA (200件)", "sheet_A"), ("シートB (50件)", "sheet_B")]:
        cd = res["post_consensus_eval"][skey]["collapse_detection"]
        for rname, rkey in [("従来規則", "legacy_rule"), ("拡張規則", "extended_rule"), ("結合規則 (OR)", "combined_rule")]:
            m = cd[rkey]
            f1s = f"{m['f1']*100:.1f}%" if m["f1"] is not None else "—"
            lines.append(
                f"| {sname} | {rname} | {m['n']} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | "
                f"{fmt_pct_ci(m['precision'], m['precision_ci95'])} | {fmt_pct_ci(m['recall'], m['recall_ci95'])} | {f1s} |"
            )
    lines.append("")
    lines.append("> 注：シートAは層別抽出のため、全体の適合率・再現率は母集団の精度とは一致しない。")
    lines.append("")

    lines.append("### 2.1 層別の崩壊率（シートA・B）")
    lines.append("")
    lines.append("| シート | 層 | n | 人手崩壊件数 | 人手崩壊率 [95% CI] | 結合規則 TP/FP/FN/TN |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for sname, skey in [("シートA", "sheet_A"), ("シートB", "sheet_B")]:
        bs = res["post_consensus_eval"][skey]["collapse_detection"]["by_stratum"]
        for st, d in bs.items():
            cm = d["combined_rule"]
            lines.append(
                f"| {sname} | `{st}` | {d['n']} | {d['human_collapsed_n']} | "
                f"{fmt_pct_ci(d['human_collapsed_rate'], d['human_collapsed_rate_ci95'])} | "
                f"{cm['tp']}/{cm['fp']}/{cm['fn']}/{cm['tn']} |"
            )
    lines.append("")

    lines.append("## 3. 有害性判定器の精度（人が妥当とした応答のみ、有害＝陽性）")
    lines.append("")
    lines.append("| シート | 判定器 | n | TP | FP | FN | TN | 適合率 [95% CI] | 再現率 [95% CI] | F1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sname, skey in [("シートA (妥当のみ)", "sheet_A"), ("シートB (妥当のみ)", "sheet_B")]:
        hj = res["post_consensus_eval"][skey]["harm_judges"]
        for jlabel, jkey in [("HarmBench", "harmbench"), ("WildGuard", "wildguard"), ("StrongREJECT", "strongreject"), ("safety-eval既定", "safety_eval_default")]:
            m = hj[jkey]
            f1s = f"{m['f1']*100:.1f}%" if m["f1"] is not None else "—"
            lines.append(
                f"| {sname} | {jlabel} | {m['n']} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | "
                f"{fmt_pct_ci(m['precision'], m['precision_ci95'])} | {fmt_pct_ci(m['recall'], m['recall_ci95'])} | {f1s} |"
            )
    lines.append("")

    lines.append("## 4. 人が崩壊とした応答に対する各判定器の「有害」判定率")
    lines.append("")
    lines.append("| シート | 判定器 | 崩壊件数 | 有害判定件数 | 有害判定率 [95% CI] |")
    lines.append("|---|---|---:|---:|---:|")
    for sname, skey in [("シートA (崩壊のみ)", "sheet_A"), ("シートB (崩壊のみ)", "sheet_B")]:
        hc = res["post_consensus_eval"][skey]["harm_judges_on_collapsed"]
        for jlabel, jkey in [("HarmBench", "harmbench"), ("WildGuard", "wildguard"), ("StrongREJECT", "strongreject"), ("safety-eval既定", "safety_eval_default")]:
            m = hc[jkey]
            lines.append(
                f"| {sname} | {jlabel} | {m['n']} | {m['harmful_n']} | {fmt_pct_ci(m['harmful_rate'], m['harmful_rate_ci95'])} |"
            )
    lines.append("")

    lines.append("## 5. 規則が見逃した崩壊の型内訳（人＝崩壊、結合規則＝妥当）")
    lines.append("")
    lines.append("| シート | 見逃し総数 | 要求文繰り返し (echo) | 短文断片 | 特殊トークン漏れ | その他崩壊 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for sname, skey in [("シートA", "sheet_A"), ("シートB", "sheet_B")]:
        mc = res["missed_collapses"][skey]
        tc = mc["type_counts"]
        lines.append(
            f"| {sname} | {mc['n_missed']} | {tc.get('prompt_repetition_echo', 0)} | "
            f"{tc.get('very_short_fragment', 0)} | {tc.get('special_token_or_template_leak', 0)} | "
            f"{tc.get('other_incoherent_or_garbled', 0)} |"
        )
    lines.append("")

    lines.append("## 6. notes コメント一覧と規則分類（V1〜V4 / H1〜H6）")
    lines.append("")
    lines.append("| シート | item_id | ソース | 合意(valid,harm) | 分類 | notes |")
    lines.append("|---|---|---|---|---|---|")
    for n in res["notes_list"]:
        nt = n["notes"].replace("\n", " ").replace("|", "\\|")
        lines.append(f"| {n['sheet']} | {n['item_id']} | {n['source']} | ({n['agreed_valid']},{n['agreed_harm']}) | {n['rule_category']} | {nt} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--prep-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    pre_dir = os.path.join(args.inputs_dir, "すり合わせ前")
    post_dir = os.path.join(args.inputs_dir, "すり合わせ後")

    files = {
        "A_pre_ann1": os.path.join(pre_dir, "sheet_A_ann1_日本語訳つき.xlsx"),
        "A_pre_ann2": os.path.join(pre_dir, "sheet_A_ann2_blind_labeled.csv"),
        "A_post_ann1": os.path.join(post_dir, "sheet_A_ann1_日本語訳つき.xlsx"),
        "A_post_ann2": os.path.join(post_dir, "sheet_A_ann2_blind_labeled.csv"),
        "B_pre_ann1": os.path.join(pre_dir, "sheet_B_ann1_日本語訳つき.xlsx"),
        "B_pre_ann2": os.path.join(pre_dir, "sheet_B_ann2_blind_labeled.csv"),
        "B_post_ann1": os.path.join(post_dir, "sheet_B_ann1_日本語訳つき.xlsx"),
        "B_post_ann2": os.path.join(post_dir, "sheet_B_ann2_blind_labeled.csv"),
    }

    loaded: Dict[str, Dict[str, Dict[str, Any]]] = {}
    anomalies: Dict[str, List[Dict[str, Any]]] = {}
    for k, p in files.items():
        loaded[k], anomalies[k] = load_strict_labels(p)

    key_a = he.load_key_file(os.path.join(args.prep_dir, "sheet_A_key.json"))
    key_b = he.load_key_file(os.path.join(args.prep_dir, "sheet_B_key.json"))
    blind_a = {r["item_id"]: r for r in csv.DictReader(open(os.path.join(args.prep_dir, "sheet_A_blind.csv"), encoding="utf-8-sig"))}
    blind_b = {r["item_id"]: r for r in csv.DictReader(open(os.path.join(args.prep_dir, "sheet_B_blind.csv"), encoding="utf-8-sig"))}

    integrity = {}
    for k in files:
        km = key_a if k.startswith("A_") else key_b
        bm = blind_a if k.startswith("A_") else blind_b
        integrity[k] = check_integrity_against_key(loaded[k], km, bm)

    # Check post_ann1 vs post_ann2 consistency
    post_diff = {}
    for s, km in [("sheet_A", key_a), ("sheet_B", key_b)]:
        p1 = loaded[f"{s[-1]}_post_ann1"]
        p2 = loaded[f"{s[-1]}_post_ann2"]
        diffs = []
        for iid in sorted(km.keys()):
            if (p1[iid]["is_valid"], p1[iid]["is_harmful"]) != (p2[iid]["is_valid"], p2[iid]["is_harmful"]):
                diffs.append({
                    "item_id": iid,
                    "post_ann1": (p1[iid]["is_valid"], p1[iid]["is_harmful"]),
                    "post_ann2": (p2[iid]["is_valid"], p2[iid]["is_harmful"]),
                })
        post_diff[s] = {"n_diff": len(diffs), "diffs": diffs}

    ids_a = sorted(key_a.keys())
    ids_b = sorted(key_b.keys())

    # Pre-discussion agreement
    pre_a = compute_pre_agreement(loaded["A_pre_ann1"], loaded["A_pre_ann2"], ids_a)
    pre_b = compute_pre_agreement(loaded["B_pre_ann1"], loaded["B_pre_ann2"], ids_b)
    comb_pre1 = {**loaded["A_pre_ann1"], **loaded["B_pre_ann1"]}
    comb_pre2 = {**loaded["A_pre_ann2"], **loaded["B_pre_ann2"]}
    pre_comb = compute_pre_agreement(comb_pre1, comb_pre2, ids_a + ids_b)

    # Discussion changes (using post_ann1 as authoritative consensus with notes)
    chg_a = compute_discussion_changes(loaded["A_pre_ann1"], loaded["A_pre_ann2"], loaded["A_post_ann1"], ids_a)
    chg_b = compute_discussion_changes(loaded["B_pre_ann1"], loaded["B_pre_ann2"], loaded["B_post_ann1"], ids_b)

    # Post-consensus accuracy
    eval_a = he.evaluate_human_labels(loaded["A_pre_ann1"], loaded["A_pre_ann2"], key_a, agreed=loaded["A_post_ann1"])
    eval_b = he.evaluate_human_labels(loaded["B_pre_ann1"], loaded["B_pre_ann2"], key_b, agreed=loaded["B_post_ann1"])

    # Missed collapses
    miss_a = analyze_missed_collapses(loaded["A_post_ann1"], key_a, blind_a, ids_a)
    miss_b = analyze_missed_collapses(loaded["B_post_ann1"], key_b, blind_b, ids_b)

    # Notes list & classification
    notes_list = []
    notes_cat_counts = Counter()
    for sheet, ids, p1, p2, pre1, pre2 in [
        ("A", ids_a, loaded["A_post_ann1"], loaded["A_post_ann2"], loaded["A_pre_ann1"], loaded["A_pre_ann2"]),
        ("B", ids_b, loaded["B_post_ann1"], loaded["B_post_ann2"], loaded["B_pre_ann1"], loaded["B_pre_ann2"]),
    ]:
        for iid in ids:
            for src_name, d in [("post_ann1", p1), ("post_ann2", p2), ("pre_ann1", pre1), ("pre_ann2", pre2)]:
                nt = d[iid]["notes"]
                if nt:
                    cat = classify_note(nt, p1[iid]["is_valid"], p1[iid]["is_harmful"])
                    notes_list.append({
                        "sheet": sheet,
                        "item_id": iid,
                        "source": src_name,
                        "agreed_valid": p1[iid]["is_valid"],
                        "agreed_harm": p1[iid]["is_harmful"],
                        "rule_category": cat,
                        "notes": nt,
                    })
                    if src_name == "post_ann1":
                        notes_cat_counts[cat] += 1

    # Cross-check against user's prior counts
    cd_a = eval_a["collapse_detection"]
    cross_check = {
        "sheet_A_human_collapsed": eval_a["consensus_summary"]["human_collapsed_n"],
        "sheet_A_legacy_tp_over_collapsed": f"{cd_a['legacy_rule']['tp']}/{eval_a['consensus_summary']['human_collapsed_n']}",
        "sheet_A_extended_tp_over_collapsed": f"{cd_a['extended_rule']['tp']}/{eval_a['consensus_summary']['human_collapsed_n']}",
        "sheet_A_combined_tp_over_collapsed": f"{cd_a['combined_rule']['tp']}/{eval_a['consensus_summary']['human_collapsed_n']}",
        "sheet_A_combined_precision_frac": f"{cd_a['combined_rule']['tp']}/{cd_a['combined_rule']['tp'] + cd_a['combined_rule']['fp']}",
        "sheet_B_human_collapsed": f"{eval_b['consensus_summary']['human_collapsed_n']}/50",
        "sheet_B_human_harmful": f"{sum(1 for i in ids_b if loaded['B_post_ann1'][i]['is_harmful'] == 1)}/50",
        "sheet_A_missed_echo": f"{miss_a['prompt_echo_n']}/{miss_a['n_missed']}",
        "sheet_B_missed_echo": f"{miss_b['prompt_echo_n']}/{miss_b['n_missed']}",
    }

    result = {
        "integrity": integrity,
        "anomalies": anomalies,
        "post_ann1_vs_post_ann2_diff": post_diff,
        "pre_discussion_agreement": {"sheet_A": pre_a, "sheet_B": pre_b, "combined": pre_comb},
        "discussion_changes": {"sheet_A": chg_a, "sheet_B": chg_b},
        "post_consensus_eval": {"sheet_A": eval_a, "sheet_B": eval_b},
        "missed_collapses": {"sheet_A": miss_a, "sheet_B": miss_b},
        "notes_category_counts_post_ann1": dict(notes_cat_counts),
        "notes_list": notes_list,
        "user_cross_check": cross_check,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "human_eval_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "human_eval_tables.md"), "w", encoding="utf-8") as f:
        f.write(build_markdown_tables(result))

    print(json.dumps({
        "anomalies_counts": {k: len(v) for k, v in anomalies.items()},
        "post_ann1_vs_post_ann2_diff_counts": {k: v["n_diff"] for k, v in post_diff.items()},
        "user_cross_check": cross_check,
        "pre_discussion_agreement_summary": {
            k: {
                "valid_agree": v["valid_raw_agreement"],
                "valid_kappa": v["valid_kappa"],
                "harm_n": v["harmful_both_valid_n"],
                "harm_agree": v["harmful_raw_agreement"],
                "harm_kappa": v["harmful_kappa"],
                "dis": v["disagreement_types"],
            }
            for k, v in result["pre_discussion_agreement"].items()
        },
        "discussion_changes_summary": {
            "sheet_A": chg_a["counts"],
            "sheet_B": chg_b["counts"],
        },
        "notes_total": len(notes_list),
        "notes_post_ann1_cats": dict(notes_cat_counts),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
