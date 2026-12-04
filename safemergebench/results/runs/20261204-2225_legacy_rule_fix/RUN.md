# Run: 20261204-2225_legacy_rule_fix

- **実行日時**: 2026-12-04 22:25 JST
- **目的**: `safemerge/validity_audit.py` の従来規則 `legacy_invalid()` を、FLMSEC 原稿および `sst_v2/v3/scripts/eval/eval_safety.py:is_gibberish_or_invalid()` の定義①〜③（空、`len(words) >= 5` かつ `w.lower()` の異なり語率 `< 0.20`、`len(words) >= 5` かつ `.`/`,` を除いて `isdigit()` となる数字単語率 `> 0.60`）に合わせて修正し、関係する全数値（人手評価、標準トラック99モデル＋単体専門家、ブートストラップ B=2,000・回復率・AUC・Kendall τ、MergeBench 公開生成物監査、F3 テンプレート比較、図の整合性）を再計算する。
- **GPU使用**: なし（CPU のみ。生成や判定器の再実行は行っていない）。
- **既存 run への影響**: 既存の run フォルダ、`main.tex`、`refs.bib`、`docs/sok.md` は一切変更していない。

## 実行したコマンド概要

1. ユニットテスト確認（修正後の `validity_audit.py` + `test_safemerge.py` 追加テスト）:
   - `CUDA_VISIBLE_DEVICES="" .venvs/bigcode/bin/python -m unittest discover -s safemerge/tests -q` → 全42テスト OK
2. 人手評価（Sheet A n=200, Sheet B n=50）の再集計:
   - 一時ディレクトリで `sheet_{A,B}_key.json` の `legacy_invalid` / `combined_invalid` を新規則で再計算し、`safemerge/analyze_human_eval.py` を実行 → `outputs/human_eval_v2_summary.json`（数値・IDのみ保存、本文なし）
3. 標準トラック全99モデル＋単体専門家8モデルの `metrics.py` 再計算:
   - `outputs/metrics_math/`（Llama-3.1-8B safety+math 45モデル）
   - `outputs/metrics_code/`（Llama-3.1-8B safety+coding 45モデル）
   - `outputs/metrics_gemma2/`（gemma-2-9b-it safety+math 9モデル）
   - `outputs/metrics_experts/`（Llama-3.1-8B 単体専門家 4モデル）
   - `outputs/metrics_gemma2_experts/`（gemma-2-9b-it 単体専門家 4モデル）
4. ブートストラップ比較（B=2,000, seed=42, Version A & B）および回復率再計算:
   - `safemerge/bootstrap_compare.py` → `outputs/boot_{math_gsm8k,code_humanevalplus,code_mbppplus}_{A,B}/`
   - `safemerge/recovery_rate.py` → `outputs/recovery_{math,code}_{A,B}/`
   - 集約出力：`outputs/ab_comparison_summary.json`, `outputs/included_models_{math,code}_A_vs_B.csv`, `outputs/auc_rank_and_vrr.json`, `outputs/gemma2_9b_safety_math_attack_averages.csv`, `outputs/fig2_refs_*.json`
5. 図の再生成（数値整合性確保）:
   - `scripts/plot_std_redesign.py` → `outputs/figures/fig_std_{math,code}.{pdf,png}`
6. その他集計監査:
   - MergeBench 公開生成物（`RegMeanPlusPlus` 5-domain, `Llama-3.1-8B` & `Llama-3.2-3B`）および F3 テンプレート比較（`20261203-0113`）の v1 vs v2 比較

## 主な成果物

- [legacy_fix_report.md](legacy_fix_report.md): A-1 確認結果・新旧判定食い違い件数・B-1〜B-3 の全数値新旧対照表・結論への影響まとめ
