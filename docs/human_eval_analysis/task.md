# タスクリスト：人手評価の集計（human-eval-analysis）

- [x] `20261206_human-eval-labels ` フォルダと `基準.md` の確認
- [x] `new_run.py` で `human-eval-analysis` run フォルダ（`20261201-2231_human-eval-analysis`）を作成し、入力ファイルを `inputs/` にコピー＆SHA-256 記録
- [x] 集計スクリプト `safemerge/analyze_human_eval.py` の作成（xlsx/csv 両対応、Excel フリガナ除外・エンコーディングフォールバック対応）
- [x] 集計実行と整合性検査・ユーザー先行集計との照合
- [x] `outputs/human_eval_analysis.json`・`outputs/human_eval_tables.md` の生成確認
- [x] `RUN.md`、`results/runs/INDEX.md`、`docs/human_eval_analysis/walkthrough.md` の更新
