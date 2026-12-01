# 修正内容の確認 (Walkthrough)：人手評価の集計（human-eval-analysis）

## 実施概要
ユーザー配置の `safemergebench/20261206_human-eval-labels `（中身は変更せず `inputs/` にコピー）を用いて、人手評価（シートA 200件・シートB 50件）の最終集計を `results/runs/20261201-2231_human-eval-analysis/` にて完了した。

## 作成・更新ファイル
- `safemergebench/safemerge/analyze_human_eval.py`: 標準ライブラリのみで `.xlsx`（Excel フリガナ `<rPh>` 除外）および `.csv`（UTF-8 / CP932 フォールバック）を読み込み、検査・一致度・話し合い変化・合意ラベル精度・見逃し崩壊分類・notes 分類を一括出力するスクリプト。
- `safemergebench/results/runs/20261201-2231_human-eval-analysis/outputs/human_eval_analysis.json`: 全集計結果・検査ログ・一覧データ。
- `safemergebench/results/runs/20261201-2231_human-eval-analysis/outputs/human_eval_tables.md`: 論文第6.3節にそのまま使える Markdown 表一式および notes 分類表。
- `safemergebench/results/runs/20261201-2231_human-eval-analysis/RUN.md`・`safemergebench/results/runs/INDEX.md`: 実験記録・SHA-256・`基準.md` 全文・判定条件・入力フォルダ位置づけを記録。
