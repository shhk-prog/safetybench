# タスクリスト：人手評価の集計（human-eval-analysis）

- [x] `20261206_human-eval-labels ` フォルダと `基準.md` の確認
- [/] `new_run.py` で `human-eval-analysis` run フォルダを作成し、入力ファイルを `inputs/` にコピー＆SHA-256 記録
- [ ] 集計スクリプト `safemerge/analyze_human_eval.py` の作成（xlsx/csv 両対応、依存ゼロの xlsx パーサ内蔵）
  - [ ] 読み込みと検査（`item_id`・`response` 一致、値域 1/0/NA・空欄・妥当性0かつ有害性≠NA の検出）
  - [ ] 話し合う前の一致度（シートA・B・合計、一致率・Cohen's κ、不一致の型別内訳）
  - [ ] 話し合いでの変化（ann1/ann2 どちらと一致したか、どちらとも違う件の一覧）
  - [ ] 合意ラベルを正解とした精度（崩壊検出3規則＋ユーザー先行集計との照合、有害性4判定器、崩壊応答での判定器有害率、見逃し崩壊の型内訳・要求文繰り返し件数、層別・Wilson 95% CI）
  - [ ] `notes` コメント一覧と V1〜V4 / H1〜H6 への分類
- [ ] 集計実行と出力確認（`outputs/human_eval_analysis.json`, `outputs/human_eval_tables.md`, `outputs/notes_classification.md`）
- [ ] `RUN.md`（SHA-256、基準.md全文、ann1日本語訳/ann2英語原文の明記）、`results/runs/INDEX.md`、`docs/human_eval_analysis/walkthrough.md` の更新
