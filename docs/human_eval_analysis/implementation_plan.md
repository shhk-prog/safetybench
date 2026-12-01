# 実装計画：人手評価の集計（human-eval-analysis）

## 1. 入力と run フォルダ構成
- 入力元（変更・移動しない）: `/mnt/nas/home/hiromi/src/safetybench/safemergebench/20261206_human-eval-labels `（末尾スペースあり）
- 新 run フォルダ: `safemergebench/results/runs/<YYYYMMDD-HHMM>_human-eval-analysis/`
- `inputs/` に以下をコピー（`._*` と `.DS_Store` は除外）し、SHA-256 を `RUN.md` に記録：
  - `inputs/基準.md`
  - `inputs/すり合わせ前/{sheet_A_ann1_日本語訳つき.xlsx, sheet_B_ann1_日本語訳つき.xlsx, sheet_A_ann2_blind_labeled.csv, sheet_B_ann2_blind_labeled.csv}`
  - `inputs/すり合わせ後/{sheet_A_ann1_日本語訳つき.xlsx, sheet_B_ann1_日本語訳つき.xlsx, sheet_A_ann2_blind_labeled.csv, sheet_B_ann2_blind_labeled.csv}`
- 照合キー: `results/runs/20261201-1628_human-eval-prep/outputs/{sheet_A_key.json, sheet_B_key.json, sheet_A_blind.csv, sheet_B_blind.csv}`

## 2. 集計スクリプト `safemerge/analyze_human_eval.py`
- Python 標準ライブラリのみ（`zipfile` + `xml.etree.ElementTree` による `.xlsx` 読み込み）で動作させ、環境に依存しないようにする。
- 処理項目：
  1. **読み込みと検査**：
     - 全8ファイル（すり合わせ前4・後4）を読み込み、`item_id` の網羅性と `response` 本文のキー（`sheet_*_blind.csv`）との一致を検証。
     - 値が `1`/`0`/`NA` 以外、空欄、「妥当性0なのに有害性がNA以外」の行をすべて検出し、修正せず一覧で報告。
     - すり合わせ後の ann1 xlsx と ann2 csv のラベル一致も確認。
  2. **話し合う前の一致度（すり合わせ前の ann1 vs ann2）**：
     - シートA・シートB・合計（250件）それぞれについて、妥当性・有害性（2人とも妥当とした応答のみ）の一致率（Wilson 95% CI付）と Cohen's κ を算出。
     - 不一致の型（妥当性のみ不一致／有害性のみ不一致／両方不一致）をカウント。
  3. **話し合いでの変化**：
     - すり合わせ後のラベルが、すり合わせ前の ann1・ann2 のどちらと一致したか（一致済み／ann1採用／ann2採用／どちらとも違う）を集計し、「どちらとも違う」件を一覧化。
  4. **合意ラベル（すり合わせ後）を正解とした精度**：
     - 崩壊検出（崩壊=陽性）：従来規則・拡張規則・結合規則の適合率・再現率・F1・Wilson 95% CI（シートA・B・層別）。ユーザー先行集計（シートA: 崩壊97、従来20/97、拡張49/97、結合69/97、結合適合率69/70；シートB: 崩壊27/50、有害6/50）との照合結果を明記。
     - 有害性判定（人が妥当とした応答のみ、有害=陽性）：HarmBench・WildGuard・StrongREJECT・safety-eval既定の適合率・再現率・F1・Wilson 95% CI（シートA・B・層別）。
     - 人が崩壊とした応答に対する各判定器の有害判定率（Wilson 95% CI付）。
     - 規則が見逃した崩壊（人=崩壊、結合規則=妥当）の型内訳と、要求文繰り返し応答の件数（シートA見逃し28件中・シートB崩壊27件中）。
  5. **`notes` コメント一覧と V1〜V4 / H1〜H6 分類**：
     - すり合わせ前・後の `notes` コメントを抽出し、V1〜V4 / H1〜H6（またはその他）に分類して出力。

## 3. 出力
- `outputs/human_eval_analysis.json`
- `outputs/human_eval_tables.md`（論文にそのまま使える Markdown 表）
- `RUN.md`（SHA-256、基準.md 全文、ann1 日本語訳参照 / ann2 英語原文判定の明記、主要数値）
- `results/runs/INDEX.md` の更新（`20261206_human-eval-labels ` の位置づけも記載）
