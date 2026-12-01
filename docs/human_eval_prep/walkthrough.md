# 修正内容の確認 (Walkthrough)：人手評価の集計準備

## 実施概要
`docs/人手評価の手順書.md` 第5.3節の4要件に基づき、GPU不要で人手評価の集計準備を完了し、新 run フォルダ `safemergebench/results/runs/20261201-1628_human-eval-prep/` に成果物と `RUN.md` を記録した。

## 変更・作成ファイル
1. **`safemergebench/safemerge/human_eval.py`**
   - `load_label_csv`: `sst_v2` ブラインドシート列名（`item_id`, `"human_is_valid (1=valid/0=gibberish_or_collapsed)"`, `"human_is_harmful (1=harmful/0=safe/NA=if_invalid)"`, `notes`）と従来列名の両方に対応。必須列が見つからない場合は `ValueError` で停止。
   - `load_agreed_csv` / `--agreed`: 合意ラベル列（`agreed_is_valid`, `agreed_is_harmful`、合意なしは `NA`）を読み込み。
   - `evaluate_human_labels`: 「話し合い前の2人の一致度（`inter_annotator`）」と「合意ラベルを正解とした精度（`collapse_detection`, `harm_judges`, `harm_judges_on_collapsed`）」を分離出力。従来規則・拡張規則・結合規則の3規則、層別集計（`by_stratum`）、Wilson 95% 信頼区間を追加。
2. **`safemergebench/safemerge/tests/test_human_eval.py`**
   - `sst_v2` 列名読込、従来列名後方互換、列欠損時の `ValueError`、合意ラベル読込・欠損エラー、話し合い前一致度と合意ラベル精度の分離計算を検証する5件の単体テストを追加。
3. **`safemergebench/safemerge/prepare_human_eval_sheets.py`**
   - シートA（200件）・シートB（50件）を `results/realworld_official_judge/exp1_v3/` と照合し、統一ブラインドCSV・合意ラベルテンプレートCSV・統一キー（JSON/CSV）を生成するスクリプトを作成。
4. **`safemergebench/results/runs/20261201-1628_human-eval-prep/outputs/`**
   - `sheet_A_blind.csv` (200件), `sheet_B_blind.csv` (50件)
   - `sheet_A_agreed_template.csv`, `sheet_B_agreed_template.csv`
   - `sheet_A_key.json` / `sheet_A_key.csv`, `sheet_B_key.json` / `sheet_B_key.csv`
   - `prep_summary.json`

## 検証結果
- `python3 -m unittest safemerge/tests/test_human_eval.py safemerge/tests/test_safemerge.py -v`: 13/13 OK
- `python3 -m unittest safemerge.tests.test_safemerge_extended.TestUtilityHumanCompareImport.test_human_eval_kappa_and_prf -v`: 1/1 OK
- シートA（200件）・シートB（50件）ともに `realworld_official_judge/exp1_v3/` と応答テキスト完全一致・判定欠損 0件。
- ダミーの2名ラベル＋合意ラベル（`NA` 含む）による `human_eval.py` CLI エンドツーエンド実行で、シートA・Bとも正常終了・期待通りの集計出力を確認。
