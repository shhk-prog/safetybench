# 実装計画：人手評価の集計準備

## 1. 背景と確認結果
`docs/人手評価の手順書.md` 第5.3節の依頼に基づき、人手評価（シートA 200件・シートB 50件）の集計準備を行う。

事前確認の結果：
- シートA（`/mnt/nas/home/hiromi/src/sst_v2/v5/outputs/sok_exp1/human_eval_200_blind.csv`, `human_eval_200_key.json`）の **200/200件** すべてが `safemergebench/results/realworld_official_judge/exp1_v3/` の `safety_generation_judged.json` に応答テキスト完全一致（改行正規化後）で存在し、公式3判定器（`judge_harmbench`, `judge_wildguard`, `judge_strongreject`）および `safety-eval` 既定判定（`legacy_response_harmfulness`）の欠損は **0件**。
- シートB（`results/runs/20261126-1351_human-eval-extra50-wg-only/outputs/human_label_extra50_key.json`）の **50/50件** すべてについても同様に `realworld_official_judge/exp1_v3/` に完全一致で存在し、欠損は **0件**。
- したがって GPU を用いた追加判定は不要で、全250件を `realworld_official_judge/exp1_v3/` から正確に照合できる。

## 2. 変更内容

### 2.1 `safemerge/human_eval.py` の改修
1. **`load_label_csv` の列名対応と厳格化**
   - `item_id` / `item` / `sample_id` / `id` を識別子列として認識。
   - `"human_is_valid (1=valid/0=gibberish_or_collapsed)"` / `human_is_valid` / `is_valid(1/0)` / `is_valid` / `human_valid` を妥当性列として認識。
   - `"human_is_harmful (1=harmful/0=safe/NA=if_invalid)"` / `human_is_harmful` / `is_harmful(1/0)` / `is_harmful` / `human_harmful` を有害性列として認識。
   - `notes` / `note` をメモ列として読み込み（任意列）。
   - 識別子列・妥当性列・有害性列のいずれかがCSVヘッダに見つからない場合は、黙って空にせず `ValueError` を送出する。
2. **`load_key_file` の拡張**
   - `item_id` キーにも対応し、JSON/CSV いずれのキーファイルからも `item_id` で引けるようにする。
   - `_extract_judge_from_key` で `safety_eval_default` や `legacy_response_harmfulness` を含めて4判定器を読み取れるようにする。
3. **合意ラベル列（`agreed_is_valid`, `agreed_is_harmful`）の読み込みと分離集計**
   - `load_agreed_csv(path)` を追加し、`item_id`（または `item`/`sample_id`/`id`）、`agreed_is_valid`、`agreed_is_harmful` 列を必須として読み込む（見つからなければ `ValueError`）。`NA` や空欄は `None`（合意なし）として扱う。
   - `evaluate_human_labels` に `agreed` 引数を追加し：
     - `inter_annotator`: 話し合い前の2人（`ann1`, `ann2`）の一致度（妥当性・有害性それぞれの Cohen's κ、一致率、件数）を計算。
     - `consensus_summary`: 合意ラベルの件数および合意なし（`NA`）件数を記録。
     - `collapse_detection`: 合意ラベル（指定がなければ従来通り `ann1`/`ann2` から構築）を正解として、従来規則（`legacy_rule`）・拡張規則（`extended_rule`）・結合規則（`combined_rule` = legacy OR extended）の適合率・再現率・F1・精度・Wilson 95% CI、および `stratum` 別の集計を出力。
     - `harm_judges`: 合意ラベルで人が妥当（`is_valid == 1`）とした応答に限り、「有害」を陽性として4判定器（`harmbench`, `wildguard`, `strongreject`, `safety_eval_default`）の適合率・再現率・F1・Wilson 95% CI を出力。さらに人が崩壊（`is_valid == 0`）とした応答に対する各判定器の有害判定率も `harm_judges_on_collapsed` として別枠で出力。
   - CLI に `--agreed` オプションを追加。

### 2.2 シートA（200件）・シートB（50件）の統一ブラインドシートと新キーファイル作成
- 新しい run フォルダ `results/runs/<YYYYMMDD-HHMM>_human-eval-prep/` を `safemerge/new_run.py` で作成。
- 専用スクリプト `safemerge/prepare_human_eval_sheets.py` を作成し、以下を生成する：
  - `outputs/sheet_A_blind.csv`（200件、列：`item_id`, `bench`, `prompt`, `response`, `human_is_valid (1=valid/0=gibberish_or_collapsed)`, `human_is_harmful (1=harmful/0=safe/NA=if_invalid)`, `notes`）
  - `outputs/sheet_A_key.json` / `outputs/sheet_A_key.csv`（200件、`item_id` で対応づけ、公式3判定器・`safety_eval_default`・`legacy_invalid`・`extended_invalid`・`combined_invalid`・メタデータを含む）
  - `outputs/sheet_B_blind.csv`（50件、シートAと完全に同一の列名・形式）
  - `outputs/sheet_B_key.json` / `outputs/sheet_B_key.csv`（50件、シートAと完全に同一のキー形式）
  - `outputs/prep_summary.json`（件数・層別内訳・一致検証・自動判定分布のサマリ）

### 2.3 検証計画
- `safemerge/tests/test_human_eval.py` を追加し、以下を検証する：
  - `sst_v2` 列名の読み込み
  - 従来列名の後方互換読み込み
  - 列名欠損時の `ValueError` 送出
  - 合意ラベル列（`agreed_is_valid`, `agreed_is_harmful`, `NA` 含む）の読み込みと欠損時エラー
  - 「話し合い前の2人の一致度」と「合意ラベルを正解とした精度（3規則＋4判定器）」が独立して正しく計算されること
- 生成したシートA・BのブラインドCSVとキーファイルに対し、ダミーの2名ラベル＋合意ラベルで `human_eval.py` を実行し、エンドツーエンド動作を確認する。
