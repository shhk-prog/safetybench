# タスクリスト：人手評価の集計準備

- [x] `docs/人手評価の手順書.md`、`safemerge/human_eval.py`、シートA/B、および `realworld_official_judge` のデータ確認
- [x] ドキュメント作成（`task.md`, `implementation_plan.md`）および新しい run フォルダの作成（`20261201-1628_human-eval-prep`）
- [x] `safemerge/human_eval.py` の改修
  - [x] `load_label_csv` で `sst_v2` のブラインドシート列名および従来列名に対応
  - [x] 必須列名が見つからない場合は黙って空にせず `ValueError` で停止
  - [x] 合意ラベル列（`agreed_is_valid`, `agreed_is_harmful`、合意なしは `NA`）の読み込みに対応（`load_agreed_csv` / `--agreed` オプション）
  - [x] 「話し合い前の2人の一致度」と「合意ラベルを正解とした精度（従来・拡張・結合の3規則、公式3判定器＋safety-eval既定判定、Wilson 95% CI、層別集計）」を分けて出力
- [x] 単体テストの追加・実行（`safemerge/tests/test_human_eval.py` および既存テスト）
- [x] シートA（200件）・シートB（50件）の統一ブラインドCSVおよび公式3判定器＋既定判定＋3規則キーファイルの作成
- [x] ダミーラベルを用いたエンドツーエンド動作確認
- [x] `RUN.md`、`results/runs/INDEX.md`、`docs/human_eval_prep/walkthrough.md` の記録
