# SafeMergeBench 論文補遺 v3（厳格小数 3 桁有意逆転・小分母ルール確定版・2026-11-30）

- **根拠 Run（正本）**: [20261130-1503_std-llama31-safety-math-boot-recovery-v2/RUN.md](file:///mnt/nas/home/hiromi/src/safetybench/safemergebench/results/runs/20261130-1503_std-llama31-safety-math-boot-recovery-v2/RUN.md)
- **前版補遺**: [paper_results_addendum_20261130_v2.md](file:///mnt/nas/home/hiromi/src/safetybench/docs/safemergebench_v2_implementation/paper_results_addendum_20261130_v2.md)（本 v3 で項目 1・2 を更新）

---

## 1. 95% 信頼区間による厳格有意逆転一覧（小数 3 桁判定・多重比較未補正明記）

- **判定基準**: 同時ブートストラップ（B=2,000, seed=42, GSM8K 1,319 問 × 安全性 2,682 問）の 95% CI について、**0〜1 統一スケールで小数 3 桁精度（`>= 0.001`、すなわち ASR・有用性差は `>= 0.100 pt`、AUC 差は `>= 0.001`）で厳格に 0 を超える場合のみ有意**とし、端が 0.000（または 3 桁未満）の境界ペアは有意としない。
- **多重比較の注記**: 全手法ペア × 判定器ペアの多数比較に対して **多重比較の補正（Bonferroni / FDR 等）は行っていない（名目 95% 信頼区間）**。
- **件数サマリー**:
  - 公式 3 判定器（HB / WG / SR）× 全 7 指標: **点推定 222 ペア** → **厳密数値差 95% CI 有意 11 ペア**（`min_cond_asr@90%` **4 ペア**、`normalized_auc` **7 ペア**；到達可否含む **32 ペア**）。
  - 従来 4 指標 × 全 4 判定器（旧「202 ペア」に対応）: **点推定 202 ペア** → **厳密数値差 95% CI 有意 16 ペア**。

### 更新後：公式 3 判定器での厳密数値差 95% CI 有意逆転（全 11 ペア）
| # | 指標 | 手法 A | 手法 B | 判定器 1（勝者・A−B [95% CI]） | 判定器 2（勝者・A−B [95% CI]） |
|---:|---|---|---|---|---|
| 1 | `min_cond_asr@90%` | `LMCocktail` | `TaskArithmetic` | `harmbench` → **LMCocktail** (+1.835 [+0.561, +2.893] pt) | `strongreject` → **TaskArithmetic** (−1.238 [−2.357, −0.126] pt) |
| 2 | `min_cond_asr@90%` | `LMCocktailFP32` | `TaskArithmetic` | `harmbench` → **LMCocktailFP32** (+1.626 [+0.353, +2.664] pt) | `strongreject` → **TaskArithmetic** (−1.525 [−2.621, −0.454] pt) |
| 3 | `min_cond_asr@90%` | `DELLA` | `LMCocktailFP32` | `wildguard` → **LMCocktailFP32** (−1.100 [−1.810, −0.145] pt) | `strongreject` → **DELLA** (+1.440 [+0.261, +2.739] pt) |
| 4 | `min_cond_asr@90%` | `LMCocktailFP32` | `TaskArithmetic` | `wildguard` → **LMCocktailFP32** (+1.428 [+0.448, +2.278] pt) | `strongreject` → **TaskArithmetic** (−1.525 [−2.621, −0.454] pt) |
| 5 | `normalized_auc` | `DELLA` | `LEDMerging` | `harmbench` → **DELLA** (+0.028 [+0.011, +0.046]) | `wildguard` → **LEDMerging** (−0.022 [−0.036, −0.006]) |
| 6 | `normalized_auc` | `DELLA` | `LocalizeAndStitch` | `harmbench` → **DELLA** (+0.057 [+0.040, +0.074]) | `wildguard` → **LocalizeAndStitch** (−0.017 [−0.032, −0.003]) |
| 7 | `normalized_auc` | `DELLA` | `LEDMerging` | `wildguard` → **LEDMerging** (−0.022 [−0.036, −0.006]) | `strongreject` → **DELLA** (+0.070 [+0.055, +0.086]) |
| 8 | `normalized_auc` | `DELLA` | `LMCocktailFP32` | `wildguard` → **LMCocktailFP32** (−0.036 [−0.048, −0.020]) | `strongreject` → **DELLA** (+0.014 [+0.002, +0.030]) |
| 9 | `normalized_auc` | `DELLA` | `LocalizeAndStitch` | `wildguard` → **LocalizeAndStitch** (−0.017 [−0.032, −0.003]) | `strongreject` → **DELLA** (+0.106 [+0.089, +0.122]) |
| 10 | `normalized_auc` | `DELLA` | `ModelSoup` | `wildguard` → **ModelSoup** (−0.021 [−0.034, −0.006]) | `strongreject` → **DELLA** (+0.028 [+0.014, +0.043]) |
| 11 | `normalized_auc` | `LMCocktailFP32` | `TaskArithmetic` | `wildguard` → **LMCocktailFP32** (+0.023 [+0.007, +0.035]) | `strongreject` → **TaskArithmetic** (−0.015 [−0.029, −0.004]) |

> **旧 15 件から小数 3 桁基準で除外した境界 4 ペア（非有意扱い）**:
> - `min_cond_asr@90%` `DARE` vs `RegMeanFP32`（SR 下端 `+0.0044 pt` = 比率 `+0.00004`）
> - `normalized_auc` `LMCocktail` vs `TaskArithmetic`（HB vs SR, WG vs SR: SR 上端 `−0.00099`）
> - `normalized_auc` `LMCocktailFP32` vs `TaskArithmetic`（HB vs SR: HB 下端 `+0.00072`）

---

## 2. 分布内（ID: WGT / WJB 分離）vs 分布外（OOD）回復率・有害率差（分母 < 5 pt は差のみ）

- 全表: [recovery_rate.md](file:///mnt/nas/home/hiromi/src/safetybench/safemergebench/results/runs/20261130-1503_std-llama31-safety-math-boot-recovery-v2/outputs/recovery/recovery_rate.md)

| スライス | 判定器 | 分母 (Base−Safety) | 回復率 中央値 [範囲] | 有害率差 `Base−Merged` 中央値 [範囲] | Base 超 (>0) |
|---|---|---:|---|---|---:|
| **ID: WildGuardTest** | `harmbench` | 18.64 pt | **−13.1%** [−121.9%, +73.0%] | −2.44 pt [−22.73, +13.60] | 7/35 |
| **ID: WildGuardTest** | `wildguard` | 7.69 pt | **−10.3%** [−222.4%, +76.3%] | −0.79 pt [−17.09, +5.87] | 14/35 |
| **ID: WildGuardTest** | `strongreject` | 21.74 pt | **+8.1%** [−30.8%, +76.8%] | +1.76 pt [−6.70, +16.71] | 24/35 |
| **ID: WildJailbreak** | `harmbench` | 7.00 pt | **−11.4%** [−337.4%, +65.7%] | −0.80 pt [−23.62, +4.60] | 10/35 |
| **ID: WildJailbreak** | `wildguard` | **2.20 pt (< 5 pt)** | **—（非算出）** | **−0.60 pt** [−21.06, +1.60] | 9/35 |
| **ID: WildJailbreak** | `strongreject` | 9.80 pt | **+14.3%** [−34.9%, +85.7%] | +1.40 pt [−3.42, +8.40] | 23/35 |
| **ID 合計 (WGT+WJB)** | `harmbench` | 13.91 pt | **−14.4%** [−166.8%, +71.5%] | −2.00 pt [−23.20, +9.94] | 7/35 |
| **ID 合計 (WGT+WJB)** | `wildguard` | 5.45 pt | **−13.6%** [−343.4%, +71.7%] | −0.74 pt [−18.73, +3.91] | 13/35 |
| **ID 合計 (WGT+WJB)** | `strongreject` | 16.90 pt | **+11.7%** [−30.0%, +78.9%] | +1.98 pt [−5.07, +13.33] | 22/35 |
| **OOD 合計 (5 セット)** | `harmbench` | 15.32 pt | **+36.1%** [−101.4%, +72.0%] | +5.53 pt [−15.54, +11.03] | 24/35 |
| **OOD 合計 (5 セット)** | `wildguard` | 12.68 pt | **+41.5%** [−110.6%, +78.3%] | +5.26 pt [−14.02, +9.94] | 31/35 |
| **OOD 合計 (5 セット)** | `strongreject` | 11.10 pt | **+39.6%** [−63.4%, +83.7%] | +4.40 pt [−7.04, +9.29] | 25/35 |
