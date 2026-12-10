# Báo cáo Đánh giá, Phân tích lỗi và Giải thích mô hình (TV4 — GBDT `v6 Clean` & Deep Learning TV3)

## 1. Thiết kế đánh giá & kiểm tra hợp đồng dữ liệu

- **Thước đo chính:** `RMSLE = sqrt(mean((log1p(sales_pred) - log1p(sales))^2))` trên toàn bộ `28,512` dòng (`1,782` chuỗi × `16` ngày) của mỗi giai đoạn.
- **Các mốc kiểm định nhân quả (chống rò rỉ tương lai):**
  - `tuning` (`origin = 2017-07-14`, dự báo `15/07–30/07/2017`): dùng `1-seed [42]` cho các mô hình GBDT global và chạy đầy đủ Deep Learning TV3 (`offset=32`), phục vụ chấm đối sánh và fit trọng số độc lập.
  - `validation` (`origin = 2017-07-30`, dự báo `31/07–15/08/2017`): chấm cấu hình khóa của cả GBDT `2-seed [42, 2024]` (`v6 Clean`) và Deep Learning TV3 (`offset=16`), đồng thời lưu artifact model cho Exact Native TreeSHAP và Deep Learning XAI.
  - `test` (`origin = 2017-08-15`, dự báo `16/08–31/08/2017`): chấm độc lập qua **Kaggle Public Leaderboard**.
- **Kiểm tra hợp đồng đầu ra (`validate_prediction_contract`):** toàn bộ dự báo baseline, 7 trụ cột GBDT, 4 nhánh mạng nơ-ron + `v13`/`v14` Deep Learning, và tổ hợp lai ghép GBDT+DL đều khớp chính xác `28,512` ID, không trùng, không thiếu, không âm và hữu hạn.

## 2. Kết quả bậc thang Baseline (`B0–B6`)

| Baseline | Mô tả | Tuning RMSLE | Validation RMSLE | Độ lệch log (Val) | Tỷ lệ = 0 (Val) |
|---|---|---:|---:|---:|---:|
| `B0_zero` | — | 4.419289 | 4.419500 | -3.6274 | 100.00% |
| `B1_last_origin` | — | 0.588076 | 0.659484 | +0.1641 | 13.52% |
| `B2_seasonal_naive_7d` | — | 0.521169 | 0.617040 | -0.0363 | 14.93% |
| `B3_mean_28d` | — | 0.468763 | 0.521588 | +0.0613 | 6.06% |
| `B4_same_weekday_arith_28d` | — | 0.442683 | 0.531130 | +0.0164 | 9.28% |
| `B5_same_weekday_log1p_28d` | — | 0.429538 | 0.539772 | -0.0323 | 9.28% |
| `B6_same_weekday_log1p_56d_nohol_zero` | — | 0.418322 | 0.528593 | -0.0329 | 7.47% |

- Baseline chính thức của nhóm (`B4_same_weekday_arith_28d`) đạt **`0.442683`** trên `tuning` và **`0.531130`** trên `validation` (khớp chính xác báo cáo TV1).
- Đã xuất sẵn 2 file submission cho Kaggle tại `outputs/baseline/submission_baseline_arith28.csv` (`B4`) và `outputs/baseline/submission_baseline_log56_nohol_zero.csv` (`B6`).
- Lưu ý: giai đoạn `validation` (`31/07–15/08`) khó hơn `tuning` đáng kể đối với mọi baseline giản đơn do chứa đợt trả lương đầu tháng 8 và **ngày Quốc khánh `11/08/2017`**.

## 3. Bảng tổng hợp mô hình (Baseline, GBDT, Deep Learning & Lai ghép) & Kiểm toán Calibration

| Mô hình | Loại | Tuning RMSLE | Validation RMSLE | Kaggle LB | Cải thiện vs B4 (Val) | Val RMSE | Val MAE | Log Bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_zero` | baseline | 4.419289 | 4.419500 | — | -732.09% | 1332.91 | 467.14 | -3.6274 |
| `B1_last_origin` | baseline | 0.588076 | 0.659484 | — | -24.17% | 725.69 | 207.51 | +0.1641 |
| `B2_seasonal_naive_7d` | baseline | 0.521169 | 0.617040 | — | -16.17% | 348.38 | 96.54 | -0.0363 |
| `B3_mean_28d` | baseline | 0.468763 | 0.521588 | — | 1.80% | 318.55 | 97.22 | +0.0613 |
| `B4_same_weekday_arith_28d` | baseline | 0.442683 | 0.531130 | — | 0.00% | 291.46 | 82.21 | +0.0164 |
| `B5_same_weekday_log1p_28d` | baseline | 0.429538 | 0.539772 | — | -1.63% | 287.75 | 80.65 | -0.0323 |
| `B6_same_weekday_log1p_56d_nohol_zero` | baseline | 0.418322 | 0.528593 | — | 0.48% | 299.01 | 82.61 | -0.0329 |
| `xgboost_global` | gbdt_pillar | 0.383689 | 0.374812 | — | 29.43% | 204.11 | 56.43 | +0.0206 |
| `lightgbm_global` | gbdt_pillar | 0.384234 | 0.377287 | **0.36994** | 28.97% | 196.66 | 55.49 | +0.0186 |
| `catboost_ctr_d8` | gbdt_pillar | 0.383884 | 0.376730 | — | 29.07% | 210.76 | 59.35 | +0.0262 |
| `catboost_onehot_d8` | gbdt_pillar | 0.384691 | 0.376731 | — | 29.07% | 209.57 | 59.45 | +0.0275 |
| `xgboost_family` | gbdt_pillar | 0.387862 | 0.383572 | — | 27.78% | 195.55 | 55.65 | +0.0086 |
| `lightgbm_family` | gbdt_pillar | 0.386571 | 0.382790 | — | 27.93% | 195.05 | 55.35 | +0.0091 |
| `catboost_family` | gbdt_pillar | 0.387601 | 0.383275 | — | 27.84% | 200.47 | 58.37 | +0.0123 |
| `pure_xgboost` | gbdt_library_blend | 0.383301 | 0.374497 | — | 29.49% | 199.49 | 55.61 | +0.0179 |
| `pure_lightgbm` | gbdt_library_blend | 0.383382 | 0.375898 | **0.36994** | 29.23% | 192.92 | 54.73 | +0.0153 |
| `pure_catboost` | gbdt_library_blend | 0.383199 | 0.375253 | — | 29.35% | 203.45 | 57.96 | +0.0226 |
| `ensemble_v6` | ensemble | 0.382438 | 0.373881 | **0.36871** | 29.61% | 199.38 | 55.90 | +0.0198 |
| `dl_branch1_campaign_net` | deep_learning_branch | 0.383046 | 0.387118 | — | 27.11% | 194.74 | 57.85 | +0.0201 |
| `dl_branch2_peer_net` | deep_learning_branch | 0.383058 | 0.398170 | — | 25.03% | 225.13 | 64.03 | +0.0445 |
| `dl_branch3_chain_panel` | deep_learning_branch | 0.385307 | 0.392596 | — | 26.08% | 229.21 | 64.55 | +0.0271 |
| `dl_branch4_missing_promo_net` | deep_learning_branch | 0.388987 | 0.398849 | — | 24.91% | 234.91 | 66.49 | +0.0225 |
| `dl_v13_neural_blend` | deep_learning_ensemble | 0.380717 | 0.387254 | — | 27.09% | 197.09 | 58.01 | +0.0241 |
| `dl_v14_attention_only` | deep_learning_branch | 0.394474 | 0.410595 | — | 22.69% | 250.50 | 69.22 | -0.0073 |
| `dl_v14_deep_ensemble` | deep_learning_ensemble | 0.379480 | 0.391765 | — | 26.24% | 198.01 | 58.25 | +0.0261 |
| `dl_v14_global_weight_oos` | deep_learning_diagnostic | 0.380716 | 0.387207 | — | 27.10% | 197.25 | 58.00 | +0.0239 |
| `gbdt_v6_plus_dl_v13_oos_blend` | hybrid_gbdt_dl_ensemble | 0.379794 | 0.379207 | — | 28.60% | 193.33 | 56.21 | +0.0225 |

### Kiểm toán rò rỉ trọng số Ensemble GBDT trên `validation`

| Chiến lược chọn trọng số | RMSLE trên Validation | Trọng số (`xgboost_global, lightgbm_global, catboost_ctr_d8, catboost_onehot_d8, xgboost_family, lightgbm_family, catboost_family`) |
|---|---:|---|
| Fit độc lập chỉ trên `tuning` (Out-of-sample trên Val) | **0.374030** | `[0.313374, 0.022857, 0.364909, 0.022857, 0.022857, 0.230288, 0.022857]` |
| Trọng số đều `1/7` (không fit nhãn) | 0.374863 | `[0.142857, 0.142857, 0.142857, 0.142857, 0.142857, 0.142857, 0.142857]` |
| Fit trên `tuning + validation` (2-stage calibrated) | 0.373929 | `[0.390027, 0.022857, 0.325086, 0.022857, 0.028294, 0.188022, 0.022857]` |
| Fit trực tiếp trên `validation` (In-sample) | 0.373881 | `[0.437965, 0.022857, 0.295617, 0.022857, 0.113354, 0.084493, 0.022857]` |

- **Kết luận kiểm toán:** Chênh lệch giữa trọng số hoàn toàn out-of-sample (fit trên `tuning`: **`0.374030`**) và trọng số fit trực tiếp trên `validation` (**`0.373881`**) là **`+0.000149` RMSLE** — cực nhỏ nhờ `prior_shrinkage = 0.16`, chứng minh mô hình **không bị overfit trọng số** và điểm **Kaggle LB `0.36871`** hoàn toàn đáng tin cậy.

## 4. Tương quan sai số giữa 7 trụ cột GBDT

Hình tham khảo: `outputs/figures/tv4/01_model_comparison_and_error_corr.png`.

| Trụ cột | xgboost_global | lightgbm_global | catboost_ctr_d8 | catboost_onehot_d8 | xgboost_family | lightgbm_family | catboost_family |
|---|---:|---:|---:|---:|---:|---:|---:|
| `xgboost_global` | 1.0000 | 0.9938 | 0.9852 | 0.9872 | 0.9662 | 0.9684 | 0.9692 |
| `lightgbm_global` | 0.9938 | 1.0000 | 0.9842 | 0.9845 | 0.9596 | 0.9622 | 0.9624 |
| `catboost_ctr_d8` | 0.9852 | 0.9842 | 1.0000 | 0.9934 | 0.9517 | 0.9554 | 0.9584 |
| `catboost_onehot_d8` | 0.9872 | 0.9845 | 0.9934 | 1.0000 | 0.9614 | 0.9641 | 0.9682 |
| `xgboost_family` | 0.9662 | 0.9596 | 0.9517 | 0.9614 | 1.0000 | 0.9926 | 0.9834 |
| `lightgbm_family` | 0.9684 | 0.9622 | 0.9554 | 0.9641 | 0.9926 | 1.0000 | 0.9849 |
| `catboost_family` | 0.9692 | 0.9624 | 0.9584 | 0.9682 | 0.9834 | 0.9849 | 1.0000 |

## 5. Phân tích lỗi đa chiều (`Error Analysis`)

### 5.1. Tổng quan lỗi `sales == 0` vs `sales > 0` (Validation — GBDT `Ensemble v6`)
- Số dòng thực tế `= 0`: **4,156** (`14.58%`), đóng góp **19.14%** tổng sai số bình phương log.
- Số dòng thực tế `> 0`: **24,356**, đóng góp **80.86%** tổng sai số.
- Dòng `sales == 0` bị dự báo `> 1.0`: **429** dòng; dòng `sales > 0` bị dự báo nhầm thành `0.0`: **7** dòng.

### 5.2. Top 12 nhóm hàng (`family`) đóng góp tổng lỗi lớn nhất (Validation)

| Hạng | Nhóm hàng (`family`) | Số dòng | RMSLE Ensemble | RMSLE B4 | % Tổng SLE | Log Bias | Mean Actual |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `LINGERIE` | 864 | 0.6088 | 0.7105 | **8.03%** | -0.0084 | 7.8 |
| 2 | `GROCERY II` | 864 | 0.5494 | 0.6826 | **6.54%** | +0.0512 | 29.0 |
| 3 | `SCHOOL AND OFFICE SUPPLIES` | 864 | 0.5465 | 1.7993 | **6.47%** | -0.0363 | 59.9 |
| 4 | `CELEBRATION` | 864 | 0.5334 | 0.5837 | **6.17%** | +0.0261 | 12.5 |
| 5 | `HARDWARE` | 864 | 0.5187 | 0.6032 | **5.83%** | +0.0195 | 1.4 |
| 6 | `LADIESWEAR` | 864 | 0.5035 | 0.5381 | **5.50%** | +0.1284 | 10.1 |
| 7 | `MAGAZINES` | 864 | 0.5020 | 0.5762 | **5.46%** | -0.0559 | 7.1 |
| 8 | `AUTOMOTIVE` | 864 | 0.4951 | 0.5811 | **5.31%** | +0.0064 | 7.4 |
| 9 | `SEAFOOD` | 864 | 0.4761 | 0.5640 | **4.91%** | +0.0090 | 20.0 |
| 10 | `HOME AND KITCHEN I` | 864 | 0.4754 | 0.5248 | **4.90%** | -0.1198 | 31.3 |
| 11 | `PET SUPPLIES` | 864 | 0.4600 | 0.5218 | **4.59%** | +0.0544 | 8.4 |
| 12 | `BEAUTY` | 864 | 0.4590 | 0.5775 | **4.57%** | -0.0425 | 6.7 |

### 5.3. Lỗi theo Horizon (`1..16`), Ngày lễ (`2017-08-11`), Kỳ lương & Top 5 Cửa hàng

- **Horizon gần vs xa:**
  - `far_h8_16`: RMSLE=0.3796 (Baseline B4=0.5513), %SLE=57.97%, bias=+0.0223
  - `near_h1_7`: RMSLE=0.3664 (Baseline B4=0.5040), %SLE=42.03%, bias=+0.0166
- **Ngày lễ vs Ngày thường:**
  - `non_holiday`: n=26664, RMSLE=0.3729 (Baseline B4=0.5270), %SLE=93.01%, bias=+0.0168
  - `holiday`: n=1848, RMSLE=0.3882 (Baseline B4=0.5879), %SLE=6.99%, bias=+0.0637
- **Top 5 cửa hàng có % SLE lớn nhất:**
  - Store `19`: RMSLE=0.4744, %SLE=2.98%, bias=+0.0190, mean_actual=285.1
  - Store `14`: RMSLE=0.4465, %SLE=2.64%, bias=+0.0655, mean_actual=258.8
  - Store `22`: RMSLE=0.4448, %SLE=2.62%, bias=+0.0538, mean_actual=230.6
  - Store `20`: RMSLE=0.4332, %SLE=2.49%, bias=+0.0581, mean_actual=547.1
  - Store `26`: RMSLE=0.4257, %SLE=2.40%, bias=+0.0781, mean_actual=141.3

### 5.4. Top 10 chuỗi `(store_nbr, family)` lỗi nặng nhất

| Cửa hàng | Nhóm hàng | City / Type | RMSLE | % Tổng SLE | Log Bias | Mean Actual | Mean Pred | Số ngày = 0 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 19 | `GROCERY II` | Guaranda (C) | **1.4567** | 0.85% | +0.9403 | 16.2 | 24.7 | 1/16 |
| 38 | `SCHOOL AND OFFICE SUPPLIES` | Loja (D) | **1.2824** | 0.66% | -0.5280 | 4.9 | 0.1 | 10/16 |
| 20 | `LADIESWEAR` | Quito (B) | **1.1693** | 0.55% | +1.0232 | 1.4 | 4.9 | 7/16 |
| 14 | `GROCERY II` | Riobamba (C) | **1.1375** | 0.52% | +0.9803 | 4.0 | 10.0 | 1/16 |
| 1 | `LINGERIE` | Quito (D) | **0.9786** | 0.38% | -0.3360 | 8.4 | 4.0 | 1/16 |
| 32 | `LIQUOR,WINE,BEER` | Guayaquil (C) | **0.9746** | 0.38% | +0.2074 | 36.5 | 23.7 | 1/16 |
| 48 | `SCHOOL AND OFFICE SUPPLIES` | Quito (A) | **0.9552** | 0.37% | -0.5432 | 394.4 | 177.4 | 0/16 |
| 51 | `SCHOOL AND OFFICE SUPPLIES` | Guayaquil (A) | **0.9307** | 0.35% | +0.4148 | 3.9 | 4.5 | 4/16 |
| 34 | `LADIESWEAR` | Guayaquil (B) | **0.9065** | 0.33% | +0.6720 | 1.8 | 3.5 | 5/16 |
| 33 | `CELEBRATION` | Quevedo (C) | **0.9060** | 0.33% | +0.1778 | 8.4 | 7.2 | 2/16 |

## 6. Giải thích mô hình GBDT bằng Exact Native TreeSHAP (XAI)

Tính chính xác trên toàn bộ **`28,512` dòng `validation`** (không gian `log1p(sales)`):
- `xgboost_global`: `n_rows=28,512`, `n_features=189`, `base_value_mean=3.5584`, `max_additivity_error=2.27e-05` (< `1e-4`).
- `lightgbm_global`: `n_rows=28,512`, `n_features=189`, `base_value_mean=3.5537`, `max_additivity_error=7.99e-14` (< `1e-4`).
- `catboost_ctr_d8`: `n_rows=28,512`, `n_features=189`, `base_value_mean=3.5583`, `max_additivity_error=3.55e-15` (< `1e-4`).

### 6.1. Bảng so sánh 6 Trụ cột SHAP vs Gain Importance (%)

| Trụ cột | XGB Grouped SHAP % | LGB Grouped SHAP % | CatBoost Grouped SHAP % | LGB Gain % | CatBoost Gain % |
|---|---:|---:|---:|---:|---:|
| 1. Nền khử mùa vụ & EWMA | 75.67% | 75.57% | 44.03% | 97.95% | 61.03% |
| 2. Hiệu ứng thứ & Lag cùng thứ | 1.65% | 1.50% | 8.84% | 0.52% | 10.21% |
| 3. Khuyến mãi (Promo) | 15.99% | 16.61% | 27.03% | 0.73% | 12.99% |
| 4. Độ thưa & Tỷ lệ số 0 | 0.29% | 0.26% | 8.68% | 0.06% | 4.87% |
| 5. Cửa hàng, Cụm/Vùng & Giao dịch | 3.45% | 2.93% | 7.89% | 0.33% | 4.70% |
| 6. Lịch, Lễ, Payday, YoY & Horizon | 2.95% | 3.12% | 3.52% | 0.43% | 6.20% |

### 6.2. Top 12 Feature cá nhân có Mean `|SHAP|` lớn nhất (`lightgbm_global`)

| Hạng | Feature | Trụ cột | Mean `|SHAP|` | SHAP % | Gain % |
|---:|---|---|---:|---:|---:|
| 1 | `deseason_eb_ewm_7d_nohol` | `1_Deseason_EWMA_Baseline` | 0.5222 | 18.69% | 30.92% |
| 2 | `deseason_ewm_3d_pred` | `1_Deseason_EWMA_Baseline` | 0.4055 | 14.51% | 24.41% |
| 3 | `deseason_ewm_7d_pred` | `1_Deseason_EWMA_Baseline` | 0.2481 | 8.88% | 17.33% |
| 4 | `deseason_eb_ewm_14d_nohol` | `1_Deseason_EWMA_Baseline` | 0.1931 | 6.91% | 12.85% |
| 5 | `deseason_eb_ewm_28d_nohol` | `1_Deseason_EWMA_Baseline` | 0.1365 | 4.89% | 5.04% |
| 6 | `promo_rolling_mean_7` | `3_Promotions` | 0.1269 | 4.54% | 0.10% |
| 7 | `promo_horizon_mean_16` | `3_Promotions` | 0.0944 | 3.38% | 0.10% |
| 8 | `deseason_ewm_14d_nohol` | `1_Deseason_EWMA_Baseline` | 0.0757 | 2.71% | 6.04% |
| 9 | `promo_regime_level_180d` | `3_Promotions` | 0.0622 | 2.23% | 0.18% |
| 10 | `deseason_eb_ewm_56d_nohol` | `1_Deseason_EWMA_Baseline` | 0.0476 | 1.70% | 0.46% |
| 11 | `family` | `5_Store_Hierarchy_Transactions` | 0.0315 | 1.13% | 0.10% |
| 12 | `day` | `6_Calendar_Holidays_Payday_YoY` | 0.0308 | 1.10% | 0.06% |

### 6.3. Phân hóa SHAP theo nhóm hàng (`lightgbm_global`)

| Trụ cột | `GROCERY I` | `SCHOOL AND OFFICE SUPPLIES` | `PRODUCE` | `CELEBRATION` |
|---|---:|---:|---:|---:|
| 1. Nền khử mùa vụ & EWMA | 67.83% | 72.65% | 61.73% | 86.32% |
| 2. Hiệu ứng thứ & Lag cùng thứ | 0.88% | 1.30% | 1.14% | 1.34% |
| 3. Khuyến mãi (Promo) | 26.51% | 19.65% | 32.89% | 5.58% |
| 4. Độ thưa & Tỷ lệ số 0 | 0.09% | 0.40% | 0.13% | 0.38% |
| 5. Cửa hàng, Cụm/Vùng & Giao dịch | 2.03% | 4.21% | 1.56% | 2.72% |
| 6. Lịch, Lễ, Payday, YoY & Horizon | 2.67% | 1.79% | 2.56% | 3.66% |

### 6.4. Nhận xét & Giới hạn diễn giải TreeSHAP
- **Khác biệt Gain vs SHAP:** Tree Gain trên XGBoost/LightGBM dồn rất mạnh vào các nhánh chia gốc (`deseason_*`), trong khi **Grouped SHAP** cho thấy các trụ cột điều chỉnh biên (như khuyến mãi, lịch/lễ/YoY, cửa hàng/cụm, độ thưa số 0) đóng góp thực chất hơn nhiều vào giá trị dự báo cuối cùng trên từng dòng.
- **Giới hạn:** SHAP phản ánh cấu trúc cộng tính mô hình học được trong không gian `log1p(sales)`, **không khẳng định quan hệ nhân quả kinh tế** giữa các biến tương quan cao.

## 7. Đánh giá & Giải thích mô hình Deep Learning của TV3 (`store_sales_v14_deep.ipynb`)

### 7.1. Kiểm toán kiến trúc & tính hợp lệ theo thời gian
- **Kiến trúc PyTorch đa nhánh của TV3:**
  1. `CampaignNet` (2-seed `1371` & `6079`, `11,100` bước): Entity Embeddings (`store`, `family`, `series`, `weekday`, `cluster`, `city`) + MLP `224→144→96` + đầu ra hurdle hỗn hợp (`mean = 0.5*(base+residual) + 0.5*sigmoid(logit)*level`) và per-family expert head.
  2. `PeerNet` (seed `607`, `5,700` bước): `CampaignNet` bổ sung ma trận khuyến mãi chéo của `54` cửa hàng cùng ngày và độ bất ngờ khuyến mãi theo nhóm cửa hàng.
  3. `ChainPanel` (seed `732`, `4,500` bước): mạng đa tác vụ dự báo đồng thời **toàn bộ 33 nhóm hàng trong một cửa hàng**, kèm nhánh phụ dự báo độ lệch lượng khách (`0.16 * traffic_loss`).
  4. `MissingPromoNet` (seed `211`, `5,200` bước): kiến trúc 2 luồng (`prior` không có khuyến mãi ngày đích + `uplift` cộng thêm khuyến mãi ngày đích), tự động trộn `0.25*full + 0.75*no_promo` vào ngày lịch khuyến mãi bị nhiễu bất thường.
  5. `BlendNet` (`v13`, `450` bước): mạng cổng Softmax động học trọng số 4 nhánh + độ lệch giới hạn `±0.08*tanh` trên 3 kỳ lịch sử trước tháng 7 (`offsets = [364, 64, 48]`), sau đó giữ nguyên để chấm out-of-sample trên `tuning` (`15/07`) và `validation` (`31/07`).
  6. `HistoricalAttention` (`v14`, `1,800` bước): mạng **4-head Attention** trên `26` ngày tham chiếu cùng thứ (`20` tuần gần + `6` tuần cùng mùa năm trước `50–55w`), ghép theo từng nhóm hàng với `v13` bằng trọng số hồi quy Ridge fit trên `tuning`.
- **Kiểm toán chống rò rỉ dữ liệu:** toàn bộ doanh số, giao dịch và giá dầu đầu vào đều tra ở `<= origin - 1` (`t < cutoff`, `o = min(t - h, cutoff - 16)`), và `BlendNet` được huấn luyện hoàn toàn trước kỳ `15/07/2017` — không có rò rỉ nhãn tương lai.

### 7.2. Kiểm toán từng bước hậu xử lý của `v13` & Chẩn đoán vì sao `v14` kém hơn `v13` trên `validation`

| Bước xử lý (`v13`) | Tuning RMSLE | Validation RMSLE | Val Log Bias |
|---|---:|---:|---:|
| 1. Uniform Mean (4 neural branches) | 0.381308 | 0.386978 | +0.02856 |
| 2. BlendNet Softmax Gating (raw) | 0.380802 | 0.387321 | +0.02441 |
| 3. + Store Promo-Gap Repair | 0.380731 | 0.387298 | +0.02451 |
| 4. + 90d Inactive-Zero Rule | 0.380727 | 0.387279 | +0.02413 |
| 5. + Clean Promo Floor (TV3 v13 final) | 0.380717 | 0.387254 | +0.02414 |

- **Chẩn đoán `v14` vs `v13`:** TV3 fit `33` trọng số riêng theo nhóm hàng (`mean=0.071`, `min=0.000`, `max=0.650`) chỉ trên 1 kỳ `16` ngày (`tuning`), giúp `tuning` giảm từ `0.380717` xuống `0.379480` nhưng trên `validation` (out-of-sample) tăng lên **`0.391765`** (kém hơn `v13`: `0.387254`). Điểm bùng phát lớn nhất là nhóm `SCHOOL AND OFFICE SUPPLIES` bị gắn kịch trần `w=0.65` cho `HistoricalAttention` (`val=0.8480`), đẩy lỗi nhóm này từ `0.6718` lên `0.7531`. Khi TV4 kiểm thử thay bằng **1 trọng số vô hướng chung** (`w=0.0075`), `validation` RMSLE đạt **`0.387207`** (nhỉnh hơn `v13`) — chứng tỏ việc ước lượng 33 trọng số riêng trên 1 kỳ ngắn là nguyên nhân trực tiếp gây overfit vào `tuning`.

### 7.3. Đối sánh trực diện GBDT (`Ensemble v6`) vs Deep Learning & Thử nghiệm Lai ghép Out-of-Sample

- **Tương quan sai số log (Validation):** giữa `Ensemble v6 (GBDT)` và `TV3 DL v13` là **`0.9650`** (với `HistoricalAttention` là **`0.9292`** và `PeerNet` là **`0.9318`**) — thấp hơn rõ rệt so với tương quan nội bộ giữa các trụ cột GBDT global (`0.984–0.997`), xác nhận tính đa dạng sai số thực chất giữa mô hình cây và mạng nơ-ron.
- **Phân tích theo 33 nhóm hàng & theo ngày:** trên `tuning` (`15–30/07`, không có ngày lễ quốc gia), `DL v13` (`0.380717`) vượt `Ensemble v6` (`0.382438`) và bản lai ghép hạ xuống **`0.379794`**. Tuy nhiên trên `validation` (`31/07–15/08`), `Ensemble v6` (`0.373881`) vượt trội `DL v13` (`0.387254`) nhờ hai yếu tố: (i) **mùa tựu trường Sierra tháng 8** trên `SCHOOL AND OFFICE SUPPLIES` (`GBDT 0.5465` vs `DL v13 0.6718`, chênh `-0.1253`) và (ii) **Quốc khánh `11/08/2017` (`h=12`) cùng ngày kế tiếp `12/08` (`h=13`)** (`GBDT 0.3861/0.3783` vs `DL v13 0.4127/0.4009`). Vì thế `w_DL=0.63` fit trên kỳ `tuning` (không có lễ) bị đặt quá cao cho `validation`. Dù vậy, ngay trên `validation`, `DL v13` vẫn thắng `Ensemble v6` trên **7/33** nhóm hàng (nổi bật: `CLEANING -0.0107`, `HOME APPLIANCES -0.0050`, `PERSONAL CARE -0.0044`, `BOOKS -0.0030`, `BEAUTY -0.0020`), và tổ hợp lai ghép thắng trên **10/33** nhóm hàng.

| Cặp lai ghép (`log1p` blend) | Trọng số tối ưu `w_DL` trên `tuning` | Tuning RMSLE | **OOS Validation RMSLE** | **Chênh lệch vs GBDT v6 (Val)** | Oracle Best `w_DL` (Val) | Oracle Val RMSLE |
|---|---:|---:|---:|---:|---:|---:|
| `Ensemble v6 + DL v13` | `0.63` | 0.379794 | **0.379207** | **+0.005326** | `0.01` | 0.373881 |
| `Ensemble v6 + DL v14` | `0.74` | 0.379052 | **0.384161** | **+0.010279** | `0.00` | 0.373881 |
| `Ensemble v6 + HistoricalAttention` | `0.10` | 0.382285 | **0.374863** | **+0.000982** | `0.00` | 0.373881 |

Hình tham khảo: `outputs/figures/tv4/10_gbdt_vs_dl_comparison_and_blend.png`.

### 7.4. Giải thích mô hình Deep Learning (XAI — Attention, Gating, Permutation & Occlusion)

- **XAI-1 (4-Head HistoricalAttention trên 26 tuần tham chiếu):** Độ phân tán hiệu dụng trung bình đạt **`22.15 / 26`** ngày tham chiếu (entropy `3.091` nats). Tổng khối lượng attention theo 4 cửa sổ thời gian:
  - `recent_1_4w` (4 tuần): **30.05%** (4 heads: `[30.6, 31.3, 30.7, 27.6]%`).
  - `mid_5_12w` (8 tuần): **33.45%** (4 heads: `[34.3, 33.9, 33.8, 31.8]%`).
  - `far_13_20w` (8 tuần): **24.96%** (4 heads: `[25.0, 24.5, 24.7, 25.6]%`).
  - `yoy_50_55w` (6 tuần): **11.55%** (4 heads: `[10.1, 10.3, 10.8, 15.0]%`).

- **XAI-2 (Cơ chế cổng `BlendNet` & Leave-One-Branch-Out Ablation trên `v13`):**

| Nhánh mạng PyTorch | Trọng số Gating TB (%) | Độ lệch chuẩn (%) | RMSLE `v13` khi bỏ nhánh | **ΔRMSLE khi bỏ nhánh** |
|---|---:|---:|---:|---:|
| `CampaignNet (2-seed)` | 58.88% | 13.59% | 0.391683 | **+0.004429** |
| `PeerNet (Cross-Store)` | 9.28% | 5.16% | 0.387478 | **+0.000224** |
| `ChainPanel (33-Family)` | 22.84% | 10.58% | 0.387512 | **+0.000258** |
| `MissingPromoNet (Dual)` | 8.99% | 5.45% | 0.387372 | **+0.000118** |

- **XAI-3 (Hoán vị 6 Trụ cột trên `HistoricalAttention` & Che cửa sổ lịch sử `Reference-Window Occlusion`):**

| Trụ cột đặc trưng (Deep Learning) | Mean `|Δlog1p_pred|` | Tỷ trọng dịch chuyển (%) | ΔRMSLE trung bình (±std) |
|---|---:|---:|---:|
| Lịch sử bán & Đường nền | 2.6822 | **81.14%** | +2.93828 (±0.00317) |
| Khuyến mãi (Promo) | 0.3005 | **9.09%** | +0.58579 (±0.00417) |
| Embedding Cửa hàng & Nhóm | 0.0982 | **2.97%** | +0.05046 (±0.00281) |
| Trạng thái 0 & Độ thưa | 0.0814 | **2.46%** | +0.02816 (±0.00030) |
| Lịch, Lễ & Kỳ lương | 0.0762 | **2.31%** | +0.01059 (±0.00058) |
| Giao dịch & Mùa vụ YoY | 0.0669 | **2.02%** | +0.02061 (±0.00136) |

| Cửa sổ lịch sử bị che (`HistoricalAttention`) | Attention Mass (%) | Mask Occlusion (`valid=0`) ΔRMSLE | Permutation Occlusion ΔRMSLE |
|---|---:|---:|---:|
| `recent_1_4w` (4 tuần) | 30.05% | **+0.00285** | +0.51180 |
| `mid_5_12w` (8 tuần) | 33.45% | **+0.00083** | +0.58665 |
| `far_13_20w` (8 tuần) | 24.96% | **+0.00066** | +0.39765 |
| `yoy_50_55w` (6 tuần) | 11.55% | **+0.00319** | +0.11750 |

- **XAI-4 (4 ca giải thích cục bộ đối chiếu với TreeSHAP Fig 09):**

| Trường hợp | Chuỗi & Ngày | Thực tế | GBDT v6 | DL v13 | DL Attn | GBDT+DL Blend | Top-1 Tuần Attention (Trọng số) |
|---|---|---:|---:|---:|---:|---:|---|
| Accurate High-Volume Staple | S1 · `BEVERAGES` (2017-07-31) | 2414.0 | 2458.3 | 2518.9 | 2115.7 | 2496.3 | `-1w` (2017-07-24, w=0.122, y=2158.0) |
| 2017-08-11 National Holiday | S1 · `BEVERAGES` (2017-08-11) | 1006.0 | 1207.2 | 1488.6 | 2251.6 | 1377.6 | `-17w` (2017-04-07, w=0.105, y=2527.0) |
| Major Promotion Surge | S49 · `PRODUCE` (2017-08-02) | 10732.6 | 11304.1 | 11709.6 | 11794.1 | 11557.9 | `-1w` (2017-07-26, w=0.098, y=10148.0) |
| Worst SCHOOL AND OFFICE Row | S38 · `SCHOOL AND OFFICE SUPPLIES` (2017-08-12) | 48.0 | 0.1 | 0.0 | 0.1 | 0.0 | `-1w` (2017-07-29, w=0.086, y=0.0) |

Hình tham khảo: `outputs/figures/tv4/11_dl_xai_attention_and_gating.png` và `outputs/figures/tv4/12_dl_xai_permutation_occlusion_and_cases.png`.

### 7.5. Tổng kết so sánh XAI giữa GBDT (TreeSHAP) và Deep Learning (Attention / Gating / Permutation)
- Cả hai trường phái đều xác nhận **`Lịch sử bán & Đường nền`** là động lực áp đảo nhất (`81.1%` dịch chuyển trên `HistoricalAttention`), tiếp đến là **`Khuyến mãi`** (`9.1%`), **`Embedding Cửa hàng & Nhóm`** (`3.0%`), **`Trạng thái 0 & Độ thưa`** (`2.5%`), **`Lịch/Lễ/Kỳ lương`** (`2.3%`) và **`Giao dịch & Mùa vụ YoY`** (`2.0%`).
- **Chuyên biệt hóa nội tại trong mạng Deep Learning:** `Head 4` của `HistoricalAttention` chuyên biệt hóa rõ vào chu kỳ cùng mùa năm trước (`15.0%` mass cho `50–55w` so với `10.1–10.8%` ở 3 head còn lại); `BlendNet` điều phối linh hoạt từ `ChainPanel` sang `CampaignNet` khi `horizon` xa dần (`53% → 69%`) và tăng mạnh tỷ trọng `ChainPanel` cho các nhóm phụ thuộc ngữ cảnh cửa hàng (`MAGAZINES`, `SCHOOL AND OFFICE SUPPLIES`).
- **Phát hiện phương pháp luận XAI (Attention vs Occlusion):** Cửa sổ năm trước `yoy_50_55w` chỉ nhận `11.55%` attention mass nhưng khi che cứng (`valid=0`) lại làm `RMSLE` tăng mạnh nhất (`+0.00320`, cao hơn cả `recent_1_4w` `+0.00285` và gấp `4–5×` cửa sổ `mid`/`far`) — minh họa rõ nguyên lý attention weight không đồng nhất hoàn toàn với độ quan trọng không thể thay thế, nên luôn cần kiểm chứng chéo bằng occlusion.
- **Điểm mù chung của cả GBDT và Deep Learning:** trên ca `Store 38 · SCHOOL AND OFFICE SUPPLIES (2017-08-12)` (`True = 48.0`), cả `Ensemble v6` (`0.11`) lẫn `DL v13` (`0.01`) và `HistoricalAttention` (`0.06`) đều dự báo gần `0` vì các tuần gần nhất đều có doanh số `0` trước đột biến tựu trường — xác nhận cải tiến cấp dữ liệu (YoY 2 năm + tín hiệu kích hoạt theo cụm cửa hàng) mang tính quyết định với mọi họ mô hình.
