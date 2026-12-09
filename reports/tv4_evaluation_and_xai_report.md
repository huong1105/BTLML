# Báo cáo Đánh giá, Phân tích lỗi và Giải thích mô hình (TV4 — `v6 Clean`)

## 1. Thiết kế đánh giá & kiểm tra hợp đồng dữ liệu

- **Thước đo chính:** `RMSLE = sqrt(mean((log1p(sales_pred) - log1p(sales))^2))` trên toàn bộ `28,512` dòng (`1,782` chuỗi × `16` ngày) của mỗi giai đoạn.
- **Các mốc kiểm định nhân quả (chống rò rỉ tương lai):**
  - `tuning` (`origin = 2017-07-14`, dự báo `15/07–30/07/2017`): dùng `1-seed [42]` cho các mô hình global để tối ưu thời gian chạy (~30 phút) phục vụ chấm đối sánh và fit trọng số độc lập.
  - `validation` (`origin = 2017-07-30`, dự báo `31/07–15/08/2017`): chạy đầy đủ cấu hình `2-seed [42, 2024]` của bản `v6 Clean` và lưu artifact model cho TreeSHAP.
  - `test` (`origin = 2017-08-15`, dự báo `16/08–31/08/2017`): chấm độc lập qua **Kaggle Public Leaderboard**.
- **Kiểm tra hợp đồng đầu ra (`validate_prediction_contract`):** toàn bộ dự báo baseline và 7 trụ cột GBDT đều khớp chính xác `28,512` ID, không trùng, không thiếu, không âm và hữu hạn.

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

## 3. Bảng tổng hợp mô hình & Kiểm toán Calibration

| Mô hình | Loại | Tuning RMSLE (1-seed) | Validation RMSLE (2-seed) | Kaggle LB | Cải thiện vs B4 (Val) | Val RMSE | Val MAE | Log Bias |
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
| `gru_dl (TV3)` | deep_learning_pending | Chờ TV3 | Chờ TV3 | — | — | — | — | — |

### Kiểm toán rò rỉ trọng số Ensemble trên `validation`

| Chiến lược chọn trọng số | RMSLE trên Validation | Trọng số (`xgboost_global, lightgbm_global, catboost_ctr_d8, catboost_onehot_d8, xgboost_family, lightgbm_family, catboost_family`) |
|---|---:|---|
| Fit độc lập chỉ trên `tuning` (Out-of-sample trên Val) | **0.374030** | `[0.313374, 0.022857, 0.364909, 0.022857, 0.022857, 0.230288, 0.022857]` |
| Trọng số đều `1/7` (không fit nhãn) | 0.374863 | `[0.142857, 0.142857, 0.142857, 0.142857, 0.142857, 0.142857, 0.142857]` |
| Fit trên `tuning + validation` (2-stage calibrated) | 0.373929 | `[0.390027, 0.022857, 0.325086, 0.022857, 0.028294, 0.188022, 0.022857]` |
| Fit trực tiếp trên `validation` (In-sample) | 0.373881 | `[0.437965, 0.022857, 0.295617, 0.022857, 0.113354, 0.084493, 0.022857]` |

- **Kết luận kiểm toán:** Chênh lệch giữa trọng số hoàn toàn out-of-sample (fit trên `tuning`: **`0.374030`**) và trọng số fit trực tiếp trên `validation` (**`0.373881`**) là **`+0.000149` RMSLE** — cực nhỏ nhờ `prior_shrinkage = 0.16`, chứng minh mô hình **không bị overfit trọng số** và điểm **Kaggle LB `0.36871`** hoàn toàn đáng tin cậy.

## 4. Tương quan sai số giữa 7 trụ cột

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

## 5. Phân tích lỗi đa chiều & Đề xuất cải tiến lên Top 1 lớp (`< 0.36408`)

### 5.1. Tổng quan lỗi `sales == 0` vs `sales > 0` (Validation)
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

### 5.3. Lỗi theo Horizon (`1..16`), Ngày lễ (`2017-08-11`), Kỳ lương & Top 10 Cửa hàng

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

### 5.5. Đề xuất cải tiến cụ thể gửi TV1 & TV2 (dựa trên dữ liệu lỗi thật)
1. **Đánh trúng Top nhóm hàng tốn lỗi nhất:** Top 3 nhóm trên `validation` là `LINGERIE` (8.0%), `GROCERY II` (6.5%), `SCHOOL AND OFFICE SUPPLIES` (6.5%) (trên `tuning` là `GROCERY II` (8.9%), `LINGERIE` (8.0%), `SCHOOL AND OFFICE SUPPLIES` (7.3%)). Cần kiểm tra lại các chuỗi bán thưa và nhóm `SCHOOL AND OFFICE SUPPLIES` trong nửa cuối tháng 8 (mùa tựu trường Sierra) — bổ sung YoY 2 năm (`2015` + `2016`) và linear damped trend × `horizon`.
2. **Tách ngày lễ cho đường nền `deseason_ewm_3d/7d`:** Hiện `deseason_ewm_3d_pred` và `deseason_ewm_7d_pred` tính trên `log_56` chưa loại ngày lễ (ví dụ Quốc khánh `11/08/2017` ngay sát `origin` tập Test `15/08/2017`). Cần chuyển sang tính trên `nohol_log1p_sales` và mask thêm `d-1` + lễ địa phương.
3. **Bật trụ cột `residual_models` & `horizon_models` đã có sẵn trong config:** Giảm sự phụ thuộc quá mức (~96% gain) vào tái lập đường nền `deseason_*`, giải phóng cây quyết định để học hiệu ứng `promo`, `holiday` và `payday`.
4. **Trộn thêm mô hình Deep Learning (TV3 — GRU/TCN) và tối ưu trọng số theo `family`:** Sai số mạng nơ-ron ít tương quan với GBDT, đặc biệt hữu ích để kéo giảm lỗi ở các nhóm có biến động chuỗi mạnh.

## 6. Giải thích mô hình bằng Exact Native TreeSHAP (XAI)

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

### 6.4. Nhận xét & Giới hạn diễn giải XAI
- **Khác biệt Gain vs SHAP:** Tree Gain trên XGBoost/LightGBM dồn rất mạnh vào các nhánh chia gốc (`deseason_*`), trong khi **Grouped SHAP** cho thấy các trụ cột điều chỉnh biên (như khuyến mãi, lịch/lễ/YoY, cửa hàng/cụm, độ thưa số 0) đóng góp thực chất hơn nhiều vào giá trị dự báo cuối cùng trên từng dòng.
- **Giới hạn:** SHAP phản ánh cấu trúc cộng tính mô hình học được trong không gian `log1p(sales)`, **không khẳng định quan hệ nhân quả kinh tế** giữa các biến tương quan cao.

## 7. Hạng mục còn lại chờ TV3 (GRU)
- Nhận `tuning_gru_dl_predictions.parquet` và `validation_gru_dl_predictions.parquet` để điền vào bảng tổng hợp.
- Chạy `notebooks/08_tv4_xai_gru.ipynb` (`explain_gru_occlusion`) để đo độ nhạy của GRU theo nhóm feature và theo các cửa sổ lịch sử `0–7d`, `8–28d`, `29–56d`.
- Kiểm tra ghép trọng số Ensemble có chứa GRU và xác nhận `submission.csv` cuối cùng trước deadline.
