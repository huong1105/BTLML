# Bàn giao & Phân tích Features — Store Sales Forecasting

TV1 giữ `base_panel.parquet` làm bảng nền cho cả nhóm và sinh các bộ dữ liệu dạng bảng trong `data/processed/features/` (mặc định) hoặc `features_step5_v6_clean/` (bộ đầy đủ). TV2 dùng các bộ này cho XGBoost, LightGBM và CatBoost; TV3 tiếp tục lấy bảng nền `base_panel.parquet` để tạo chuỗi GRU; TV4 dùng nhãn kiểm tra và bảng giải thích feature dưới đây để chấm và thực hiện XAI. CSV/Parquet sinh cục bộ, không commit lên Git.

---

## 1. Hai chế độ tái tạo dữ liệu

Sau khi đặt đủ 7 CSV nguồn và tạo `data/processed/base_panel.parquet` theo README, chạy từ gốc repo:

### Chế độ A — Baseline mặc định (29 feature lịch sử)
```powershell
.\.venv\Scripts\python.exe scripts/prepare_features.py
```
- Bước lấy mẫu `16` ngày (`--train-step-days 16`), gồm `29` feature lịch sử cơ bản cộng thông tin lịch/cửa hàng gốc và `horizon`.
- Dùng để dựng mốc so sánh baseline/sơ bộ đồng bộ cho cả nhóm.

### Chế độ B — Bộ đầy đủ `v6 Clean` (`--competition-preset`, **194 feature → 189 active**)
```powershell
.\.venv\Scripts\python.exe scripts/prepare_features.py `
  --panel data/processed/base_panel.parquet `
  --output-dir data/processed/features_step5_v6_clean `
  --report-dir reports/features_step5_v6_clean `
  --train-step-days 8 `
  --min-train-origin 2014-07-15 `
  --competition-preset
```
- Sinh bảng `197` cột (`3` cột metadata `id, date, origin` + **`194` cột feature**), nén `float32` để tiết kiệm RAM.
- Khi huấn luyện GBDT theo `configs/models_competition.json`, `5` cột gây lệch/nhiễu được loại qua `drop_features`, còn **`189` feature đầu vào mô hình** (đạt **`0.373874` Val RMSLE** và **`0.36871` Kaggle LB** trên tổ hợp 7 trụ cột).

Mã chính: `src/store_sales/features.py`. Có thể gọi `HistoryFeatureBuilder(panel, ...).snapshot(origin)` để lấy thống kê lịch sử tại `origin`, hoặc `.build(origin)` để ghép features với 16 ngày dự báo. `.build` không bao giờ chứa `sales`/`is_test`/`sales_observed` của ngày đích; `.labels(origin)` trả về đáp án riêng để chấm.

---

## 2. Các bộ dữ liệu và quy tắc chống rò rỉ (Cutoff)

| Thư mục | Sales được biết đến (`origin`) | Khoảng dự báo (`features.parquet`) | Các tệp |
|---|---|---|---|
| `tuning/` | `14/07/2017` | `15/07–30/07/2017` (`28,512` dòng) | `train.parquet`, `features.parquet`, `labels.parquet` |
| `validation/` | `30/07/2017` | `31/07–15/08/2017` (`28,512` dòng) | `train.parquet`, `features.parquet`, `labels.parquet` |
| `test/` | `15/08/2017` | `16/08–31/08/2017` (`28,512` dòng) | `train.parquet`, `features.parquet` (không có nhãn) |

- **Khóa mẫu:** **`(origin, id)`**. Khi dùng `--train-step-days 8`, mỗi ngày đích có thể xuất hiện ở tối đa 2 mốc học khác nhau (`horizon` 1–8 và 9–16), không được xóa trùng chỉ theo `id`.
- **Nguyên tắc thời gian:** Mọi thống kê sales và `transactions` đều chốt **tại hoặc trước `origin`**. Chỉ thông tin đã biết trước theo lịch kinh doanh (cửa hàng, lịch, ngày lễ, `onpromotion` dự kiến) được đọc theo `date` đích.
- **Tách bộ chặt chẽ:** Model chấm ở `tuning/` chỉ học trên `tuning/train.parquet`; model chấm ở `validation/` chỉ học trên `validation/train.parquet`; toàn bộ 16 ngày nhãn của mỗi mẫu học đều thỏa `origin + 16 ngày <= cutoff`.

---

## 3. Feature cơ bản (chế độ mặc định — 29 cột lịch sử)

`origin` là ngày cuối biết sales; `date` là ngày đích; `horizon = date - origin` (`1..16`). Ngày không có quan sát giữ `NaN`, không điền `0`.

| Cột | Quy tắc |
|---|---|
| `sales_at_origin` | Sales đúng ngày `origin` |
| `sales_origin_lag_7/14/28` | Sales đúng ngày `origin` trừ `7/14/28` ngày lịch |
| `sales_same_weekday_recent_1..4` | 4 giá trị sales gần nhất `<= origin` có cùng thứ với ngày đích (`recent_1` gần nhất) |
| `sales_same_weekday_mean_4` | Trung bình các giá trị cùng thứ đã quan sát trong tối đa 4 tuần |
| `sales_same_weekday_std_4` | Độ lệch chuẩn population (`ddof=0`) cùng thứ trong tối đa 4 tuần |
| `sales_target_weekday_observed_weeks_4` | Số tuần có nhãn thật trong 4 tuần cùng thứ |
| `sales_mean_7/14/28` | Trung bình trong `7/14/28` ngày lịch, tính cả `origin` |
| `sales_std_7/14/28` | Độ lệch chuẩn (`ddof=0`) trong `7/14/28` ngày |
| `sales_zero_rate_28` | Tỷ lệ ngày quan sát có `sales = 0` trong 28 ngày |
| `sales_observed_days_7/14/28` | Số ngày có nhãn thật trong từng cửa sổ (không phải số ngày bán `> 0`) |
| `sales_at_origin_missing`, `sales_origin_lag_7/14/28_missing` | Cờ thiếu nhãn tại đúng ngày tương ứng |
| `sales_same_weekday_recent_1..4_missing` | Cờ thiếu nhãn của từng tuần cùng thứ tương ứng |
| `sales_log_trend_7_28` *(tùy chọn `--include-trend`)* | `log1p(sales_mean_7) - log1p(sales_mean_28)` (chỉ bật riêng, mặc định tắt) |

---

## 4. Toàn cảnh 14 nhóm / 194 feature của bộ đầy đủ (`--competition-preset`)

| STT | Nhóm cột | Số cột | Tính tại | Mục đích chính cho mô hình |
|---|---|---:|---|---|
| 1 | `KNOWN_COLUMNS` (bỏ `year`) | 23 | `date` đích / tĩnh | Mã chuỗi (`store_nbr`, `family`), metadata cửa hàng, `onpromotion`, lịch cơ bản & cờ lễ |
| 2 | `RICH_CALENDAR_COLUMNS` | 17 | `date` đích | Khoảng cách ngày trả lương (`15`/cuối tháng), sóng tuần/năm (`sin/cos`), trước/sau ngày lễ, năm mới, động đất |
| 3 | `horizon` | 1 | `date - origin` | Số ngày dự báo trước (`1..16`), phân biệt độ tin cậy ngắn hạn vs dài hạn |
| 4 | `HISTORY_COLUMNS` | 29 | `<= origin` | Mức sales gốc, lag theo mốc, cùng thứ gần nhất và cờ thiếu nhãn |
| 5 | `LOG_HISTORY_COLUMNS` | 17 | `<= origin` | Lịch sử thang `log1p`, EWMA 7 ngày, median 28 ngày, độ biến động và xu hướng `7/28`, `7/56` |
| 6 | `ORIGIN_CONTEXT_COLUMNS` | 6 | tại `origin` | Ngữ cảnh ngày `origin` (thứ, lễ, mùng 1/1, tỷ lệ mặt hàng = 0 của cửa hàng tại `origin`) |
| 7 | `YOY_COLUMNS` | 4 | `<= origin` | Doanh số cùng kỳ năm trước (`lag 364`, cửa sổ `±7d`, cùng thứ 3 tuần quanh mốc 1 năm trước) |
| 8 | `PROMO_COLUMNS` | 23 | `<= origin` & `date` đích | Lịch sử promo, độ nhạy lịch sử `promo > 0`, tổng promo theo cửa hàng/nhóm hàng, z-score & xung promo |
| 9 | `GROUP_ZERO_COLUMNS` | 12 | `<= origin` | Độ thưa chuỗi (`days_since_last_sale`, `nonzero_days_28/90`), tỷ trọng đóng góp và trung bình theo `store/family/cluster/city` |
| 10 | `TRANSACTIONS_COLUMNS` | 6 | `<= origin` | Lượng khách (`transactions`) tại `<= origin` và doanh số trung bình trên mỗi giao dịch (`store_sales_per_tx_28`) |
| 11 | `OIL_COLUMNS` | 2 | `<= origin` | Biến động giá dầu trước mốc (`oil_diff_7_28`, `oil_pct_change_14` — bị drop ở config competition) |
| 12 | `COMPETITION_SNAPSHOT_COLUMNS` | 21 | `<= origin` | EWMA ngắn/trung hạn (`3d..140d`), bản sạch lễ `nohol`, vùng cao nguyên Sierra, `state×family`, payday lift 180d, tỷ lệ 0 khi không promo |
| 13 | `COMPETITION_TARGET_COLUMNS` | 31 | `<= origin` & `date` đích | **Nhóm trụ cột:** khử mùa vụ tuần + **Empirical-Bayes 26w**, `target_lag_21..49`, YoY delta, `effective_log1p_promo` & tín hiệu promo cả kỳ 16 ngày |
| 14 | `COMPETITION_OIL_TARGET_COLUMNS` | 2 | `date` đích | Giá dầu tại ngày đích và chênh lệch với MA28 (bị drop ở config competition) |
| | **Tổng sinh ra / Sau `drop_features`** | **194 / 189** | | **`194` cột trong `features.parquet`, trừ `5` cột `drop_features` còn `189` cột train model** |

---

## 5. Giải thích chi tiết từng nhóm feature nâng cao (dễ hiểu cho TV2/TV3/TV4)

### 5.1. Lịch giàu & đặc thù bán lẻ Ecuador (`KNOWN`, `RICH_CALENDAR_COLUMNS`)
- **Trả lương ngày 15 & cuối tháng:** `days_since_payday`, `days_to_payday`, `is_post_payday_1_2` giúp cây quyết định học nhịp chi tiêu tăng mạnh ngay sau kỳ lương (`1–4` và `16–17`).
- **Tín hiệu chu kỳ liên tục:** `doy_sin`, `doy_cos`, `dow_sin`, `dow_cos` mã hóa vị trí trong năm/tuần không bị đứt đoạn giữa tháng 12 và tháng 1.
- **Lễ cục bộ & hiệu ứng trước/sau lễ:** `is_pre_holiday_1d`, `is_post_holiday_1d`, `is_pre_or_post_holiday` tính đúng theo phạm vi `National / Regional / Local` của từng `store_nbr`, cộng thêm cờ `is_new_year_day` và `is_earthquake_window`.
- **Vì sao bật `--drop-year`:** GBDT không thể ngoại suy giá trị `year = 2017` vượt ra ngoài phân vùng `2014–2016`; bỏ `year` tránh chia nhánh giả theo năm.

### 5.2. Lịch sử thang `log1p` & EWMA đa khung (`LOG_HISTORY`, `COMPETITION_SNAPSHOT`)
- Metric cuộc thi là **RMSLE** (`RMSE` trên `log1p(sales)`). Tính trực tiếp `sales_log1p_mean_{3,5,7,14,28,56,140}`, `sales_log1p_ewm_{3,7,14,28}d` và `sales_log1p_median_28` giúp các giá trị nhập trực tiếp khớp đúng thang mục tiêu và giảm ảnh hưởng ngày bán đột biến.
- `sales_log1p_ewm_{14,28}d_nohol` che các ngày lễ quốc gia (và 2 ngày sau lễ) cùng giai đoạn động đất `2016-04-16..2016-05-08` thành `NaN` trước khi lấy trung bình trượt, ngăn đỉnh lễ kéo lệch nền ngày thường.
- `sales_log1p_momentum_3_14` và `sales_log1p_momentum_14_56` đo tốc độ tăng/giảm gần đây để model tự bắt xu hướng ngắn hạn.

### 5.3. Nhóm cốt lõi — Khử mùa vụ tuần & Empirical-Bayes 26 tuần (`COMPETITION_TARGET`)
Đây là nhóm feature **quan trọng nhất của toàn bộ hệ thống** (chiếm >75% tổng gain ở XGBoost/LightGBM):

1. **`deseason_ewm_{3d,7d}_pred`, `deseason_ewm_{14d,28d}_nohol` (khử mùa vụ 8 tuần):**
   - Với 8 tuần gần nhất, tính hiệu ứng từng thứ trong tuần (`slot_eff = mean_thứ - mean_56d`), trừ khỏi `log1p(sales)` để lấy mức nền sạch yếu tố thứ (`deseason`), tính EWMA tại `origin`, rồi **cộng lại `series_dow_effect_8w` của đúng thứ ngày đích**.
   - Ý nghĩa: dù `origin` là Chủ nhật đông khách hay thứ Tư vắng khách, `deseason_ewm_3d_pred` vẫn phản ánh đúng mức nền ngày thường cộng đúng hệ số của ngày đích cần dự báo.
2. **`series_dow_effect_eb_26w` & `deseason_eb_ewm_{7,14,28,56}d_nohol` (Empirical-Bayes 26 tuần sạch lễ):**
   - Tính trên `nohol_log1p_sales` (đã loại ngày lễ & động đất) trong `26` tuần = `182` ngày.
   - Điểm cải tiến quan trọng: thay vì trừ trung bình cả 182 ngày (dễ bị sai khi chuỗi có xu hướng tăng/giảm), hệ số thứ được tính từ độ lệch **trong nội bộ từng tuần 7 ngày** (`blk26 - blk_mean`), loại bỏ hoàn toàn xu hướng dài hạn.
   - Sau đó áp dụng **Empirical-Bayes shrinkage** co về trung bình cùng `family` (`lambda = count / (count + 12.0)`): chuỗi bán đều dùng sát hệ số riêng, chuỗi mới mở/thưa dữ liệu được mượn sức mạnh từ cả nhóm hàng, loại nhiễu ngoại lai cực mạnh.

### 5.4. Khuyến mãi (`PROMO_COLUMNS` + `COMPETITION_TARGET`)
- **Hiệu ứng riêng khi có promo:** `sales_log1p_promo_gt0_mean_180d` (trung bình khi `onpromotion > 0`), `sales_log1p_promo_eq0_mean_180d` (khi `onpromotion == 0`), hiệu số `sales_promo_lift_180d` và biến chọn nhánh **`promo_regime_level_180d`** (lấy trực tiếp mốc nền tương ứng với trạng thái `onpromotion > 0` hay `== 0` của ngày đích).
- **Cường độ & xu hướng khuyến mãi tại ngày đích:** `promo_diff_from_mean_28`, `promo_ratio_to_mean_28`, `promo_zscore_28`, `promo_new_surge` (`> 0` sau 7 ngày `= 0`), `promo_streak_days`, `promo_lag_1`, `promo_lag_7`, cùng biến tương lai được biết trước trong 16 ngày (`promo_lead_1_log1p`, `promo_lead_7_log1p`, `promo_horizon_mean_16`, `promo_diff_horizon_mean`).
- **Ngữ cảnh chéo cửa hàng/nhóm hàng:** `store_total_promo_on_date`, `family_total_promo_on_date`, **`family_promo_gt0_rate_on_date`** (tỷ lệ `0..1` số cửa hàng có promo của nhóm hàng trong ngày, bất biến theo số lượng SKU) và **`effective_log1p_promo_clipped`** (chặn trên tại `log1p(2.5 * promo_mean_28 + 3)` để tránh cây bị ngoại suy quá mức khi gặp mega-promo bất thường).

### 5.5. Phân cấp không gian & độ thưa / số 0 (`GROUP_ZERO`, `COMPETITION_SNAPSHOT`)
- **Độ thưa / chuỗi ngừng bán:** `days_since_last_sale`, `sales_nonzero_days_{28,90}`, `has_sale_last_90d`, `sales_zero_rate_{7,14,28}`, `sales_same_weekday_zero_rate_8` và **`sales_zero_rate_promo_eq0_180d`** (xác suất bán bằng `0` trong 180 ngày vào những ngày không khuyến mãi).
- **Phân cấp nhóm:** `store_log1p_mean_28`, `family_log1p_mean_28`, `cluster_family_log1p_mean_28`, `city_family_log1p_mean_28`, `state_family_log1p_mean_{7,28}`, `series_share_of_store_28` và cờ `is_sierra_region` (nhận diện khu vực cao nguyên Ecuador — nơi mùa tựu trường rơi vào cuối tháng 8, khớp mạnh với `SCHOOL AND OFFICE SUPPLIES`).

### 5.6. Mùa vụ cùng kỳ năm trước (`YOY`), lag theo ngày đích & `transactions`
- **YoY (`YOY_COLUMNS` & `yoy_*`):** `sales_yoy_lag_364`, `sales_yoy_log1p_mean_15` (`±7` ngày quanh ngày này năm ngoái, nhưng chốt `<= origin`), `yoy_seasonal_delta` (tăng/giảm theo mùa giữa khoảng đích năm ngoái và nền 28 ngày trước `origin` năm ngoái; chuỗi mới chưa có lịch sử năm trước lấy từ `state_family_yoy_delta`), và **`yoy_projected_log1p`** (`mean_28_hiện_tại + yoy_delta`, giúp bắt được đà tăng tựu trường tháng 8 hàng năm).
- **Lag đích dài hạn (`target_lag_{21,28,35}_log1p`, `target_same_dow_mean_21_49`):** chỉ dùng lag `>= 21` ngày nên luôn hợp lệ `<= origin` với cả 16 ngày dự báo.
- **Transactions (`<= origin`):** `trans_at_origin`, `trans_log1p_mean_{7,28}`, `trans_same_weekday_log1p_mean_4`, `store_sales_per_tx_28` (hệ số quy mô giỏ hàng từng siêu thị).

---

## 6. Làm sạch dữ liệu & lý do bỏ 5 cột (`drop_features`)

Chế độ `--competition-preset` bật cả `--clean-history-noise`, `--clean-train-noise` và `--clean-promo-anomalies` để loại các lỗi nguồn đã kiểm chứng thực nghiệm:

1. **Làm sạch doanh số lịch sử & mẫu học:**
   - Giai đoạn chưa khai trương cửa hàng, ngày đóng cửa toàn cửa hàng (`sum == 0`) và cửa sổ động đất Manabi (`2016-04-16..2016-05-16`) được mask `NaN` trong ma trận lịch sử và loại khỏi `train.parquet`.
   - **85 tháng blackout sau khai trương (`2014-02..2015-05`):** một số nhóm hàng như `HOME CARE`, `PET SUPPLIES`, `LADIESWEAR` có trọn tháng bị ghi nhận doanh số `0` sau khi đã từng mở bán. Các tháng này được mask `NaN` và loại mẫu học có `origin` hoặc `date` nằm trong tháng blackout — giúp giữ lại toàn bộ dữ liệu sạch từ `2014-07-15` cho 22 nhóm hàng khỏe khác thay vì cắt cứng lịch sử.
2. **Sửa lỗi `onpromotion` ngày `2017-08-16` & `166` store-promo dropouts:**
   - Ngày đầu Test (`2017-08-16`) bị lỗi xuất danh mục toàn hệ thống (promo nhảy vọt bất thường lên `30,539`, nhiều chuỗi chết 365 ngày vẫn có promo `> 0`, gây lệch `Val ↔ LB` và làm dự báo `SCHOOL` tăng ảo). Thuật toán phát hiện tự động phát hiện duy nhất ngày `2017-08-16` và khôi phục theo từng nhóm hàng bằng cách **tự chọn causal** giữa nội suy ngày kề (`mid1`) và cùng thứ (`mid7`) dựa trên sai số ở các thứ Tư trước đó (`d-14, d-21, d-28`), chặn trên bằng `min(raw, ref)` — đây là cải tiến kéo LB giảm mạnh nhất từ `0.38288 → 0.37036`.
   - Ngoài ra, có **`166` store-days** (`5,478` dòng, gồm `5` store-days trong tập Test: `08-17` ở cửa hàng `7, 8, 24, 42` và `08-29` ở cửa hàng `8`) bị tụt log promo toàn cửa hàng xuống `<= 2` dù trung vị 28 ngày `> 20`. Những ngày này được vá bằng trung bình cùng thứ lân cận và gắn cờ `is_store_promo_dropout = True`, trong khi vẫn **bảo toàn nguyên vẹn** các sự kiện mega-promo thật ở một cửa hàng (ví dụ cửa hàng `33` ngày `2017-08-31` có `onpromotion = 1,639`).
3. **Lý do loại 5 cột trong `configs/models_competition.json` (`drop_features`):**
   - `origin_is_payday`: ở `test`, `origin = 2017-08-15` khiến cờ này bằng `True` cho toàn bộ 28,512 dòng dự báo (lệch phân phối mạnh vì hiếm mốc học trùng ngày 15, từng bị nhiễu bởi `2014-08-31`).
   - `oil_diff_7_28`, `oil_pct_change_14`, `oil_at_target`, `oil_target_vs_ma28`: giá dầu ngắn hạn mang nhiễu chu kỳ vĩ mô không ổn định trên từng cửa sổ 16 ngày; thử nghiệm A/B cho thấy loại 5 cột này giảm lỗi đồng thời trên cả `tuning` và `validation`.

---

## 7. Phân tích tầm quan trọng feature thực tế trên mô hình (`v6 Clean`)

Trích từ lần chạy `validation` thực tế của `v6 Clean` (**Val RMSLE = `0.373874`**, **Kaggle LB = `0.36871`** trên `28,512` dòng):

| Hạng | `xgboost_global` (`Val 0.37508`, tỷ trọng `38.6%`) | `lightgbm_global` (`Val 0.37704`, `LB 0.36994`) | `catboost_ctr_d8` (`Val 0.37686`, tỷ trọng `30.4%`) | `catboost_onehot_d8` (`Val 0.37639`, tỷ trọng `5.2%`) |
|---:|---|---|---|----|
| 1 | `deseason_eb_ewm_14d_nohol` (**31.58%**) | `deseason_eb_ewm_7d_nohol` (**30.89%**) | `deseason_eb_ewm_7d_nohol` (**20.20%**) | `deseason_eb_ewm_7d_nohol` (**18.92%**) |
| 2 | `deseason_eb_ewm_7d_nohol` (**22.30%**) | `deseason_ewm_3d_pred` (**24.44%**) | `deseason_ewm_3d_pred` (**10.88%**) | `deseason_ewm_3d_pred` (**10.89%**) |
| 3 | `deseason_ewm_3d_pred` (**17.78%**) | `deseason_ewm_7d_pred` (**17.33%**) | `deseason_eb_ewm_14d_nohol` (**9.79%**) | `deseason_eb_ewm_14d_nohol` (**9.12%**) |
| 4 | `deseason_ewm_7d_pred` (**12.90%**) | `deseason_eb_ewm_14d_nohol` (**12.84%**) | `deseason_eb_ewm_28d_nohol` (**6.84%**) | `deseason_eb_ewm_28d_nohol` (**7.14%**) |
| 5 | `deseason_eb_ewm_28d_nohol` (**8.02%**) | `deseason_ewm_14d_nohol` (**6.06%**) | `deseason_ewm_28d_nohol` (**4.03%**) | `deseason_ewm_28d_nohol` (**4.62%**) |
| 6–8 | `deseason_ewm_14d_nohol` (2.69%), `deseason_ewm_28d_nohol` (1.67%), `deseason_eb_ewm_56d_nohol` (0.29%) | `deseason_eb_ewm_28d_nohol` (5.04%), `deseason_eb_ewm_56d_nohol` (0.44%), `deseason_ewm_28d_nohol` (0.33%) | `sales_log1p_promo_eq0_mean_180d` (3.95%), `deseason_eb_ewm_56d_nohol` (3.71%), `deseason_ewm_7d_pred` (3.49%) | `sales_log1p_promo_eq0_mean_180d` (4.00%), `sales_same_weekday_log1p_median_8` (3.53%), `promo_rolling_mean_7` (2.62%) |
| 9–12 | `sales_same_weekday_log1p_median_8` (0.27%), `sales_same_weekday_ewm_4` (0.22%), `sales_same_weekday_recent_1` (0.13%), `promo_regime_level_180d` (0.11%) | `sales_same_weekday_log1p_median_8` (0.19%), `promo_regime_level_180d` (0.18%), `sales_same_weekday_recent_1` (0.15%), `sales_log1p_ewm_14d_nohol` (0.15%) | `promo_rolling_mean_7` (2.51%), `sales_same_weekday_log1p_median_8` (2.49%), `cluster_family_log1p_mean_28` (1.72%), `promo_horizon_mean_16` (1.61%) | `deseason_ewm_14d_nohol` (2.56%), `family` (2.21%), `sales_same_weekday_mean_4` (2.17%), `cluster_family_log1p_mean_28` (1.86%) |

### Nhận xét rút ra cho nhóm (TV2, TV3, TV4):
- **Vì sao cần kết hợp cả 3 thư viện:**
  - `XGBoost` và `LightGBM` (cây bất đối xứng) dồn **`~96–97%` gain** vào 7–8 đường nền khử mùa vụ `deseason_*` — giúp bắt rất sát xu hướng mức nền gần nhất (`RMSE` & `MAE` thấp: `LightGBM combined MAE = 54.73`, `RMSE = 192.49`).
  - `CatBoost` (cây đối xứng oblivious + CTR tương tác category) chỉ dồn `~60–63%` gain vào `deseason_*`, còn lại phân bổ đều cho **khuyến mãi** (`sales_log1p_promo_eq0_mean_180d`, `promo_rolling_mean_7`, `promo_horizon_mean_16`), **phân nhóm cửa hàng** (`cluster_family_log1p_mean_28`, `family`) và **thống kê cùng thứ** (`sales_same_weekday_*`). Nhờ sai số ít tương quan với XGB/LGB, tổ hợp 3 thư viện kéo điểm từ `0.36994` (LGB) / `0.37036` (CatBoost) xuống **`0.36871` LB**.
- **Hướng dẫn cho TV3 (GRU):** vẫn đọc thẳng từ `data/processed/base_panel.parquet` để dựng chuỗi 56 ngày; khi thiết kế đặc trưng cho GRU nên lưu ý 4 kinh nghiệm đã chứng minh của TV1/TV2: tách ngày lễ quốc gia & cửa sổ động đất khỏi chuỗi nền, xử lý bất thường `onpromotion` ngày `2017-08-16` & 5 dropout trong Test, và đánh giá `log1p(sales)` để khớp metric RMSLE.
- **Hướng dẫn cho TV4 (XAI / SHAP & đánh giá):** ngoài 189 cột active trong `reports/.../features_manifest.json`, nên gom nhóm SHAP theo 6 trụ cột ý nghĩa (`Nền khử mùa vụ EWMA`, `Hiệu ứng thứ trong tuần`, `Khuyến mãi`, `Độ thưa & số 0`, `Nhóm/vùng cửa hàng`, `Lịch & YoY`) để tránh biểu đồ SHAP bị loãng bởi 7–8 biến `deseason_*` tương quan cao với nhau.

---

## 8. Kiểm tra bàn giao & tái tạo kiểm thử

- `reports/features_manifest.json` liệt kê chính xác `feature_columns`, `sanitized_promo_dates`, `sanitized_dropout_store_days`, `blackout_family_months_count`, `feature_schema`, checksum và môi trường. Chỉ dùng đầu ra có `complete = true`.
- `tests/test_features.py` (`31` unit test) kiểm tra tính toán tay, chống rò rỉ tương lai, cắt chuỗi theo `cutoff`, làm sạch blackout tháng và sửa `onpromotion` thích ứng `2017-08-16` / store dropout.

Chạy toàn bộ kiểm thử:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
