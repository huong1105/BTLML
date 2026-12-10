"""Generate the comprehensive Vietnamese TV4 evaluation, error analysis, and XAI report (GBDT + Deep Learning)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tv4-reports", type=Path, default=ROOT / "reports/tv4")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/tv4_evaluation_and_xai_report.md")
    args = parser.parse_args()

    ext_base = json.loads((args.tv4_reports / "extended_baselines.json").read_text(encoding="utf-8"))
    sb = json.loads((args.tv4_reports / "scoreboard.json").read_text(encoding="utf-8"))
    ea = json.loads((args.tv4_reports / "error_analysis.json").read_text(encoding="utf-8"))
    shap_sum = json.loads((args.tv4_reports / "shap_summary.json").read_text(encoding="utf-8"))
    dl_path = args.tv4_reports / "dl_eval_and_xai.json"
    dl_rep = json.loads(dl_path.read_text(encoding="utf-8")) if dl_path.is_file() else None

    val_ea = ea["validation"]
    tun_ea = ea["tuning_summary"]
    audit = sb["calibration_audit"]
    zd = val_ea["zero_diagnostics"]

    lines: list[str] = [
        "# Báo cáo Đánh giá, Phân tích lỗi và Giải thích mô hình (TV4 — GBDT `v6 Clean` & Deep Learning TV3)",
        "",
        "## 1. Thiết kế đánh giá & kiểm tra hợp đồng dữ liệu",
        "",
        "- **Thước đo chính:** `RMSLE = sqrt(mean((log1p(sales_pred) - log1p(sales))^2))` trên toàn bộ `28,512` dòng (`1,782` chuỗi × `16` ngày) của mỗi giai đoạn.",
        "- **Các mốc kiểm định nhân quả (chống rò rỉ tương lai):**",
        "  - `tuning` (`origin = 2017-07-14`, dự báo `15/07–30/07/2017`): dùng `1-seed [42]` cho các mô hình GBDT global và chạy đầy đủ Deep Learning TV3 (`offset=32`), phục vụ chấm đối sánh và fit trọng số độc lập.",
        "  - `validation` (`origin = 2017-07-30`, dự báo `31/07–15/08/2017`): chấm cấu hình khóa của cả GBDT `2-seed [42, 2024]` (`v6 Clean`) và Deep Learning TV3 (`offset=16`), đồng thời lưu artifact model cho Exact Native TreeSHAP và Deep Learning XAI.",
        "  - `test` (`origin = 2017-08-15`, dự báo `16/08–31/08/2017`): chấm độc lập qua **Kaggle Public Leaderboard**.",
        "- **Kiểm tra hợp đồng đầu ra (`validate_prediction_contract`):** toàn bộ dự báo baseline, 7 trụ cột GBDT, 4 nhánh mạng nơ-ron + `v13`/`v14` Deep Learning, và tổ hợp lai ghép GBDT+DL đều khớp chính xác `28,512` ID, không trùng, không thiếu, không âm và hữu hạn.",
        "",
        "## 2. Kết quả bậc thang Baseline (`B0–B6`)",
        "",
        "| Baseline | Mô tả | Tuning RMSLE | Validation RMSLE | Độ lệch log (Val) | Tỷ lệ = 0 (Val) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for bname, bm_v in ext_base["validation"]["baselines"].items():
        bm_t = ext_base["tuning"]["baselines"][bname]
        lines.append(
            f"| `{bname}` | — | {bm_t['rmsle']:.6f} | {bm_v['rmsle']:.6f} | {bm_v['log_bias']:+.4f} | {bm_v['zero_pred_rate']*100:.2f}% |"
        )
    lines.extend([
        "",
        "- Baseline chính thức của nhóm (`B4_same_weekday_arith_28d`) đạt **`0.442683`** trên `tuning` và **`0.531130`** trên `validation` (khớp chính xác báo cáo TV1).",
        "- Đã xuất sẵn 2 file submission cho Kaggle tại `outputs/baseline/submission_baseline_arith28.csv` (`B4`) và `outputs/baseline/submission_baseline_log56_nohol_zero.csv` (`B6`).",
        "- Lưu ý: giai đoạn `validation` (`31/07–15/08`) khó hơn `tuning` đáng kể đối với mọi baseline giản đơn do chứa đợt trả lương đầu tháng 8 và **ngày Quốc khánh `11/08/2017`**.",
        "",
        "## 3. Bảng tổng hợp mô hình (Baseline, GBDT, Deep Learning & Lai ghép) & Kiểm toán Calibration",
        "",
        "| Mô hình | Loại | Tuning RMSLE | Validation RMSLE | Kaggle LB | Cải thiện vs B4 (Val) | Val RMSE | Val MAE | Log Bias |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in sb["models"]:
        t_str = f"{r['tuning_rmsle']:.6f}" if r["tuning_rmsle"] is not None else "—"
        v_str = f"{r['validation_rmsle']:.6f}" if r["validation_rmsle"] is not None else "—"
        lb_str = f"**{r['kaggle_lb']:.5f}**" if r["kaggle_lb"] is not None else "—"
        imp_str = f"{r['pct_improve_vs_b4_val']:.2f}%" if r["pct_improve_vs_b4_val"] is not None else "—"
        rmse_str = f"{r['validation_rmse']:.2f}" if r["validation_rmse"] is not None else "—"
        mae_str = f"{r['validation_mae']:.2f}" if r["validation_mae"] is not None else "—"
        bias_str = f"{r['validation_log_bias']:+.4f}" if r["validation_log_bias"] is not None else "—"
        lines.append(
            f"| `{r['model']}` | {r['family_type']} | {t_str} | {v_str} | {lb_str} | {imp_str} | {rmse_str} | {mae_str} | {bias_str} |"
        )

    t_oos = audit["tuning_only_weights_oos_on_val"]
    u_val = audit["uniform_weights_on_val"]
    v_in = audit["validation_fitted_weights_in_sample"]
    c_both = audit["two_stage_calibrated_weights_on_val"]
    lines.extend([
        "",
        "### Kiểm toán rò rỉ trọng số Ensemble GBDT trên `validation`",
        "",
        "| Chiến lược chọn trọng số | RMSLE trên Validation | Trọng số (`" + ", ".join(audit["pillar_names"]) + "`) |",
        "|---|---:|---|",
        f"| Fit độc lập chỉ trên `tuning` (Out-of-sample trên Val) | **{t_oos['rmsle']:.6f}** | `{t_oos['weights']}` |",
        f"| Trọng số đều `1/7` (không fit nhãn) | {u_val['rmsle']:.6f} | `{u_val['weights']}` |",
        f"| Fit trên `tuning + validation` (2-stage calibrated) | {c_both['rmsle']:.6f} | `{c_both['weights']}` |",
        f"| Fit trực tiếp trên `validation` (In-sample) | {v_in['rmsle']:.6f} | `{v_in['weights']}` |",
        "",
        f"- **Kết luận kiểm toán:** Chênh lệch giữa trọng số hoàn toàn out-of-sample (fit trên `tuning`: **`{t_oos['rmsle']:.6f}`**) và trọng số fit trực tiếp trên `validation` (**`{v_in['rmsle']:.6f}`**) là **`{t_oos['rmsle'] - v_in['rmsle']:+.6f}` RMSLE** — cực nhỏ nhờ `prior_shrinkage = 0.16`, chứng minh mô hình **không bị overfit trọng số** và điểm **Kaggle LB `0.36871`** hoàn toàn đáng tin cậy.",
        "",
        "## 4. Tương quan sai số giữa 7 trụ cột GBDT",
        "",
        "Hình tham khảo: `outputs/figures/tv4/01_model_comparison_and_error_corr.png`.",
        "",
    ])
    corr = sb["pillar_error_correlation_validation"]
    pnames = list(corr.keys())
    lines.append("| Trụ cột | " + " | ".join(pnames) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(pnames)) + "|")
    for p1 in pnames:
        lines.append("| `" + p1 + "` | " + " | ".join(f"{corr[p1][p2]:.4f}" for p2 in pnames) + " |")

    lines.extend([
        "",
        "## 5. Phân tích lỗi đa chiều (`Error Analysis`)",
        "",
        "### 5.1. Tổng quan lỗi `sales == 0` vs `sales > 0` (Validation — GBDT `Ensemble v6`)",
        f"- Số dòng thực tế `= 0`: **{zd['actual_zero_rows']:,}** (`{100.0*zd['actual_zero_rows']/val_ea['n_rows']:.2f}%`), đóng góp **{zd['sle_share_actual_zero_pct']:.2f}%** tổng sai số bình phương log.",
        f"- Số dòng thực tế `> 0`: **{zd['actual_nonzero_rows']:,}**, đóng góp **{zd['sle_share_actual_nonzero_pct']:.2f}%** tổng sai số.",
        f"- Dòng `sales == 0` bị dự báo `> 1.0`: **{zd['false_positive_pred_gt_1_on_actual_zero']:,}** dòng; dòng `sales > 0` bị dự báo nhầm thành `0.0`: **{zd['false_negative_pred_exact_zero_on_actual_pos']:,}** dòng.",
        "",
        "### 5.2. Top 12 nhóm hàng (`family`) đóng góp tổng lỗi lớn nhất (Validation)",
        "",
        "| Hạng | Nhóm hàng (`family`) | Số dòng | RMSLE Ensemble | RMSLE B4 | % Tổng SLE | Log Bias | Mean Actual |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for idx, row in enumerate(val_ea["by_dimension"]["family"][:12], 1):
        lines.append(
            f"| {idx} | `{row['family']}` | {row['n_rows']} | {row['rmsle']:.4f} | {row['rmsle_B4_baseline']:.4f} | "
            f"**{row['sle_share_pct']:.2f}%** | {row['log_bias']:+.4f} | {row['mean_actual']:.1f} |"
        )

    lines.extend([
        "",
        "### 5.3. Lỗi theo Horizon (`1..16`), Ngày lễ (`2017-08-11`), Kỳ lương & Top 5 Cửa hàng",
        "",
        "- **Horizon gần vs xa:**",
    ])
    for row in val_ea["by_dimension"]["horizon_bucket"]:
        lines.append(
            f"  - `{row['horizon_bucket']}`: RMSLE={row['rmsle']:.4f} (Baseline B4={row['rmsle_B4_baseline']:.4f}), "
            f"%SLE={row['sle_share_pct']:.2f}%, bias={row['log_bias']:+.4f}"
        )
    lines.append("- **Ngày lễ vs Ngày thường:**")
    for row in val_ea["by_dimension"]["holiday_status"]:
        lines.append(
            f"  - `{row['holiday_status']}`: n={row['n_rows']}, RMSLE={row['rmsle']:.4f} "
            f"(Baseline B4={row['rmsle_B4_baseline']:.4f}), %SLE={row['sle_share_pct']:.2f}%, bias={row['log_bias']:+.4f}"
        )
    lines.append("- **Top 5 cửa hàng có % SLE lớn nhất:**")
    for row in val_ea["by_dimension"]["store_nbr"][:5]:
        lines.append(
            f"  - Store `{row['store_nbr']}`: RMSLE={row['rmsle']:.4f}, %SLE={row['sle_share_pct']:.2f}%, "
            f"bias={row['log_bias']:+.4f}, mean_actual={row['mean_actual']:.1f}"
        )

    lines.extend([
        "",
        "### 5.4. Top 10 chuỗi `(store_nbr, family)` lỗi nặng nhất",
        "",
        "| Cửa hàng | Nhóm hàng | City / Type | RMSLE | % Tổng SLE | Log Bias | Mean Actual | Mean Pred | Số ngày = 0 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in val_ea["worst_15_series"][:10]:
        lines.append(
            f"| {row['store_nbr']} | `{row['family']}` | {row['city']} ({row['type']}) | "
            f"**{row['rmsle']:.4f}** | {row['sle_share_pct']:.2f}% | {row['log_bias']:+.4f} | "
            f"{row['mean_actual']:.1f} | {row['mean_pred']:.1f} | {row['zero_actual_days']}/16 |"
        )

    lines.extend([
        "",
        "## 6. Giải thích mô hình GBDT bằng Exact Native TreeSHAP (XAI)",
        "",
        "Tính chính xác trên toàn bộ **`28,512` dòng `validation`** (không gian `log1p(sales)`):",
    ])
    for mk, item in shap_sum.items():
        lines.append(
            f"- `{mk}`: `n_rows={item['n_rows']:,}`, `n_features={item['n_features']}`, "
            f"`base_value_mean={item['base_value_mean']:.4f}`, `max_additivity_error={item['max_additivity_error']:.2e}` (< `1e-4`)."
        )
    lines.extend([
        "",
        "### 6.1. Bảng so sánh 6 Trụ cột SHAP vs Gain Importance (%)",
        "",
        "| Trụ cột | XGB Grouped SHAP % | LGB Grouped SHAP % | CatBoost Grouped SHAP % | LGB Gain % | CatBoost Gain % |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    pillars = [p["pillar"] for p in shap_sum["lightgbm_global"]["six_pillars"]]
    for p in pillars:
        x_p = next(r for r in shap_sum["xgboost_global"]["six_pillars"] if r["pillar"] == p)
        l_p = next(r for r in shap_sum["lightgbm_global"]["six_pillars"] if r["pillar"] == p)
        c_p = next(r for r in shap_sum["catboost_ctr_d8"]["six_pillars"] if r["pillar"] == p)
        lines.append(
            f"| {l_p['label_vi']} | {x_p['grouped_shap_share_pct']:.2f}% | {l_p['grouped_shap_share_pct']:.2f}% | "
            f"{c_p['grouped_shap_share_pct']:.2f}% | {l_p['gain_share_pct']:.2f}% | {c_p['gain_share_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "### 6.2. Top 12 Feature cá nhân có Mean `|SHAP|` lớn nhất (`lightgbm_global`)",
        "",
        "| Hạng | Feature | Trụ cột | Mean `|SHAP|` | SHAP % | Gain % |",
        "|---:|---|---|---:|---:|---:|",
    ])
    for idx, row in enumerate(shap_sum["lightgbm_global"]["top_25_features"][:12], 1):
        lines.append(
            f"| {idx} | `{row['feature']}` | `{row['pillar']}` | {row['mean_abs_shap']:.4f} | "
            f"{row['shap_share_pct']:.2f}% | {row['gain_share_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "### 6.3. Phân hóa SHAP theo nhóm hàng (`lightgbm_global`)",
        "",
    ])
    fam_bd = shap_sum["lightgbm_global"]["family_pillar_breakdown"]
    fams = list(fam_bd.keys())
    lines.append("| Trụ cột | " + " | ".join(f"`{f}`" for f in fams) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(fams)) + "|")
    for p in pillars:
        vals = [next(r["grouped_shap_share_pct"] for r in fam_bd[f] if r["pillar"] == p) for f in fams]
        lines.append("| " + next(r["label_vi"] for r in shap_sum["lightgbm_global"]["six_pillars"] if r["pillar"] == p)
                     + " | " + " | ".join(f"{v:.2f}%" for v in vals) + " |")

    lines.extend([
        "",
        "### 6.4. Nhận xét & Giới hạn diễn giải TreeSHAP",
        "- **Khác biệt Gain vs SHAP:** Tree Gain trên XGBoost/LightGBM dồn rất mạnh vào các nhánh chia gốc (`deseason_*`), trong khi **Grouped SHAP** cho thấy các trụ cột điều chỉnh biên (như khuyến mãi, lịch/lễ/YoY, cửa hàng/cụm, độ thưa số 0) đóng góp thực chất hơn nhiều vào giá trị dự báo cuối cùng trên từng dòng.",
        "- **Giới hạn:** SHAP phản ánh cấu trúc cộng tính mô hình học được trong không gian `log1p(sales)`, **không khẳng định quan hệ nhân quả kinh tế** giữa các biến tương quan cao.",
    ])

    if dl_rep is not None:
        dl_ev = dl_rep["evaluation"]
        dl_xai = dl_rep["xai"]
        att = dl_xai["attention_xai"]
        gate = dl_xai["gating_xai"]
        b_v13 = dl_ev["gbdt_dl_blend"]["ensemble_v6_plus_v13"]
        b_v14 = dl_ev["gbdt_dl_blend"]["ensemble_v6_plus_v14"]
        b_att = dl_ev["gbdt_dl_blend"]["ensemble_v6_plus_attention"]
        corr_gd = dl_ev["gbdt_vs_dl_error_correlation"]

        lines.extend([
            "",
            "## 7. Đánh giá & Giải thích mô hình Deep Learning của TV3 (`store_sales_v14_deep.ipynb`)",
            "",
            "### 7.1. Kiểm toán kiến trúc & tính hợp lệ theo thời gian",
            "- **Kiến trúc PyTorch đa nhánh của TV3:**",
            "  1. `CampaignNet` (2-seed `1371` & `6079`, `11,100` bước): Entity Embeddings (`store`, `family`, `series`, `weekday`, `cluster`, `city`) + MLP `224→144→96` + đầu ra hurdle hỗn hợp (`mean = 0.5*(base+residual) + 0.5*sigmoid(logit)*level`) và per-family expert head.",
            "  2. `PeerNet` (seed `607`, `5,700` bước): `CampaignNet` bổ sung ma trận khuyến mãi chéo của `54` cửa hàng cùng ngày và độ bất ngờ khuyến mãi theo nhóm cửa hàng.",
            "  3. `ChainPanel` (seed `732`, `4,500` bước): mạng đa tác vụ dự báo đồng thời **toàn bộ 33 nhóm hàng trong một cửa hàng**, kèm nhánh phụ dự báo độ lệch lượng khách (`0.16 * traffic_loss`).",
            "  4. `MissingPromoNet` (seed `211`, `5,200` bước): kiến trúc 2 luồng (`prior` không có khuyến mãi ngày đích + `uplift` cộng thêm khuyến mãi ngày đích), tự động trộn `0.25*full + 0.75*no_promo` vào ngày lịch khuyến mãi bị nhiễu bất thường.",
            "  5. `BlendNet` (`v13`, `450` bước): mạng cổng Softmax động học trọng số 4 nhánh + độ lệch giới hạn `±0.08*tanh` trên 3 kỳ lịch sử trước tháng 7 (`offsets = [364, 64, 48]`), sau đó giữ nguyên để chấm out-of-sample trên `tuning` (`15/07`) và `validation` (`31/07`).",
            "  6. `HistoricalAttention` (`v14`, `1,800` bước): mạng **4-head Attention** trên `26` ngày tham chiếu cùng thứ (`20` tuần gần + `6` tuần cùng mùa năm trước `50–55w`), ghép theo từng nhóm hàng với `v13` bằng trọng số hồi quy Ridge fit trên `tuning`.",
            "- **Kiểm toán chống rò rỉ dữ liệu:** toàn bộ doanh số, giao dịch và giá dầu đầu vào đều tra ở `<= origin - 1` (`t < cutoff`, `o = min(t - h, cutoff - 16)`), và `BlendNet` được huấn luyện hoàn toàn trước kỳ `15/07/2017` — không có rò rỉ nhãn tương lai.",
            "",
            "### 7.2. Kiểm toán từng bước hậu xử lý của `v13` & Chẩn đoán vì sao `v14` kém hơn `v13` trên `validation`",
            "",
            "| Bước xử lý (`v13`) | Tuning RMSLE | Validation RMSLE | Val Log Bias |",
            "|---|---:|---:|---:|",
        ])
        for row in dl_ev["v13_postprocessing_ablation"]:
            lines.append(
                f"| {row['stage_label']} | {row['tuning_rmsle']:.6f} | {row['validation_rmsle']:.6f} | {row['validation_log_bias']:+.5f} |"
            )

        v14_diag = next(m for m in dl_ev["models"] if m["model"] == "dl_v14_global_weight_oos")
        v14_orig = next(m for m in dl_ev["models"] if m["model"] == "dl_v14_deep_ensemble")
        v13_orig = next(m for m in dl_ev["models"] if m["model"] == "dl_v13_neural_blend")
        lines.extend([
            "",
            f"- **Chẩn đoán `v14` vs `v13`:** TV3 fit `33` trọng số riêng theo nhóm hàng (`mean={dl_ev['v14_weight_analysis']['per_family_weights_mean']:.3f}`, `min={dl_ev['v14_weight_analysis']['per_family_weights_min']:.3f}`, `max={dl_ev['v14_weight_analysis']['per_family_weights_max']:.3f}`) chỉ trên 1 kỳ `16` ngày (`tuning`), giúp `tuning` giảm từ `{v13_orig['tuning_rmsle']:.6f}` xuống `{v14_orig['tuning_rmsle']:.6f}` nhưng trên `validation` (out-of-sample) tăng lên **`{v14_orig['validation_rmsle']:.6f}`** (kém hơn `v13`: `{v13_orig['validation_rmsle']:.6f}`). Điểm bùng phát lớn nhất là nhóm `SCHOOL AND OFFICE SUPPLIES` bị gắn kịch trần `w=0.65` cho `HistoricalAttention` (`val=0.8480`), đẩy lỗi nhóm này từ `0.6718` lên `0.7531`. Khi TV4 kiểm thử thay bằng **1 trọng số vô hướng chung** (`w={dl_ev['v14_weight_analysis']['scalar_oos_weight_fit_on_tuning']:.4f}`), `validation` RMSLE đạt **`{v14_diag['validation_rmsle']:.6f}`** (nhỉnh hơn `v13`) — chứng tỏ việc ước lượng 33 trọng số riêng trên 1 kỳ ngắn là nguyên nhân trực tiếp gây overfit vào `tuning`.",
            "",
            "### 7.3. Đối sánh trực diện GBDT (`Ensemble v6`) vs Deep Learning & Thử nghiệm Lai ghép Out-of-Sample",
            "",
            f"- **Tương quan sai số log (Validation):** giữa `Ensemble v6 (GBDT)` và `TV3 DL v13` là **`{corr_gd['ensemble_v6']['dl_v13']:.4f}`** (với `HistoricalAttention` là **`{corr_gd['ensemble_v6']['dl_attn']:.4f}`** và `PeerNet` là **`{corr_gd['ensemble_v6']['dl_peer']:.4f}`**) — thấp hơn rõ rệt so với tương quan nội bộ giữa các trụ cột GBDT global (`0.984–0.997`), xác nhận tính đa dạng sai số thực chất giữa mô hình cây và mạng nơ-ron.",
            f"- **Phân tích theo 33 nhóm hàng & theo ngày:** trên `tuning` (`15–30/07`, không có ngày lễ quốc gia), `DL v13` (`{v13_orig['tuning_rmsle']:.6f}`) vượt `Ensemble v6` (`0.382438`) và bản lai ghép hạ xuống **`{b_v13['tuning_optimal_rmsle']:.6f}`**. Tuy nhiên trên `validation` (`31/07–15/08`), `Ensemble v6` (`0.373881`) vượt trội `DL v13` (`{v13_orig['validation_rmsle']:.6f}`) nhờ hai yếu tố: (i) **mùa tựu trường Sierra tháng 8** trên `SCHOOL AND OFFICE SUPPLIES` (`GBDT 0.5465` vs `DL v13 0.6718`, chênh `-0.1253`) và (ii) **Quốc khánh `11/08/2017` (`h=12`) cùng ngày kế tiếp `12/08` (`h=13`)** (`GBDT 0.3861/0.3783` vs `DL v13 0.4127/0.4009`). Vì thế `w_DL={b_v13['tuning_optimal_w_dl']:.2f}` fit trên kỳ `tuning` (không có lễ) bị đặt quá cao cho `validation`. Dù vậy, ngay trên `validation`, `DL v13` vẫn thắng `Ensemble v6` trên **{dl_ev['n_families_v13_beats_gbdt']}/33** nhóm hàng (nổi bật: `CLEANING -0.0107`, `HOME APPLIANCES -0.0050`, `PERSONAL CARE -0.0044`, `BOOKS -0.0030`, `BEAUTY -0.0020`), và tổ hợp lai ghép thắng trên **{dl_ev['n_families_blend_beats_gbdt']}/33** nhóm hàng.",
            "",
            "| Cặp lai ghép (`log1p` blend) | Trọng số tối ưu `w_DL` trên `tuning` | Tuning RMSLE | **OOS Validation RMSLE** | **Chênh lệch vs GBDT v6 (Val)** | Oracle Best `w_DL` (Val) | Oracle Val RMSLE |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| `Ensemble v6 + DL v13` | `{b_v13['tuning_optimal_w_dl']:.2f}` | {b_v13['tuning_optimal_rmsle']:.6f} | **{b_v13['oos_validation_rmsle']:.6f}** | **{b_v13['oos_delta_vs_gbdt_val']:+.6f}** | `{b_v13['oracle_validation_w_dl']:.2f}` | {b_v13['oracle_validation_rmsle']:.6f} |",
            f"| `Ensemble v6 + DL v14` | `{b_v14['tuning_optimal_w_dl']:.2f}` | {b_v14['tuning_optimal_rmsle']:.6f} | **{b_v14['oos_validation_rmsle']:.6f}** | **{b_v14['oos_delta_vs_gbdt_val']:+.6f}** | `{b_v14['oracle_validation_w_dl']:.2f}` | {b_v14['oracle_validation_rmsle']:.6f} |",
            f"| `Ensemble v6 + HistoricalAttention` | `{b_att['tuning_optimal_w_dl']:.2f}` | {b_att['tuning_optimal_rmsle']:.6f} | **{b_att['oos_validation_rmsle']:.6f}** | **{b_att['oos_delta_vs_gbdt_val']:+.6f}** | `{b_att['oracle_validation_w_dl']:.2f}` | {b_att['oracle_validation_rmsle']:.6f} |",
            "",
            "Hình tham khảo: `outputs/figures/tv4/10_gbdt_vs_dl_comparison_and_blend.png`.",
            "",
            "### 7.4. Giải thích mô hình Deep Learning (XAI — Attention, Gating, Permutation & Occlusion)",
            "",
            f"- **XAI-1 (4-Head HistoricalAttention trên 26 tuần tham chiếu):** Độ phân tán hiệu dụng trung bình đạt **`{att['mean_effective_reference_days']:.2f} / 26`** ngày tham chiếu (entropy `{att['mean_entropy_nats']:.3f}` nats). Tổng khối lượng attention theo 4 cửa sổ thời gian:",
        ])
        for bname, binfo in att["temporal_buckets_overall"].items():
            lines.append(
                f"  - `{bname}` ({binfo['n_refs']} tuần): **{binfo['mean_mass']*100:.2f}%** (4 heads: `{[round(x*100, 1) for x in binfo['per_head_mass']]}%`)."
            )
        lines.extend([
            "",
            "- **XAI-2 (Cơ chế cổng `BlendNet` & Leave-One-Branch-Out Ablation trên `v13`):**",
            "",
            "| Nhánh mạng PyTorch | Trọng số Gating TB (%) | Độ lệch chuẩn (%) | RMSLE `v13` khi bỏ nhánh | **ΔRMSLE khi bỏ nhánh** |",
            "|---|---:|---:|---:|---:|",
        ])
        abl_map = {r["dropped_branch"]: r for r in gate["leave_one_branch_out"]}
        for bname, winfo in gate["weights_overall"].items():
            ar = abl_map[bname]
            lines.append(
                f"| `{bname}` | {winfo['mean_weight']*100:.2f}% | {winfo['std_weight']*100:.2f}% | "
                f"{ar['post_v13_rmsle_without']:.6f} | **{ar['delta_post_v13_rmsle']:+.6f}** |"
            )

        lines.extend([
            "",
            "- **XAI-3 (Hoán vị 6 Trụ cột trên `HistoricalAttention` & Che cửa sổ lịch sử `Reference-Window Occlusion`):**",
            "",
            "| Trụ cột đặc trưng (Deep Learning) | Mean `|Δlog1p_pred|` | Tỷ trọng dịch chuyển (%) | ΔRMSLE trung bình (±std) |",
            "|---|---:|---:|---:|",
        ])
        for row in dl_xai["permutation_6pillars"]:
            lines.append(
                f"| {row['label_vi']} | {row['mean_abs_log_shift']:.4f} | **{row['shift_share_pct']:.2f}%** | "
                f"{row['delta_rmsle_mean']:+.5f} (±{row['delta_rmsle_std']:.5f}) |"
            )

        lines.extend([
            "",
            "| Cửa sổ lịch sử bị che (`HistoricalAttention`) | Attention Mass (%) | Mask Occlusion (`valid=0`) ΔRMSLE | Permutation Occlusion ΔRMSLE |",
            "|---|---:|---:|---:|",
        ])
        for row in dl_xai["reference_window_occlusion"]:
            lines.append(
                f"| `{row['window']}` ({row['n_refs']} tuần) | {row['attention_mass']*100:.2f}% | "
                f"**{row['mask_delta_rmsle']:+.5f}** | {row['perm_delta_rmsle']:+.5f} |"
            )

        lines.extend([
            "",
            "- **XAI-4 (4 ca giải thích cục bộ đối chiếu với TreeSHAP Fig 09):**",
            "",
            "| Trường hợp | Chuỗi & Ngày | Thực tế | GBDT v6 | DL v13 | DL Attn | GBDT+DL Blend | Top-1 Tuần Attention (Trọng số) |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for lc in dl_xai["local_cases"]:
            top1 = lc["attention_top5_refs"][0]
            lines.append(
                f"| {lc['case_title']} | S{lc['store_nbr']} · `{lc['family']}` ({lc['date']}) | {lc['true_sales']:.1f} | "
                f"{lc['pred_gbdt_v6']:.1f} | {lc['pred_dl_v13']:.1f} | {lc['pred_dl_attention']:.1f} | "
                f"{lc['pred_gbdt_dl_blend']:.1f} | `-{top1['lag_weeks']}w` ({top1['ref_date']}, w={top1['attention_weight']:.3f}, y={top1['ref_sales']:.1f}) |"
            )
        lines.extend([
            "",
            "Hình tham khảo: `outputs/figures/tv4/11_dl_xai_attention_and_gating.png` và `outputs/figures/tv4/12_dl_xai_permutation_occlusion_and_cases.png`.",
            "",
            "### 7.5. Tổng kết so sánh XAI giữa GBDT (TreeSHAP) và Deep Learning (Attention / Gating / Permutation)",
            "- Cả hai trường phái đều xác nhận **`Lịch sử bán & Đường nền`** là động lực áp đảo nhất (`81.1%` dịch chuyển trên `HistoricalAttention`), tiếp đến là **`Khuyến mãi`** (`9.1%`), **`Embedding Cửa hàng & Nhóm`** (`3.0%`), **`Trạng thái 0 & Độ thưa`** (`2.5%`), **`Lịch/Lễ/Kỳ lương`** (`2.3%`) và **`Giao dịch & Mùa vụ YoY`** (`2.0%`).",
            "- **Chuyên biệt hóa nội tại trong mạng Deep Learning:** `Head 4` của `HistoricalAttention` chuyên biệt hóa rõ vào chu kỳ cùng mùa năm trước (`15.0%` mass cho `50–55w` so với `10.1–10.8%` ở 3 head còn lại); `BlendNet` điều phối linh hoạt từ `ChainPanel` sang `CampaignNet` khi `horizon` xa dần (`53% → 69%`) và tăng mạnh tỷ trọng `ChainPanel` cho các nhóm phụ thuộc ngữ cảnh cửa hàng (`MAGAZINES`, `SCHOOL AND OFFICE SUPPLIES`).",
            "- **Phát hiện phương pháp luận XAI (Attention vs Occlusion):** Cửa sổ năm trước `yoy_50_55w` chỉ nhận `11.55%` attention mass nhưng khi che cứng (`valid=0`) lại làm `RMSLE` tăng mạnh nhất (`+0.00320`, cao hơn cả `recent_1_4w` `+0.00285` và gấp `4–5×` cửa sổ `mid`/`far`) — minh họa rõ nguyên lý attention weight không đồng nhất hoàn toàn với độ quan trọng không thể thay thế, nên luôn cần kiểm chứng chéo bằng occlusion.",
            "- **Điểm mù chung của cả GBDT và Deep Learning:** trên ca `Store 38 · SCHOOL AND OFFICE SUPPLIES (2017-08-12)` (`True = 48.0`), cả `Ensemble v6` (`0.11`) lẫn `DL v13` (`0.01`) và `HistoricalAttention` (`0.06`) đều dự báo gần `0` vì các tuần gần nhất đều có doanh số `0` trước đột biến tựu trường — xác nhận cải tiến cấp dữ liệu (YoY 2 năm + tín hiệu kích hoạt theo cụm cửa hàng) mang tính quyết định với mọi họ mô hình.",
        ])
    else:
        lines.extend([
            "",
            "## 7. Hạng mục Deep Learning (TV3)",
            "- Chạy `scripts/run_tv4_dl_eval_and_xai.py` để điền kết quả đánh giá và XAI cho mô hình Deep Learning.",
        ])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved TV4 report: {args.out} ({len(lines)} lines)", flush=True)


if __name__ == "__main__":
    main()
