"""Generate and execute TV4 evaluation, error analysis, TreeSHAP XAI, and Deep Learning XAI notebooks."""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def _root_setup_cell() -> str:
    return (
        "from pathlib import Path\n"
        "import json, sys\n"
        "import pandas as pd\n"
        "from IPython.display import display, Image\n\n"
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "sys.path.insert(0, str(ROOT / 'src'))\n"
        "TV4_REP = ROOT / 'reports' / 'tv4'\n"
        "TV4_FIG = ROOT / 'outputs' / 'figures' / 'tv4'\n"
        "pd.set_option('display.max_columns', 25)\n"
        "pd.set_option('display.width', 140)\n"
    )


def build_nb05() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# TV4 — Baseline, So sánh mô hình (GBDT & Deep Learning) & Kiểm toán Calibration\n\n"
            "Notebook này tổng hợp kết quả đánh giá thống nhất trên cùng bộ ID (`28,512` dòng/giai đoạn) và hàm `RMSLE` cho:\n"
            "- Bậc thang Baseline `B0..B6` trên `tuning` (`15–30/07/2017`) và `validation` (`31/07–15/08/2017`);\n"
            "- 7 trụ cột GBDT (`XGBoost`, `LightGBM`, `CatBoost`) + tổ hợp theo thư viện + `Ensemble v6`;\n"
            "- Hệ thống Deep Learning PyTorch của TV3 (`4` mạng nhánh + `BlendNet` `v13` + `HistoricalAttention` `v14`);\n"
            "- Thử nghiệm lai ghép Out-of-Sample **GBDT (`Ensemble v6`) + Deep Learning (`v13`)**;\n"
            "- Kiểm toán trọng số ensemble và ma trận tương quan sai số log."
        ),
        nbf.v4.new_code_cell(_root_setup_cell()),
        nbf.v4.new_code_cell(
            "ext_base = json.loads((TV4_REP / 'extended_baselines.json').read_text(encoding='utf-8'))\n"
            "rows = []\n"
            "for stage in ('tuning', 'validation'):\n"
            "    for bname, bm in ext_base[stage]['baselines'].items():\n"
            "        rows.append({'stage': stage, 'baseline': bname, **bm})\n"
            "df_base = pd.DataFrame(rows).pivot(index='baseline', columns='stage', values='rmsle')\n"
            "df_base['val_minus_tun'] = df_base['validation'] - df_base['tuning']\n"
            "display(df_base.round(6))"
        ),
        nbf.v4.new_code_cell(
            "sb = json.loads((TV4_REP / 'scoreboard.json').read_text(encoding='utf-8'))\n"
            "df_sb = pd.DataFrame(sb['models'])\n"
            "cols = ['model', 'family_type', 'tuning_rmsle', 'validation_rmsle', 'kaggle_lb',\n"
            "        'pct_improve_vs_b4_val', 'validation_rmse', 'validation_mae', 'validation_log_bias', 'zero_pred_rate']\n"
            "display(df_sb[cols].round(6))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Kiểm toán hiệu chỉnh trọng số Ensemble GBDT v6 trên Validation ===')\n"
            "audit = sb['calibration_audit']\n"
            "audit_rows = []\n"
            "for key in ('tuning_only_weights_oos_on_val', 'uniform_weights_on_val',\n"
            "            'validation_fitted_weights_in_sample', 'two_stage_calibrated_weights_on_val'):\n"
            "    item = audit[key]\n"
            "    audit_rows.append({'strategy': key, 'rmsle': item['rmsle'], 'rmse': item['rmse'],\n"
            "                       'mae': item['mae'], 'log_bias': item['log_bias']})\n"
            "display(pd.DataFrame(audit_rows).round(6))\n"
            "print('Published Kaggle LB:', audit['kaggle_lb_published'])\n"
            "if 'gbdt_dl_blend_audit' in sb:\n"
            "    print('\\n=== Kiểm toán lai ghép Out-of-Sample GBDT v6 + Deep Learning TV3 ===')\n"
            "    b_rows = []\n"
            "    for bname, info in sb['gbdt_dl_blend_audit'].items():\n"
            "        b_rows.append({\n"
            "            'pair': bname,\n"
            "            'tuning_opt_w_dl': info['tuning_optimal_w_dl'],\n"
            "            'tuning_rmsle': info['tuning_optimal_rmsle'],\n"
            "            'oos_val_rmsle': info['oos_validation_rmsle'],\n"
            "            'oos_delta_vs_gbdt': info['oos_delta_vs_gbdt_val'],\n"
            "            'oracle_val_w_dl': info['oracle_validation_w_dl'],\n"
            "            'oracle_val_rmsle': info['oracle_validation_rmsle'],\n"
            "        })\n"
            "    display(pd.DataFrame(b_rows).round(6))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Ma trận tương quan sai số log1p giữa 7 trụ cột GBDT (Validation) ===')\n"
            "df_corr = pd.DataFrame(sb['pillar_error_correlation_validation'])\n"
            "display(df_corr.round(4))\n"
            "display(Image(filename=str(TV4_FIG / '01_model_comparison_and_error_corr.png')))\n"
            "if (TV4_FIG / '10_gbdt_vs_dl_comparison_and_blend.png').is_file():\n"
            "    display(Image(filename=str(TV4_FIG / '10_gbdt_vs_dl_comparison_and_blend.png')))"
        ),
    ]
    return nb


def build_nb06() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# TV4 — Phân tích lỗi đa chiều (`Error Analysis`: GBDT vs Deep Learning)\n\n"
            "Phân rã `RMSLE`, tỷ trọng đóng góp vào tổng bình phương sai số log (`sle_share_pct`), và độ lệch `log_bias = mean(log1p(pred) - log1p(true))` trên `validation` (`31/07–15/08/2017`) theo:\n"
            "- Nhóm sản phẩm (`family`), cửa hàng (`store_nbr`), loại/cụm cửa hàng;\n"
            "- Khoảng cách dự báo (`horizon 1..16`), thứ trong tuần, ngày lễ (`2017-08-11`), kỳ lương;\n"
            "- Chế độ doanh số (`sales == 0` vs `> 0`), Top 15 chuỗi sai nặng nhất, và đối sánh trực diện **GBDT (`Ensemble v6`) vs Deep Learning (`TV3 v13/v14`)**."
        ),
        nbf.v4.new_code_cell(_root_setup_cell()),
        nbf.v4.new_code_cell(
            "ea = json.loads((TV4_REP / 'error_analysis.json').read_text(encoding='utf-8'))\n"
            "val_ea = ea['validation']\n"
            "print(f\"Validation overall RMSLE ({val_ea['primary_model']}): {val_ea['overall_rmsle']:.6f} | n_rows={val_ea['n_rows']:,}\")\n"
            "print('Zero vs Non-Zero diagnostics (GBDT Ensemble v6):', json.dumps(val_ea['zero_diagnostics'], indent=2))\n"
            "if 'validation_dl_v13' in ea:\n"
            "    dl_ea = ea['validation_dl_v13']\n"
            "    print(f\"Validation overall RMSLE (TV3 DL v13): {dl_ea['overall_rmsle']:.6f}\")\n"
            "    print('Zero vs Non-Zero diagnostics (TV3 DL v13):', json.dumps(dl_ea['zero_diagnostics'], indent=2))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Top 15 nhóm hàng đóng góp nhiều lỗi nhất (Validation) ===')\n"
            "df_fam = pd.DataFrame(val_ea['by_dimension']['family'])\n"
            "display(df_fam.head(15).round(4))\n"
            "display(Image(filename=str(TV4_FIG / '02_error_by_family_top15.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Lỗi theo Horizon (1..16) & Thứ trong tuần ===')\n"
            "df_hor = pd.DataFrame(val_ea['by_dimension']['horizon'])\n"
            "df_hor['horizon'] = df_hor['horizon'].astype(int)\n"
            "display(df_hor.sort_values('horizon').round(4))\n"
            "display(Image(filename=str(TV4_FIG / '03_error_by_horizon_and_weekday.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Lỗi theo Chế độ Sales, Khuyến mãi, Lễ & Top 10 Cửa hàng ===')\n"
            "for dim in ('sales_regime', 'promo_bucket', 'holiday_status', 'payday_window'):\n"
            "    print(f'--- {dim} ---')\n"
            "    display(pd.DataFrame(val_ea['by_dimension'][dim]).round(4))\n"
            "print('--- Top 10 Stores by SLE Share ---')\n"
            "display(pd.DataFrame(val_ea['by_dimension']['store_nbr']).head(10).round(4))\n"
            "display(Image(filename=str(TV4_FIG / '04_error_by_regime_store_promo_zero.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Top 15 chuỗi (store_nbr, family) sai nặng nhất ===')\n"
            "display(pd.DataFrame(val_ea['worst_15_series']).round(4))\n"
            "display(Image(filename=str(TV4_FIG / '05_worst_series_trajectories.png')))"
        ),
    ]
    return nb


def build_nb07() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# TV4 — Giải thích mô hình GBDT bằng Exact Native TreeSHAP (`XAI`)\n\n"
            "Tính **Exact Native TreeSHAP** trên toàn bộ `28,512` dòng `validation` (trong không gian `log1p(sales)`) cho cả 3 thư viện:\n"
            "- `xgboost_global`\n"
            "- `lightgbm_global`\n"
            "- `catboost_ctr_d8`\n\n"
            "Tất cả `189` feature active được gom vào **6 trụ cột ý nghĩa** để tránh loãng giữa các biến `deseason_*` tương quan cao, đồng thời đối chiếu **Tree Gain % vs Grouped SHAP %**."
        ),
        nbf.v4.new_code_cell(_root_setup_cell()),
        nbf.v4.new_code_cell(
            "shap_sum = json.loads((TV4_REP / 'shap_summary.json').read_text(encoding='utf-8'))\n"
            "for mk, item in shap_sum.items():\n"
            "    print(f\"{mk:18s} | rows={item['n_rows']:,} | features={item['n_features']} | \"\n"
            "          f\"base={item['base_value_mean']:.4f} | max_additivity_err={item['max_additivity_error']:.2e}\")"
        ),
        nbf.v4.new_code_cell(
            "print('=== So sánh 6 Trụ cột SHAP & Gain Importance across XGBoost / LightGBM / CatBoost ===')\n"
            "pillar_rows = []\n"
            "for mk, item in shap_sum.items():\n"
            "    for p in item['six_pillars']:\n"
            "        pillar_rows.append({'model': mk, **p})\n"
            "df_pil = pd.DataFrame(pillar_rows)\n"
            "display(df_pil.pivot(index='label_vi', columns='model', values='grouped_shap_share_pct').round(2))\n"
            "display(df_pil.pivot(index='label_vi', columns='model', values='gain_share_pct').round(2))\n"
            "display(Image(filename=str(TV4_FIG / '06_shap_6pillars_and_gain_vs_shap.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Top 20 Feature quan trọng nhất (LightGBM Global) ===')\n"
            "display(pd.DataFrame(shap_sum['lightgbm_global']['top_25_features'][:20]).round(4))\n"
            "display(Image(filename=str(TV4_FIG / '07_shap_top20_bar_and_beeswarm.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Dependence Plots & Phân hóa theo Nhóm hàng ===')\n"
            "fam_bd = shap_sum['lightgbm_global']['family_pillar_breakdown']\n"
            "fam_tbl = pd.DataFrame({\n"
            "    fam: {r['pillar']: r['grouped_shap_share_pct'] for r in rows}\n"
            "    for fam, rows in fam_bd.items()\n"
            "})\n"
            "display(fam_tbl.round(2))\n"
            "display(Image(filename=str(TV4_FIG / '08_shap_dependence_key_drivers.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Giải thích cục bộ 4 trường hợp thực tế (Local Waterfalls) ===')\n"
            "display(Image(filename=str(TV4_FIG / '09_shap_local_waterfalls_4cases.png')))"
        ),
        nbf.v4.new_markdown_cell(
            "### Giới hạn diễn giải XAI\n"
            "- Toàn bộ giá trị SHAP nằm trong **không gian `log1p(sales)`** (cộng tuyến tính để tạo `log1p(sales_pred)`).\n"
            "- SHAP đo **đóng góp thống kê mô hình học được**, không phải quan hệ nhân quả kinh tế trực tiếp (ví dụ các biến khuyến mãi và lịch tương quan với nhau)."
        ),
    ]
    return nb


def build_nb08_dl() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# TV4 — Đánh giá & Giải thích mô hình Deep Learning của TV3 (`store_sales_v14_deep.ipynb`)\n\n"
            "Notebook này đánh giá đầy đủ và chạy **XAI chuyên sâu cho kiến trúc Deep Learning PyTorch của TV3** trên cùng bộ `28,512` dòng `tuning` (`15–30/07/2017`) và `validation` (`31/07–15/08/2017`):\n"
            "1. **Đánh giá 4 mạng nhánh + kiểm toán hậu xử lý `v13` + `HistoricalAttention` (`v14`)**;\n"
            "2. **Đối sánh trực diện GBDT (`Ensemble v6`) vs Deep Learning & Thử nghiệm lai ghép Out-of-Sample (`GBDT + DL`)**;\n"
            "3. **XAI nội tại Deep Learning:** trọng số `4-head Attention` trên `26` tuần lịch sử cùng thứ (`1–20w` + `50–55w YoY`) & trọng số cổng `BlendNet` theo nhóm hàng / horizon / khuyến mãi;\n"
            "4. **XAI nhiễu loạn & cắt bỏ:** `6-Pillar Feature-Group Permutation` (đối sánh trực tiếp với TreeSHAP), `Reference-Window Occlusion`, `Leave-One-Branch-Out Ablation`, `Input-Gradient Saliency`, và **4 ca cục bộ (Local Cases)** trùng khớp Fig 09 của TreeSHAP."
        ),
        nbf.v4.new_code_cell(_root_setup_cell()),
        nbf.v4.new_code_cell(
            "dl_rep = json.loads((TV4_REP / 'dl_eval_and_xai.json').read_text(encoding='utf-8'))\n"
            "dl_ev = dl_rep['evaluation']\n"
            "dl_xai = dl_rep['xai']\n"
            "print('Device:', dl_ev['device_used'], '| Source:', dl_ev['notebook_source'])\n"
            "print('TV3 notebook reported:', dl_ev['tv3_notebook_reported_metrics'])\n"
            "print('\\n=== Bảng kết quả các mô hình Deep Learning & Lai ghép GBDT+DL ===')\n"
            "display(pd.DataFrame(dl_ev['models'])[['model', 'family_type', 'tuning_rmsle', 'validation_rmsle', 'pct_improve_vs_b4_val', 'validation_log_bias']].round(6))\n"
            "print('\\n=== Kiểm toán từng bước hậu xử lý của TV3 v13 ===')\n"
            "display(pd.DataFrame(dl_ev['v13_postprocessing_ablation']).round(6))"
        ),
        nbf.v4.new_code_cell(
            "print('=== Đối sánh GBDT v6 vs Deep Learning v13 theo 33 nhóm hàng (Validation) ===')\n"
            "df_fc = pd.DataFrame(dl_ev['gbdt_vs_dl_by_family'])\n"
            "print(f\"Số nhóm hàng DL v13 thắng GBDT v6: {dl_ev['n_families_v13_beats_gbdt']}/33 | \"\n"
            "      f\"Số nhóm hàng Blend OOS thắng GBDT v6: {dl_ev['n_families_blend_beats_gbdt']}/33\")\n"
            "print('Top 8 nhóm hàng DL v13 cạnh tranh tốt nhất so với GBDT:')\n"
            "display(df_fc.head(8).round(5))\n"
            "print('Top 8 nhóm hàng GBDT v6 vượt trội mạnh nhất so với DL v13:')\n"
            "display(df_fc.tail(8).iloc[::-1].round(5))\n"
            "display(Image(filename=str(TV4_FIG / '10_gbdt_vs_dl_comparison_and_blend.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== XAI-1: Phân bố 4-Head Attention trên 26 tuần tham chiếu cùng thứ ===')\n"
            "att = dl_xai['attention_xai']\n"
            "print(f\"HistoricalAttention raw final-step Val RMSLE = {att['model_rmsle_final_step_raw']:.6f} | \"\n"
            "      f\"Effective Reference Days = {att['mean_effective_reference_days']:.2f} / 26\")\n"
            "display(pd.DataFrame(att['temporal_buckets_overall']).T)\n"
            "display(pd.DataFrame(att['temporal_buckets_by_family']).T.round(4))\n"
            "print('\\n=== XAI-2: Trọng số cổng BlendNet tổng thể & Leave-One-Branch-Out Ablation ===')\n"
            "gate = dl_xai['gating_xai']\n"
            "display(pd.DataFrame(gate['weights_overall']).T.round(4))\n"
            "display(pd.DataFrame(gate['leave_one_branch_out']).round(6))\n"
            "display(Image(filename=str(TV4_FIG / '11_dl_xai_attention_and_gating.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== XAI-3: 6-Pillar Permutation, Reference-Window Occlusion & Token Saliency ===')\n"
            "display(pd.DataFrame(dl_xai['permutation_6pillars']).round(5))\n"
            "display(pd.DataFrame(dl_xai['reference_window_occlusion']).round(5))\n"
            "display(pd.DataFrame(dl_xai['token_gradient_saliency']).round(6))\n"
            "display(Image(filename=str(TV4_FIG / '12_dl_xai_permutation_occlusion_and_cases.png')))"
        ),
        nbf.v4.new_code_cell(
            "print('=== XAI-4: Giải thích cục bộ 4 ca đối chiếu với TreeSHAP Fig 09 ===')\n"
            "for lc in dl_xai['local_cases']:\n"
            "    print(f\"\\n--- {lc['case_title']} | Store {lc['store_nbr']} | {lc['family']} | {lc['date']} (promo={lc['onpromotion']}, hol={lc['is_holiday']}) ---\")\n"
            "    print(f\"  True={lc['true_sales']} | GBDT v6={lc['pred_gbdt_v6']} | DL v13={lc['pred_dl_v13']} | DL Attn={lc['pred_dl_attention']} | Blend={lc['pred_gbdt_dl_blend']}\")\n"
            "    print('  BlendNet weights:', lc['blendnet_gating_weights'], '| adj:', lc['blendnet_log_adjustment'])\n"
            "    display(pd.DataFrame(lc['attention_top5_refs']))"
        ),
        nbf.v4.new_markdown_cell(
            "### Giới hạn diễn giải XAI cho Deep Learning\n"
            "- **Attention weight không đồng nhất tuyệt đối với độ quan trọng nhân quả** (Jain & Wallace, 2019): trọng số attention cho biết mô hình trích xuất tín hiệu từ những tuần lịch sử nào, cần đối chiếu chéo với **Reference-Window Occlusion (`valid=0`)** và **Permutation Importance** để xác nhận tác động thực tế lên RMSLE.\n"
            "- **Tác động của phép hoán vị nhóm biến (Permutation):** khi hoán vị nhóm biến tương quan cao (như `Lịch sử bán & Đường nền`), mô hình nhận đầu vào ngoài phân phối (out-of-distribution), nên `ΔRMSLE` phản ánh tổng mức độ phụ thuộc cấu trúc của mạng vào kênh thông tin đó."
        ),
    ]
    return nb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks-dir", type=Path, default=ROOT / "notebooks")
    args = parser.parse_args()
    args.notebooks_dir.mkdir(parents=True, exist_ok=True)

    has_dl = (ROOT / "reports/tv4/dl_eval_and_xai.json").is_file()
    specs = [
        ("05_tv4_baselines_and_comparison.ipynb", build_nb05(), True),
        ("06_tv4_error_analysis.ipynb", build_nb06(), True),
        ("07_tv4_xai_shap.ipynb", build_nb07(), True),
        ("08_tv4_xai_deep_learning.ipynb", build_nb08_dl(), has_dl),
    ]
    for fname, nb, should_exec in specs:
        out_path = args.notebooks_dir / fname
        if should_exec:
            print(f"Executing {fname} ...", flush=True)
            client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(args.notebooks_dir)}})
            client.execute()
        nbf.write(nb, out_path)
        print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
