"""Generate and execute TV4 evaluation, error analysis, and XAI Jupyter notebooks."""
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
            "# TV4 — Baseline, So sánh mô hình & Kiểm toán Calibration (`v6 Clean`)\n\n"
            "Notebook này tổng hợp kết quả đánh giá thống nhất trên cùng bộ ID (`28,512` dòng/giai đoạn) và hàm `RMSLE` cho:\n"
            "- Bậc thang Baseline `B0..B6` trên `tuning` (`15–30/07/2017`) và `validation` (`31/07–15/08/2017`);\n"
            "- 7 trụ cột GBDT (`XGBoost`, `LightGBM`, `CatBoost`) + tổ hợp theo thư viện + `Ensemble v6`;\n"
            "- Kiểm toán trọng số ensemble (so sánh trọng số fit độc lập trên `tuning` rồi chấm trên `validation` với trọng số fit trên `validation` và điểm độc lập `Kaggle LB`);\n"
            "- Ma trận tương quan sai số log giữa 7 trụ cột."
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
            "print('=== Kiểm toán hiệu chỉnh trọng số Ensemble trên Validation ===')\n"
            "audit = sb['calibration_audit']\n"
            "audit_rows = []\n"
            "for key in ('tuning_only_weights_oos_on_val', 'uniform_weights_on_val',\n"
            "            'validation_fitted_weights_in_sample', 'two_stage_calibrated_weights_on_val'):\n"
            "    item = audit[key]\n"
            "    audit_rows.append({'strategy': key, 'rmsle': item['rmsle'], 'rmse': item['rmse'],\n"
            "                       'mae': item['mae'], 'log_bias': item['log_bias']})\n"
            "display(pd.DataFrame(audit_rows).round(6))\n"
            "print('Published Kaggle LB:', audit['kaggle_lb_published'])"
        ),
        nbf.v4.new_code_cell(
            "print('=== Ma trận tương quan sai số log1p giữa 7 trụ cột (Validation) ===')\n"
            "df_corr = pd.DataFrame(sb['pillar_error_correlation_validation'])\n"
            "display(df_corr.round(4))\n"
            "display(Image(filename=str(TV4_FIG / '01_model_comparison_and_error_corr.png')))"
        ),
    ]
    return nb


def build_nb06() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# TV4 — Phân tích lỗi đa chiều (`Error Analysis`)\n\n"
            "Phân rã `RMSLE`, tỷ trọng đóng góp vào tổng bình phương sai số log (`sle_share_pct`), và độ lệch `log_bias = mean(log1p(pred) - log1p(true))` trên `validation` (`31/07–15/08/2017`) theo:\n"
            "- Nhóm sản phẩm (`family`), cửa hàng (`store_nbr`), loại/cụm cửa hàng;\n"
            "- Khoảng cách dự báo (`horizon 1..16`), thứ trong tuần, ngày lễ (`2017-08-11`), kỳ lương;\n"
            "- Chế độ doanh số (`sales == 0` vs `> 0`) và Top 15 chuỗi sai nặng nhất."
        ),
        nbf.v4.new_code_cell(_root_setup_cell()),
        nbf.v4.new_code_cell(
            "ea = json.loads((TV4_REP / 'error_analysis.json').read_text(encoding='utf-8'))\n"
            "val_ea = ea['validation']\n"
            "print(f\"Validation overall RMSLE ({val_ea['primary_model']}): {val_ea['overall_rmsle']:.6f} | n_rows={val_ea['n_rows']:,}\")\n"
            "print('Zero vs Non-Zero diagnostics:', json.dumps(val_ea['zero_diagnostics'], indent=2))"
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
            "# TV4 — Giải thích mô hình bằng TreeSHAP (`XAI`)\n\n"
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


def build_nb08_template() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# TV4 — Khung Đánh giá & XAI cho GRU (Chờ bàn giao từ TV3)\n\n"
            "Notebook mẫu sẵn sàng chạy ngay khi TV3 bàn giao:\n"
            "1. File dự báo `tuning_gru_dl_predictions.parquet` và `validation_gru_dl_predictions.parquet` (`id, sales_pred`);\n"
            "2. Mô hình GRU, bộ tiền xử lý/scaler, tensor đầu vào `seq_inputs (N, 56, C_seq)` và `predict_fn(seq, fut)`."
        ),
        nbf.v4.new_code_cell(_root_setup_cell()),
        nbf.v4.new_code_cell(
            "from store_sales.tv4_eval import explain_gru_occlusion, validate_prediction_contract, compute_metrics_bundle\n"
            "print('Ready to evaluate GRU predictions and run permutation/window-occlusion XAI.')"
        ),
        nbf.v4.new_code_cell(
            "# Điền hàm dự báo và tensor từ TV3 tại đây khi nhận bàn giao:\n"
            "# labels_val = pd.read_parquet(ROOT / 'data/processed/features_step5_v6_clean/validation/labels.parquet').sort_values('id')\n"
            "# gru_pred_df = validate_prediction_contract(pd.read_parquet('...'), labels_val['id'], name='gru_dl')\n"
            "# print(compute_metrics_bundle(labels_val['sales'].to_numpy(), gru_pred_df['sales_pred'].to_numpy()))\n"
            "# xai_gru = explain_gru_occlusion(\n"
            "#     predict_fn=gru_predict_fn,\n"
            "#     seq_inputs=seq_val,\n"
            "#     static_or_future_inputs=fut_val,\n"
            "#     y_true=labels_val['sales'].to_numpy(),\n"
            "#     seq_feature_groups={'sales_history': [0], 'onpromotion': [1], 'calendar_holiday': [2, 3]},\n"
            "# )\n"
        ),
    ]
    return nb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks-dir", type=Path, default=ROOT / "notebooks")
    args = parser.parse_args()
    args.notebooks_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("05_tv4_baselines_and_comparison.ipynb", build_nb05(), True),
        ("06_tv4_error_analysis.ipynb", build_nb06(), True),
        ("07_tv4_xai_shap.ipynb", build_nb07(), True),
        ("08_tv4_xai_gru.ipynb", build_nb08_template(), False),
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
