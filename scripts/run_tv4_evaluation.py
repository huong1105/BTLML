"""Execute TV4 model comparison, calibration audit, error analysis, TreeSHAP XAI, and figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from store_sales.ml_models import blend_log1p, postprocess_predictions, read_config  # noqa: E402
from store_sales.tv4_eval import (  # noqa: E402
    compute_metrics_bundle,
    compute_native_treeshap,
    run_error_analysis,
    save_tv4_figures,
    summarize_shap_results,
    validate_prediction_contract,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", type=Path, default=ROOT / "data/processed/features_step5_v6_clean")
    parser.add_argument("--panel", type=Path, default=ROOT / "data/processed/base_panel.parquet")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/models_competition.json")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "outputs/models/v6_clean")
    parser.add_argument("--baselines-dir", type=Path, default=ROOT / "outputs/baseline")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/tv4")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "outputs/figures/tv4")
    return parser.parse_args()


def _load_stage_data(features_root: Path, stage: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    fc = pd.read_parquet(features_root / stage / "features.parquet").sort_values("id").reset_index(drop=True)
    lb = pd.read_parquet(features_root / stage / "labels.parquet").sort_values("id").reset_index(drop=True)
    if not fc["id"].equals(lb["id"]):
        raise ValueError(f"ID mismatch in {stage}")
    fc["date"] = pd.to_datetime(fc["date"])
    return fc, lb


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    config = read_config(args.config)

    fc_val, lb_val = _load_stage_data(args.features_root, "validation")
    fc_tun, lb_tun = _load_stage_data(args.features_root, "tuning")
    y_val = lb_val["sales"].to_numpy(dtype=np.float64)
    y_tun = lb_tun["sales"].to_numpy(dtype=np.float64)

    base_val = pd.read_parquet(args.baselines_dir / "validation_extended_baselines.parquet")
    base_tun = pd.read_parquet(args.baselines_dir / "tuning_extended_baselines.parquet")

    val_summary = json.loads((args.models_dir / "validation_competition_summary.json").read_text(encoding="utf-8"))
    tun_summary = json.loads((args.models_dir / "tuning_competition_summary.json").read_text(encoding="utf-8"))
    pillar_names: list[str] = val_summary["pillar_names"]

    # Load and strictly validate every pillar prediction on both tuning and validation
    pillar_val_raw: dict[str, np.ndarray] = {}
    pillar_tun_raw: dict[str, np.ndarray] = {}
    pillar_val: dict[str, np.ndarray] = {}
    pillar_tun: dict[str, np.ndarray] = {}
    for pname in pillar_names:
        pv_df = validate_prediction_contract(
            pd.read_parquet(args.models_dir / f"validation_{pname}_predictions.parquet"),
            fc_val["id"], name=f"validation_{pname}",
        )
        pt_df = validate_prediction_contract(
            pd.read_parquet(args.models_dir / f"tuning_{pname}_predictions.parquet"),
            fc_tun["id"], name=f"tuning_{pname}",
        )
        pillar_val_raw[pname] = pv_df["sales_pred"].to_numpy(dtype=np.float64)
        pillar_tun_raw[pname] = pt_df["sales_pred"].to_numpy(dtype=np.float64)
        pillar_val[pname] = postprocess_predictions(fc_val, pillar_val_raw[pname])
        pillar_tun[pname] = postprocess_predictions(fc_tun, pillar_tun_raw[pname])

    ens_val_df = validate_prediction_contract(
        pd.read_parquet(args.models_dir / "validation_ensemble_predictions.parquet"),
        fc_val["id"], name="validation_ensemble",
    )
    ens_tun_df = validate_prediction_contract(
        pd.read_parquet(args.models_dir / "tuning_ensemble_predictions.parquet"),
        fc_tun["id"], name="tuning_ensemble",
    )
    ens_val = ens_val_df["sales_pred"].to_numpy(dtype=np.float64)
    ens_tun = ens_tun_df["sales_pred"].to_numpy(dtype=np.float64)

    # Leakage-free weight calibration audit on validation
    w_val_in = json.loads((args.models_dir / "validation_ensemble_weights.json").read_text(encoding="utf-8"))["weights_all"]
    w_tun_only = json.loads((args.models_dir / "tuning_only_weights.json").read_text(encoding="utf-8"))["weights_all"]
    w_cal_both = json.loads((args.models_dir / "calibrated_ensemble_weights.json").read_text(encoding="utf-8"))["weights_all"]
    w_uniform = [1.0 / len(pillar_names)] * len(pillar_names)

    def _eval_weights(w: list[float]) -> dict[str, float]:
        pred_v = postprocess_predictions(fc_val, blend_log1p([pillar_val_raw[p] for p in pillar_names], w))
        return compute_metrics_bundle(y_val, pred_v)

    calibration_audit = {
        "pillar_names": pillar_names,
        "tuning_only_weights_oos_on_val": {"weights": w_tun_only, **_eval_weights(w_tun_only)},
        "uniform_weights_on_val": {"weights": [round(x, 6) for x in w_uniform], **_eval_weights(w_uniform)},
        "validation_fitted_weights_in_sample": {"weights": w_val_in, **_eval_weights(w_val_in)},
        "two_stage_calibrated_weights_on_val": {"weights": w_cal_both, **_eval_weights(w_cal_both)},
        "kaggle_lb_published": {"ensemble_v6": 0.36871, "lightgbm_combined": 0.36994},
    }

    # Build Master Scoreboard
    b4_val_rmsle = compute_metrics_bundle(y_val, base_val["B4_same_weekday_arith_28d"].to_numpy())["rmsle"]
    b4_tun_rmsle = compute_metrics_bundle(y_tun, base_tun["B4_same_weekday_arith_28d"].to_numpy())["rmsle"]
    kaggle_lb_map = {"lightgbm_global": 0.36994, "ensemble_v6": 0.36871}

    scoreboard_rows: list[dict] = []
    for bcol in [c for c in base_val.columns if c.startswith("B")]:
        mv = compute_metrics_bundle(y_val, base_val[bcol].to_numpy())
        mt = compute_metrics_bundle(y_tun, base_tun[bcol].to_numpy())
        scoreboard_rows.append({
            "model": bcol,
            "family_type": "baseline",
            "tuning_rmsle": mt["rmsle"],
            "validation_rmsle": mv["rmsle"],
            "kaggle_lb": None,
            "pct_improve_vs_b4_val": 100.0 * (b4_val_rmsle - mv["rmsle"]) / b4_val_rmsle,
            "pct_improve_vs_b4_tun": 100.0 * (b4_tun_rmsle - mt["rmsle"]) / b4_tun_rmsle,
            "validation_rmse": mv["rmse"],
            "validation_mae": mv["mae"],
            "validation_log_bias": mv["log_bias"],
            "zero_pred_rate": mv["zero_pred_rate"],
        })

    for pname in pillar_names:
        mv = compute_metrics_bundle(y_val, pillar_val[pname])
        mt = compute_metrics_bundle(y_tun, pillar_tun[pname])
        scoreboard_rows.append({
            "model": pname,
            "family_type": "gbdt_pillar",
            "tuning_rmsle": mt["rmsle"],
            "validation_rmsle": mv["rmsle"],
            "kaggle_lb": kaggle_lb_map.get(pname),
            "pct_improve_vs_b4_val": 100.0 * (b4_val_rmsle - mv["rmsle"]) / b4_val_rmsle,
            "pct_improve_vs_b4_tun": 100.0 * (b4_tun_rmsle - mt["rmsle"]) / b4_tun_rmsle,
            "validation_rmse": mv["rmse"],
            "validation_mae": mv["mae"],
            "validation_log_bias": mv["log_bias"],
            "zero_pred_rate": mv["zero_pred_rate"],
        })

    # Per-library blends + Ensemble v6
    w_val_payload = json.loads((args.models_dir / "validation_ensemble_weights.json").read_text(encoding="utf-8"))
    for lib, prefix, wkey in (
        ("pure_xgboost", "xgboost_", "weights_xgboost"),
        ("pure_lightgbm", "lightgbm_", "weights_lightgbm"),
        ("pure_catboost", "catboost_", "weights_catboost"),
    ):
        cols_lib = [p for p in pillar_names if p.startswith(prefix)]
        w_lib = w_val_payload[wkey]
        pv = postprocess_predictions(fc_val, blend_log1p([pillar_val_raw[p] for p in cols_lib], w_lib))
        pt = postprocess_predictions(fc_tun, blend_log1p([pillar_tun_raw[p] for p in cols_lib], w_lib))
        mv = compute_metrics_bundle(y_val, pv)
        mt = compute_metrics_bundle(y_tun, pt)
        scoreboard_rows.append({
            "model": lib,
            "family_type": "gbdt_library_blend",
            "tuning_rmsle": mt["rmsle"],
            "validation_rmsle": mv["rmsle"],
            "kaggle_lb": 0.36994 if lib == "pure_lightgbm" else None,
            "pct_improve_vs_b4_val": 100.0 * (b4_val_rmsle - mv["rmsle"]) / b4_val_rmsle,
            "pct_improve_vs_b4_tun": 100.0 * (b4_tun_rmsle - mt["rmsle"]) / b4_tun_rmsle,
            "validation_rmse": mv["rmse"],
            "validation_mae": mv["mae"],
            "validation_log_bias": mv["log_bias"],
            "zero_pred_rate": mv["zero_pred_rate"],
        })

    mv_ens = compute_metrics_bundle(y_val, ens_val)
    mt_ens = compute_metrics_bundle(y_tun, ens_tun)
    scoreboard_rows.append({
        "model": "ensemble_v6",
        "family_type": "ensemble",
        "tuning_rmsle": mt_ens["rmsle"],
        "validation_rmsle": mv_ens["rmsle"],
        "kaggle_lb": 0.36871,
        "pct_improve_vs_b4_val": 100.0 * (b4_val_rmsle - mv_ens["rmsle"]) / b4_val_rmsle,
        "pct_improve_vs_b4_tun": 100.0 * (b4_tun_rmsle - mt_ens["rmsle"]) / b4_tun_rmsle,
        "validation_rmse": mv_ens["rmse"],
        "validation_mae": mv_ens["mae"],
        "validation_log_bias": mv_ens["log_bias"],
        "zero_pred_rate": mv_ens["zero_pred_rate"],
    })
    scoreboard_rows.append({
        "model": "gru_dl (TV3)",
        "family_type": "deep_learning_pending",
        "tuning_rmsle": None,
        "validation_rmsle": None,
        "kaggle_lb": None,
        "pct_improve_vs_b4_val": None,
        "pct_improve_vs_b4_tun": None,
        "validation_rmse": None,
        "validation_mae": None,
        "validation_log_bias": None,
        "zero_pred_rate": None,
    })

    # Log-error correlation matrix across 7 pillars
    y_log_val = np.log1p(y_val)
    err_mat = np.vstack([np.log1p(pillar_val[p]) - y_log_val for p in pillar_names])
    corr_mat = np.corrcoef(err_mat)
    error_corr = {
        pillar_names[i]: {pillar_names[j]: round(float(corr_mat[i, j]), 5) for j in range(len(pillar_names))}
        for i in range(len(pillar_names))
    }

    scoreboard = {
        "validation_origin": "2017-07-30",
        "tuning_origin": "2017-07-14",
        "n_rows_per_stage": len(fc_val),
        "models": scoreboard_rows,
        "calibration_audit": calibration_audit,
        "pillar_error_correlation_validation": error_corr,
        "runtimes_sec": {
            "tuning_total": tun_summary.get("total_runtime_sec"),
            "validation_total": val_summary.get("total_runtime_sec"),
        },
    }
    (args.report_dir / "scoreboard.json").write_text(
        json.dumps(scoreboard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print("Saved scoreboard.json", flush=True)

    # Multi-dimensional Error Analysis on validation (and tuning cross-check)
    eval_val = fc_val.merge(lb_val[["id", "sales"]], on="id", how="left", validate="one_to_one")
    model_preds_val = {
        "B4_baseline": base_val["B4_same_weekday_arith_28d"].to_numpy(dtype=np.float64),
        "B6_baseline": base_val["B6_same_weekday_log1p_56d_nohol_zero"].to_numpy(dtype=np.float64),
        "xgboost_global": pillar_val["xgboost_global"],
        "lightgbm_global": pillar_val["lightgbm_global"],
        "catboost_ctr_d8": pillar_val["catboost_ctr_d8"],
        "catboost_onehot_d8": pillar_val["catboost_onehot_d8"],
        "ensemble": ens_val,
    }
    err_val_report = run_error_analysis(eval_val, model_preds_val, primary_model="ensemble")

    eval_tun = fc_tun.merge(lb_tun[["id", "sales"]], on="id", how="left", validate="one_to_one")
    model_preds_tun = {
        "B4_baseline": base_tun["B4_same_weekday_arith_28d"].to_numpy(dtype=np.float64),
        "ensemble": ens_tun,
    }
    err_tun_report = run_error_analysis(eval_tun, model_preds_tun, primary_model="ensemble")
    err_payload = {
        "validation": err_val_report,
        "tuning_summary": {
            "overall_rmsle": err_tun_report["overall_rmsle"],
            "zero_diagnostics": err_tun_report["zero_diagnostics"],
            "top_10_families": err_tun_report["by_dimension"]["family"][:10],
            "by_horizon": err_tun_report["by_dimension"]["horizon"],
            "worst_10_series": err_tun_report["worst_15_series"][:10],
        },
    }
    (args.report_dir / "error_analysis.json").write_text(
        json.dumps(err_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print("Saved error_analysis.json", flush=True)

    # Exact Native TreeSHAP on all 28,512 validation rows for XGBoost, LightGBM, CatBoost CTR
    saved_models_root = args.models_dir / "saved_models" / "validation"
    shap_bundles: dict[str, dict] = {}
    shap_summaries: dict[str, dict] = {}
    for m_art in ("xgboost_global", "lightgbm_global", "catboost_ctr_d8"):
        m_dir = saved_models_root / m_art
        if not m_dir.is_dir():
            raise SystemExit(f"Missing saved model directory for SHAP: {m_dir}")
        t_s = time.perf_counter()
        print(f"Computing exact native TreeSHAP on {len(fc_val):,} rows for {m_art} ...", flush=True)
        bundle = compute_native_treeshap(m_dir, fc_val)
        summ = summarize_shap_results(bundle, fc_val)
        shap_bundles[m_art] = bundle
        shap_summaries[m_art] = summ
        print(
            f"  {m_art}: max_additivity_err={bundle['max_additivity_error']:.2e} "
            f"({time.perf_counter()-t_s:.1f}s)",
            flush=True,
        )

    shap_json_payload = {
        k: {key: val for key, val in v.items() if key != "all_features_shap"}
        for k, v in shap_summaries.items()
    }
    (args.report_dir / "shap_summary.json").write_text(
        json.dumps(shap_json_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    # Save full 189-feature table separately for reference
    (args.report_dir / "shap_all_189_features.json").write_text(
        json.dumps({k: v["all_features_shap"] for k, v in shap_summaries.items()}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Saved shap_summary.json and shap_all_189_features.json", flush=True)

    # Figures
    eval_val_fig = eval_val.copy()
    eval_val_fig["B4_baseline"] = model_preds_val["B4_baseline"]
    eval_val_fig["ensemble"] = ens_val
    panel_df = pd.read_parquet(args.panel)
    panel_df["date"] = pd.to_datetime(panel_df["date"])
    saved_figs = save_tv4_figures(
        figures_dir=args.figures_dir,
        scoreboard=scoreboard,
        error_report=err_val_report,
        eval_frame=eval_val_fig,
        panel_df=panel_df,
        pillar_preds_val=pillar_val,
        shap_summaries=shap_summaries,
        shap_bundles=shap_bundles,
    )
    print(f"Generated {len(saved_figs)} TV4 figures in {args.figures_dir} (total elapsed={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
