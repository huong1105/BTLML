"""Train and evaluate the multi-paradigm XGBoost + LightGBM + CatBoost competition ensemble.

Pillars (config-driven, cutoff-safe features):
- Global Direct log1p : xgboost_global, lightgbm_global, catboost_global (multi-seed)
- Optional Tweedie    : xgboost_tweedie (raw sales Tweedie loss for intermittent demand)
- Optional Residual   : xgboost_residual, lightgbm_residual (holiday-clean EWM residual)
- Optional Hurdle     : xgboost_hurdle, lightgbm_hurdle, catboost_hurdle (P(Y>0) * E[log1p|Y>0])
- 33 Per-Family       : xgboost_family, lightgbm_family, catboost_family

Supports single-stage calibration (`validation`), multi-stage OOF calibration
(`--calibrate-only --oof-stages tuning validation`), and final `--stage test`
submission export (`submission_xgboost.csv`, `submission_lightgbm.csv`,
`submission_catboost.csv`, `submission_ensemble.csv`).
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from store_sales.ml_models import (  # noqa: E402
    aligned_predictions,
    blend_log1p,
    categories_from_train,
    feature_columns,
    fit_predict_horizon_buckets,
    fit_predict_hurdle,
    fit_predict_multi_seed,
    fit_predict_per_family,
    optimize_log1p_weights,
    postprocess_predictions,
    read_config,
    score_by_id,
    subgroup_metrics,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", type=Path, default=ROOT / "data/processed/features_step5")
    parser.add_argument("--stage", choices=("tuning", "validation", "test"), default="validation")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/models_competition.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/models/competition_step5")
    parser.add_argument("--weights-file", type=Path, default=None,
                        help="Optional path to calibrated/validation weights JSON when running --stage test")
    parser.add_argument("--sample-submission", type=Path, default=ROOT / "data/raw/sample_submission.csv")
    parser.add_argument("--log-period", type=int, default=200)
    parser.add_argument("--calibrate-only", action="store_true",
                        help="Fit joint ensemble weights across saved OOF predictions from --oof-stages")
    parser.add_argument("--oof-stages", nargs="+", default=["tuning", "validation"],
                        help="Stages to stack when --calibrate-only is set")
    parser.add_argument("--save-models", action="store_true",
                        help="Save seed-1 trained global models and metadata under output_dir/saved_models/stage")
    parser.add_argument("--pillars", nargs="+", default=None,
                        help="Optional subset of pillars to train and save predictions for")
    parser.add_argument("--assemble-only", action="store_true",
                        help="Load saved per-pillar predictions for --stage and run scoring/ensemble/submission")
    parser.add_argument("--single-seed", action="store_true",
                        help="Override multi-seed lists to run only config['random_state'] for faster tuning")
    return parser.parse_args()


def active_pillar_names(config: dict) -> list[str]:
    names: list[str] = []
    models_cfg = config.get("models", {})
    for m in ("xgboost", "lightgbm", "catboost"):
        if m in models_cfg:
            names.append(f"{m}_global")
    for v_name in config.get("catboost_variants", {}):
        if not v_name.startswith("catboost_"):
            raise ValueError(f"catboost_variants key {v_name!r} must start with 'catboost_'")
        names.append(v_name)
    tw_cfg = config.get("tweedie_models", {})
    if tw_cfg.get("enabled", False):
        for m in ("xgboost", "lightgbm", "catboost"):
            if m in tw_cfg:
                names.append(f"{m}_tweedie")
    res_cfg = config.get("residual_models", {})
    if res_cfg.get("enabled", False):
        for m in ("xgboost", "lightgbm", "catboost"):
            if m in res_cfg:
                names.append(f"{m}_residual")
    hur_cfg = config.get("hurdle_models", {})
    if hur_cfg.get("enabled", False):
        for m in ("xgboost", "lightgbm", "catboost"):
            if m in hur_cfg:
                names.append(f"{m}_hurdle")
    rec_cfg = config.get("recent_models", {})
    if rec_cfg.get("enabled", False):
        for m in ("xgboost", "lightgbm", "catboost"):
            if m in rec_cfg:
                names.append(f"{m}_recent")
    hor_cfg = config.get("horizon_models", {})
    if hor_cfg.get("enabled", False):
        for m in ("xgboost", "lightgbm", "catboost"):
            if m in hor_cfg:
                names.append(f"{m}_horizon")
    pf_cfg = config["per_family_models"] if "per_family_models" in config else models_cfg
    for m in ("xgboost", "lightgbm", "catboost"):
        if m in pf_cfg:
            names.append(f"{m}_family")
    return names


def write_submission(sample: pd.DataFrame, forecast_ids: np.ndarray,
                     predicted: np.ndarray, path: Path) -> None:
    by_id = pd.DataFrame({"id": forecast_ids, "sales": predicted})
    submission = sample[["id"]].merge(by_id, on="id", how="left", sort=False, validate="one_to_one")
    if submission["sales"].isna().any() or len(submission) != len(sample):
        raise ValueError("Predictions do not cover every sample submission ID")
    submission = submission[sample.columns]
    submission.to_csv(path, index=False)
    print(f"Saved submission: {path} (mean={submission['sales'].mean():.3f}, "
          f"zero%={(submission['sales']==0).mean()*100:.2f}%)", flush=True)


def calibrate_multi_stage(args, config: dict) -> None:
    pillar_names = active_pillar_names(config)
    shrinkage = float(config.get("prior_shrinkage", 0.08))
    actual_parts = []
    fc_parts = []
    pred_parts: dict[str, list[np.ndarray]] = {p: [] for p in pillar_names}

    for st in args.oof_stages:
        stage_dir = args.features_root / st
        fc = pd.read_parquet(stage_dir / "features.parquet").sort_values("id").reset_index(drop=True)
        lb = pd.read_parquet(stage_dir / "labels.parquet").sort_values("id").reset_index(drop=True)
        if not fc["id"].equals(lb["id"]):
            raise ValueError(f"ID mismatch between features and labels in stage {st}")
        fc_parts.append(fc)
        actual_parts.append(lb["sales"].to_numpy(dtype=np.float64))
        for p in pillar_names:
            pred_path = args.output_dir / f"{st}_{p}_predictions.parquet"
            if not pred_path.is_file():
                raise SystemExit(f"Missing OOF prediction file for calibration: {pred_path}")
            df_p = pd.read_parquet(pred_path).set_index("id").loc[fc["id"], "sales_pred"].to_numpy(dtype=np.float64)
            pred_parts[p].append(df_p)

    actual_all = np.concatenate(actual_parts)
    fc_all = pd.concat(fc_parts, ignore_index=True)
    stacked = {p: np.concatenate(pred_parts[p]) for p in pillar_names}

    xgb_pillars = [p for p in pillar_names if p.startswith("xgboost_")]
    lgb_pillars = [p for p in pillar_names if p.startswith("lightgbm_")]
    cat_pillars = [p for p in pillar_names if p.startswith("catboost_")]

    w_xgb = optimize_log1p_weights(actual_all, [stacked[p] for p in xgb_pillars], prior_shrinkage=shrinkage) if xgb_pillars else []
    w_lgb = optimize_log1p_weights(actual_all, [stacked[p] for p in lgb_pillars], prior_shrinkage=shrinkage) if lgb_pillars else []
    w_cat = optimize_log1p_weights(actual_all, [stacked[p] for p in cat_pillars], prior_shrinkage=shrinkage) if cat_pillars else []
    w_all = optimize_log1p_weights(actual_all, [stacked[p] for p in pillar_names], prior_shrinkage=shrinkage)

    def _rmsle(a: np.ndarray, p: np.ndarray) -> float:
        return float(np.sqrt(np.mean((np.log1p(np.maximum(p, 0.0)) - np.log1p(a)) ** 2)))

    pred_xgb = postprocess_predictions(fc_all, blend_log1p([stacked[p] for p in xgb_pillars], w_xgb)) if xgb_pillars else None
    pred_lgb = postprocess_predictions(fc_all, blend_log1p([stacked[p] for p in lgb_pillars], w_lgb)) if lgb_pillars else None
    pred_cat = postprocess_predictions(fc_all, blend_log1p([stacked[p] for p in cat_pillars], w_cat)) if cat_pillars else None
    pred_ens = postprocess_predictions(fc_all, blend_log1p([stacked[p] for p in pillar_names], w_all))

    print(f"\n=== Multi-Stage OOF Calibration ({' + '.join(args.oof_stages)}, {len(actual_all):,} rows) ===", flush=True)
    for p in pillar_names:
        pp = postprocess_predictions(fc_all, stacked[p])
        print(f"  {p:20s}: OOF RMSLE={_rmsle(actual_all, pp):.6f}", flush=True)
    if pred_xgb is not None:
        print(f"\n  Pure XGBoost ({len(xgb_pillars)} pillars, w={w_xgb}): OOF RMSLE={_rmsle(actual_all, pred_xgb):.6f}", flush=True)
    if pred_lgb is not None:
        print(f"  Pure LightGBM ({len(lgb_pillars)} pillars, w={w_lgb}): OOF RMSLE={_rmsle(actual_all, pred_lgb):.6f}", flush=True)
    if pred_cat is not None:
        print(f"  Pure CatBoost ({len(cat_pillars)} pillars, w={w_cat}): OOF RMSLE={_rmsle(actual_all, pred_cat):.6f}", flush=True)
    print(f"  Full Ensemble ({len(pillar_names)} pillars, w={w_all}): OOF RMSLE={_rmsle(actual_all, pred_ens):.6f}", flush=True)

    payload = {
        "source_stage": "+".join(args.oof_stages),
        "n_oof_rows": int(len(actual_all)),
        "pillar_names": pillar_names,
        "xgb_pillars": xgb_pillars,
        "lgb_pillars": lgb_pillars,
        "cat_pillars": cat_pillars,
        "weights_all": w_all,
        "weights_xgboost": w_xgb,
        "weights_lightgbm": w_lgb,
        "weights_catboost": w_cat,
        "oof_rmsle_ensemble": _rmsle(actual_all, pred_ens),
        "oof_rmsle_xgboost": _rmsle(actual_all, pred_xgb) if pred_xgb is not None else None,
        "oof_rmsle_lightgbm": _rmsle(actual_all, pred_lgb) if pred_lgb is not None else None,
        "oof_rmsle_catboost": _rmsle(actual_all, pred_cat) if pred_cat is not None else None,
    }
    out_path = args.weights_file or (args.output_dir / "calibrated_ensemble_weights.json")
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved calibrated multi-stage weights to {out_path}", flush=True)


def main():
    args = parse_args()
    config = read_config(args.config)
    if args.calibrate_only:
        calibrate_multi_stage(args, config)
        return

    stage_dir = args.features_root / args.stage
    train_path = stage_dir / "train.parquet"
    forecast_path = stage_dir / "features.parquet"
    labels_path = stage_dir / "labels.parquet"
    if not forecast_path.is_file():
        raise SystemExit(f"Missing input file: {forecast_path}")
    if not args.assemble_only and not train_path.is_file():
        raise SystemExit(f"Missing input file: {train_path}")

    pillar_names = active_pillar_names(config)
    total_pillars = len(pillar_names)
    if args.pillars is not None:
        unknown = [p for p in args.pillars if p not in pillar_names]
        if unknown:
            raise SystemExit(f"Unknown pillar(s) {unknown}; valid pillars: {pillar_names}")
        selected_pillars = set(args.pillars)
    else:
        selected_pillars = set(pillar_names)

    t_start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    forecast = pd.read_parquet(forecast_path)
    labels = pd.read_parquet(labels_path) if labels_path.is_file() else None
    if labels is not None and set(forecast["id"]) != set(labels["id"]):
        raise ValueError("Forecast feature IDs and label IDs do not match")

    pillar_preds: dict[str, np.ndarray] = {}
    top_features: dict[str, list] = {}

    if args.assemble_only:
        all_cols = [c for c in feature_columns(forecast, config)]
        dropped = [c for c in config.get("drop_features", []) if c in forecast.columns]
        print(f"Assembling {args.stage} from saved pillar predictions in {args.output_dir} ...", flush=True)
        for pname in pillar_names:
            pred_path = args.output_dir / f"{args.stage}_{pname}_predictions.parquet"
            if not pred_path.is_file():
                raise SystemExit(f"Missing saved pillar prediction file: {pred_path}")
            df_p = pd.read_parquet(pred_path).set_index("id").loc[forecast["id"], "sales_pred"]
            pillar_preds[pname] = df_p.to_numpy(dtype=np.float64)
            tf_path = args.output_dir / f"{args.stage}_{pname}_top_features.json"
            if tf_path.is_file():
                top_features[pname] = json.loads(tf_path.read_text(encoding="utf-8"))
    else:
        print(f"Loading {args.stage} datasets from {stage_dir} ...", flush=True)
        train = pd.read_parquet(train_path)
        print(f"Loaded train={len(train):,} rows, forecast={len(forecast):,} rows "
              f"({len(forecast.columns)} cols) in {time.perf_counter()-t_start:.1f}s", flush=True)

        # Normalize dtypes once in-place so prepare_features avoids duplicating multi-GB frames.
        all_cols = feature_columns(train, config)
        dropped = [c for c in config.get("drop_features", []) if c in train.columns]
        if dropped:
            print(f"Active model features: {len(all_cols)} (dropped {len(dropped)}: {dropped})", flush=True)
        cat_cols = [c for c in config["categorical_features"] if c in all_cols]
        cat_levels = categories_from_train(train, cat_cols)
        for c in cat_cols:
            train[c] = pd.Categorical(train[c], categories=cat_levels[c], ordered=False)
            forecast[c] = pd.Categorical(forecast[c], categories=cat_levels[c], ordered=False)
        for c in all_cols:
            if c in cat_cols:
                continue
            if pd.api.types.is_bool_dtype(train[c].dtype):
                train[c] = train[c].astype("uint8")
                forecast[c] = forecast[c].astype("uint8")
            elif pd.api.types.is_float_dtype(train[c].dtype) and train[c].dtype != np.float32:
                train[c] = train[c].astype("float32")
                forecast[c] = forecast[c].astype("float32")
        gc.collect()

        sr_filter = config.get("seasonal_recent_filter")
        if sr_filter and sr_filter.get("enabled", False):
            tr_dates = pd.to_datetime(train["date"])
            recent_cutoff = tr_dates.max() - pd.Timedelta(days=int(sr_filter.get("recent_days", 410)))
            hist_months = set(sr_filter.get("historical_months", [7, 8, 9]))
            keep_mask = (tr_dates >= recent_cutoff) | (tr_dates.dt.month.isin(hist_months))
            train = train.loc[keep_mask].reset_index(drop=True)
            gc.collect()
            print(f"Seasonal+Recent filter kept {len(train):,} rows", flush=True)

        global_seeds = config.get("global_seeds", [int(config.get("random_state", 42))])
        per_family_cfg = config["per_family_models"] if "per_family_models" in config else config.get("models", {})
        save_dir = (args.output_dir / "saved_models" / args.stage) if args.save_models else None
        step_no = 0

        # 1. Global Direct Models (XGBoost, LightGBM, CatBoost)
        models_cfg = config.get("models", {})
        for m_name in ("xgboost", "lightgbm", "catboost"):
            if m_name not in models_cfg:
                continue
            pname = f"{m_name}_global"
            step_no += 1
            if pname not in selected_pillars:
                continue
            m_seeds = [int(config.get("random_state", 42))] if args.single_seed else config.get(f"{m_name}_global_seeds", global_seeds)
            print(f"\n=== [{step_no}/{total_pillars}] Global Direct {m_name.upper()} (seeds={m_seeds}) ===", flush=True)
            t_m = time.perf_counter()
            pillar_preds[pname], top_features[pname] = fit_predict_multi_seed(
                m_name, config, train, forecast, seeds=m_seeds, log_period=args.log_period,
                save_dir=save_dir, artifact_name=pname,
            )
            print(f"  {pname} done in {time.perf_counter()-t_m:.1f}s", flush=True)

        # 1b. Named CatBoost Multi-Depth / Multi-Seed Global Variants
        for v_name, v_spec in config.get("catboost_variants", {}).items():
            step_no += 1
            if v_name not in selected_pillars:
                continue
            v_seeds = [int(config.get("random_state", 42))] if args.single_seed else v_spec.get("seeds", config.get("catboost_global_seeds", global_seeds))
            print(f"\n=== [{step_no}/{total_pillars}] CatBoost Variant {v_name} (seeds={v_seeds}) ===", flush=True)
            t_v = time.perf_counter()
            pillar_preds[v_name], top_features[v_name] = fit_predict_multi_seed(
                "catboost", config, train, forecast, seeds=v_seeds,
                params_override=v_spec["params"], log_period=args.log_period,
                save_dir=save_dir, artifact_name=v_name,
            )
            print(f"  {v_name} done in {time.perf_counter()-t_v:.1f}s", flush=True)

        # 2. Optional Tweedie-Loss Models (raw sales count/intermittent objective)
        tw_cfg = config.get("tweedie_models", {})
        if tw_cfg.get("enabled", False):
            for m_name in ("xgboost", "lightgbm", "catboost"):
                if m_name not in tw_cfg:
                    continue
                pname = f"{m_name}_tweedie"
                step_no += 1
                if pname not in selected_pillars:
                    continue
                tw_seeds = tw_cfg.get(f"{m_name}_seeds", tw_cfg.get("seeds", [int(config.get("random_state", 42))]))
                print(f"\n=== [{step_no}/{total_pillars}] Tweedie-Loss {m_name.upper()} (seeds={tw_seeds}) ===", flush=True)
                t_tw = time.perf_counter()
                pillar_preds[pname], top_features[pname] = fit_predict_multi_seed(
                    m_name, config, train, forecast, seeds=tw_seeds,
                    params_override=tw_cfg[m_name], raw_target=True, log_period=args.log_period,
                    save_dir=save_dir, artifact_name=pname,
                )
                print(f"  {pname} done in {time.perf_counter()-t_tw:.1f}s", flush=True)

        # 3. Optional Holiday-Clean Residual Target Models
        res_cfg = config.get("residual_models", {})
        if res_cfg.get("enabled", False):
            res_base = config.get("residual_base_column", "deseason_ewm_14d_nohol")
            for m_name in ("xgboost", "lightgbm", "catboost"):
                if m_name not in res_cfg:
                    continue
                pname = f"{m_name}_residual"
                step_no += 1
                if pname not in selected_pillars:
                    continue
                res_seeds = res_cfg.get(f"{m_name}_seeds", res_cfg.get("seeds", global_seeds))
                print(f"\n=== [{step_no}/{total_pillars}] Residual-Target {m_name.upper()} (base={res_base}, seeds={res_seeds}) ===", flush=True)
                t_r = time.perf_counter()
                pillar_preds[pname], top_features[pname] = fit_predict_multi_seed(
                    m_name, config, train, forecast, seeds=res_seeds,
                    params_override=res_cfg[m_name], residual_base_col=res_base, log_period=args.log_period,
                    save_dir=save_dir, artifact_name=pname,
                )
                print(f"  {pname} done in {time.perf_counter()-t_r:.1f}s", flush=True)

        # 4. Optional Two-Stage Bayes Hurdle Models (P(Y>0) * E[log1p(Y) | Y>0])
        hur_cfg = config.get("hurdle_models", {})
        if hur_cfg.get("enabled", False):
            for m_name in ("xgboost", "lightgbm", "catboost"):
                if m_name not in hur_cfg:
                    continue
                pname = f"{m_name}_hurdle"
                step_no += 1
                if pname not in selected_pillars:
                    continue
                print(f"\n=== [{step_no}/{total_pillars}] Two-Stage Hurdle {m_name.upper()} (P>0 * E[log1p|Y>0]) ===", flush=True)
                t_h = time.perf_counter()
                pillar_preds[pname] = fit_predict_hurdle(
                    m_name, config, train, forecast,
                    clf_params=hur_cfg[m_name]["classifier"],
                    reg_params=hur_cfg[m_name]["regressor"],
                    log_period=args.log_period,
                )
                print(f"  {pname} done in {time.perf_counter()-t_h:.1f}s", flush=True)

        # 5. Seasonal+Recent slice (recent_days + historical Jul/Aug/Sep) shared by recent, horizon, and per-family models
        rec_cfg = config.get("recent_models", {})
        hor_cfg = config.get("horizon_models", {})
        sr_candidates = (
            [f"{m}_recent" for m in ("xgboost", "lightgbm", "catboost") if rec_cfg.get("enabled", False) and m in rec_cfg]
            + [f"{m}_horizon" for m in ("xgboost", "lightgbm", "catboost") if hor_cfg.get("enabled", False) and m in hor_cfg]
            + [f"{m}_family" for m in ("xgboost", "lightgbm", "catboost") if m in per_family_cfg]
        )
        need_sr_stage = any(p in selected_pillars for p in sr_candidates)
        pf_sr = config.get("per_family_seasonal_recent_filter")
        if need_sr_stage and pf_sr and pf_sr.get("enabled", False):
            pf_dates = pd.to_datetime(train["date"])
            pf_recent = pf_dates.max() - pd.Timedelta(days=int(pf_sr.get("recent_days", 410)))
            pf_months = set(pf_sr.get("historical_months", [7, 8, 9]))
            pf_mask = (pf_dates >= pf_recent) | (pf_dates.dt.month.isin(pf_months))
            train = train.loc[pf_mask].reset_index(drop=True)
            del pf_dates, pf_mask
            gc.collect()
            print(f"\nSeasonal+Recent filter kept {len(train):,} rows", flush=True)

        pf_sw = config.get("per_family_sample_weighting")
        pf_config = {**config, "sample_weighting": pf_sw} if pf_sw is not None else config

        # 5a. Optional Recent-Regime Global Models (fast, focused on 2016-2017 + Jul-Sep)
        if rec_cfg.get("enabled", False):
            for m_name in ("xgboost", "lightgbm", "catboost"):
                if m_name not in rec_cfg:
                    continue
                pname = f"{m_name}_recent"
                step_no += 1
                if pname not in selected_pillars:
                    continue
                r_seeds = rec_cfg.get(f"{m_name}_seeds", rec_cfg.get("seeds", [int(config.get("random_state", 42))]))
                print(f"\n=== [{step_no}/{total_pillars}] Seasonal+Recent {m_name.upper()} (seeds={r_seeds}) ===", flush=True)
                t_rc = time.perf_counter()
                pillar_preds[pname], top_features[pname] = fit_predict_multi_seed(
                    m_name, pf_config, train, forecast, seeds=r_seeds,
                    params_override=rec_cfg[m_name], log_period=args.log_period,
                    save_dir=save_dir, artifact_name=pname,
                )
                print(f"  {pname} done in {time.perf_counter()-t_rc:.1f}s", flush=True)

        # 5b. Optional Horizon-Bucketed Models (e.g., Near h=1..7 vs Far h=8..16)
        if hor_cfg.get("enabled", False):
            buckets = [tuple(b) for b in hor_cfg.get("buckets", [[1, 7], [8, 16]])]
            for m_name in ("xgboost", "lightgbm", "catboost"):
                if m_name not in hor_cfg:
                    continue
                pname = f"{m_name}_horizon"
                step_no += 1
                if pname not in selected_pillars:
                    continue
                print(f"\n=== [{step_no}/{total_pillars}] Horizon-Bucketed {m_name.upper()} (buckets={buckets}) ===", flush=True)
                t_hb = time.perf_counter()
                pillar_preds[pname] = fit_predict_horizon_buckets(
                    m_name, pf_config, train, forecast, buckets,
                    params_override=hor_cfg[m_name], log_period=args.log_period,
                )
                print(f"  {pname} done in {time.perf_counter()-t_hb:.1f}s", flush=True)

        # 5c. Dedicated 33 Per-Family Models
        for m_name in ("xgboost", "lightgbm", "catboost"):
            if m_name not in per_family_cfg:
                continue
            pname = f"{m_name}_family"
            step_no += 1
            if pname not in selected_pillars:
                continue
            print(f"\n=== [{step_no}/{total_pillars}] 33 Per-Family {m_name.upper()} ===", flush=True)
            pillar_preds[pname] = fit_predict_per_family(
                m_name, pf_config, train, forecast, params_override=per_family_cfg[m_name],
            )

        del train
        gc.collect()

        for pname, pred in pillar_preds.items():
            aligned_predictions(forecast, pred).to_parquet(
                args.output_dir / f"{args.stage}_{pname}_predictions.parquet", index=False,
            )
            if pname in top_features:
                (args.output_dir / f"{args.stage}_{pname}_top_features.json").write_text(
                    json.dumps(top_features[pname], ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )

        if selected_pillars != set(pillar_names):
            print(f"\nSaved pillars {sorted(pillar_preds)} to {args.output_dir} "
                  f"(elapsed={time.perf_counter()-t_start:.1f}s). Run --assemble-only once all pillars finish.",
                  flush=True)
            return

    xgb_pillars = [p for p in pillar_names if p.startswith("xgboost_")]
    lgb_pillars = [p for p in pillar_names if p.startswith("lightgbm_")]
    cat_pillars = [p for p in pillar_names if p.startswith("catboost_")]
    shrinkage = float(config.get("prior_shrinkage", 0.08))
    weights_path = args.weights_file
    if weights_path is None:
        cal_path = args.output_dir / "calibrated_ensemble_weights.json"
        weights_path = cal_path if cal_path.is_file() else (args.output_dir / "validation_ensemble_weights.json")

    summary: dict = {
        "stage": args.stage,
        "forecast_rows": len(forecast),
        "n_features": len(all_cols),
        "dropped_features": dropped,
        "pillar_names": pillar_names,
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "top_features_gain_pct": top_features,
        "pillars": {},
    }

    if labels is not None:
        actual = labels.set_index("id").loc[forecast["id"], "sales"].to_numpy(dtype=np.float64)
        print(f"\n=== {args.stage.title()} Scoreboard ({total_pillars} Pillars) ===", flush=True)
        for pname in pillar_names:
            raw_score = score_by_id(labels, forecast, pillar_preds[pname])
            pp_pred = postprocess_predictions(forecast, pillar_preds[pname])
            pp_score = score_by_id(labels, forecast, pp_pred)
            summary["pillars"][pname] = {"raw": raw_score, "postprocessed": pp_score}
            print(f"  {pname:20s}: raw RMSLE={raw_score['rmsle']:.6f} | postproc RMSLE={pp_score['rmsle']:.6f}", flush=True)

        w_xgb = optimize_log1p_weights(actual, [pillar_preds[k] for k in xgb_pillars], prior_shrinkage=shrinkage) if xgb_pillars else []
        w_lgb = optimize_log1p_weights(actual, [pillar_preds[k] for k in lgb_pillars], prior_shrinkage=shrinkage) if lgb_pillars else []
        w_cat = optimize_log1p_weights(actual, [pillar_preds[k] for k in cat_pillars], prior_shrinkage=shrinkage) if cat_pillars else []
        w_all = optimize_log1p_weights(actual, [pillar_preds[k] for k in pillar_names], prior_shrinkage=shrinkage)

        pred_xgb = postprocess_predictions(forecast, blend_log1p([pillar_preds[k] for k in xgb_pillars], w_xgb)) if xgb_pillars else None
        pred_lgb = postprocess_predictions(forecast, blend_log1p([pillar_preds[k] for k in lgb_pillars], w_lgb)) if lgb_pillars else None
        pred_cat = postprocess_predictions(forecast, blend_log1p([pillar_preds[k] for k in cat_pillars], w_cat)) if cat_pillars else None
        pred_ens_raw = blend_log1p([pillar_preds[k] for k in pillar_names], w_all)
        pred_ens = postprocess_predictions(forecast, pred_ens_raw)

        s_xgb = score_by_id(labels, forecast, pred_xgb) if pred_xgb is not None else None
        s_lgb = score_by_id(labels, forecast, pred_lgb) if pred_lgb is not None else None
        s_cat = score_by_id(labels, forecast, pred_cat) if pred_cat is not None else None
        s_ens_raw = score_by_id(labels, forecast, pred_ens_raw)
        s_ens = score_by_id(labels, forecast, pred_ens)

        if s_xgb is not None:
            print(f"\n  Pure XGBoost ({len(xgb_pillars)} pillars, w={w_xgb})  : RMSLE={s_xgb['rmsle']:.6f}", flush=True)
        if s_lgb is not None:
            print(f"  Pure LightGBM ({len(lgb_pillars)} pillars, w={w_lgb}) : RMSLE={s_lgb['rmsle']:.6f}", flush=True)
        if s_cat is not None:
            print(f"  Pure CatBoost ({len(cat_pillars)} pillars, w={w_cat}) : RMSLE={s_cat['rmsle']:.6f}", flush=True)
        print(f"  {total_pillars}-Pillar Ensemble (raw, w={w_all})          : RMSLE={s_ens_raw['rmsle']:.6f}", flush=True)
        print(f"  {total_pillars}-Pillar Ensemble (+ zero post-processing)  : RMSLE={s_ens['rmsle']:.6f}", flush=True)

        weights_payload = {
            "source_stage": args.stage,
            "pillar_names": pillar_names,
            "xgb_pillars": xgb_pillars,
            "lgb_pillars": lgb_pillars,
            "cat_pillars": cat_pillars,
            "weights_all": w_all,
            "weights_xgboost": w_xgb,
            "weights_lightgbm": w_lgb,
            "weights_catboost": w_cat,
            "validation_rmsle_ensemble": s_ens["rmsle"],
            "validation_rmsle_xgboost": s_xgb["rmsle"] if s_xgb is not None else None,
            "validation_rmsle_lightgbm": s_lgb["rmsle"] if s_lgb is not None else None,
            "validation_rmsle_catboost": s_cat["rmsle"] if s_cat is not None else None,
        }
        (args.output_dir / f"{args.stage}_ensemble_weights.json").write_text(
            json.dumps(weights_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        aligned_predictions(forecast, pred_ens).to_parquet(
            args.output_dir / f"{args.stage}_ensemble_predictions.parquet", index=False,
        )
        merged_eval = forecast.merge(labels[["id", "sales"]], on="id", how="left", validate="one_to_one")
        (args.output_dir / f"{args.stage}_ensemble_subgroup_metrics.json").write_text(
            json.dumps(subgroup_metrics(merged_eval, pred_ens), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["xgboost_combined"] = s_xgb
        summary["lightgbm_combined"] = s_lgb
        summary["catboost_combined"] = s_cat
        summary["ensemble_raw"] = s_ens_raw
        summary["ensemble_postprocessed"] = s_ens
        summary["weights"] = weights_payload
    else:
        if weights_path.is_file():
            w_data = json.loads(weights_path.read_text(encoding="utf-8"))
            if w_data.get("pillar_names") == pillar_names:
                w_all = w_data["weights_all"]
                w_xgb = w_data.get("weights_xgboost", [])
                w_lgb = w_data.get("weights_lightgbm", [])
                w_cat = w_data.get("weights_catboost", [])
                print(f"\nLoaded calibrated ensemble weights from {weights_path}: {w_all}", flush=True)
            else:
                w_all = [1.0 / len(pillar_names)] * len(pillar_names)
                w_xgb = [1.0 / len(xgb_pillars)] * len(xgb_pillars) if xgb_pillars else []
                w_lgb = [1.0 / len(lgb_pillars)] * len(lgb_pillars) if lgb_pillars else []
                w_cat = [1.0 / len(cat_pillars)] * len(cat_pillars) if cat_pillars else []
                print(f"\nWeights pillar mismatch at {weights_path}; using uniform weights", flush=True)
        else:
            w_all = [1.0 / len(pillar_names)] * len(pillar_names)
            w_xgb = [1.0 / len(xgb_pillars)] * len(xgb_pillars) if xgb_pillars else []
            w_lgb = [1.0 / len(lgb_pillars)] * len(lgb_pillars) if lgb_pillars else []
            w_cat = [1.0 / len(cat_pillars)] * len(cat_pillars) if cat_pillars else []
            print(f"\nNo weights file found at {weights_path}; using uniform weights {w_all}", flush=True)

        pred_xgb = postprocess_predictions(forecast, blend_log1p([pillar_preds[k] for k in xgb_pillars], w_xgb)) if xgb_pillars else None
        pred_lgb = postprocess_predictions(forecast, blend_log1p([pillar_preds[k] for k in lgb_pillars], w_lgb)) if lgb_pillars else None
        pred_cat = postprocess_predictions(forecast, blend_log1p([pillar_preds[k] for k in cat_pillars], w_cat)) if cat_pillars else None
        pred_ens = postprocess_predictions(forecast, blend_log1p([pillar_preds[k] for k in pillar_names], w_all))

        if not args.sample_submission.is_file():
            raise SystemExit(f"Missing sample submission: {args.sample_submission}")
        sample = pd.read_csv(args.sample_submission)
        f_ids = forecast["id"].to_numpy()
        subs_written: dict[str, str] = {}
        if pred_xgb is not None:
            p = args.output_dir / "submission_xgboost.csv"
            write_submission(sample, f_ids, pred_xgb, p)
            subs_written["xgboost"] = str(p)
        if pred_lgb is not None:
            p = args.output_dir / "submission_lightgbm.csv"
            write_submission(sample, f_ids, pred_lgb, p)
            subs_written["lightgbm"] = str(p)
        if pred_cat is not None:
            p = args.output_dir / "submission_catboost.csv"
            write_submission(sample, f_ids, pred_cat, p)
            subs_written["catboost"] = str(p)
        if pred_cat is not None and (pred_xgb is not None or pred_lgb is not None):
            other_parts = [x for x in (pred_xgb, pred_lgb) if x is not None]
            other_avg = blend_log1p(other_parts, [1.0 / len(other_parts)] * len(other_parts))
            pred_cb_blend = postprocess_predictions(forecast, blend_log1p([pred_cat, other_avg], [0.65, 0.35]))
            p_cbb = args.output_dir / "submission_catboost_blend.csv"
            write_submission(sample, f_ids, pred_cb_blend, p_cbb)
            subs_written["catboost_blend"] = str(p_cbb)
        p_ens = args.output_dir / "submission_ensemble.csv"
        write_submission(sample, f_ids, pred_ens, p_ens)
        subs_written["ensemble"] = str(p_ens)
        aligned_predictions(forecast, pred_ens).to_parquet(
            args.output_dir / "test_ensemble_predictions.parquet", index=False,
        )
        summary["weights_used"] = {"all": w_all, "xgboost": w_xgb, "lightgbm": w_lgb, "catboost": w_cat}
        summary["submissions"] = subs_written

    summary_path = args.output_dir / f"{args.stage}_competition_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSummary written to {summary_path} (elapsed={time.perf_counter()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
