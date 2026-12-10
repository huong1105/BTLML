"""Run TV4 Deep Learning evaluation, GBDT+DL OOS blending audit, DL XAI, and update TV4 reports/figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from store_sales.ml_models import blend_log1p, postprocess_predictions  # noqa: E402
from store_sales.tv4_dl_eval import (  # noqa: E402
    BRANCH_KEYS,
    BRANCH_NAMES,
    grid_log1p_to_id_frame,
    load_tv3_notebook_namespace,
    run_dl_xai_suite,
    save_tv4_dl_figures,
    train_attention_with_model,
    train_blend_net_and_extract,
    train_or_load_v13_branches,
)
from store_sales.tv4_eval import (  # noqa: E402
    compute_metrics_bundle,
    rmsle,
    run_error_analysis,
    validate_prediction_contract,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=ROOT / "store_sales_v14_deep.ipynb")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--features-root", type=Path, default=ROOT / "data/processed/features_step5_v6_clean")
    parser.add_argument("--v6-dir", type=Path, default=ROOT / "outputs/models/v6_clean")
    parser.add_argument("--baselines-dir", type=Path, default=ROOT / "outputs/baseline")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/models/v14_deep")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/tv4")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "outputs/figures/tv4")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--include-test", action="store_true", help="Also train fold_0 (test 2017-08-16..31).")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel fold worker processes.")
    parser.add_argument("--single-fold", type=int, default=None, help="Internal worker mode: train only one fold offset.")
    return parser.parse_args()


def _load_stage(features_root: Path, stage: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    fc = pd.read_parquet(features_root / stage / "features.parquet").sort_values("id").reset_index(drop=True)
    lb = pd.read_parquet(features_root / stage / "labels.parquet").sort_values("id").reset_index(drop=True)
    if not fc["id"].equals(lb["id"]):
        raise ValueError(f"ID mismatch in {stage}")
    fc["date"] = pd.to_datetime(fc["date"])
    return fc, lb


def _grid_blend_audit(
    y_tun: np.ndarray,
    gbdt_tun: np.ndarray,
    dl_tun: np.ndarray,
    y_val: np.ndarray,
    gbdt_val: np.ndarray,
    dl_val: np.ndarray,
    w_grid: np.ndarray,
) -> dict:
    curve = []
    best_tun_w = 0.0
    best_tun_rmsle = float("inf")
    best_val_w = 0.0
    best_val_rmsle = float("inf")

    for w in w_grid:
        w_f = float(round(w, 4))
        p_t = blend_log1p([gbdt_tun, dl_tun], [1.0 - w_f, w_f])
        p_v = blend_log1p([gbdt_val, dl_val], [1.0 - w_f, w_f])
        r_t = rmsle(y_tun, p_t)
        r_v = rmsle(y_val, p_v)
        curve.append({"w_dl": w_f, "tuning_rmsle": round(r_t, 6), "validation_rmsle": round(r_v, 6)})
        if r_t < best_tun_rmsle:
            best_tun_rmsle = r_t
            best_tun_w = w_f
        if r_v < best_val_rmsle:
            best_val_rmsle = r_v
            best_val_w = w_f

    oos_val_pred = blend_log1p([gbdt_val, dl_val], [1.0 - best_tun_w, best_tun_w])
    oos_tun_pred = blend_log1p([gbdt_tun, dl_tun], [1.0 - best_tun_w, best_tun_w])
    gbdt_val_rmsle = rmsle(y_val, gbdt_val)
    oos_val_metrics = compute_metrics_bundle(y_val, oos_val_pred)
    oos_tun_metrics = compute_metrics_bundle(y_tun, oos_tun_pred)

    return {
        "tuning_optimal_w_dl": best_tun_w,
        "tuning_optimal_rmsle": round(best_tun_rmsle, 6),
        "oos_validation_rmsle": round(oos_val_metrics["rmsle"], 6),
        "oos_delta_vs_gbdt_val": round(oos_val_metrics["rmsle"] - gbdt_val_rmsle, 6),
        "oos_validation_metrics": oos_val_metrics,
        "oos_tuning_metrics": oos_tun_metrics,
        "oracle_validation_w_dl": best_val_w,
        "oracle_validation_rmsle": round(best_val_rmsle, 6),
        "oracle_delta_vs_gbdt_val": round(best_val_rmsle - gbdt_val_rmsle, 6),
        "curve": curve,
    }


def _select_local_cases(eval_val: pd.DataFrame, lgb_pred: np.ndarray) -> list[tuple[str, int]]:
    df_c = eval_val[["id", "date", "store_nbr", "family", "sales", "onpromotion"]].copy()
    df_c["abs_log_err"] = np.abs(np.log1p(np.maximum(lgb_pred, 0.0)) - np.log1p(df_c["sales"]))
    specs: list[tuple[str, int]] = []
    c1 = df_c.loc[(df_c["sales"] > 500) & (df_c["abs_log_err"] < 0.08)]
    specs.append(("Accurate High-Volume Staple", int(c1.index[0]) if len(c1) else 0))
    c2 = df_c.loc[(df_c["date"] == pd.Timestamp("2017-08-11")) & (df_c["sales"] > 100)]
    specs.append(("2017-08-11 National Holiday", int(c2.index[0]) if len(c2) else 1))
    c3 = df_c.loc[(df_c["onpromotion"] >= 20) & (df_c["sales"] > 50)]
    specs.append(("Major Promotion Surge", int(c3.sort_values("onpromotion", ascending=False).index[0]) if len(c3) else 2))
    c4 = df_c.loc[df_c["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES"]
    specs.append(("Worst SCHOOL AND OFFICE Row", int(c4.sort_values("abs_log_err", ascending=False).index[0]) if len(c4) else int(df_c["abs_log_err"].idxmax())))
    return specs


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    # Internal single-fold worker mode for parallel training across folds
    if args.single_fold is not None:
        fold_path = args.out_dir / f"fold_{args.single_fold}.npz"
        print(f"[worker fold_{args.single_fold}] Loading TV3 notebook on {args.device} ...", flush=True)
        ns_w = load_tv3_notebook_namespace(args.notebook, args.data_dir, device_str=args.device)
        _, timings_w = train_or_load_v13_branches(ns_w, fold_path, offsets=(int(args.single_fold),))
        (args.out_dir / f"fold_{args.single_fold}_timing.json").write_text(
            json.dumps(timings_w, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[worker fold_{args.single_fold}] Finished in {time.perf_counter() - t0:.1f}s", flush=True)
        return

    fc_tun, lb_tun = _load_stage(args.features_root, "tuning")
    fc_val, lb_val = _load_stage(args.features_root, "validation")
    y_tun = lb_tun["sales"].to_numpy(dtype=np.float64)
    y_val = lb_val["sales"].to_numpy(dtype=np.float64)

    base_tun = pd.read_parquet(args.baselines_dir / "tuning_extended_baselines.parquet")
    base_val = pd.read_parquet(args.baselines_dir / "validation_extended_baselines.parquet")
    b4_tun_rmsle = rmsle(y_tun, base_tun["B4_same_weekday_arith_28d"].to_numpy())
    b4_val_rmsle = rmsle(y_val, base_val["B4_same_weekday_arith_28d"].to_numpy())

    # Load cached v6 Clean GBDT predictions
    ens_tun = validate_prediction_contract(
        pd.read_parquet(args.v6_dir / "tuning_ensemble_predictions.parquet"), fc_tun["id"], name="v6_ens_tun"
    )["sales_pred"].to_numpy(dtype=np.float64)
    ens_val = validate_prediction_contract(
        pd.read_parquet(args.v6_dir / "validation_ensemble_predictions.parquet"), fc_val["id"], name="v6_ens_val"
    )["sales_pred"].to_numpy(dtype=np.float64)

    gbdt_pillars_val: dict[str, np.ndarray] = {}
    for pname in ("xgboost_global", "lightgbm_global", "catboost_ctr_d8", "catboost_onehot_d8"):
        raw_p = validate_prediction_contract(
            pd.read_parquet(args.v6_dir / f"validation_{pname}_predictions.parquet"), fc_val["id"], name=pname
        )["sales_pred"].to_numpy(dtype=np.float64)
        gbdt_pillars_val[pname] = postprocess_predictions(fc_val, raw_p)

    # Parallel fan-out for any missing v13 folds BEFORE loading main namespace
    offsets = (364, 64, 48, 32, 16, 0) if args.include_test else (364, 64, 48, 32, 16)
    eval_offsets = (32, 16, 0) if args.include_test else (32, 16)
    cache_path = args.out_dir / "v13_neural_forecasts.npz"

    existing_folds: dict[int, np.ndarray] = {}
    need_rewrite_cache = False
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as loaded:
            for k in loaded.files:
                if k.startswith("fold_"):
                    existing_folds[int(k.split("_", 1)[1])] = loaded[k].astype(np.float32)
    for off in offsets:
        fp = args.out_dir / f"fold_{off}.npz"
        if off not in existing_folds and fp.is_file():
            with np.load(fp, allow_pickle=False) as lf:
                if f"fold_{off}" in lf.files:
                    existing_folds[off] = lf[f"fold_{off}"].astype(np.float32)
                    need_rewrite_cache = True

    missing_offsets = [off for off in offsets if off not in existing_folds]
    parallel_timings: dict[str, dict] = {}
    if missing_offsets and args.workers > 1:
        print(f"Spawning up to {args.workers} parallel GPU workers for missing folds: {missing_offsets}", flush=True)
        pending = list(missing_offsets)
        running: list[tuple[int, subprocess.Popen]] = []
        while pending or running:
            while pending and len(running) < args.workers:
                off = pending.pop(0)
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--notebook", str(args.notebook),
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(args.out_dir),
                    "--device", args.device,
                    "--single-fold", str(off),
                ]
                proc = subprocess.Popen(cmd)
                running.append((off, proc))
                print(f"  Launched worker pid={proc.pid} for fold_{off}", flush=True)
            still: list[tuple[int, subprocess.Popen]] = []
            for off, proc in running:
                rc = proc.poll()
                if rc is None:
                    still.append((off, proc))
                elif rc != 0:
                    for _, p2 in running:
                        if p2.poll() is None:
                            p2.terminate()
                    raise RuntimeError(f"Worker for fold_{off} failed with exit code {rc}")
                else:
                    print(f"  Worker fold_{off} completed cleanly.", flush=True)
                    with np.load(args.out_dir / f"fold_{off}.npz", allow_pickle=False) as lf:
                        existing_folds[off] = lf[f"fold_{off}"].astype(np.float32)
                    need_rewrite_cache = True
                    tf = args.out_dir / f"fold_{off}_timing.json"
                    if tf.is_file():
                        parallel_timings.update(json.loads(tf.read_text(encoding="utf-8")))
            running = still
            if running:
                time.sleep(2.0)

    if existing_folds and (need_rewrite_cache or not cache_path.is_file()):
        tmp_c = cache_path.with_name(cache_path.stem + "_tmp.npz")
        np.savez_compressed(tmp_c, **{f"fold_{k}": v for k, v in sorted(existing_folds.items())})
        tmp_c.replace(cache_path)

    # 1. Load TV3 notebook namespace (feature engineering + model classes)
    print(f"Loading TV3 notebook {args.notebook.name} (device={args.device}) ...", flush=True)
    ns = load_tv3_notebook_namespace(args.notebook, args.data_dir, device_str=args.device)
    print(f"TV3 namespace ready on device={ns['_resolved_device']} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Load/train any remaining v13 folds & bind components()
    folds, branch_timings = train_or_load_v13_branches(ns, cache_path, offsets=offsets)
    branch_timings = {**parallel_timings, **branch_timings}

    # 3. Train BlendNet gating network on [364, 64, 48] and extract predictions + gating weights
    print("Training TV3 BlendNet gating network on folds [364, 64, 48] ...", flush=True)
    blend_net, blend_outputs = train_blend_net_and_extract(
        ns,
        train_offsets=(364, 64, 48),
        eval_offsets=eval_offsets,
        save_path=args.out_dir / "blend_net.pt",
    )

    # 4. Train HistoricalAttention (v14) on tuning (offset=32) & validation (offset=16)
    print("Training TV3 HistoricalAttention (v14) on tuning (2017-07-15) ...", flush=True)
    att_tun = train_attention_with_model(
        ns,
        cutoff=int(ns["test_origin"]) - 32,
        steps=1800,
        seed=1414,
        save_path=args.out_dir / "attention_tuning.pt",
    )
    print(f"  tuning HistoricalAttention done in {att_tun['runtime_sec']:.1f}s", flush=True)

    print("Training TV3 HistoricalAttention (v14) on validation (2017-07-31) ...", flush=True)
    att_val = train_attention_with_model(
        ns,
        cutoff=int(ns["test_origin"]) - 16,
        steps=1800,
        seed=1414,
        save_path=args.out_dir / "attention_validation.pt",
    )
    print(f"  validation HistoricalAttention done in {att_val['runtime_sec']:.1f}s", flush=True)

    # 5. Compute TV3 v14 exact per-family weights fit on tuning (offset=32) + diagnostic scalar weight
    v13_tun_grid = blend_outputs[32]["v13_final_log1p"]
    v13_val_grid = blend_outputs[16]["v13_final_log1p"]
    att_tun_grid = att_tun["final_log1p"]
    att_val_grid = att_val["final_log1p"]
    truth_tun_grid = ns["log_y"][int(ns["test_origin"]) - 32 : int(ns["test_origin"]) - 16].T

    v14_family_weights = ns["choose_weights"](v13_tun_grid, att_tun_grid, truth_tun_grid)
    v14_tun_grid = ns["combine"](v13_tun_grid, att_tun_grid, v14_family_weights)
    v14_val_grid = ns["combine"](v13_val_grid, att_val_grid, v14_family_weights)

    # Diagnostic global scalar weight fit on tuning (testing whether per-family 33 weights overfit tuning)
    diff_t = att_tun_grid - v13_tun_grid
    err_t = truth_tun_grid - v13_tun_grid
    w_scalar_v14 = float(np.clip(np.mean(diff_t * err_t) / max(1e-6, float(np.mean(diff_t ** 2))), 0.0, 0.65))
    v14_scalar_tun_grid = v13_tun_grid + w_scalar_v14 * (att_tun_grid - v13_tun_grid)
    v14_scalar_val_grid = v13_val_grid + w_scalar_v14 * (att_val_grid - v13_val_grid)

    # 6. Convert all DL grids to contract-validated (id, sales_pred) aligned to fc_tun & fc_val
    dl_preds_tun: dict[str, np.ndarray] = {}
    dl_preds_val: dict[str, np.ndarray] = {}

    def _register(key: str, grid_t: np.ndarray, grid_v: np.ndarray, save_parquet: bool = False) -> None:
        df_t = grid_log1p_to_id_frame(ns, 32, grid_t, fc_tun, name=f"tun_{key}")
        df_v = grid_log1p_to_id_frame(ns, 16, grid_v, fc_val, name=f"val_{key}")
        dl_preds_tun[key] = df_t["sales_pred"].to_numpy(dtype=np.float64)
        dl_preds_val[key] = df_v["sales_pred"].to_numpy(dtype=np.float64)
        if save_parquet:
            df_t.to_parquet(args.out_dir / f"tuning_{key}_predictions.parquet", index=False)
            df_v.to_parquet(args.out_dir / f"validation_{key}_predictions.parquet", index=False)

    for bi, bkey in enumerate(BRANCH_KEYS):
        _register(bkey, folds[32][:, :, bi], folds[16][:, :, bi], save_parquet=True)

    _register("dl_v13_uniform_raw", folds[32].mean(axis=-1), folds[16].mean(axis=-1))
    _register("dl_v13_blendnet_raw", blend_outputs[32]["post_stages"]["raw"], blend_outputs[16]["post_stages"]["raw"])
    _register("dl_v13_after_gap_repair", blend_outputs[32]["post_stages"]["after_gap_repair"], blend_outputs[16]["post_stages"]["after_gap_repair"])
    _register("dl_v13_after_inactive_zero", blend_outputs[32]["post_stages"]["after_inactive_zero"], blend_outputs[16]["post_stages"]["after_inactive_zero"])
    _register("dl_v13_neural_blend", v13_tun_grid, v13_val_grid, save_parquet=True)
    _register("dl_v14_attention_raw", att_tun["raw_avg_log1p"], att_val["raw_avg_log1p"])
    _register("dl_v14_attention_only", att_tun_grid, att_val_grid, save_parquet=True)
    _register("dl_v14_deep_ensemble", v14_tun_grid, v14_val_grid, save_parquet=True)
    _register("dl_v14_global_weight_oos", v14_scalar_tun_grid, v14_scalar_val_grid)

    # Print quick verification vs TV3's notebook printout
    print("\n=== Reproduced TV3 Deep Learning RMSLE ===", flush=True)
    for k in (
        *BRANCH_KEYS,
        "dl_v13_uniform_raw",
        "dl_v13_blendnet_raw",
        "dl_v13_neural_blend",
        "dl_v14_attention_only",
        "dl_v14_deep_ensemble",
        "dl_v14_global_weight_oos",
    ):
        print(f"  {k:30s} | tuning={rmsle(y_tun, dl_preds_tun[k]):.6f} | val={rmsle(y_val, dl_preds_val[k]):.6f}", flush=True)

    # 7. GBDT + Deep Learning Out-of-Sample Blend Audit
    w_grid = np.linspace(0.0, 1.0, 101)
    blend_v13 = _grid_blend_audit(y_tun, ens_tun, dl_preds_tun["dl_v13_neural_blend"], y_val, ens_val, dl_preds_val["dl_v13_neural_blend"], w_grid)
    blend_v14 = _grid_blend_audit(y_tun, ens_tun, dl_preds_tun["dl_v14_deep_ensemble"], y_val, ens_val, dl_preds_val["dl_v14_deep_ensemble"], w_grid)
    blend_att = _grid_blend_audit(y_tun, ens_tun, dl_preds_tun["dl_v14_attention_only"], y_val, ens_val, dl_preds_val["dl_v14_attention_only"], w_grid)

    w_star = blend_v13["tuning_optimal_w_dl"]
    gbdt_dl_oos_tun = blend_log1p([ens_tun, dl_preds_tun["dl_v13_neural_blend"]], [1.0 - w_star, w_star])
    gbdt_dl_oos_val = blend_log1p([ens_val, dl_preds_val["dl_v13_neural_blend"]], [1.0 - w_star, w_star])
    pd.DataFrame({"id": fc_tun["id"], "sales_pred": gbdt_dl_oos_tun}).to_parquet(
        args.out_dir / "tuning_gbdt_v6_plus_dl_v13_oos_blend_predictions.parquet", index=False
    )
    pd.DataFrame({"id": fc_val["id"], "sales_pred": gbdt_dl_oos_val}).to_parquet(
        args.out_dir / "validation_gbdt_v6_plus_dl_v13_oos_blend_predictions.parquet", index=False
    )

    print(
        f"\n=== GBDT v6 + DL v13 OOS Blend ===\n"
        f"  GBDT Ensemble v6: tuning={rmsle(y_tun, ens_tun):.6f} | val={rmsle(y_val, ens_val):.6f}\n"
        f"  OOS w* (fit on tuning) = {w_star:.2f} -> tuning={blend_v13['tuning_optimal_rmsle']:.6f} | "
        f"val={blend_v13['oos_validation_rmsle']:.6f} (delta={blend_v13['oos_delta_vs_gbdt_val']:+.6f})\n"
        f"  Oracle best on val: w={blend_v13['oracle_validation_w_dl']:.2f} -> val={blend_v13['oracle_validation_rmsle']:.6f} "
        f"(delta={blend_v13['oracle_delta_vs_gbdt_val']:+.6f})",
        flush=True,
    )

    # 8. Log-error correlation matrix across GBDT and DL models on validation
    y_log_val = np.log1p(y_val)
    corr_models = {
        "xgb_global": gbdt_pillars_val["xgboost_global"],
        "lgb_global": gbdt_pillars_val["lightgbm_global"],
        "cat_ctr": gbdt_pillars_val["catboost_ctr_d8"],
        "ensemble_v6": ens_val,
        "dl_campaign": dl_preds_val["dl_branch1_campaign_net"],
        "dl_peer": dl_preds_val["dl_branch2_peer_net"],
        "dl_chain": dl_preds_val["dl_branch3_chain_panel"],
        "dl_maskpromo": dl_preds_val["dl_branch4_missing_promo_net"],
        "dl_v13": dl_preds_val["dl_v13_neural_blend"],
        "dl_attn": dl_preds_val["dl_v14_attention_only"],
        "dl_v14": dl_preds_val["dl_v14_deep_ensemble"],
    }
    ck = list(corr_models.keys())
    err_mat = np.vstack([np.log1p(np.maximum(corr_models[m], 0.0)) - y_log_val for m in ck])
    c_mat = np.corrcoef(err_mat)
    gbdt_dl_corr = {ck[i]: {ck[j]: round(float(c_mat[i, j]), 5) for j in range(len(ck))} for i in range(len(ck))}

    # 9. Detailed GBDT vs DL Breakdown (33 families, Horizon 1..16, Holiday, Regime, Promo)
    eval_val = fc_val.merge(lb_val[["id", "sales"]], on="id", how="left", validate="one_to_one")
    eval_val["family"] = eval_val["family"].astype(str)

    fam_comp = []
    for fname, grp in eval_val.groupby("family", sort=True):
        idx = grp.index.to_numpy()
        yt = y_val[idx]
        r_gbdt = rmsle(yt, ens_val[idx])
        r_v13 = rmsle(yt, dl_preds_val["dl_v13_neural_blend"][idx])
        r_att = rmsle(yt, dl_preds_val["dl_v14_attention_only"][idx])
        r_v14 = rmsle(yt, dl_preds_val["dl_v14_deep_ensemble"][idx])
        r_bl = rmsle(yt, gbdt_dl_oos_val[idx])
        f_idx = list(ns["family_names"]).index(fname)
        fam_comp.append({
            "family": fname,
            "n_rows": int(len(idx)),
            "ensemble_v6": round(r_gbdt, 5),
            "dl_v13_neural_blend": round(r_v13, 5),
            "dl_v14_attention_only": round(r_att, 5),
            "dl_v14_deep_ensemble": round(r_v14, 5),
            "gbdt_dl_oos_blend": round(r_bl, 5),
            "v13_minus_gbdt": round(r_v13 - r_gbdt, 5),
            "blend_minus_gbdt": round(r_bl - r_gbdt, 5),
            "tv3_v14_family_weight": round(float(v14_family_weights[f_idx]), 4),
        })
    fam_comp.sort(key=lambda r: r["v13_minus_gbdt"])
    n_fams_v13_beats_gbdt = sum(1 for r in fam_comp if r["dl_v13_neural_blend"] < r["ensemble_v6"])
    n_fams_blend_beats_gbdt = sum(1 for r in fam_comp if r["gbdt_dl_oos_blend"] < r["ensemble_v6"])

    hor_comp = []
    for h_val in range(1, 17):
        idx = eval_val.index[eval_val["horizon"] == h_val].to_numpy()
        yt = y_val[idx]
        d_str = str(eval_val.loc[idx[0], "date"])[:10]
        is_hol = bool(eval_val.loc[idx, "is_holiday"].any())
        hor_comp.append({
            "horizon": int(h_val),
            "date": d_str,
            "is_holiday": is_hol,
            "ensemble_v6": round(rmsle(yt, ens_val[idx]), 5),
            "dl_v13_neural_blend": round(rmsle(yt, dl_preds_val["dl_v13_neural_blend"][idx]), 5),
            "dl_v14_attention_only": round(rmsle(yt, dl_preds_val["dl_v14_attention_only"][idx]), 5),
            "dl_v14_deep_ensemble": round(rmsle(yt, dl_preds_val["dl_v14_deep_ensemble"][idx]), 5),
            "gbdt_dl_oos_blend": round(rmsle(yt, gbdt_dl_oos_val[idx]), 5),
        })

    # Post-processing ablation table for TV3 v13
    post_ablation = []
    for label, key in [
        ("1. Uniform Mean (4 neural branches)", "dl_v13_uniform_raw"),
        ("2. BlendNet Softmax Gating (raw)", "dl_v13_blendnet_raw"),
        ("3. + Store Promo-Gap Repair", "dl_v13_after_gap_repair"),
        ("4. + 90d Inactive-Zero Rule", "dl_v13_after_inactive_zero"),
        ("5. + Clean Promo Floor (TV3 v13 final)", "dl_v13_neural_blend"),
    ]:
        mt = compute_metrics_bundle(y_tun, dl_preds_tun[key])
        mv = compute_metrics_bundle(y_val, dl_preds_val[key])
        post_ablation.append({
            "stage_label": label,
            "key": key,
            "tuning_rmsle": round(mt["rmsle"], 6),
            "validation_rmsle": round(mv["rmsle"], 6),
            "validation_log_bias": round(mv["log_bias"], 5),
        })

    # Build full DL scoreboard entries
    dl_model_specs = [
        ("dl_branch1_campaign_net", "deep_learning_branch", "TV3 Branch 1: CampaignNet (2-seed)"),
        ("dl_branch2_peer_net", "deep_learning_branch", "TV3 Branch 2: PeerNet"),
        ("dl_branch3_chain_panel", "deep_learning_branch", "TV3 Branch 3: ChainPanel (33-fam)"),
        ("dl_branch4_missing_promo_net", "deep_learning_branch", "TV3 Branch 4: MissingPromoNet"),
        ("dl_v13_neural_blend", "deep_learning_ensemble", "TV3 DL v13 (BlendNet)"),
        ("dl_v14_attention_only", "deep_learning_branch", "TV3 HistoricalAttention (4-head)"),
        ("dl_v14_deep_ensemble", "deep_learning_ensemble", "TV3 DL v14 (v13 + Attn)"),
        ("dl_v14_global_weight_oos", "deep_learning_diagnostic", "TV3 v14 Scalar Weight (TV4 diag)"),
    ]
    dl_scoreboard_rows = []
    for key, ftype, label in dl_model_specs:
        mt = compute_metrics_bundle(y_tun, dl_preds_tun[key])
        mv = compute_metrics_bundle(y_val, dl_preds_val[key])
        dl_scoreboard_rows.append({
            "model": key,
            "label": label,
            "family_type": ftype,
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

    # Add GBDT+DL OOS blend row
    mt_bl = compute_metrics_bundle(y_tun, gbdt_dl_oos_tun)
    mv_bl = compute_metrics_bundle(y_val, gbdt_dl_oos_val)
    blend_scoreboard_row = {
        "model": f"gbdt_v6_plus_dl_v13_oos_blend",
        "label": f"GBDT v6 + DL v13 OOS Blend (w={w_star:.2f})",
        "family_type": "hybrid_gbdt_dl_ensemble",
        "tuning_rmsle": mt_bl["rmsle"],
        "validation_rmsle": mv_bl["rmsle"],
        "kaggle_lb": None,
        "pct_improve_vs_b4_val": 100.0 * (b4_val_rmsle - mv_bl["rmsle"]) / b4_val_rmsle,
        "pct_improve_vs_b4_tun": 100.0 * (b4_tun_rmsle - mt_bl["rmsle"]) / b4_tun_rmsle,
        "validation_rmse": mv_bl["rmse"],
        "validation_mae": mv_bl["mae"],
        "validation_log_bias": mv_bl["log_bias"],
        "zero_pred_rate": mv_bl["zero_pred_rate"],
    }

    # Comparison bar data for Fig 10 Panel A
    comparison_bar_models = [
        {"label": "B4 Baseline (28d arith)", "validation_rmsle": round(b4_val_rmsle, 6), "category": "baseline"},
        {"label": "B6 Baseline (56d log nohol)", "validation_rmsle": round(rmsle(y_val, base_val["B6_same_weekday_log1p_56d_nohol_zero"].to_numpy()), 6), "category": "baseline"},
        {"label": "TV3 Branch 1: CampaignNet", "validation_rmsle": round(rmsle(y_val, dl_preds_val["dl_branch1_campaign_net"]), 6), "category": "dl_branch"},
        {"label": "TV3 Branch 2: PeerNet", "validation_rmsle": round(rmsle(y_val, dl_preds_val["dl_branch2_peer_net"]), 6), "category": "dl_branch"},
        {"label": "TV3 Branch 3: ChainPanel", "validation_rmsle": round(rmsle(y_val, dl_preds_val["dl_branch3_chain_panel"]), 6), "category": "dl_branch"},
        {"label": "TV3 Branch 4: MissingPromoNet", "validation_rmsle": round(rmsle(y_val, dl_preds_val["dl_branch4_missing_promo_net"]), 6), "category": "dl_branch"},
        {"label": "TV3 HistoricalAttention (4-head)", "validation_rmsle": round(rmsle(y_val, dl_preds_val["dl_v14_attention_only"]), 6), "category": "dl_branch"},
        {"label": "TV3 DL v14 (v13 + Attn)", "validation_rmsle": round(rmsle(y_val, dl_preds_val["dl_v14_deep_ensemble"]), 6), "category": "dl_ensemble"},
        {"label": "TV3 DL v13 (BlendNet)", "validation_rmsle": round(rmsle(y_val, dl_preds_val["dl_v13_neural_blend"]), 6), "category": "dl_ensemble"},
        {"label": "LightGBM Global (v6)", "validation_rmsle": round(rmsle(y_val, gbdt_pillars_val["lightgbm_global"]), 6), "category": "gbdt"},
        {"label": "CatBoost CTR (v6)", "validation_rmsle": round(rmsle(y_val, gbdt_pillars_val["catboost_ctr_d8"]), 6), "category": "gbdt"},
        {"label": "XGBoost Global (v6)", "validation_rmsle": round(rmsle(y_val, gbdt_pillars_val["xgboost_global"]), 6), "category": "gbdt"},
        {"label": "Ensemble v6 (7-Pillar GBDT)", "validation_rmsle": round(rmsle(y_val, ens_val), 6), "category": "gbdt"},
        {"label": f"GBDT v6 + DL v13 OOS (w={w_star:.2f})", "validation_rmsle": round(mv_bl["rmsle"], 6), "category": "hybrid"},
    ]

    # 10. Run Deep Learning XAI Suite on Validation
    print("\nRunning Deep Learning XAI Suite (4-head Attention, BlendNet Gating, 6-Pillar Permutation, Window Occlusion, Gradients, Local Cases) ...", flush=True)
    local_case_specs = _select_local_cases(eval_val, gbdt_pillars_val["lightgbm_global"])
    dl_xai = run_dl_xai_suite(
        ns=ns,
        attention_model=att_val["model"],
        val_blend_bundle=blend_outputs[16],
        fc_val=fc_val,
        y_val=y_val,
        gbdt_ens_val=ens_val,
        dl_v13_val=dl_preds_val["dl_v13_neural_blend"],
        dl_v14_val=dl_preds_val["dl_v14_deep_ensemble"],
        dl_att_val=dl_preds_val["dl_v14_attention_only"],
        blend_oos_val=gbdt_dl_oos_val,
        local_case_specs=local_case_specs,
    )

    dl_eval_payload = {
        "device_used": ns["_resolved_device"],
        "notebook_source": args.notebook.name,
        "tv3_notebook_reported_metrics": {
            "tuning_2017_07_15": {"v13": 0.380989, "v14": 0.379554},
            "validation_2017_07_31": {"v13": 0.387983, "v14": 0.392037},
        },
        "v14_weight_analysis": {
            "scalar_oos_weight_fit_on_tuning": round(w_scalar_v14, 5),
            "per_family_weights_mean": round(float(np.mean(v14_family_weights)), 4),
            "per_family_weights_min": round(float(np.min(v14_family_weights)), 4),
            "per_family_weights_max": round(float(np.max(v14_family_weights)), 4),
            "per_family_weights_by_family": {
                str(ns["family_names"][i]): round(float(v14_family_weights[i]), 4)
                for i in range(len(ns["family_names"]))
            },
        },
        "models": [*dl_scoreboard_rows, blend_scoreboard_row],
        "v13_postprocessing_ablation": post_ablation,
        "gbdt_vs_dl_error_correlation": gbdt_dl_corr,
        "gbdt_dl_blend": {
            "ensemble_v6_plus_v13": blend_v13,
            "ensemble_v6_plus_v14": blend_v14,
            "ensemble_v6_plus_attention": blend_att,
        },
        "gbdt_vs_dl_by_family": fam_comp,
        "n_families_v13_beats_gbdt": int(n_fams_v13_beats_gbdt),
        "n_families_blend_beats_gbdt": int(n_fams_blend_beats_gbdt),
        "gbdt_vs_dl_by_horizon": hor_comp,
        "comparison_bar_models": comparison_bar_models,
        "training_timings": {
            "v13_branches": branch_timings,
            "attention_tuning_sec": att_tun["runtime_sec"],
            "attention_validation_sec": att_val["runtime_sec"],
            "total_script_sec": round(time.perf_counter() - t0, 2),
        },
    }

    full_dl_report = {
        "evaluation": dl_eval_payload,
        "xai": dl_xai,
    }
    (args.report_dir / "dl_eval_and_xai.json").write_text(
        json.dumps(full_dl_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved reports/tv4/dl_eval_and_xai.json", flush=True)

    # 11. Update reports/tv4/scoreboard.json (replace pending placeholder with real TV3 DL models)
    sb_path = args.report_dir / "scoreboard.json"
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    keep_models = [
        m for m in sb["models"]
        if m.get("family_type") not in {
            "deep_learning_pending",
            "deep_learning_branch",
            "deep_learning_ensemble",
            "deep_learning_diagnostic",
            "hybrid_gbdt_dl_ensemble",
        }
    ]
    for r in [*dl_scoreboard_rows, blend_scoreboard_row]:
        keep_models.append({k: v for k, v in r.items() if k != "label"})
    sb["models"] = keep_models
    sb["gbdt_vs_dl_error_correlation_validation"] = gbdt_dl_corr
    sb["gbdt_dl_blend_audit"] = {
        "ensemble_v6_plus_v13": {k: v for k, v in blend_v13.items() if k != "curve"},
        "ensemble_v6_plus_v14": {k: v for k, v in blend_v14.items() if k != "curve"},
        "ensemble_v6_plus_attention": {k: v for k, v in blend_att.items() if k != "curve"},
    }
    sb_path.write_text(json.dumps(sb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Updated reports/tv4/scoreboard.json", flush=True)

    # 12. Update reports/tv4/error_analysis.json to include DL v13, DL v14, and GBDT+DL OOS blend
    ea_path = args.report_dir / "error_analysis.json"
    ea = json.loads(ea_path.read_text(encoding="utf-8"))
    model_preds_val_full = {
        "B4_baseline": base_val["B4_same_weekday_arith_28d"].to_numpy(dtype=np.float64),
        "B6_baseline": base_val["B6_same_weekday_log1p_56d_nohol_zero"].to_numpy(dtype=np.float64),
        "xgboost_global": gbdt_pillars_val["xgboost_global"],
        "lightgbm_global": gbdt_pillars_val["lightgbm_global"],
        "catboost_ctr_d8": gbdt_pillars_val["catboost_ctr_d8"],
        "catboost_onehot_d8": gbdt_pillars_val["catboost_onehot_d8"],
        "ensemble": ens_val,
        "dl_v13_neural_blend": dl_preds_val["dl_v13_neural_blend"],
        "dl_v14_deep_ensemble": dl_preds_val["dl_v14_deep_ensemble"],
        "gbdt_dl_oos_blend": gbdt_dl_oos_val,
    }
    ea["validation"] = run_error_analysis(eval_val, model_preds_val_full, primary_model="ensemble")
    ea["validation_dl_v13"] = run_error_analysis(eval_val, model_preds_val_full, primary_model="dl_v13_neural_blend")
    ea_path.write_text(json.dumps(ea, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Updated reports/tv4/error_analysis.json", flush=True)

    # 13. Generate Figs 10, 11, 12
    shap_sum = json.loads((args.report_dir / "shap_summary.json").read_text(encoding="utf-8"))
    saved_figs = save_tv4_dl_figures(
        figures_dir=args.figures_dir,
        dl_eval=dl_eval_payload,
        dl_xai=dl_xai,
        shap_lgb_pillars=shap_sum["lightgbm_global"]["six_pillars"],
    )
    print(f"Generated {len(saved_figs)} DL evaluation & XAI figures in {args.figures_dir}", flush=True)
    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
