"""TV4 unified evaluation, extended baselines, multi-dimensional error analysis, and XAI (SHAP & GRU occlusion)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import evaluate_by_id, rmsle

SIX_PILLARS: tuple[str, ...] = (
    "1_Deseason_EWMA_Baseline",
    "2_Weekday_Target_Lags",
    "3_Promotions",
    "4_Sparsity_Zeros",
    "5_Store_Hierarchy_Transactions",
    "6_Calendar_Holidays_Payday_YoY",
)

PILLAR_LABELS_VI: dict[str, str] = {
    "1_Deseason_EWMA_Baseline": "1. Nền khử mùa vụ & EWMA",
    "2_Weekday_Target_Lags": "2. Hiệu ứng thứ & Lag cùng thứ",
    "3_Promotions": "3. Khuyến mãi (Promo)",
    "4_Sparsity_Zeros": "4. Độ thưa & Tỷ lệ số 0",
    "5_Store_Hierarchy_Transactions": "5. Cửa hàng, Cụm/Vùng & Giao dịch",
    "6_Calendar_Holidays_Payday_YoY": "6. Lịch, Lễ, Payday, YoY & Horizon",
}


# ---------------------------------------------------------------------------
# 1. Strict Prediction & Submission Validation
# ---------------------------------------------------------------------------

def validate_prediction_contract(
    pred_df: pd.DataFrame,
    expected_ids: pd.Series | np.ndarray,
    *,
    pred_col: str = "sales_pred",
    name: str = "prediction",
) -> pd.DataFrame:
    """Validate prediction DataFrame contract: exact IDs, finite, nonnegative."""
    if not isinstance(pred_df, pd.DataFrame) or "id" not in pred_df.columns or pred_col not in pred_df.columns:
        raise ValueError(f"{name}: DataFrame must contain ['id', {pred_col!r}]")
    exp = np.asarray(expected_ids)
    if len(pred_df) != len(exp):
        raise ValueError(f"{name}: row count {len(pred_df)} != expected {len(exp)}")
    if pred_df["id"].isna().any() or pred_df["id"].duplicated().any():
        raise ValueError(f"{name}: IDs contain nulls or duplicates")
    if set(pred_df["id"].to_numpy()) != set(exp):
        raise ValueError(f"{name}: IDs do not match expected IDs")
    vals = pd.to_numeric(pred_df[pred_col], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError(f"{name}: contains non-finite values")
    if (vals < 0).any():
        raise ValueError(f"{name}: contains negative predictions (min={vals.min():.6f})")
    aligned = pd.DataFrame({"id": exp}).merge(
        pred_df[["id", pred_col]], on="id", how="left", sort=False, validate="one_to_one",
    )
    return aligned


def compute_metrics_bundle(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute RMSLE, RMSE, MAE, log1p bias, and zero-prediction diagnostics."""
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    score_rmsle = rmsle(y, p)
    log_err = np.log1p(p) - np.log1p(y)
    return {
        "rmsle": float(score_rmsle),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(np.mean(np.abs(y - p))),
        "log_bias": float(np.mean(log_err)),
        "mean_pred": float(np.mean(p)),
        "zero_pred_rate": float(np.mean(p == 0.0)),
    }


# ---------------------------------------------------------------------------
# 2. Extended Baseline Ladder (B0 - B6)
# ---------------------------------------------------------------------------

def _window_history(panel: pd.DataFrame, origin: pd.Timestamp, days: int) -> pd.DataFrame:
    start = origin - pd.Timedelta(days=days - 1)
    mask = (
        panel["sales_observed"].to_numpy(dtype=bool)
        & (panel["date"] >= start)
        & (panel["date"] <= origin)
    )
    return panel.loc[mask, ["date", "store_nbr", "family", "sales", "is_national_holiday", "is_holiday"]].copy()


def run_extended_baselines(
    panel: pd.DataFrame,
    origin: str | pd.Timestamp,
    *,
    horizon_days: int = 16,
    labels_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Compute B0..B6 causal baselines for a fixed origin over the next `horizon_days`.

    Returns (wide predictions DataFrame with id, date, store_nbr, family, B0..B6,
             metrics dict keyed by baseline name if labels_df is provided).
    """
    origin = pd.Timestamp(origin)
    h_start = origin + pd.Timedelta(days=1)
    h_end = origin + pd.Timedelta(days=horizon_days)
    target = panel.loc[
        panel["date"].between(h_start, h_end),
        ["id", "date", "store_nbr", "family", "onpromotion", "is_holiday"],
    ].sort_values("id").reset_index(drop=True)
    if target.empty:
        raise ValueError(f"No rows in forecast horizon {h_start.date()}..{h_end.date()}")
    target["_dow"] = target["date"].dt.dayofweek

    hist56 = _window_history(panel, origin, 56)
    hist56["_dow"] = hist56["date"].dt.dayofweek
    hist28 = hist56.loc[hist56["date"] >= origin - pd.Timedelta(days=27)].copy()
    hist7 = hist56.loc[hist56["date"] >= origin - pd.Timedelta(days=6)].copy()

    # Inactive 90-day mask for B6 zero-thresholding
    hist90 = _window_history(panel, origin, 90)
    nz90 = (
        hist90.assign(_pos=(hist90["sales"] > 0).astype(int))
        .groupby(["store_nbr", "family"], observed=True, as_index=False)["_pos"]
        .sum()
        .rename(columns={"_pos": "_nz90"})
    )

    # B0: All zeros
    b0 = np.zeros(len(target), dtype=np.float64)

    # B1: Last observed day (origin)
    last_day = (
        hist7.loc[hist7["date"] == origin, ["store_nbr", "family", "sales"]]
        .rename(columns={"sales": "_b1"})
    )
    b1_df = target[["store_nbr", "family"]].merge(last_day, on=["store_nbr", "family"], how="left")
    b1 = b1_df["_b1"].fillna(0.0).to_numpy(dtype=np.float64)

    # B2: Seasonal naive (last 7 days same weekday)
    wk7 = (
        hist7.groupby(["store_nbr", "family", "_dow"], observed=True, as_index=False)["sales"]
        .mean()
        .rename(columns={"sales": "_b2"})
    )
    b2_df = target[["store_nbr", "family", "_dow"]].merge(wk7, on=["store_nbr", "family", "_dow"], how="left")
    b2 = b2_df["_b2"].fillna(pd.Series(b1)).to_numpy(dtype=np.float64)

    # B3: 28-day arithmetic mean per series
    m28 = (
        hist28.groupby(["store_nbr", "family"], observed=True, as_index=False)["sales"]
        .mean()
        .rename(columns={"sales": "_b3"})
    )
    b3_df = target[["store_nbr", "family"]].merge(m28, on=["store_nbr", "family"], how="left")
    b3 = b3_df["_b3"].fillna(0.0).to_numpy(dtype=np.float64)

    # B4: 28-day same-weekday arithmetic mean (official team baseline)
    wk28 = (
        hist28.groupby(["store_nbr", "family", "_dow"], observed=True, as_index=False)["sales"]
        .mean()
        .rename(columns={"sales": "_b4"})
    )
    b4_df = target[["store_nbr", "family", "_dow"]].merge(wk28, on=["store_nbr", "family", "_dow"], how="left")
    b4 = b4_df["_b4"].fillna(b3_df["_b3"]).fillna(0.0).to_numpy(dtype=np.float64)

    # B5: 28-day same-weekday geometric mean in log1p space (optimal for RMSLE)
    hist28_log = hist28.assign(_log=np.log1p(hist28["sales"]))
    m28_log = (
        hist28_log.groupby(["store_nbr", "family"], observed=True, as_index=False)["_log"]
        .mean()
        .rename(columns={"_log": "_m28_log"})
    )
    wk28_log = (
        hist28_log.groupby(["store_nbr", "family", "_dow"], observed=True, as_index=False)["_log"]
        .mean()
        .rename(columns={"_log": "_b5_log"})
    )
    b5_df = (
        target[["store_nbr", "family", "_dow"]]
        .merge(wk28_log, on=["store_nbr", "family", "_dow"], how="left")
        .merge(m28_log, on=["store_nbr", "family"], how="left")
    )
    b5 = np.maximum(np.expm1(b5_df["_b5_log"].fillna(b5_df["_m28_log"]).fillna(0.0).to_numpy(dtype=np.float64)), 0.0)

    # B6: 56-day holiday-masked same-weekday log1p mean + 90-day inactive zeroing
    nat_dates = hist56.loc[hist56["is_national_holiday"] == True, "date"].drop_duplicates()
    mask_dates = set(nat_dates)
    for d in nat_dates:
        mask_dates.add(d + pd.Timedelta(days=1))
        mask_dates.add(d + pd.Timedelta(days=2))
    # Also exclude store closed days (store sum == 0)
    st_sum = hist56.groupby(["date", "store_nbr"], observed=True)["sales"].sum()
    closed_keys = set(st_sum[st_sum <= 0].index)
    keep_56 = ~hist56["date"].isin(mask_dates) & ~pd.MultiIndex.from_frame(hist56[["date", "store_nbr"]]).isin(closed_keys)
    hist56_clean = hist56.loc[keep_56].assign(_log=np.log1p(hist56.loc[keep_56, "sales"]))
    m56_log = (
        hist56_clean.groupby(["store_nbr", "family"], observed=True, as_index=False)["_log"]
        .mean()
        .rename(columns={"_log": "_m56_log"})
    )
    wk56_log = (
        hist56_clean.groupby(["store_nbr", "family", "_dow"], observed=True, as_index=False)["_log"]
        .mean()
        .rename(columns={"_log": "_b6_log"})
    )
    b6_df = (
        target[["store_nbr", "family", "_dow", "onpromotion"]]
        .merge(wk56_log, on=["store_nbr", "family", "_dow"], how="left")
        .merge(m56_log, on=["store_nbr", "family"], how="left")
        .merge(nz90, on=["store_nbr", "family"], how="left")
    )
    b6 = np.maximum(np.expm1(b6_df["_b6_log"].fillna(b6_df["_m56_log"]).fillna(0.0).to_numpy(dtype=np.float64)), 0.0)
    dead90 = (b6_df["_nz90"].fillna(0).to_numpy() <= 0) & (b6_df["onpromotion"].to_numpy() == 0)
    b6[dead90] = 0.0

    preds = pd.DataFrame({
        "id": target["id"].to_numpy(),
        "date": target["date"],
        "store_nbr": target["store_nbr"],
        "family": target["family"],
        "B0_zero": b0,
        "B1_last_origin": b1,
        "B2_seasonal_naive_7d": b2,
        "B3_mean_28d": b3,
        "B4_same_weekday_arith_28d": b4,
        "B5_same_weekday_log1p_28d": b5,
        "B6_same_weekday_log1p_56d_nohol_zero": b6,
    })

    metrics: dict[str, dict[str, float]] = {}
    if labels_df is not None:
        aligned_lbl = labels_df.set_index("id").loc[preds["id"], "sales"].to_numpy(dtype=np.float64)
        for col in [c for c in preds.columns if c.startswith("B")]:
            evaluate_by_id(labels_df[["id", "sales"]], pd.DataFrame({"id": preds["id"], "sales_pred": preds[col]}))
            metrics[col] = compute_metrics_bundle(aligned_lbl, preds[col].to_numpy(dtype=np.float64))
    return preds, metrics


# ---------------------------------------------------------------------------
# 3. Multi-Dimensional Error Analysis
# ---------------------------------------------------------------------------

def _group_error_table(
    df: pd.DataFrame,
    group_col: str,
    model_cols: Sequence[str],
    *,
    primary_col: str = "ensemble",
    total_sle: float | None = None,
) -> pd.DataFrame:
    y = df["sales"].to_numpy(dtype=np.float64)
    p_main = df[primary_col].to_numpy(dtype=np.float64)
    sle_main = (np.log1p(p_main) - np.log1p(y)) ** 2
    if total_sle is None:
        total_sle = float(sle_main.sum()) or 1.0

    rows = []
    for key, idx in df.groupby(group_col, observed=True, sort=True).groups.items():
        pos = np.asarray(list(idx), dtype=np.int64)
        y_g = y[pos]
        p_g = p_main[pos]
        log_err = np.log1p(p_g) - np.log1p(y_g)
        sle_g = float(np.sum(log_err * log_err))
        row: dict[str, Any] = {
            group_col: str(key),
            "n_rows": int(len(pos)),
            "mean_actual": float(np.mean(y_g)),
            "zero_actual_rate": float(np.mean(y_g == 0.0)),
            "rmsle": float(np.sqrt(sle_g / len(pos))),
            "sle_share_pct": float(100.0 * sle_g / total_sle),
            "rmse": float(np.sqrt(np.mean((y_g - p_g) ** 2))),
            "mae": float(np.mean(np.abs(y_g - p_g))),
            "log_bias": float(np.mean(log_err)),
        }
        for mc in model_cols:
            if mc == primary_col:
                continue
            pm = df[mc].to_numpy(dtype=np.float64)[pos]
            row[f"rmsle_{mc}"] = float(np.sqrt(np.mean((np.log1p(pm) - np.log1p(y_g)) ** 2)))
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values("sle_share_pct", ascending=False).reset_index(drop=True)


def run_error_analysis(
    eval_frame: pd.DataFrame,
    model_preds: dict[str, np.ndarray],
    *,
    primary_model: str = "ensemble",
) -> dict[str, Any]:
    """Run comprehensive multi-dimensional error decomposition on aligned validation data."""
    df = eval_frame.copy()
    for name, arr in model_preds.items():
        df[name] = np.asarray(arr, dtype=np.float64)

    y = df["sales"].to_numpy(dtype=np.float64)
    p_main = df[primary_model].to_numpy(dtype=np.float64)
    sle_main = (np.log1p(p_main) - np.log1p(y)) ** 2
    total_sle = float(sle_main.sum()) or 1.0

    # Derive bucket columns cleanly
    onp = df["onpromotion"].to_numpy(dtype=np.float64)
    df["promo_bucket"] = pd.Categorical(
        np.select([onp == 0, onp <= 5, onp <= 20], ["0_none", "1_1to5", "2_6to20"], default="3_gt20"),
        categories=["0_none", "1_1to5", "2_6to20", "3_gt20"], ordered=True,
    )
    df["sales_regime"] = pd.Categorical(
        np.select([y == 0.0, y <= 10.0, y <= 100.0], ["0_zero", "1_low_(0,10]", "2_mid_(10,100]"], default="3_high_>100"),
        categories=["0_zero", "1_low_(0,10]", "2_mid_(10,100]", "3_high_>100"], ordered=True,
    )
    df["horizon_bucket"] = np.where(df["horizon"] <= 7, "near_h1_7", "far_h8_16")
    df["holiday_status"] = np.where(df["is_holiday"].astype(bool), "holiday", "non_holiday")
    df["payday_window"] = np.select(
        [df["is_payday"].astype(bool), df["is_post_payday_1_2"].astype(bool)],
        ["payday", "post_payday_1_2"], default="regular_day",
    )
    if "is_sierra_region" in df.columns:
        df["region"] = np.where(df["is_sierra_region"].astype(bool), "Sierra", "Coast_Amazon")
    if "dayofweek" not in df.columns and "date" in df.columns:
        df["dayofweek"] = pd.to_datetime(df["date"]).dt.dayofweek

    model_cols = list(model_preds.keys())
    dims = [
        c for c in (
            "family", "store_nbr", "type", "cluster", "horizon", "horizon_bucket",
            "dayofweek", "holiday_status", "payday_window", "promo_bucket", "sales_regime", "region",
        ) if c in df.columns
    ]

    by_dim: dict[str, list[dict[str, Any]]] = {}
    for col in dims:
        tbl = _group_error_table(df, col, model_cols, primary_col=primary_model, total_sle=total_sle)
        by_dim[col] = tbl.to_dict(orient="records")

    # Zero vs non-zero confusion breakdown
    actual_zero = y == 0.0
    pred_zero = p_main == 0.0
    pred_lt_05 = p_main < 0.5
    zero_diag = {
        "actual_zero_rows": int(actual_zero.sum()),
        "actual_nonzero_rows": int((~actual_zero).sum()),
        "pred_exact_zero_on_actual_zero": int((actual_zero & pred_zero).sum()),
        "pred_lt_0_5_on_actual_zero": int((actual_zero & pred_lt_05).sum()),
        "false_positive_pred_gt_1_on_actual_zero": int((actual_zero & (p_main > 1.0)).sum()),
        "false_negative_pred_exact_zero_on_actual_pos": int((~actual_zero & pred_zero).sum()),
        "sle_share_actual_zero_pct": float(100.0 * sle_main[actual_zero].sum() / total_sle),
        "sle_share_actual_nonzero_pct": float(100.0 * sle_main[~actual_zero].sum() / total_sle),
    }

    # Top 15 worst series (store_nbr, family)
    df["_sle"] = sle_main
    df["_log_err"] = np.log1p(p_main) - np.log1p(y)
    series_rows = []
    for (st, fam), grp in df.groupby(["store_nbr", "family"], observed=True, sort=False):
        s_sle = float(grp["_sle"].sum())
        series_rows.append({
            "store_nbr": int(st),
            "family": str(fam),
            "city": str(grp["city"].iloc[0]) if "city" in grp.columns else "",
            "type": str(grp["type"].iloc[0]) if "type" in grp.columns else "",
            "n_rows": int(len(grp)),
            "rmsle": float(np.sqrt(s_sle / len(grp))),
            "sle_share_pct": float(100.0 * s_sle / total_sle),
            "log_bias": float(grp["_log_err"].mean()),
            "mean_actual": float(grp["sales"].mean()),
            "mean_pred": float(grp[primary_model].mean()),
            "zero_actual_days": int((grp["sales"] == 0).sum()),
            "max_actual": float(grp["sales"].max()),
            "baseline_rmsle": float(np.sqrt(np.mean((np.log1p(grp["B4_baseline"]) - np.log1p(grp["sales"])) ** 2)))
            if "B4_baseline" in grp.columns else None,
        })
    worst_series = sorted(series_rows, key=lambda r: r["sle_share_pct"], reverse=True)[:15]

    return {
        "primary_model": primary_model,
        "n_rows": int(len(df)),
        "total_sle": total_sle,
        "overall_rmsle": float(np.sqrt(total_sle / len(df))),
        "zero_diagnostics": zero_diag,
        "by_dimension": by_dim,
        "worst_15_series": worst_series,
    }


# ---------------------------------------------------------------------------
# 4. Exact 6-Pillar Mapping & Native TreeSHAP Engine
# ---------------------------------------------------------------------------

def map_feature_to_pillar(feature_name: str) -> str:
    """Map every v6 Clean feature name deterministically into one of the 6 semantic pillars."""
    f = feature_name
    # 4. Sparsity & zeros
    if (
        f.startswith("sales_zero_rate")
        or f.startswith("sales_same_weekday_zero_rate")
        or f.startswith("sales_nonzero_days_")
        or f in {"origin_store_zero_rate", "has_sale_last_90d", "days_since_last_sale"}
    ):
        return "4_Sparsity_Zeros"

    # 3. Promotions
    if (
        f == "onpromotion"
        or f.startswith("promo_")
        or "promo" in f
    ):
        return "3_Promotions"

    # 2. Weekday & target-anchored lags
    if (
        f.startswith("series_dow_effect")
        or f.startswith("sales_same_weekday_")
        or f.startswith("sales_target_weekday_")
        or f.startswith("target_lag_")
        or f == "target_same_dow_mean_21_49"
        or f == "same_weekday_recency_days"
        or f == "family_same_weekday_log1p_mean_4"
    ):
        return "2_Weekday_Target_Lags"

    # 1. Deseasonalized & EWMA/history baseline
    if (
        f.startswith("deseason_")
        or f.startswith("sales_at_origin")
        or f.startswith("sales_origin_lag_")
        or f.startswith("sales_mean_")
        or f.startswith("sales_std_")
        or f.startswith("sales_observed_days_")
        or f.startswith("sales_log1p_")
        or f == "sales_log_trend_7_28"
    ):
        return "1_Deseason_EWMA_Baseline"

    # 5. Store metadata, spatial hierarchy & transactions
    if (
        f in {"store_nbr", "family", "city", "state", "type", "cluster", "is_sierra_region"}
        or f.startswith("store_")
        or f.startswith("family_log1p_")
        or f.startswith("cluster_family_")
        or f.startswith("city_family_")
        or f.startswith("state_family_log1p_")
        or f.startswith("state_family_trend_")
        or f == "series_share_of_store_28"
        or f.startswith("trans_")
    ):
        return "5_Store_Hierarchy_Transactions"

    # 6. Calendar, holidays, payday, YoY & horizon
    if (
        f in {
            "horizon", "year", "month", "day", "dayofweek", "is_weekend", "is_payday",
            "dayofyear", "weekofyear", "days_in_month", "is_month_start", "is_month_end",
            "days_since_payday", "days_to_payday", "is_post_payday_1_2",
            "doy_sin", "doy_cos", "dow_sin", "dow_cos",
            "is_new_year_day", "is_earthquake_window",
            "is_holiday", "is_national_holiday", "is_regional_holiday", "is_local_holiday",
            "is_transfer_day", "is_bridge_day", "is_additional_day", "is_work_day",
            "is_event", "is_transferred_original", "is_workday",
            "is_pre_holiday_1d", "is_post_holiday_1d", "is_pre_or_post_holiday",
            "origin_dayofweek", "origin_is_weekend", "origin_is_payday",
            "origin_is_jan1", "origin_is_holiday",
            "series_payday_lift_180d", "state_family_yoy_delta",
        }
        or f.startswith("sales_yoy_")
        or f.startswith("yoy_")
    ):
        return "6_Calendar_Holidays_Payday_YoY"

    raise ValueError(f"Unmapped feature in 6-pillar SHAP grouping: {feature_name!r}")


def map_features_to_6_pillars(feature_names: Sequence[str]) -> dict[str, str]:
    """Return {feature: pillar} mapping after verifying 100% coverage and zero duplicates."""
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Duplicate feature names passed to pillar mapper")
    return {col: map_feature_to_pillar(col) for col in feature_names}


def compute_native_treeshap(
    model_dir: Path,
    features_df: pd.DataFrame,
    *,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Compute exact native TreeSHAP values (in log1p space) from a saved TV2 model artifact."""
    from .ml_models import _prepare_catboost_frame, prepare_features

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    mtype = meta["model_type"]
    cols: list[str] = meta["feature_columns"]
    cats: list[str] = meta["categorical_features"]
    levels: dict[str, list] = meta["category_levels"]

    frame = features_df.iloc[:max_rows].copy() if max_rows is not None else features_df.copy()
    x = prepare_features(frame, cols, cats, levels)

    if mtype == "lightgbm":
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        raw_preds = np.asarray(booster.predict(x, num_threads=-1), dtype=np.float64)
        contrib = np.asarray(booster.predict(x, pred_contrib=True, num_threads=-1), dtype=np.float64)
        shap_vals = contrib[:, :-1]
        base_vals = contrib[:, -1]
        gain_raw = booster.feature_importance(importance_type="gain")
        gain_dict = dict(zip(cols, map(float, gain_raw)))
    elif mtype == "xgboost":
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(str(model_dir / "model.json"))
        try:
            booster.set_param({"device": "cuda"})
        except Exception:
            pass
        dmat = xgb.DMatrix(x, enable_categorical=True)
        raw_preds = np.asarray(booster.predict(dmat), dtype=np.float64)
        contrib = np.asarray(booster.predict(dmat, pred_contribs=True), dtype=np.float64)
        shap_vals = contrib[:, :-1]
        base_vals = contrib[:, -1]
        score_map = booster.get_score(importance_type="gain")
        gain_dict = {c: float(score_map.get(c, 0.0)) for c in cols}
    elif mtype == "catboost":
        from catboost import CatBoostRegressor, Pool

        model = CatBoostRegressor()
        model.load_model(str(model_dir / "model.cbm"))
        cb_x, cb_cats = _prepare_catboost_frame(x, cats)
        pool = Pool(cb_x, cat_features=cb_cats)
        raw_preds = np.asarray(model.predict(pool, thread_count=-1), dtype=np.float64)
        contrib = np.asarray(
            model.get_feature_importance(pool, type="ShapValues", thread_count=-1),
            dtype=np.float64,
        )
        shap_vals = contrib[:, :-1]
        base_vals = contrib[:, -1]
        imp = model.get_feature_importance()
        if len(imp) != len(cb_x.columns):
            raise AssertionError(f"CatBoost importance length {len(imp)} != {len(cb_x.columns)}")
        gain_dict = dict(zip(list(cb_x.columns), map(float, imp)))
    else:
        raise ValueError(f"Unsupported model_type {mtype!r} for TreeSHAP")

    reconstructed = base_vals + shap_vals.sum(axis=1)
    max_additivity_err = float(np.max(np.abs(reconstructed - raw_preds)))
    if max_additivity_err >= 1e-3:
        raise AssertionError(
            f"TreeSHAP additivity check failed for {model_dir.name}: max_err={max_additivity_err}"
        )

    return {
        "model_type": mtype,
        "artifact_name": meta["artifact_name"],
        "feature_columns": cols,
        "x_prepared": x,
        "raw_log1p_preds": raw_preds,
        "base_values": base_vals,
        "shap_values": shap_vals,
        "max_additivity_error": max_additivity_err,
        "gain_importance": gain_dict,
    }


def summarize_shap_results(
    shap_bundle: dict[str, Any],
    meta_df: pd.DataFrame,
    *,
    focus_families: Sequence[str] = ("GROCERY I", "SCHOOL AND OFFICE SUPPLIES", "PRODUCE", "CELEBRATION"),
) -> dict[str, Any]:
    """Summarize TreeSHAP into 6 pillars, top-25 individual features, Gain vs SHAP contrast, and family splits."""
    cols = shap_bundle["feature_columns"]
    shap_vals = shap_bundle["shap_values"]
    gain_dict = shap_bundle["gain_importance"]
    pillar_map = map_features_to_6_pillars(cols)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    total_abs = float(mean_abs.sum()) or 1.0
    total_gain = sum(gain_dict.values()) or 1.0

    # Per-feature table
    feat_rows = []
    for i, col in enumerate(cols):
        g_val = float(gain_dict.get(col, 0.0))
        feat_rows.append({
            "feature": col,
            "pillar": pillar_map[col],
            "mean_abs_shap": float(mean_abs[i]),
            "shap_share_pct": float(100.0 * mean_abs[i] / total_abs),
            "gain_share_pct": float(100.0 * g_val / total_gain),
            "mean_signed_shap": float(np.mean(shap_vals[:, i])),
        })
    feat_df = pd.DataFrame(feat_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # 6-pillar aggregation (grouped SHAP = sum of member SHAP values per row, preserving additivity!)
    pillar_rows = []
    for p in SIX_PILLARS:
        idxs = [i for i, c in enumerate(cols) if pillar_map[c] == p]
        if idxs:
            grp_shap = shap_vals[:, idxs].sum(axis=1)
            grp_mean_abs = float(np.mean(np.abs(grp_shap)))
            sum_member_abs = float(mean_abs[idxs].sum())
            grp_gain = sum(float(gain_dict.get(cols[i], 0.0)) for i in idxs)
        else:
            grp_mean_abs = 0.0
            sum_member_abs = 0.0
            grp_gain = 0.0
        pillar_rows.append({
            "pillar": p,
            "label_vi": PILLAR_LABELS_VI[p],
            "n_features": len(idxs),
            "grouped_mean_abs_shap": grp_mean_abs,
            "sum_member_abs_shap": sum_member_abs,
            "sum_member_shap_share_pct": float(100.0 * sum_member_abs / total_abs),
            "gain_share_pct": float(100.0 * grp_gain / total_gain),
        })
    # Normalize grouped_mean_abs_shap share as well
    tot_grp = sum(r["grouped_mean_abs_shap"] for r in pillar_rows) or 1.0
    for r in pillar_rows:
        r["grouped_shap_share_pct"] = float(100.0 * r["grouped_mean_abs_shap"] / tot_grp)

    # Family-specific grouped SHAP share
    fam_breakdown: dict[str, list[dict[str, Any]]] = {}
    fam_series = meta_df["family"].astype(str).to_numpy()
    for fam in focus_families:
        fmask = fam_series == fam
        if not fmask.any():
            continue
        sub_shap = shap_vals[fmask]
        sub_rows = []
        for p in SIX_PILLARS:
            idxs = [i for i, c in enumerate(cols) if pillar_map[c] == p]
            val = float(np.mean(np.abs(sub_shap[:, idxs].sum(axis=1)))) if idxs else 0.0
            sub_rows.append({"pillar": p, "grouped_mean_abs_shap": val})
        tot_f = sum(r["grouped_mean_abs_shap"] for r in sub_rows) or 1.0
        for r in sub_rows:
            r["grouped_shap_share_pct"] = float(100.0 * r["grouped_mean_abs_shap"] / tot_f)
        fam_breakdown[fam] = sub_rows

    return {
        "model_type": shap_bundle["model_type"],
        "artifact_name": shap_bundle["artifact_name"],
        "n_rows": int(shap_vals.shape[0]),
        "n_features": int(shap_vals.shape[1]),
        "base_value_mean": float(np.mean(shap_bundle["base_values"])),
        "max_additivity_error": shap_bundle["max_additivity_error"],
        "six_pillars": pillar_rows,
        "top_25_features": feat_df.head(25).to_dict(orient="records"),
        "all_features_shap": feat_df.to_dict(orient="records"),
        "family_pillar_breakdown": fam_breakdown,
    }


# ---------------------------------------------------------------------------
# 5. Ready-to-Use GRU (TV3) Occlusion & Permutation XAI Harness
# ---------------------------------------------------------------------------

def explain_gru_occlusion(
    predict_fn: Callable[[np.ndarray, np.ndarray | None], np.ndarray],
    seq_inputs: np.ndarray,
    static_or_future_inputs: np.ndarray | None,
    y_true: np.ndarray,
    *,
    seq_feature_groups: dict[str, Sequence[int]] | None = None,
    future_feature_groups: dict[str, Sequence[int]] | None = None,
    history_windows: Sequence[tuple[str, int, int]] = (
        ("recent_0_7d", -7, 0),
        ("mid_8_28d", -28, -7),
        ("far_29_56d", -56, -28),
    ),
    random_state: int = 42,
) -> dict[str, Any]:
    """Model-agnostic XAI for TV3's GRU: group permutation & historical window occlusion.

    Args:
        predict_fn: Callable taking (seq_inputs, static_or_future_inputs) -> 1-D non-negative sales predictions.
        seq_inputs: Array of shape (N, T, C_seq) where T is lookback length (e.g. 56).
        static_or_future_inputs: Optional array (N, ...) for horizon/static covariates.
        y_true: 1-D actual sales aligned with seq_inputs.
        seq_feature_groups: Mapping {group_name: [channel_indices]} in seq_inputs.
        future_feature_groups: Mapping {group_name: [col_indices]} in static_or_future_inputs.
        history_windows: Tuples (label, start_idx, end_idx) along axis=1 (end_idx=0 means end of sequence).
    """
    rng = np.random.default_rng(random_state)
    seq_arr = np.asarray(seq_inputs, dtype=np.float32)
    fut_arr = np.asarray(static_or_future_inputs) if static_or_future_inputs is not None else None
    y = np.asarray(y_true, dtype=np.float64)

    base_pred = np.maximum(np.asarray(predict_fn(seq_arr, fut_arr), dtype=np.float64), 0.0)
    base_rmsle = rmsle(y, base_pred)
    n_samples = seq_arr.shape[0]

    seq_group_results = []
    if seq_feature_groups:
        for gname, ch_idx in seq_feature_groups.items():
            perm = rng.permutation(n_samples)
            mod_seq = seq_arr.copy()
            mod_seq[:, :, list(ch_idx)] = seq_arr[perm][:, :, list(ch_idx)]
            p_mod = np.maximum(np.asarray(predict_fn(mod_seq, fut_arr), dtype=np.float64), 0.0)
            mod_rmsle = rmsle(y, p_mod)
            seq_group_results.append({
                "group": gname,
                "channels": list(ch_idx),
                "rmsle_permuted": float(mod_rmsle),
                "delta_rmsle": float(mod_rmsle - base_rmsle),
                "mean_abs_log_shift": float(np.mean(np.abs(np.log1p(p_mod) - np.log1p(base_pred)))),
            })

    fut_group_results = []
    if fut_arr is not None and future_feature_groups:
        for gname, col_idx in future_feature_groups.items():
            perm = rng.permutation(n_samples)
            mod_fut = fut_arr.copy()
            mod_fut[..., list(col_idx)] = fut_arr[perm][..., list(col_idx)]
            p_mod = np.maximum(np.asarray(predict_fn(seq_arr, mod_fut), dtype=np.float64), 0.0)
            mod_rmsle = rmsle(y, p_mod)
            fut_group_results.append({
                "group": gname,
                "columns": list(col_idx),
                "rmsle_permuted": float(mod_rmsle),
                "delta_rmsle": float(mod_rmsle - base_rmsle),
                "mean_abs_log_shift": float(np.mean(np.abs(np.log1p(p_mod) - np.log1p(base_pred)))),
            })

    window_results = []
    t_len = seq_arr.shape[1]
    for wlabel, s_rel, e_rel in history_windows:
        s_idx = max(0, t_len + s_rel) if s_rel < 0 else s_rel
        e_idx = t_len if e_rel == 0 else (t_len + e_rel if e_rel < 0 else e_rel)
        if s_idx >= e_idx:
            continue
        perm = rng.permutation(n_samples)
        mod_seq = seq_arr.copy()
        mod_seq[:, s_idx:e_idx, :] = seq_arr[perm][:, s_idx:e_idx, :]
        p_mod = np.maximum(np.asarray(predict_fn(mod_seq, fut_arr), dtype=np.float64), 0.0)
        mod_rmsle = rmsle(y, p_mod)
        window_results.append({
            "window": wlabel,
            "slice": [int(s_idx), int(e_idx)],
            "rmsle_occluded": float(mod_rmsle),
            "delta_rmsle": float(mod_rmsle - base_rmsle),
            "mean_abs_log_shift": float(np.mean(np.abs(np.log1p(p_mod) - np.log1p(base_pred)))),
        })

    return {
        "baseline_rmsle": float(base_rmsle),
        "n_samples": int(n_samples),
        "seq_feature_groups": sorted(seq_group_results, key=lambda r: r["delta_rmsle"], reverse=True),
        "future_feature_groups": sorted(fut_group_results, key=lambda r: r["delta_rmsle"], reverse=True),
        "history_windows": sorted(window_results, key=lambda r: r["delta_rmsle"], reverse=True),
    }


# ---------------------------------------------------------------------------
# 6. Publication-Quality TV4 Figures
# ---------------------------------------------------------------------------

def save_tv4_figures(
    *,
    figures_dir: Path,
    scoreboard: dict[str, Any],
    error_report: dict[str, Any],
    eval_frame: pd.DataFrame,
    panel_df: pd.DataFrame,
    pillar_preds_val: dict[str, np.ndarray],
    shap_summaries: dict[str, dict[str, Any]],
    shap_bundles: dict[str, dict[str, Any]],
) -> list[str]:
    """Generate all 9 TV4 diagnostic, comparison, error-analysis, and XAI figures."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    saved: list[str] = []

    # --- Fig 01: Model Comparison & Log-Error Correlation Matrix ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    rows = [r for r in scoreboard["models"] if r.get("validation_rmsle") is not None]
    rows_sorted = sorted(rows, key=lambda r: r["validation_rmsle"], reverse=True)
    names = [r["model"] for r in rows_sorted]
    vals = [r["validation_rmsle"] for r in rows_sorted]
    colors = [
        "#8c96a5" if r["family_type"] == "baseline"
        else ("#2ca02c" if r["model"] == "ensemble_v6" else "#1f77b4")
        for r in rows_sorted
    ]
    bars = axes[0].barh(names, vals, color=colors)
    axes[0].set_xlabel("Validation RMSLE (lower is better)")
    axes[0].set_title("Model Progression: Baselines -> 7 Pillars -> Ensemble v6")
    axes[0].set_xlim(0.34, max(vals) * 1.07)
    for b, v in zip(bars, vals):
        axes[0].text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.5f}", va="center", fontsize=8.5)

    y_log = np.log1p(eval_frame["sales"].to_numpy(dtype=np.float64))
    p_names = list(pillar_preds_val.keys())
    err_mat = np.vstack([np.log1p(np.maximum(pillar_preds_val[k], 0.0)) - y_log for k in p_names])
    corr = np.corrcoef(err_mat)
    im = axes[1].imshow(corr, cmap="YlOrRd", vmin=0.80, vmax=1.0)
    axes[1].set_xticks(range(len(p_names)))
    axes[1].set_yticks(range(len(p_names)))
    axes[1].set_xticklabels(p_names, rotation=35, ha="right", fontsize=8.5)
    axes[1].set_yticklabels(p_names, fontsize=8.5)
    axes[1].set_title("Log-Error Correlation Across 7 v6 Pillars (Validation)")
    for i in range(len(p_names)):
        for j in range(len(p_names)):
            axes[1].text(j, i, f"{corr[i, j]:.3f}", ha="center", va="center", fontsize=8,
                         color="white" if corr[i, j] > 0.93 else "black")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    p1 = figures_dir / "01_model_comparison_and_error_corr.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # --- Fig 02: Top 15 Families by % SLE Share & RMSLE ---
    fam_tbl = pd.DataFrame(error_report["by_dimension"]["family"]).head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    axes[0].barh(fam_tbl["family"], fam_tbl["sle_share_pct"], color="#d95f02")
    axes[0].set_xlabel("% Share of Total Squared Log Error (SLE)")
    axes[0].set_title("Top 15 Families Driving Total Validation Loss")
    for idx, v in enumerate(fam_tbl["sle_share_pct"]):
        axes[0].text(v + 0.15, idx, f"{v:.1f}%", va="center", fontsize=8.5)

    y_pos = np.arange(len(fam_tbl))
    axes[1].barh(y_pos - 0.18, fam_tbl["rmsle_B4_baseline"], height=0.35, label="Baseline B4", color="#999999")
    axes[1].barh(y_pos + 0.18, fam_tbl["rmsle"], height=0.35, label="Ensemble v6", color="#1b9e77")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(fam_tbl["family"], fontsize=8.5)
    axes[1].set_xlabel("Family RMSLE")
    axes[1].set_title("Family RMSLE: Baseline B4 vs Ensemble v6")
    axes[1].legend()
    fig.tight_layout()
    p2 = figures_dir / "02_error_by_family_top15.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # --- Fig 03: Error by Horizon (1..16) and Day of Week ---
    hor_tbl = pd.DataFrame(error_report["by_dimension"]["horizon"])
    hor_tbl["horizon"] = hor_tbl["horizon"].astype(int)
    hor_tbl = hor_tbl.sort_values("horizon")

    dow_tbl = pd.DataFrame(error_report["by_dimension"]["dayofweek"])
    dow_tbl["dayofweek"] = dow_tbl["dayofweek"].astype(int)
    dow_tbl = dow_tbl.sort_values("dayofweek")
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    axes[0].plot(hor_tbl["horizon"], hor_tbl["rmsle_B4_baseline"], marker="o", linestyle="--", color="#888888", label="Baseline B4")
    for mc, col_c, lbl in [
        ("rmsle_xgboost_global", "#1f77b4", "XGBoost global"),
        ("rmsle_lightgbm_global", "#ff7f0e", "LightGBM global"),
        ("rmsle_catboost_ctr_d8", "#9467bd", "CatBoost CTR"),
        ("rmsle", "#2ca02c", "Ensemble v6"),
    ]:
        if mc in hor_tbl.columns:
            axes[0].plot(hor_tbl["horizon"], hor_tbl[mc], marker="o", color=col_c, label=lbl)
    axes[0].set_xticks(range(1, 17))
    axes[0].set_xlabel("Forecast Horizon (days ahead from 2017-07-30)")
    axes[0].set_ylabel("RMSLE")
    axes[0].set_title("Validation RMSLE by Forecast Horizon (h=1..16)")
    axes[0].legend(fontsize=8.5)

    x_d = np.arange(len(dow_tbl))
    axes[1].bar(x_d - 0.18, dow_tbl["rmsle_B4_baseline"], width=0.35, color="#999999", label="Baseline B4")
    axes[1].bar(x_d + 0.18, dow_tbl["rmsle"], width=0.35, color="#2ca02c", label="Ensemble v6")
    axes[1].set_xticks(x_d)
    axes[1].set_xticklabels([dow_names[d] for d in dow_tbl["dayofweek"]])
    axes[1].set_ylabel("RMSLE")
    axes[1].set_title("Validation RMSLE by Day of Week (Fri includes 2017-08-11 Holiday)")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p3 = figures_dir / "03_error_by_horizon_and_weekday.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # --- Fig 04: Error by Sales Regime, Promo Bucket, Holiday/Payday & Top 10 Worst Stores ---
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    reg_tbl = pd.DataFrame(error_report["by_dimension"]["sales_regime"])
    axes[0, 0].bar(reg_tbl["sales_regime"], reg_tbl["rmsle"], color="#1f77b4")
    axes[0, 0].set_title("RMSLE by Actual Sales Regime (Ensemble v6)")
    axes[0, 0].set_ylabel("RMSLE")
    for i, r in reg_tbl.iterrows():
        axes[0, 0].text(i, r["rmsle"] + 0.01, f"{r['rmsle']:.3f}\n({r['sle_share_pct']:.1f}%)", ha="center", fontsize=8)

    pr_tbl = pd.DataFrame(error_report["by_dimension"]["promo_bucket"])
    axes[0, 1].bar(pr_tbl["promo_bucket"], pr_tbl["rmsle"], color="#ff7f0e")
    axes[0, 1].set_title("RMSLE & Bias by Promotion Bucket")
    axes[0, 1].set_ylabel("RMSLE")
    for i, r in pr_tbl.iterrows():
        axes[0, 1].text(i, r["rmsle"] + 0.01, f"{r['rmsle']:.3f}\nbias={r['log_bias']:+.3f}", ha="center", fontsize=8)

    hol_tbl = pd.DataFrame(error_report["by_dimension"]["holiday_status"])
    pay_tbl = pd.DataFrame(error_report["by_dimension"]["payday_window"])
    cal_df = pd.concat([hol_tbl.rename(columns={"holiday_status": "segment"}), pay_tbl.rename(columns={"payday_window": "segment"})], ignore_index=True)
    x_c = np.arange(len(cal_df))
    axes[1, 0].bar(x_c - 0.18, cal_df["rmsle_B4_baseline"], width=0.35, color="#999999", label="Baseline B4")
    axes[1, 0].bar(x_c + 0.18, cal_df["rmsle"], width=0.35, color="#2ca02c", label="Ensemble v6")
    axes[1, 0].set_xticks(x_c)
    axes[1, 0].set_xticklabels(cal_df["segment"], rotation=20, ha="right", fontsize=8.5)
    axes[1, 0].set_title("Holiday & Payday Window RMSLE")
    axes[1, 0].set_ylabel("RMSLE")
    axes[1, 0].legend(fontsize=8.5)

    st_tbl = pd.DataFrame(error_report["by_dimension"]["store_nbr"]).head(10).iloc[::-1]
    axes[1, 1].barh([f"Store {s}" for s in st_tbl["store_nbr"]], st_tbl["rmsle"], color="#d62728")
    axes[1, 1].set_title("Top 10 Stores by SLE Share (Validation)")
    axes[1, 1].set_xlabel("Store RMSLE")
    for idx, (_, r) in enumerate(st_tbl.iterrows()):
        axes[1, 1].text(r["rmsle"] + 0.005, idx, f"{r['rmsle']:.3f} ({r['sle_share_pct']:.1f}%)", va="center", fontsize=8)
    fig.tight_layout()
    p4 = figures_dir / "04_error_by_regime_store_promo_zero.png"
    fig.savefig(p4, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # --- Fig 05: Top 6 Worst Series Trajectories (28d trailing history + 16d forecast) ---
    top6 = error_report["worst_15_series"][:6]
    fig, axes = plt.subplots(3, 2, figsize=(15, 10.5))
    val_start = eval_frame["date"].min()
    hist_start = val_start - pd.Timedelta(days=28)
    for ax, item in zip(axes.flat, top6):
        st, fam = item["store_nbr"], item["family"]
        h_sub = panel_df.loc[
            (panel_df["store_nbr"] == st)
            & (panel_df["family"].astype(str) == fam)
            & (panel_df["date"] >= hist_start)
            & (panel_df["date"] < val_start)
            & (panel_df["sales_observed"])
        ].sort_values("date")
        v_sub = eval_frame.loc[
            (eval_frame["store_nbr"] == st) & (eval_frame["family"].astype(str) == fam)
        ].sort_values("date")
        ax.plot(h_sub["date"], h_sub["sales"], color="#555555", alpha=0.8, label="History (28d)")
        ax.plot(v_sub["date"], v_sub["sales"], color="black", marker="o", markersize=3.5, label="Actual")
        ax.plot(v_sub["date"], v_sub["B4_baseline"], color="#999999", linestyle="--", label="Baseline B4")
        ax.plot(v_sub["date"], v_sub["ensemble"], color="#2ca02c", marker="x", markersize=4, label="Ensemble v6")
        ax.axvline(val_start, color="#d62728", linestyle=":", alpha=0.7)
        ax.set_title(f"Store {st} | {fam} (RMSLE={item['rmsle']:.3f}, SLE={item['sle_share_pct']:.2f}%)", fontsize=9.5)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Top 6 Worst-Error Series in Validation: History vs Actual vs Forecast", fontsize=12, y=1.01)
    fig.tight_layout()
    p5 = figures_dir / "05_worst_series_trajectories.png"
    fig.savefig(p5, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    # --- Fig 06: 6-Pillar SHAP Comparison across 3 Models + Gain vs SHAP ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    pillar_labels = [PILLAR_LABELS_VI[p] for p in SIX_PILLARS]
    y_p = np.arange(len(SIX_PILLARS))
    w_bar = 0.25
    m_keys = [k for k in ("xgboost_global", "lightgbm_global", "catboost_ctr_d8") if k in shap_summaries]
    m_colors = {"xgboost_global": "#1f77b4", "lightgbm_global": "#ff7f0e", "catboost_ctr_d8": "#9467bd"}
    for idx_m, mk in enumerate(m_keys):
        shares = [next(r["grouped_shap_share_pct"] for r in shap_summaries[mk]["six_pillars"] if r["pillar"] == p) for p in SIX_PILLARS]
        axes[0].barh(y_p + (idx_m - 1) * w_bar, shares, height=w_bar, color=m_colors[mk], label=mk)
    axes[0].set_yticks(y_p)
    axes[0].set_yticklabels(pillar_labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Grouped Mean |SHAP| Share (%)")
    axes[0].set_title("6-Pillar Grouped SHAP Across XGBoost, LightGBM & CatBoost")
    axes[0].legend(fontsize=8.5)

    # Gain vs SHAP for LightGBM (or first available)
    ref_k = "lightgbm_global" if "lightgbm_global" in shap_summaries else m_keys[0]
    ref_p = shap_summaries[ref_k]["six_pillars"]
    gain_shares = [next(r["gain_share_pct"] for r in ref_p if r["pillar"] == p) for p in SIX_PILLARS]
    shap_shares = [next(r["grouped_shap_share_pct"] for r in ref_p if r["pillar"] == p) for p in SIX_PILLARS]
    axes[1].barh(y_p - 0.18, gain_shares, height=0.35, color="#8c564b", label=f"{ref_k} Gain %")
    axes[1].barh(y_p + 0.18, shap_shares, height=0.35, color="#17becf", label=f"{ref_k} Grouped SHAP %")
    axes[1].set_yticks(y_p)
    axes[1].set_yticklabels(pillar_labels, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Importance Share (%)")
    axes[1].set_title(f"Tree Gain Importance vs Grouped SHAP ({ref_k})")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p6 = figures_dir / "06_shap_6pillars_and_gain_vs_shap.png"
    fig.savefig(p6, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p6))

    # --- Fig 07: Top-20 Individual Features Bar + Directionality Beeswarm (LightGBM) ---
    lgb_sum = shap_summaries.get("lightgbm_global", next(iter(shap_summaries.values())))
    lgb_bun = shap_bundles.get("lightgbm_global", next(iter(shap_bundles.values())))
    top20 = pd.DataFrame(lgb_sum["top_25_features"][:20]).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    axes[0].barh(top20["feature"], top20["mean_abs_shap"], color="#ff7f0e")
    axes[0].set_xlabel("Mean |SHAP| (log1p sales)")
    axes[0].set_title(f"Top 20 Features by Mean |SHAP| ({lgb_sum['artifact_name']})")
    axes[0].tick_params(axis="y", labelsize=8.5)

    # Custom beeswarm-style scatter on 2,000 sampled rows for the top 15 features
    top15_names = list(pd.DataFrame(lgb_sum["top_25_features"][:15])["feature"])[::-1]
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(lgb_bun["shap_values"].shape[0], size=min(2000, lgb_bun["shap_values"].shape[0]), replace=False)
    x_prep = lgb_bun["x_prepared"].iloc[sample_idx]
    cols_list = lgb_bun["feature_columns"]
    for row_i, fname in enumerate(top15_names):
        c_idx = cols_list.index(fname)
        sv = lgb_bun["shap_values"][sample_idx, c_idx]
        raw_v = pd.to_numeric(x_prep[fname], errors="coerce").to_numpy(dtype=np.float64)
        # Rank-normalize feature value to [0, 1] for color
        valid = np.isfinite(raw_v)
        c_norm = np.full_like(raw_v, 0.5)
        if valid.any() and np.nanstd(raw_v[valid]) > 0:
            ranks = pd.Series(raw_v[valid]).rank(pct=True).to_numpy()
            c_norm[valid] = ranks
        jitter = rng.uniform(-0.28, 0.28, size=len(sv))
        sc = axes[1].scatter(sv, np.full_like(sv, row_i) + jitter, c=c_norm, cmap="coolwarm", s=6, alpha=0.55)
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_yticks(range(len(top15_names)))
    axes[1].set_yticklabels(top15_names, fontsize=8.5)
    axes[1].set_xlabel("SHAP value (impact on log1p prediction)")
    axes[1].set_title("SHAP Directionality Summary (Blue = Low, Red = High)")
    fig.colorbar(sc, ax=axes[1], label="Feature Value Percentile", fraction=0.04, pad=0.03)
    fig.tight_layout()
    p7 = figures_dir / "07_shap_top20_bar_and_beeswarm.png"
    fig.savefig(p7, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p7))

    # --- Fig 08: 4-Panel SHAP Dependence Plots ---
    dep_features = [
        ("deseason_eb_ewm_7d_nohol", "Deseasonalized EB EWM 7d (nohol)"),
        ("effective_log1p_promo_clipped", "Effective log1p(onpromotion) Clipped"),
        ("dayofweek", "Day of Week (0=Mon .. 6=Sun)"),
        ("horizon", "Forecast Horizon (1..16 days)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    x_full = lgb_bun["x_prepared"]
    for ax, (fname, title) in zip(axes.flat, dep_features):
        if fname not in cols_list:
            ax.set_title(f"{fname} (missing)")
            continue
        c_idx = cols_list.index(fname)
        fv = pd.to_numeric(x_full[fname].iloc[sample_idx], errors="coerce").to_numpy(dtype=np.float64)
        sv = lgb_bun["shap_values"][sample_idx, c_idx]
        valid = np.isfinite(fv)
        ax.scatter(fv[valid], sv[valid], s=7, alpha=0.4, color="#1f77b4")
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel(fname)
        ax.set_ylabel("SHAP value (log1p)")
        ax.set_title(f"Dependence: {title}")
    fig.tight_layout()
    p8 = figures_dir / "08_shap_dependence_key_drivers.png"
    fig.savefig(p8, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p8))

    # --- Fig 09: 4 Local Waterfall Explanations ---
    df_cases = eval_frame[["id", "date", "store_nbr", "family", "sales", "onpromotion", "is_holiday", "ensemble"]].copy()
    df_cases["lgb_raw_pred"] = np.maximum(np.expm1(lgb_bun["raw_log1p_preds"]), 0.0)
    df_cases["abs_log_err"] = np.abs(np.log1p(df_cases["lgb_raw_pred"]) - np.log1p(df_cases["sales"]))
    case_specs: list[tuple[str, int]] = []
    # Case 1: Accurate high-volume staple
    c1 = df_cases.loc[(df_cases["sales"] > 500) & (df_cases["abs_log_err"] < 0.08)]
    case_specs.append(("Accurate High-Volume Staple", int(c1.index[0]) if len(c1) else 0))
    # Case 2: National Holiday 2017-08-11
    c2 = df_cases.loc[(df_cases["date"] == pd.Timestamp("2017-08-11")) & (df_cases["sales"] > 100)]
    case_specs.append(("2017-08-11 National Holiday", int(c2.index[0]) if len(c2) else 1))
    # Case 3: Major promo surge
    c3 = df_cases.loc[(df_cases["onpromotion"] >= 20) & (df_cases["sales"] > 50)]
    case_specs.append(("Major Promotion Surge", int(c3.sort_values("onpromotion", ascending=False).index[0]) if len(c3) else 2))
    # Case 4: High-error SCHOOL AND OFFICE SUPPLIES
    c4 = df_cases.loc[df_cases["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES"]
    case_specs.append(("Worst SCHOOL AND OFFICE Row", int(c4.sort_values("abs_log_err", ascending=False).index[0]) if len(c4) else int(df_cases["abs_log_err"].idxmax())))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))
    for ax, (ctitle, r_idx) in zip(axes.flat, case_specs):
        row_sv = lgb_bun["shap_values"][r_idx]
        top_idx = np.argsort(np.abs(row_sv))[::-1][:10][::-1]
        lbls = []
        for i in top_idx:
            fv = x_full[cols_list[i]].iloc[r_idx]
            fv_s = f"{fv:.2f}" if isinstance(fv, (float, np.floating)) else str(fv)
            lbls.append(f"{cols_list[i]}={fv_s}")
        vals_sv = row_sv[top_idx]
        cols_bar = ["#d62728" if v > 0 else "#1f77b4" for v in vals_sv]
        ax.barh(range(len(top_idx)), vals_sv, color=cols_bar)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(range(len(top_idx)))
        ax.set_yticklabels(lbls, fontsize=8)
        meta_r = df_cases.loc[r_idx]
        ax.set_title(
            f"{ctitle}\nStore {meta_r['store_nbr']} | {meta_r['family']} | {str(meta_r['date'])[:10]} | "
            f"True={meta_r['sales']:.1f}, Pred={meta_r['lgb_raw_pred']:.1f}",
            fontsize=9,
        )
        ax.set_xlabel("SHAP contribution (log1p)")
    fig.tight_layout()
    p9 = figures_dir / "09_shap_local_waterfalls_4cases.png"
    fig.savefig(p9, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p9))

    return saved
