"""Origin-safe historical features and reproducible TV1 handoff datasets.

History is indexed by calendar date and store/family, never by adjacent rows.
Targets retain only known covariates; validation labels are stored separately.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import json
import platform
import uuid

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .calendar import HOLIDAY_COLUMNS, rich_calendar_features
from .data import sha256_file

SERIES_KEYS = ["store_nbr", "family"]
WINDOWS = (7, 14, 28)
EXTENDED_WINDOWS = (7, 14, 28, 56)
LAGS = (0, 7, 14, 28)
LAG_NAMES = {0: "sales_at_origin", **{n: f"sales_origin_lag_{n}" for n in LAGS if n}}
HISTORY_COLUMNS = [*LAG_NAMES.values(),
                   *[f"sales_mean_{n}" for n in WINDOWS],
                   *[f"sales_std_{n}" for n in WINDOWS], "sales_zero_rate_28",
                   *[f"sales_observed_days_{n}" for n in WINDOWS],
                   *[f"{name}_missing" for name in LAG_NAMES.values()]]
TARGET_WEEKDAY_RECENCY = range(1, 5)
TARGET_WEEKDAY_COLUMNS = [
    *[f"sales_same_weekday_recent_{week}" for week in TARGET_WEEKDAY_RECENCY],
    "sales_same_weekday_mean_4", "sales_same_weekday_std_4",
    "sales_target_weekday_observed_weeks_4",
    *[f"sales_same_weekday_recent_{week}_missing" for week in TARGET_WEEKDAY_RECENCY],
]
HISTORY_COLUMNS = [*HISTORY_COLUMNS, *TARGET_WEEKDAY_COLUMNS]
TREND_COLUMNS = ["sales_log_trend_7_28"]
LOG_HISTORY_COLUMNS = [
    "sales_log1p_at_origin",
    *[f"sales_log1p_mean_{n}" for n in EXTENDED_WINDOWS],
    "sales_log1p_std_7", "sales_log1p_std_28",
    "sales_log1p_median_28",
    "sales_log1p_ewm_7d",
    "sales_log1p_trend_7_28", "sales_log1p_trend_7_56",
    "sales_observed_days_56",
    "sales_same_weekday_log1p_mean_4",
    "sales_same_weekday_log1p_mean_8",
    "sales_same_weekday_log1p_median_8",
    "sales_same_weekday_log1p_std_8",
    "sales_target_weekday_observed_weeks_8",
]
ORIGIN_CONTEXT_COLUMNS = [
    "origin_dayofweek", "origin_is_weekend", "origin_is_payday",
    "origin_is_jan1", "origin_is_holiday", "origin_store_zero_rate",
]
YOY_COLUMNS = [
    "sales_yoy_lag_364",
    "sales_yoy_log1p_mean_15",
    "sales_yoy_same_weekday_log1p_mean_3",
    "sales_yoy_lag_364_missing",
]
PROMO_COLUMNS = [
    "promo_at_origin",
    "promo_mean_7",
    "promo_mean_28",
    "promo_std_28",
    "promo_nonzero_rate_28",
    "sales_log1p_promo_gt0_mean_180d",
    "sales_log1p_promo_eq0_mean_180d",
    "sales_promo_lift_180d",
    "promo_same_weekday_mean_4",
    "promo_lag_1",
    "promo_lag_7",
    "promo_diff_1",
    "promo_rolling_mean_7",
    "promo_streak_days",
    "store_total_promo_on_date",
    "family_total_promo_on_date",
    "promo_diff_from_mean_28",
    "promo_ratio_to_mean_28",
    "promo_zscore_28",
    "promo_diff_same_weekday_4",
    "promo_share_in_store",
    "promo_is_zero",
    "promo_new_surge",
]
RICH_CALENDAR_COLUMNS = [
    "days_in_month",
    "is_month_start",
    "is_month_end",
    "days_since_payday",
    "days_to_payday",
    "is_post_payday_1_2",
    "dayofyear",
    "weekofyear",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
    "is_new_year_day",
    "is_earthquake_window",
    "is_pre_holiday_1d",
    "is_post_holiday_1d",
    "is_pre_or_post_holiday",
]
GROUP_ZERO_COLUMNS = [
    "sales_nonzero_days_28",
    "sales_nonzero_days_90",
    "has_sale_last_90d",
    "days_since_last_sale",
    "sales_log1p_mean_90",
    "sales_log1p_mean_nonzero_28",
    "series_share_of_store_28",
    "store_log1p_mean_28",
    "family_log1p_mean_28",
    "cluster_family_log1p_mean_28",
    "city_family_log1p_mean_28",
    "family_same_weekday_log1p_mean_4",
]
TRANSACTIONS_COLUMNS = [
    "trans_at_origin",
    "trans_log1p_mean_7",
    "trans_log1p_mean_28",
    "trans_log1p_trend_7_28",
    "trans_same_weekday_log1p_mean_4",
    "store_sales_per_tx_28",
]
OIL_COLUMNS = [
    "oil_diff_7_28",
    "oil_pct_change_14",
]
AUX_COLUMNS = [*TRANSACTIONS_COLUMNS, *OIL_COLUMNS]
SIERRA_STATES = frozenset({
    "Azuay", "Bolivar", "Chimborazo", "Cotopaxi", "Imbabura",
    "Loja", "Pastaza", "Pichincha", "Tungurahua",
})
COMPETITION_SNAPSHOT_COLUMNS = [
    "sales_log1p_mean_3",
    "sales_log1p_mean_5",
    "sales_log1p_mean_140",
    "sales_log1p_ewm_3d",
    "sales_log1p_ewm_14d",
    "sales_log1p_ewm_28d",
    "sales_log1p_ewm_14d_nohol",
    "sales_log1p_ewm_28d_nohol",
    "sales_log1p_momentum_3_14",
    "sales_log1p_momentum_14_56",
    "sales_log1p_max_7",
    "sales_log1p_min_7",
    "is_sierra_region",
    "state_family_log1p_mean_7",
    "state_family_log1p_mean_28",
    "state_family_trend_7_28",
    "yoy_origin_log1p_mean_28",
    "sales_zero_rate_7",
    "sales_zero_rate_14",
    "series_payday_lift_180d",
    "sales_zero_rate_promo_eq0_180d",
]
COMPETITION_TARGET_COLUMNS = [
    "series_dow_effect_8w",
    "deseason_ewm_7d_pred",
    "deseason_ewm_3d_pred",
    "deseason_ewm_14d_nohol",
    "deseason_ewm_28d_nohol",
    "series_dow_effect_eb_26w",
    "deseason_eb_ewm_7d_nohol",
    "deseason_eb_ewm_14d_nohol",
    "deseason_eb_ewm_28d_nohol",
    "deseason_eb_ewm_56d_nohol",
    "same_weekday_recency_days",
    "sales_same_weekday_ewm_4",
    "sales_same_weekday_zero_rate_8",
    "target_lag_21_log1p",
    "target_lag_28_log1p",
    "target_lag_35_log1p",
    "target_same_dow_mean_21_49",
    "yoy_seasonal_delta",
    "state_family_yoy_delta",
    "yoy_projected_log1p",
    "log1p_onpromotion",
    "is_store_promo_dropout",
    "effective_log1p_promo",
    "effective_log1p_promo_clipped",
    "promo_regime_level_180d",
    "family_promo_gt0_rate_on_date",
    "promo_lead_1_log1p",
    "promo_lead_7_log1p",
    "promo_horizon_mean_16",
    "promo_diff_horizon_mean",
    "state_family_promo_on_date",
]
COMPETITION_OIL_TARGET_COLUMNS = [
    "oil_at_target",
    "oil_target_vs_ma28",
]
COMPETITION_COLUMNS = [
    *COMPETITION_SNAPSHOT_COLUMNS,
    *COMPETITION_TARGET_COLUMNS,
]
KNOWN_COLUMNS = [*SERIES_KEYS, "onpromotion", "city", "state", "type", "cluster",
                 "year", "month", "day", "dayofweek", "is_weekend", "is_payday",
                 *HOLIDAY_COLUMNS, "is_workday"]
DEFAULT_STAGES = {"tuning": "2017-07-14", "validation": "2017-07-30", "test": "2017-08-15"}


def _nanmean_std_count(values: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(values)
    count = valid.sum(axis=axis)
    mean = np.divide(
        np.nansum(values, axis=axis), count,
        out=np.full(count.shape, np.nan, dtype="float64"), where=count > 0,
    )
    centered = values - (mean[None, :] if axis == 0 else mean[:, None])
    variance = np.divide(
        np.nansum(centered ** 2, axis=axis), count,
        out=np.full(count.shape, np.nan, dtype="float64"), where=count > 0,
    )
    return mean, np.sqrt(variance), count


def _nanmedian_masked(values: np.ndarray, axis: int) -> np.ndarray:
    has_any = np.isfinite(values).any(axis=axis)
    out = np.full(has_any.shape, np.nan, dtype="float64")
    if has_any.any():
        if axis == 0:
            out[has_any] = np.nanmedian(values[:, has_any], axis=0)
        else:
            out[has_any] = np.nanmedian(values[has_any, :], axis=1)
    return out


def calendar_day(value) -> pd.Timestamp:
    value = pd.Timestamp(value)
    if pd.isna(value) or value.tzinfo is not None or value != value.normalize():
        raise ValueError("Origin/cutoff must be a calendar date without time or timezone")
    return value


def _ewma_nan(values: np.ndarray, halflife: float) -> np.ndarray:
    ages = np.arange(values.shape[0] - 1, -1, -1, dtype="float64")
    weights = (0.5 ** (ages / halflife))[:, None]
    valid = np.isfinite(values)
    weighted_sum = np.nansum(np.where(valid, values * weights, 0.0), axis=0)
    weight_sum = np.sum(np.where(valid, weights, 0.0), axis=0)
    return np.divide(
        weighted_sum, weight_sum,
        out=np.full(weight_sum.shape, np.nan, dtype="float64"), where=weight_sum > 0,
    )


def _find_catalog_promo_anomaly_dates(
    panel: pd.DataFrame,
    *,
    min_stores: int = 10,
    min_families: int = 10,
    max_unique_vals: int = 5,
    min_flagged_families: int = 5,
) -> list[pd.Timestamp]:
    """Detect dates where multiple product families have uniform catalog-wide onpromotion values."""
    if "onpromotion" not in panel.columns or panel.empty:
        return []
    n_stores = int(panel["store_nbr"].nunique())
    n_families = int(panel["family"].nunique())
    if n_stores < min_stores or n_families < min_families:
        return []
    fam_str = panel["family"].astype(str)
    gt0 = panel["onpromotion"].gt(0).groupby([panel["date"], fam_str], observed=True).sum()
    uniq = panel["onpromotion"].groupby([panel["date"], fam_str], observed=True).nunique()
    flagged_fam = (gt0 == n_stores) & (uniq <= max_unique_vals)
    flagged_counts = flagged_fam.groupby(level=0).sum()
    return sorted(pd.Timestamp(d) for d in flagged_counts[flagged_counts >= min_flagged_families].index)


def _clean_promo_pair(a: np.ndarray, b: np.ndarray, col_stores: np.ndarray) -> np.ndarray:
    """Average two reference vectors while masking single-side store promo dropouts."""
    a_c = a.copy()
    b_c = b.copy()
    sa_map = pd.Series(a_c).groupby(col_stores).sum(min_count=1)
    sb_map = pd.Series(b_c).groupby(col_stores).sum(min_count=1)
    sa = pd.Series(col_stores).map(sa_map).to_numpy(dtype="float64")
    sb = pd.Series(col_stores).map(sb_map).to_numpy(dtype="float64")
    a_c[np.isfinite(sa) & (sa <= 2.0) & np.isfinite(sb) & (sb > 20.0)] = np.nan
    b_c[np.isfinite(sb) & (sb <= 2.0) & np.isfinite(sa) & (sa > 20.0)] = np.nan
    both = np.isfinite(a_c) & np.isfinite(b_c)
    return np.where(
        both,
        0.5 * (a_c + b_c),
        np.where(np.isfinite(a_c), a_c, np.where(np.isfinite(b_c), b_c, np.nan)),
    )


def _sanitize_store_promo_dropouts(
    panel: pd.DataFrame,
    *,
    exclude_dates: set[pd.Timestamp],
    min_history_median: float = 20.0,
    max_dropout_sum: float = 2.0,
) -> tuple[pd.DataFrame, pd.MultiIndex]:
    """Repair open/test store-days with near-zero promo logging dropouts using adjacent same-weekdays."""
    empty_keys = pd.MultiIndex.from_tuples([], names=["date", "store_nbr"])
    if "onpromotion" not in panel.columns or panel.empty:
        return panel, empty_keys
    sum_p = panel["onpromotion"].groupby([panel["date"], panel["store_nbr"]], observed=True).sum()
    obs_sales = panel["sales"].fillna(0.0).groupby([panel["date"], panel["store_nbr"]], observed=True).sum()
    any_test = panel["is_test"].groupby([panel["date"], panel["store_nbr"]], observed=True).any()
    is_open_or_test = any_test | (obs_sales > 0.0)

    sum_p_wide = sum_p.unstack("store_nbr").sort_index()
    open_wide = is_open_or_test.unstack("store_nbr").reindex_like(sum_p_wide).fillna(False)
    sum_p_clean = sum_p_wide.copy()
    if exclude_dates:
        sum_p_clean.loc[sum_p_clean.index.isin(exclude_dates), :] = np.nan
    med28 = sum_p_clean.shift(1).rolling(28, min_periods=7).median()

    is_ny = (sum_p_wide.index.month == 1) & (sum_p_wide.index.day == 1)
    is_excl = sum_p_wide.index.isin(exclude_dates) if exclude_dates else np.zeros(len(sum_p_wide), dtype=bool)
    dropout_df = (
        open_wide
        & (~is_ny)[:, None]
        & (~is_excl)[:, None]
        & (sum_p_wide <= max_dropout_sum)
        & (med28 > min_history_median)
    )
    flagged_series = dropout_df.stack()
    flagged_idx = flagged_series[flagged_series].index
    if len(flagged_idx) == 0:
        return panel, empty_keys

    flagged_pairs = [(pd.Timestamp(d), s) for d, s in flagged_idx]
    bad_set = set(flagged_pairs)
    needed_dates = set()
    for d, _ in flagged_pairs:
        needed_dates.update((d - pd.Timedelta(days=14), d - pd.Timedelta(days=7), d, d + pd.Timedelta(days=7)))
    sub = panel.loc[panel["date"].isin(needed_dates), ["date", *SERIES_KEYS, "onpromotion"]]
    promo_slice = sub.pivot(index="date", columns=SERIES_KEYS, values="onpromotion").sort_index()
    col_stores = promo_slice.columns.get_level_values("store_nbr").to_numpy()
    col_fams = promo_slice.columns.get_level_values("family").astype(str).to_numpy()
    orig_dtype = panel["onpromotion"].dtype
    is_int_dtype = pd.api.types.is_integer_dtype(orig_dtype)

    repaired_list: list[tuple[pd.Timestamp, object]] = []
    for d, s in flagged_pairs:
        store_mask = col_stores == s
        if not store_mask.any():
            continue
        d_l7 = d - pd.Timedelta(days=7)
        d_r7 = d + pd.Timedelta(days=7)
        d_l14 = d - pd.Timedelta(days=14)
        l7 = (
            promo_slice.loc[d_l7].to_numpy(dtype="float64")[store_mask]
            if (d_l7 in promo_slice.index and d_l7 not in exclude_dates and (d_l7, s) not in bad_set)
            else None
        )
        r7 = (
            promo_slice.loc[d_r7].to_numpy(dtype="float64")[store_mask]
            if (d_r7 in promo_slice.index and d_r7 not in exclude_dates and (d_r7, s) not in bad_set)
            else None
        )
        if l7 is not None and r7 is not None:
            both = np.isfinite(l7) & np.isfinite(r7)
            ref = np.where(both, 0.5 * (l7 + r7), np.where(np.isfinite(l7), l7, r7))
        elif l7 is not None:
            ref = l7
        elif r7 is not None:
            ref = r7
        elif d_l14 in promo_slice.index and d_l14 not in exclude_dates and (d_l14, s) not in bad_set:
            ref = promo_slice.loc[d_l14].to_numpy(dtype="float64")[store_mask]
        else:
            continue

        valid_ref = np.isfinite(ref)
        if not valid_ref.any():
            continue
        repaired_vals = np.maximum(np.rint(np.where(valid_ref, ref, 0.0)), 0.0)
        repaired_map = pd.Series(repaired_vals, index=col_fams[store_mask])
        row_mask = panel["date"].eq(d) & panel["store_nbr"].eq(s)
        aligned = repaired_map.reindex(panel.loc[row_mask, "family"].astype(str)).to_numpy(dtype="float64")
        if is_int_dtype:
            panel.loc[row_mask, "onpromotion"] = np.rint(aligned).astype(orig_dtype)
        else:
            panel.loc[row_mask, "onpromotion"] = aligned.astype(orig_dtype)
        repaired_list.append((d, s))

    if not repaired_list:
        return panel, empty_keys
    return panel, pd.MultiIndex.from_tuples(repaired_list, names=["date", "store_nbr"])


def _sanitize_catalog_promo_anomalies(
    panel: pd.DataFrame,
    *,
    min_stores: int = 10,
    min_families: int = 10,
    max_unique_vals: int = 5,
    min_flagged_families: int = 5,
) -> tuple[pd.DataFrame, list[str], pd.MultiIndex]:
    """Repair store-level promo dropouts and catalog-wide constant onpromotion anomaly dates."""
    empty_dropouts = pd.MultiIndex.from_tuples([], names=["date", "store_nbr"])
    if "onpromotion" not in panel.columns or panel.empty:
        return panel, [], empty_dropouts
    flagged_dates = _find_catalog_promo_anomaly_dates(
        panel,
        min_stores=min_stores,
        min_families=min_families,
        max_unique_vals=max_unique_vals,
        min_flagged_families=min_flagged_families,
    )
    flagged_set = set(flagged_dates)
    panel, dropout_keys = _sanitize_store_promo_dropouts(panel, exclude_dates=flagged_set)
    if not flagged_dates:
        return panel, [], dropout_keys

    needed_dates = set()
    for d in flagged_dates:
        for delta in (-7, -1, 0, 1, 7):
            needed_dates.add(d + pd.Timedelta(days=delta))
        for wk in (2, 3, 4):
            rd = d - pd.Timedelta(days=7 * wk)
            for delta in (-7, -1, 0, 1, 7):
                needed_dates.add(rd + pd.Timedelta(days=delta))
    sub = panel.loc[panel["date"].isin(needed_dates), ["date", *SERIES_KEYS, "onpromotion"]]
    promo_slice = sub.pivot(index="date", columns=SERIES_KEYS, values="onpromotion").sort_index()
    col_stores = promo_slice.columns.get_level_values("store_nbr").to_numpy()
    col_fams = promo_slice.columns.get_level_values("family").astype(str).to_numpy()
    unique_fams = sorted(set(col_fams))
    fam_masks = {f: (col_fams == f) for f in unique_fams}
    orig_dtype = panel["onpromotion"].dtype
    is_int_dtype = pd.api.types.is_integer_dtype(orig_dtype)

    for d in flagged_dates:
        if d not in promo_slice.index:
            continue
        raw = promo_slice.loc[d].to_numpy(dtype="float64")

        def _vec(day_ts: pd.Timestamp) -> np.ndarray:
            if day_ts in promo_slice.index and day_ts not in flagged_set:
                return promo_slice.loc[day_ts].to_numpy(dtype="float64")
            return np.full_like(raw, np.nan)

        m7 = _clean_promo_pair(_vec(d - pd.Timedelta(days=7)), _vec(d + pd.Timedelta(days=7)), col_stores)
        d_m1 = d - pd.Timedelta(days=1)
        d_p1 = d + pd.Timedelta(days=1)
        has_adj = (d_m1 in promo_slice.index and d_m1 not in flagged_set) or (
            d_p1 in promo_slice.index and d_p1 not in flagged_set
        )
        m1 = _clean_promo_pair(_vec(d_m1), _vec(d_p1), col_stores) if has_adj else np.full_like(raw, np.nan)

        valid_rds: list[pd.Timestamp] = []
        for wk in (2, 3, 4):
            rd = d - pd.Timedelta(days=7 * wk)
            req = (
                rd - pd.Timedelta(days=7),
                rd - pd.Timedelta(days=1),
                rd,
                rd + pd.Timedelta(days=1),
                rd + pd.Timedelta(days=7),
            )
            if all(dt in promo_slice.index and dt not in flagged_set for dt in req):
                valid_rds.append(rd)

        is_m1 = np.zeros(len(raw), dtype=bool)
        if len(valid_rds) >= 2 and has_adj:
            err7 = {f: 0.0 for f in unique_fams}
            err1 = {f: 0.0 for f in unique_fams}
            for rd in valid_rds:
                true_log = np.log1p(np.maximum(promo_slice.loc[rd].to_numpy(dtype="float64"), 0.0))
                p7_log = np.log1p(np.maximum(_clean_promo_pair(
                    promo_slice.loc[rd - pd.Timedelta(days=7)].to_numpy(dtype="float64"),
                    promo_slice.loc[rd + pd.Timedelta(days=7)].to_numpy(dtype="float64"),
                    col_stores,
                ), 0.0))
                p1_log = np.log1p(np.maximum(_clean_promo_pair(
                    promo_slice.loc[rd - pd.Timedelta(days=1)].to_numpy(dtype="float64"),
                    promo_slice.loc[rd + pd.Timedelta(days=1)].to_numpy(dtype="float64"),
                    col_stores,
                ), 0.0))
                for f, fm in fam_masks.items():
                    diff7 = p7_log[fm] - true_log[fm]
                    diff1 = p1_log[fm] - true_log[fm]
                    if np.isfinite(diff7).any():
                        err7[f] += float(np.nanmean(diff7 * diff7))
                    if np.isfinite(diff1).any():
                        err1[f] += float(np.nanmean(diff1 * diff1))
            for f, fm in fam_masks.items():
                if err1[f] < err7[f]:
                    is_m1[fm] = True

        ref = np.where(is_m1 & np.isfinite(m1), m1, m7)
        ref = np.rint(ref)
        repaired = np.where(np.isfinite(ref), np.minimum(raw, ref), raw)
        repaired = np.maximum(repaired, 0.0)

        repaired_map = pd.Series(repaired, index=promo_slice.columns)
        date_mask = panel["date"].eq(d)
        row_keys = pd.MultiIndex.from_arrays([
            panel.loc[date_mask, "store_nbr"],
            panel.loc[date_mask, "family"],
        ])
        aligned = repaired_map.reindex(row_keys).to_numpy(dtype="float64")
        if is_int_dtype:
            panel.loc[date_mask, "onpromotion"] = np.rint(aligned).astype(orig_dtype)
        else:
            panel.loc[date_mask, "onpromotion"] = aligned.astype(orig_dtype)

    return panel, [str(pd.Timestamp(d).date()) for d in flagged_dates], dropout_keys


def _detect_family_month_blackouts(
    observed: pd.DataFrame,
    *,
    min_stores: int = 10,
) -> tuple[pd.DataFrame | None, pd.MultiIndex]:
    """Identify post-launch complete calendar months where a family had zero total sales."""
    empty_idx = pd.MultiIndex.from_arrays([pd.PeriodIndex([], freq="M"), np.array([], dtype=object)])
    if observed.empty or int(observed["store_nbr"].nunique()) < min_stores:
        return None, empty_idx
    obs_ym = observed["date"].dt.to_period("M")
    days_per_ym = observed.groupby(obs_ym)["date"].nunique()
    complete_ym = days_per_ym >= (days_per_ym.index.days_in_month - 1)
    fm_sum = (
        observed.groupby([obs_ym, observed["family"].astype(str)], observed=True)["sales"]
        .sum()
        .unstack(fill_value=0.0)
        .sort_index()
    )
    ever_pos = fm_sum.cumsum() > 0
    blk_df = ever_pos & (fm_sum == 0.0) & complete_ym.reindex(fm_sum.index, fill_value=False).to_numpy()[:, None]
    blk_pairs = blk_df.stack()
    blk_idx = blk_pairs[blk_pairs].index
    if len(blk_idx) == 0:
        return blk_df, empty_idx
    return blk_df, blk_idx


class HistoryFeatureBuilder:
    """Reuse a date/series sales matrix for multiple forecast origins."""

    def __init__(
        self,
        panel: pd.DataFrame,
        *,
        include_trend: bool = False,
        include_log_history: bool = False,
        include_origin_context: bool = False,
        include_yoy: bool = False,
        include_promo_features: bool = False,
        include_rich_calendar: bool = False,
        drop_year: bool = False,
        include_group_zero_features: bool = False,
        include_aux_features: bool = False,
        include_transactions_features: bool = False,
        include_oil_features: bool = False,
        clean_history_noise: bool = False,
        clean_promo_anomalies: bool = False,
        include_competition_features: bool = False,
        float32_features: bool = False,
        transactions: pd.DataFrame | None = None,
        oil: pd.DataFrame | None = None,
    ):
        required = {"id", "date", *SERIES_KEYS, "sales", "is_test", "sales_observed"}
        if not required.issubset(panel.columns):
            raise ValueError(f"Panel missing columns: {sorted(required - set(panel.columns))}")
        panel = panel.copy()
        panel["date"] = pd.to_datetime(panel["date"], errors="raise")
        if panel.empty or panel[["id", "date", *SERIES_KEYS]].isna().any().any():
            raise ValueError("Panel must have nonempty, complete keys")
        if panel["date"].dt.tz is not None or panel["date"].ne(panel["date"].dt.normalize()).any():
            raise ValueError("Panel dates must be calendar dates without timezone")
        if panel["id"].duplicated().any() or panel.duplicated(["date", *SERIES_KEYS]).any():
            raise ValueError("Panel IDs and series/date keys must be unique")
        for column in ("is_test", "sales_observed"):
            if not pd.api.types.is_bool_dtype(panel[column]) or panel[column].isna().any():
                raise ValueError(f"{column} must contain nonmissing booleans")
        if not panel["sales_observed"].eq(~panel["is_test"]).all():
            raise ValueError("Source/observed masks disagree")
        actual = panel.loc[panel["sales_observed"], "sales"]
        if actual.empty or actual.isna().any() or not np.isfinite(actual).all() or actual.lt(0).any():
            raise ValueError("Observed sales must be finite and nonnegative")
        if panel.loc[panel["is_test"], "sales"].notna().any():
            raise ValueError("Test must not have sales labels")
        if clean_promo_anomalies:
            panel, self.sanitized_promo_dates, self._sanitized_dropout_keys = _sanitize_catalog_promo_anomalies(panel)
        else:
            self.sanitized_promo_dates = []
            self._sanitized_dropout_keys = pd.MultiIndex.from_tuples([], names=["date", "store_nbr"])
        observed = panel.loc[panel["sales_observed"]]
        if panel["is_test"].any() and observed["date"].max() >= panel.loc[panel["is_test"], "date"].min():
            raise ValueError("Test must follow training dates")
        self.pairs = panel[SERIES_KEYS].drop_duplicates().reset_index(drop=True)
        self.pair_index = pd.MultiIndex.from_frame(self.pairs)
        pair_fams = self.pairs["family"].astype(str).to_numpy()
        self._family_col_masks = [pair_fams == fam for fam in sorted(set(pair_fams))]
        raw_sales = observed.pivot(index="date", columns=SERIES_KEYS, values="sales").reindex(columns=self.pair_index).sort_index()
        self._blackout_fam_month_df, self._blackout_ym_fam = _detect_family_month_blackouts(observed)
        store_daily_sales = (
            observed.groupby(["date", "store_nbr"], observed=True)["sales"]
            .sum()
            .unstack("store_nbr")
            .sort_index()
        )
        valid_store_dates = (store_daily_sales.cumsum() > 0) & (store_daily_sales > 0)
        self._valid_store_date_series = valid_store_dates.stack()
        self.clean_history_noise = clean_history_noise
        self.clean_promo_anomalies = clean_promo_anomalies
        if clean_history_noise:
            open_mask = valid_store_dates.reindex(
                index=raw_sales.index, columns=self.pairs["store_nbr"].to_numpy(),
            ).fillna(False).to_numpy(dtype=bool)
            if self._blackout_fam_month_df is not None and len(self._blackout_ym_fam) > 0:
                blk_mask = (
                    self._blackout_fam_month_df.reindex(
                        index=raw_sales.index.to_period("M"),
                        columns=self.pairs["family"].astype(str).to_numpy(),
                    )
                    .fillna(False)
                    .to_numpy(dtype=bool)
                )
                open_mask = open_mask & (~blk_mask)
            self.sales = raw_sales.where(open_mask)
        else:
            self.sales = raw_sales
        self.include_trend = include_trend
        self.include_log_history = include_log_history
        self.include_origin_context = include_origin_context
        self.include_yoy = include_yoy
        self.include_promo_features = include_promo_features
        self.include_rich_calendar = include_rich_calendar
        self.drop_year = drop_year
        self.include_group_zero_features = include_group_zero_features
        self.include_transactions_features = include_aux_features or include_transactions_features
        self.include_oil_features = include_aux_features or include_oil_features
        self.include_aux_features = self.include_transactions_features or self.include_oil_features
        self.include_competition_features = include_competition_features
        self.float32_features = float32_features
        need_log = (
            include_log_history or include_yoy or include_promo_features
            or include_group_zero_features or self.include_transactions_features
            or include_competition_features
        )
        self.log1p_sales = np.log1p(self.sales) if need_log else None
        if clean_history_noise and (include_yoy or include_competition_features):
            eq_mask = pd.Series(
                (self.sales.index >= pd.Timestamp("2016-04-16")) & (self.sales.index <= pd.Timestamp("2016-05-01")),
                index=self.sales.index,
            )
            self.yoy_sales = self.sales.mask(eq_mask)
            self.yoy_log1p_sales = self.log1p_sales.mask(eq_mask) if self.log1p_sales is not None else None
        else:
            self.yoy_sales = self.sales
            self.yoy_log1p_sales = self.log1p_sales
        if include_competition_features and self.log1p_sales is not None:
            nohol_mask = np.zeros(len(self.log1p_sales.index), dtype=bool)
            if "is_national_holiday" in panel.columns:
                nat_daily = (
                    panel.groupby("date", observed=True)["is_national_holiday"]
                    .max()
                    .reindex(self.log1p_sales.index)
                    .fillna(False)
                    .to_numpy(dtype=bool)
                )
                nat_win = nat_daily.copy()
                if len(nat_win) > 1:
                    nat_win[1:] |= nat_daily[:-1]
                if len(nat_win) > 2:
                    nat_win[2:] |= nat_daily[:-2]
                nohol_mask |= nat_win
            if clean_history_noise:
                nohol_mask |= np.asarray(
                    (self.log1p_sales.index >= pd.Timestamp("2016-04-16"))
                    & (self.log1p_sales.index <= pd.Timestamp("2016-05-08")),
                    dtype=bool,
                )
            self.nohol_log1p_sales = self.log1p_sales.mask(
                pd.Series(nohol_mask, index=self.log1p_sales.index)
            )
        else:
            self.nohol_log1p_sales = self.log1p_sales
        meta_cols = [c for c in ("cluster", "city", "state") if c in panel.columns]
        self.store_meta = panel[["store_nbr", *meta_cols]].drop_duplicates("store_nbr").reset_index(drop=True) if meta_cols else None
        self.store_ids = sorted(self.pairs["store_nbr"].unique().tolist())
        if self.include_transactions_features:
            if transactions is None:
                raise ValueError("transactions table is required when transactions features are enabled")
            tx_df = transactions[["date", "store_nbr", "transactions"]].copy()
            tx_df["date"] = pd.to_datetime(tx_df["date"], errors="raise")
            if tx_df.duplicated(["date", "store_nbr"]).any():
                raise ValueError("transactions must have unique (date, store_nbr)")
            self.transactions = (
                tx_df.pivot(index="date", columns="store_nbr", values="transactions")
                .reindex(columns=self.store_ids)
                .sort_index()
            )
            self.log1p_transactions = np.log1p(self.transactions.clip(lower=0))
        else:
            self.transactions = None
            self.log1p_transactions = None
        if self.include_oil_features:
            if oil is None:
                raise ValueError("oil table is required when oil features are enabled")
            oil_df = oil[["date", "dcoilwtico"]].copy()
            oil_df["date"] = pd.to_datetime(oil_df["date"], errors="raise")
            if oil_df["date"].duplicated().any():
                raise ValueError("oil must have unique dates")
            full_oil_idx = pd.date_range(
                min(oil_df["date"].min(), panel["date"].min()),
                max(oil_df["date"].max(), panel["date"].max()),
            )
            # Forward-fill strictly causally across weekends/missing oil days.
            self.oil_ffill = oil_df.set_index("date")["dcoilwtico"].reindex(full_oil_idx).ffill()
        else:
            self.oil_ffill = None
        if include_promo_features or include_competition_features:
            if "onpromotion" not in panel.columns:
                raise ValueError("Panel must contain 'onpromotion' when promo/competition features are enabled")
            self.promo = (
                panel.pivot(index="date", columns=SERIES_KEYS, values="onpromotion")
                .reindex(columns=self.pair_index)
                .sort_index()
            )
            self.observed_promo = self.promo.reindex(self.sales.index)
        else:
            self.promo = None
            self.observed_promo = None
        if (include_origin_context or include_rich_calendar or include_competition_features) and "is_holiday" in panel.columns:
            self._store_holiday_series = (
                panel.groupby(["date", "store_nbr"], observed=True)["is_holiday"].max().astype(bool)
            )
            self.store_holidays = self._store_holiday_series.unstack("store_nbr")
        else:
            self._store_holiday_series = None
            self.store_holidays = None
        self.panel = panel.sort_values(["date", "id"]).set_index("date", drop=False)
        self.panel.index.name = "calendar_index"
        self.covariates = [
            c for c in KNOWN_COLUMNS
            if c in panel.columns and not (drop_year and c == "year")
        ]
        self.history_columns = [
            *HISTORY_COLUMNS,
            *(TREND_COLUMNS if include_trend else []),
            *(LOG_HISTORY_COLUMNS if include_log_history else []),
            *(ORIGIN_CONTEXT_COLUMNS if include_origin_context else []),
            *(YOY_COLUMNS if include_yoy else []),
            *(PROMO_COLUMNS if include_promo_features else []),
            *(GROUP_ZERO_COLUMNS if include_group_zero_features else []),
            *(TRANSACTIONS_COLUMNS if self.include_transactions_features else []),
            *(OIL_COLUMNS if self.include_oil_features else []),
            *(COMPETITION_COLUMNS if include_competition_features else []),
            *(COMPETITION_OIL_TARGET_COLUMNS if (include_competition_features and self.include_oil_features) else []),
        ]
        self.calendar_extra_columns = list(RICH_CALENDAR_COLUMNS) if include_rich_calendar else []
        self.feature_columns = [
            *self.covariates,
            *self.calendar_extra_columns,
            "horizon",
            *self.history_columns,
        ]

    def snapshot(self, origin) -> pd.DataFrame:
        """One row per series; windows include origin, std uses ddof=0.

        A missing date stays NaN. Means/std/zero fractions use observed days;
        counts and exact-lag masks describe the missingness explicitly.
        """
        origin = calendar_day(origin)
        lookback_days = 55 if self.include_log_history else 28
        dates = pd.date_range(origin - pd.Timedelta(days=lookback_days), origin)
        values = self.sales.reindex(dates).to_numpy(dtype="float64")
        result = self.pairs.copy()
        for lag, name in LAG_NAMES.items():
            result[name] = values[-lag - 1]
        means, deviations, counts = {}, {}, {}
        for window in WINDOWS:
            mean, std, count = _nanmean_std_count(values[-window:], axis=0)
            means[window], deviations[window], counts[window] = mean, std, count
        for window in WINDOWS:
            result[f"sales_mean_{window}"] = means[window]
        if self.include_trend:
            result["sales_log_trend_7_28"] = (
                np.log1p(result["sales_mean_7"]) - np.log1p(result["sales_mean_28"])
            )
        for window in WINDOWS:
            result[f"sales_std_{window}"] = deviations[window]
        result["sales_zero_rate_28"] = np.divide((values[-28:] == 0).sum(axis=0), counts[28],
                                                  out=np.full(len(counts[28]), np.nan), where=counts[28] > 0)
        for window in WINDOWS:
            result[f"sales_observed_days_{window}"] = counts[window].astype("int16")
        for name in LAG_NAMES.values():
            result[f"{name}_missing"] = result[name].isna()

        if self.include_log_history:
            log_values = self.log1p_sales.reindex(dates).to_numpy(dtype="float64")
            result["sales_log1p_at_origin"] = log_values[-1]
            log_means, log_stds, log_counts = {}, {}, {}
            for window in EXTENDED_WINDOWS:
                mean, std, count = _nanmean_std_count(log_values[-window:], axis=0)
                log_means[window], log_stds[window], log_counts[window] = mean, std, count
                result[f"sales_log1p_mean_{window}"] = mean
            result["sales_log1p_std_7"] = log_stds[7]
            result["sales_log1p_std_28"] = log_stds[28]
            result["sales_log1p_median_28"] = _nanmedian_masked(log_values[-28:], axis=0)
            ages = np.arange(55, -1, -1, dtype="float64")
            weights = (0.5 ** (ages / 7.0))[:, None]
            valid = np.isfinite(log_values)
            weighted_sum = np.nansum(np.where(valid, log_values * weights, 0.0), axis=0)
            weight_sum = np.sum(np.where(valid, weights, 0.0), axis=0)
            result["sales_log1p_ewm_7d"] = np.divide(
                weighted_sum, weight_sum,
                out=np.full(weight_sum.shape, np.nan, dtype="float64"), where=weight_sum > 0,
            )
            result["sales_log1p_trend_7_28"] = log_means[7] - log_means[28]
            result["sales_log1p_trend_7_56"] = log_means[7] - log_means[56]
            result["sales_observed_days_56"] = log_counts[56].astype("int16")

        if self.include_origin_context:
            result["origin_dayofweek"] = np.int8(origin.dayofweek)
            result["origin_is_weekend"] = bool(origin.dayofweek >= 5)
            result["origin_is_payday"] = bool(origin.day == 15 or origin.is_month_end)
            result["origin_is_jan1"] = bool(origin.month == 1 and origin.day == 1)
            if self.store_holidays is not None and origin in self.store_holidays.index:
                holiday_row = self.store_holidays.loc[origin]
                result["origin_is_holiday"] = result["store_nbr"].map(holiday_row).eq(True).to_numpy(dtype=bool)
            else:
                result["origin_is_holiday"] = False
            origin_sales = values[-1]
            origin_stats = pd.DataFrame({
                "store_nbr": self.pairs["store_nbr"].to_numpy(),
                "obs": np.isfinite(origin_sales).astype("int32"),
                "zero": (origin_sales == 0).astype("int32"),
            }).groupby("store_nbr", sort=False).sum()
            zero_rate = np.divide(
                origin_stats["zero"].to_numpy(dtype="float64"),
                origin_stats["obs"].to_numpy(dtype="float64"),
                out=np.full(len(origin_stats), np.nan, dtype="float64"),
                where=origin_stats["obs"].to_numpy() > 0,
            )
            result["origin_store_zero_rate"] = result["store_nbr"].map(
                dict(zip(origin_stats.index, zero_rate))
            ).astype("float64")

        if self.include_promo_features:
            promo_28 = self.promo.reindex(dates[-28:]).to_numpy(dtype="float64")
            result["promo_at_origin"] = promo_28[-1]
            promo_m7, _, _ = _nanmean_std_count(promo_28[-7:], axis=0)
            promo_m28, promo_s28, promo_c28 = _nanmean_std_count(promo_28, axis=0)
            result["promo_mean_7"] = promo_m7
            result["promo_mean_28"] = promo_m28
            result["promo_std_28"] = promo_s28
            result["promo_nonzero_rate_28"] = np.divide(
                (promo_28 > 0).sum(axis=0), promo_c28,
                out=np.full(len(promo_c28), np.nan, dtype="float64"), where=promo_c28 > 0,
            )
            dates_180 = pd.date_range(origin - pd.Timedelta(days=179), origin)
            log_180 = self.log1p_sales.reindex(dates_180).to_numpy(dtype="float64")
            promo_180 = self.observed_promo.reindex(dates_180).to_numpy(dtype="float64")
            valid_180 = np.isfinite(log_180) & np.isfinite(promo_180)
            gt0_mean, _, _ = _nanmean_std_count(np.where(valid_180 & (promo_180 > 0), log_180, np.nan), axis=0)
            eq0_mean, _, _ = _nanmean_std_count(np.where(valid_180 & (promo_180 == 0), log_180, np.nan), axis=0)
            result["sales_log1p_promo_gt0_mean_180d"] = gt0_mean
            result["sales_log1p_promo_eq0_mean_180d"] = eq0_mean
            result["sales_promo_lift_180d"] = gt0_mean - eq0_mean

        if self.include_group_zero_features:
            dates_365 = pd.date_range(origin - pd.Timedelta(days=364), origin)
            vals_365 = self.sales.reindex(dates_365).to_numpy(dtype="float64")
            log_90 = self.log1p_sales.reindex(dates_365[-90:]).to_numpy(dtype="float64")
            pos_365 = np.isfinite(vals_365) & (vals_365 > 0)
            rev_pos = pos_365[::-1, :]
            has_pos_365 = rev_pos.any(axis=0)
            days_since = np.where(has_pos_365, np.argmax(rev_pos, axis=0), np.nan).astype("float64")
            log_m90, _, _ = _nanmean_std_count(log_90, axis=0)
            log_28 = log_90[-28:]
            log_nz28, _, _ = _nanmean_std_count(np.where(pos_365[-28:], log_28, np.nan), axis=0)
            log_m28, _, _ = _nanmean_std_count(log_28, axis=0)

            group_df = self.pairs.copy()
            group_df["_log28"] = log_m28
            group_df["_mean28"] = means[28]
            if self.store_meta is not None:
                group_df = group_df.merge(self.store_meta, on="store_nbr", how="left", sort=False)
            store_mean28_sum = group_df.groupby("store_nbr", observed=True)["_mean28"].transform("sum").to_numpy(dtype="float64")
            result["sales_nonzero_days_28"] = pos_365[-28:].sum(axis=0).astype("int16")
            result["sales_nonzero_days_90"] = pos_365[-90:].sum(axis=0).astype("int16")
            result["has_sale_last_90d"] = pos_365[-90:].any(axis=0)
            result["days_since_last_sale"] = days_since
            result["sales_log1p_mean_90"] = log_m90
            result["sales_log1p_mean_nonzero_28"] = log_nz28
            result["series_share_of_store_28"] = np.divide(
                means[28], store_mean28_sum + 1e-6,
                out=np.full(len(means[28]), np.nan, dtype="float64"),
                where=np.isfinite(means[28]),
            )
            result["store_log1p_mean_28"] = group_df.groupby("store_nbr", observed=True)["_log28"].transform("mean").to_numpy(dtype="float64")
            result["family_log1p_mean_28"] = group_df.groupby("family", observed=True)["_log28"].transform("mean").to_numpy(dtype="float64")
            if "cluster" in group_df:
                result["cluster_family_log1p_mean_28"] = group_df.groupby(["cluster", "family"], observed=True)["_log28"].transform("mean").to_numpy(dtype="float64")
            else:
                result["cluster_family_log1p_mean_28"] = np.nan
            if "city" in group_df:
                result["city_family_log1p_mean_28"] = group_df.groupby(["city", "family"], observed=True)["_log28"].transform("mean").to_numpy(dtype="float64")
            else:
                result["city_family_log1p_mean_28"] = np.nan

        if self.include_transactions_features:
            dates_28 = dates[-28:]
            tx_28 = self.transactions.reindex(dates_28).to_numpy(dtype="float64")
            log_tx_28 = self.log1p_transactions.reindex(dates_28).to_numpy(dtype="float64")
            tx_origin = tx_28[-1]
            tx_log_m7, _, _ = _nanmean_std_count(log_tx_28[-7:], axis=0)
            tx_log_m28, _, _ = _nanmean_std_count(log_tx_28, axis=0)
            tx_m28, _, _ = _nanmean_std_count(tx_28, axis=0)
            tx_trend = tx_log_m7 - tx_log_m28
            store_sales_28 = (
                pd.Series(means[28]).groupby(self.pairs["store_nbr"].to_numpy()).sum(min_count=1)
                .reindex(self.store_ids).to_numpy(dtype="float64")
            )
            valid_spt = np.isfinite(store_sales_28) & np.isfinite(tx_m28)
            sales_per_tx = np.divide(
                store_sales_28, tx_m28 + 1.0,
                out=np.full(len(self.store_ids), np.nan, dtype="float64"),
                where=valid_spt,
            )
            store_col = result["store_nbr"]
            result["trans_at_origin"] = store_col.map(dict(zip(self.store_ids, tx_origin))).astype("float64")
            result["trans_log1p_mean_7"] = store_col.map(dict(zip(self.store_ids, tx_log_m7))).astype("float64")
            result["trans_log1p_mean_28"] = store_col.map(dict(zip(self.store_ids, tx_log_m28))).astype("float64")
            result["trans_log1p_trend_7_28"] = store_col.map(dict(zip(self.store_ids, tx_trend))).astype("float64")
            result["store_sales_per_tx_28"] = store_col.map(dict(zip(self.store_ids, sales_per_tx))).astype("float64")

        if self.include_oil_features:
            dates_28 = dates[-28:]
            oil_28 = self.oil_ffill.reindex(dates_28).to_numpy(dtype="float64")[:, None]
            oil_ma7 = float(_nanmean_std_count(oil_28[-7:], axis=0)[0][0])
            oil_ma28 = float(_nanmean_std_count(oil_28, axis=0)[0][0])
            o0 = float(oil_28[-1, 0])
            o14 = float(oil_28[-15, 0])
            result["oil_diff_7_28"] = oil_ma7 - oil_ma28
            result["oil_pct_change_14"] = (o0 - o14) / o14 if (np.isfinite(o0) and np.isfinite(o14) and o14 > 0) else np.nan

        if self.include_competition_features:
            result = result.copy()
            comp_cols: dict[str, np.ndarray] = {}
            dates_140 = pd.date_range(origin - pd.Timedelta(days=139), origin)
            log_140 = self.log1p_sales.reindex(dates_140).to_numpy(dtype="float64")
            log_56 = log_140[-56:]
            log_28 = log_140[-28:]
            log_14 = log_140[-14:]
            log_7 = log_140[-7:]
            m3, _, _ = _nanmean_std_count(log_140[-3:], axis=0)
            m5, _, _ = _nanmean_std_count(log_140[-5:], axis=0)
            m7, _, _ = _nanmean_std_count(log_7, axis=0)
            m14, _, _ = _nanmean_std_count(log_14, axis=0)
            m28, _, _ = _nanmean_std_count(log_28, axis=0)
            m56, _, _ = _nanmean_std_count(log_56, axis=0)
            m140, _, _ = _nanmean_std_count(log_140, axis=0)
            ewm3 = _ewma_nan(log_28, 3.0)
            ewm14 = _ewma_nan(log_56, 14.0)
            ewm28 = _ewma_nan(log_140, 28.0)
            nohol_140 = self.nohol_log1p_sales.reindex(dates_140).to_numpy(dtype="float64")
            ewm14_nh = _ewma_nan(nohol_140[-56:], 14.0)
            ewm28_nh = _ewma_nan(nohol_140, 28.0)
            has7 = np.isfinite(log_7).any(axis=0)
            max7 = np.where(has7, np.max(np.where(np.isfinite(log_7), log_7, -np.inf), axis=0), np.nan)
            min7 = np.where(has7, np.min(np.where(np.isfinite(log_7), log_7, np.inf), axis=0), np.nan)

            comp_cols["sales_log1p_mean_3"] = m3
            comp_cols["sales_log1p_mean_5"] = m5
            comp_cols["sales_log1p_mean_140"] = m140
            comp_cols["sales_log1p_ewm_3d"] = ewm3
            comp_cols["sales_log1p_ewm_14d"] = ewm14
            comp_cols["sales_log1p_ewm_28d"] = ewm28
            comp_cols["sales_log1p_ewm_14d_nohol"] = ewm14_nh
            comp_cols["sales_log1p_ewm_28d_nohol"] = ewm28_nh
            comp_cols["sales_log1p_momentum_3_14"] = ewm3 - ewm14
            comp_cols["sales_log1p_momentum_14_56"] = m14 - m56
            comp_cols["sales_log1p_max_7"] = max7
            comp_cols["sales_log1p_min_7"] = min7

            slot_means, _, _ = _nanmean_std_count(log_56.reshape(8, 7, -1), axis=0)
            slot_eff = np.where(np.isfinite(slot_means) & np.isfinite(m56[None, :]), slot_means - m56[None, :], 0.0)
            deseason_56 = log_56 - np.tile(slot_eff, (8, 1))
            deseason_nohol_140 = nohol_140 - np.tile(slot_eff, (20, 1))
            comp_cols["_deseason_ewm_7d"] = _ewma_nan(deseason_56, 7.0)
            comp_cols["_deseason_ewm_3d"] = _ewma_nan(deseason_56[-28:], 3.0)
            comp_cols["_deseason_ewm_14d_nohol"] = _ewma_nan(deseason_nohol_140[-56:], 14.0)
            comp_cols["_deseason_ewm_28d_nohol"] = _ewma_nan(deseason_nohol_140, 28.0)
            comp_cols["_comp_m56"] = m56
            comp_cols["_comp_m28"] = m28

            reg_df = self.pairs.copy()
            if self.store_meta is not None:
                reg_df = reg_df.merge(self.store_meta, on="store_nbr", how="left", sort=False)
            if "state" in reg_df.columns:
                comp_cols["is_sierra_region"] = reg_df["state"].astype(str).isin(SIERRA_STATES).to_numpy(dtype=bool)
                grp_keys = ["state", "family"]
            else:
                comp_cols["is_sierra_region"] = np.zeros(len(reg_df), dtype=bool)
                grp_keys = ["family"]
            sf_m7 = reg_df.assign(_v=m7).groupby(grp_keys, observed=True)["_v"].transform("mean").to_numpy(dtype="float64")
            sf_m28 = reg_df.assign(_v=m28).groupby(grp_keys, observed=True)["_v"].transform("mean").to_numpy(dtype="float64")
            comp_cols["state_family_log1p_mean_7"] = sf_m7
            comp_cols["state_family_log1p_mean_28"] = sf_m28
            comp_cols["state_family_trend_7_28"] = sf_m7 - sf_m28

            yoy_orig_dates = pd.date_range(origin - pd.Timedelta(days=391), origin - pd.Timedelta(days=364))
            yoy_orig_log = self.yoy_log1p_sales.reindex(yoy_orig_dates).to_numpy(dtype="float64")
            comp_cols["yoy_origin_log1p_mean_28"] = _nanmean_std_count(yoy_orig_log, axis=0)[0]

            p28 = self.promo.reindex(dates_140[-28:]).to_numpy(dtype="float64")
            pm28_ser = _nanmean_std_count(p28, axis=0)[0]
            st_pm28 = pd.Series(pm28_ser).groupby(self.pairs["store_nbr"].to_numpy()).sum(min_count=1)
            comp_cols["_store_promo_m28"] = result["store_nbr"].map(st_pm28).to_numpy(dtype="float64")
            comp_cols["_series_promo_m28"] = pm28_ser

            # Short-term zero rates (7d / 14d) for intermittent demand & newly inactive series.
            raw_14 = self.sales.reindex(dates_140[-14:]).to_numpy(dtype="float64")
            raw_7 = raw_14[-7:]
            obs_7 = np.isfinite(raw_7).sum(axis=0)
            obs_14 = np.isfinite(raw_14).sum(axis=0)
            comp_cols["sales_zero_rate_7"] = np.divide(
                (raw_7 == 0).sum(axis=0), obs_7,
                out=np.full(obs_7.shape, np.nan, dtype="float64"), where=obs_7 > 0,
            )
            comp_cols["sales_zero_rate_14"] = np.divide(
                (raw_14 == 0).sum(axis=0), obs_14,
                out=np.full(obs_14.shape, np.nan, dtype="float64"), where=obs_14 > 0,
            )

            # Strictly causal 180-day per-series payday lift in log1p space + EB-26w DOW + promo==0 zero rate.
            dates_180 = pd.date_range(origin - pd.Timedelta(days=179), origin)
            log_180 = self.log1p_sales.reindex(dates_180).to_numpy(dtype="float64")
            pay_mask = np.asarray((dates_180.day == 15) | dates_180.is_month_end, dtype=bool)
            pay_mean, _, _ = _nanmean_std_count(log_180[pay_mask], axis=0)
            nonpay_mean, _, _ = _nanmean_std_count(log_180[~pay_mask], axis=0)
            comp_cols["series_payday_lift_180d"] = pay_mean - nonpay_mean

            promo_180_c = self.observed_promo.reindex(dates_180).to_numpy(dtype="float64")
            eq0_obs = np.isfinite(log_180) & np.isfinite(promo_180_c) & (promo_180_c == 0)
            eq0_cnt = eq0_obs.sum(axis=0)
            comp_cols["sales_zero_rate_promo_eq0_180d"] = np.divide(
                (eq0_obs & (log_180 == 0.0)).sum(axis=0),
                eq0_cnt,
                out=np.full(eq0_cnt.shape, np.nan, dtype="float64"),
                where=eq0_cnt > 0,
            )
            if not self.include_promo_features:
                valid_p180 = np.isfinite(log_180) & np.isfinite(promo_180_c)
                comp_cols["_comp_promo_gt0_m180"] = _nanmean_std_count(
                    np.where(valid_p180 & (promo_180_c > 0), log_180, np.nan), axis=0,
                )[0]
                comp_cols["_comp_promo_eq0_m180"] = _nanmean_std_count(
                    np.where(valid_p180 & (promo_180_c == 0), log_180, np.nan), axis=0,
                )[0]

            dates_182 = pd.date_range(origin - pd.Timedelta(days=181), origin)
            nohol_182 = self.nohol_log1p_sales.reindex(dates_182).to_numpy(dtype="float64")
            blk26 = nohol_182.reshape(26, 7, -1)
            blk_cnt = np.isfinite(blk26).sum(axis=1, keepdims=True)
            blk_mean = np.divide(
                np.nansum(blk26, axis=1, keepdims=True),
                blk_cnt,
                out=np.full(blk_cnt.shape, np.nan, dtype="float64"),
                where=blk_cnt > 0,
            )
            dow26_raw, _, dow26_cnt = _nanmean_std_count(blk26 - blk_mean, axis=0)
            fam_dow = np.zeros_like(dow26_raw)
            for fm in self._family_col_masks:
                fam_mean, _, _ = _nanmean_std_count(dow26_raw[:, fm], axis=1)
                fam_dow[:, fm] = fam_mean[:, None]
            lam = dow26_cnt / (dow26_cnt + 12.0)
            dow26_eb = lam * np.nan_to_num(dow26_raw, nan=0.0) + (1.0 - lam) * np.nan_to_num(fam_dow, nan=0.0)
            deseason_eb_182 = nohol_182 - np.tile(dow26_eb, (26, 1))
            for slot in range(7):
                comp_cols[f"_eb_dow_{slot}"] = dow26_eb[slot]
            comp_cols["_deseason_eb_ewm_7d_nohol"] = _ewma_nan(deseason_eb_182[-56:], 7.0)
            comp_cols["_deseason_eb_ewm_14d_nohol"] = _ewma_nan(deseason_eb_182[-84:], 14.0)
            comp_cols["_deseason_eb_ewm_28d_nohol"] = _ewma_nan(deseason_eb_182, 28.0)
            comp_cols["_deseason_eb_ewm_56d_nohol"] = _ewma_nan(deseason_eb_182, 56.0)

            result = pd.concat([result, pd.DataFrame(comp_cols, index=result.index)], axis=1)
        return result

    def target_weekday_snapshot(self, origin) -> pd.DataFrame:
        """History for each target weekday using exact same-weekday dates <= origin.

        Each weekday gets its four most recent calendar dates on that weekday at
        or before origin (or eight weeks when log history is enabled). Missing
        exact dates remain NaN; we never shift to a different weekday or use
        labels after origin.
        """
        origin = calendar_day(origin)
        n_weeks = 8 if (self.include_log_history or self.include_competition_features) else 4
        blocks = []
        ewm4_weights = np.array([0.46, 0.27, 0.16, 0.11], dtype="float64")[None, :]
        for weekday in range(7):
            days_back = (origin.dayofweek - weekday) % 7
            latest = origin - pd.Timedelta(days=days_back)
            dates = [latest - pd.Timedelta(days=7 * offset)
                     for offset in range(n_weeks)]
            values = self.sales.reindex(dates).to_numpy(dtype="float64").T
            recent4 = values[:, :4]
            mean, std, count = _nanmean_std_count(recent4, axis=1)

            block = self.pairs.copy()
            block["target_dayofweek"] = weekday
            for index, week in enumerate(TARGET_WEEKDAY_RECENCY):
                name = f"sales_same_weekday_recent_{week}"
                block[name] = recent4[:, index]
                block[f"{name}_missing"] = ~np.isfinite(recent4[:, index])
            block["sales_same_weekday_mean_4"] = mean
            block["sales_same_weekday_std_4"] = std
            block["sales_target_weekday_observed_weeks_4"] = count.astype("int8")

            log_values = None
            if self.include_log_history or self.include_competition_features:
                log_values = self.log1p_sales.reindex(dates).to_numpy(dtype="float64").T
                log_mean4, _, _ = _nanmean_std_count(log_values[:, :4], axis=1)
                log_mean8, log_std8, log_count8 = _nanmean_std_count(log_values, axis=1)
            if self.include_log_history:
                block["sales_same_weekday_log1p_mean_4"] = log_mean4
                block["sales_same_weekday_log1p_mean_8"] = log_mean8
                block["sales_same_weekday_log1p_median_8"] = _nanmedian_masked(log_values, axis=1)
                block["sales_same_weekday_log1p_std_8"] = log_std8
                block["sales_target_weekday_observed_weeks_8"] = log_count8.astype("int8")
            if self.include_competition_features:
                block["_latest_same_weekday_date"] = latest
                block["_comp_wk_m8"] = log_mean8
                rec4_log = log_values[:, :4]
                v4 = np.isfinite(rec4_log)
                w_sum = np.sum(np.where(v4, ewm4_weights, 0.0), axis=1)
                block["sales_same_weekday_ewm_4"] = np.divide(
                    np.nansum(np.where(v4, rec4_log * ewm4_weights, 0.0), axis=1),
                    w_sum,
                    out=np.full(len(block), np.nan, dtype="float64"),
                    where=w_sum > 0,
                )
                obs_wk8 = np.isfinite(values).sum(axis=1)
                block["sales_same_weekday_zero_rate_8"] = np.divide(
                    (values == 0).sum(axis=1), obs_wk8,
                    out=np.full(len(block), np.nan, dtype="float64"), where=obs_wk8 > 0,
                )
            if self.include_group_zero_features:
                if log_values is None:
                    log_recent4 = self.log1p_sales.reindex(dates[:4]).to_numpy(dtype="float64").T
                    log_mean4, _, _ = _nanmean_std_count(log_recent4, axis=1)
                block["family_same_weekday_log1p_mean_4"] = (
                    block.assign(_wk_log4=log_mean4)
                    .groupby("family", observed=True)["_wk_log4"]
                    .transform("mean")
                    .to_numpy(dtype="float64")
                )
            if self.include_transactions_features:
                tx_wk_log4 = self.log1p_transactions.reindex(dates[:4]).to_numpy(dtype="float64").T
                tx_wk_mean4, _, _ = _nanmean_std_count(tx_wk_log4, axis=1)
                block["trans_same_weekday_log1p_mean_4"] = (
                    block["store_nbr"].map(dict(zip(self.store_ids, tx_wk_mean4))).astype("float64")
                )
            if self.include_promo_features:
                promo_recent4 = self.promo.reindex(dates[:4]).to_numpy(dtype="float64").T
                promo_wk_mean4, _, _ = _nanmean_std_count(promo_recent4, axis=1)
                block["promo_same_weekday_mean_4"] = promo_wk_mean4
            blocks.append(block)
        return pd.concat(blocks, ignore_index=True)

    def promo_target_snapshot(self, origin, horizon_days: int) -> pd.DataFrame:
        """Causal onpromotion trajectory features up to each target date."""
        origin = calendar_day(origin)
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon_days)
        full_dates = pd.date_range(dates[0] - pd.Timedelta(days=27), dates[-1])
        promo_mat = self.promo.reindex(full_dates).to_numpy(dtype="float64")
        blocks = []
        for h_idx, target_date in enumerate(dates):
            t = 27 + h_idx
            today_promo = promo_mat[t]
            lag_1 = promo_mat[t - 1]
            lag_7 = promo_mat[t - 7]
            roll_7, _, _ = _nanmean_std_count(promo_mat[t - 6 : t + 1], axis=0)
            streak_win = promo_mat[t - 27 : t + 1]
            active = np.isfinite(streak_win) & (streak_win > 0)
            rev = active[::-1, :]
            has_false = (~rev).any(axis=0)
            streak = np.where(has_false, np.argmin(rev, axis=0), len(rev)).astype("int16")

            block = self.pairs.copy()
            block["date"] = target_date
            block["promo_lag_1"] = lag_1
            block["promo_lag_7"] = lag_7
            block["promo_diff_1"] = today_promo - lag_1
            block["promo_rolling_mean_7"] = roll_7
            block["promo_streak_days"] = streak
            blocks.append(block)
        return pd.concat(blocks, ignore_index=True)

    def yoy_snapshot(self, origin, horizon_days: int) -> pd.DataFrame:
        """Target-anchored Year-over-Year sales statistics using only dates <= origin."""
        origin = calendar_day(origin)
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon_days)
        anchor_start = dates[0] - pd.Timedelta(days=371)
        anchor_end = min(dates[-1] - pd.Timedelta(days=357), origin)
        blocks = []
        if anchor_start <= anchor_end:
            yoy_dates = pd.date_range(anchor_start, anchor_end)
            yoy_sales = self.yoy_sales.reindex(yoy_dates).to_numpy(dtype="float64")
            yoy_log = self.yoy_log1p_sales.reindex(yoy_dates).to_numpy(dtype="float64")
            max_idx = (origin - anchor_start).days
        else:
            yoy_sales = yoy_log = None
            max_idx = -1

        n_series = len(self.pairs)
        for h_idx, target_date in enumerate(dates):
            block = self.pairs.copy()
            block["date"] = target_date
            lag364_idx = h_idx + 7
            if yoy_sales is not None and lag364_idx <= max_idx:
                lag364 = yoy_sales[lag364_idx]
            else:
                lag364 = np.full(n_series, np.nan, dtype="float64")

            win_start = h_idx
            win_end = min(h_idx + 14, max_idx)
            if yoy_log is not None and win_start <= win_end:
                yoy_log_mean15, _, _ = _nanmean_std_count(yoy_log[win_start:win_end + 1], axis=0)
            else:
                yoy_log_mean15 = np.full(n_series, np.nan, dtype="float64")

            wk_indices = [idx for idx in (h_idx, h_idx + 7, h_idx + 14) if yoy_log is not None and idx <= max_idx]
            if wk_indices:
                yoy_wk_mean3, _, _ = _nanmean_std_count(yoy_log[wk_indices], axis=0)
            else:
                yoy_wk_mean3 = np.full(n_series, np.nan, dtype="float64")

            block["sales_yoy_lag_364"] = lag364
            block["sales_yoy_log1p_mean_15"] = yoy_log_mean15
            block["sales_yoy_same_weekday_log1p_mean_3"] = yoy_wk_mean3
            block["sales_yoy_lag_364_missing"] = ~np.isfinite(lag364)
            blocks.append(block)
        return pd.concat(blocks, ignore_index=True)

    def competition_target_snapshot(self, origin, horizon_days: int) -> pd.DataFrame:
        """Target-anchored exact same-weekday lags (>=21d, <=origin) and horizon promo window."""
        origin = calendar_day(origin)
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon_days)
        lag_start = dates[0] - pd.Timedelta(days=49)
        lag_end = min(dates[-1] - pd.Timedelta(days=21), origin)
        if lag_start <= lag_end:
            lag_dates = pd.date_range(lag_start, lag_end)
            lag_log_mat = self.log1p_sales.reindex(lag_dates).to_numpy(dtype="float64")
            max_lag_idx = (lag_end - lag_start).days
        else:
            lag_log_mat = None
            max_lag_idx = -1

        promo_full = pd.date_range(dates[0] - pd.Timedelta(days=7), dates[-1])
        promo_mat = self.promo.reindex(promo_full).to_numpy(dtype="float64")
        horizon_promo = promo_mat[7:]
        promo_h_mean, _, _ = _nanmean_std_count(horizon_promo, axis=0)

        oil_target_vals = None
        oil_target_ma28 = None
        if self.include_oil_features and self.oil_ffill is not None:
            oil_win_dates = pd.date_range(dates[0] - pd.Timedelta(days=27), dates[-1])
            oil_vec = self.oil_ffill.reindex(oil_win_dates).to_numpy(dtype="float64")
            oil_target_vals = oil_vec[27:]
            oil_target_ma28 = np.array([
                float(_nanmean_std_count(oil_vec[i : i + 28][:, None], axis=0)[0][0])
                for i in range(horizon_days)
            ], dtype="float64")

        n_series = len(self.pairs)
        blocks = []
        for h_idx, target_date in enumerate(dates):
            block = self.pairs.copy()
            block["date"] = target_date
            lag_cols = {}
            wk_stack = []
            for lag_d in (21, 28, 35, 42, 49):
                ref_day = target_date - pd.Timedelta(days=lag_d)
                idx = (ref_day - lag_start).days
                if lag_log_mat is not None and 0 <= idx <= max_lag_idx and ref_day <= origin:
                    arr = lag_log_mat[idx]
                else:
                    arr = np.full(n_series, np.nan, dtype="float64")
                lag_cols[lag_d] = arr
                wk_stack.append(arr)
            block["target_lag_21_log1p"] = lag_cols[21]
            block["target_lag_28_log1p"] = lag_cols[28]
            block["target_lag_35_log1p"] = lag_cols[35]
            block["target_same_dow_mean_21_49"] = _nanmean_std_count(np.vstack(wk_stack), axis=0)[0]

            block["_comp_promo_lag7"] = promo_mat[h_idx]
            block["promo_horizon_mean_16"] = promo_h_mean
            block["promo_lead_1_log1p"] = (
                np.log1p(np.maximum(horizon_promo[h_idx + 1], 0.0))
                if h_idx + 1 < horizon_days else np.full(n_series, np.nan, dtype="float64")
            )
            block["promo_lead_7_log1p"] = (
                np.log1p(np.maximum(horizon_promo[h_idx + 7], 0.0))
                if h_idx + 7 < horizon_days else np.full(n_series, np.nan, dtype="float64")
            )
            if oil_target_vals is not None:
                ot = float(oil_target_vals[h_idx])
                oma = float(oil_target_ma28[h_idx])
                block["oil_at_target"] = ot
                block["oil_target_vs_ma28"] = ot - oma if (np.isfinite(ot) and np.isfinite(oma)) else np.nan
            blocks.append(block)
        return pd.concat(blocks, ignore_index=True)

    def targets(self, origin, horizon_days: int = 16) -> pd.DataFrame:
        origin = calendar_day(origin)
        if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1:
            raise ValueError("horizon_days must be a positive integer")
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon_days)
        targets = self.panel.loc[dates[0]:dates[-1]].copy()
        counts = targets.groupby("date", observed=True).size().reindex(dates, fill_value=0)
        if not counts.eq(len(self.pairs)).all():
            raise ValueError("Forecast horizon must contain every series on every calendar day")
        return targets.sort_values("id").reset_index(drop=True)

    def clean_target_mask(self, frame: pd.DataFrame) -> np.ndarray:
        """True for training rows that are post-opening, open-store, non-earthquake, non-blackout."""
        dates = pd.to_datetime(frame["date"])
        keys = pd.MultiIndex.from_arrays([dates, frame["store_nbr"]])
        valid_store = self._valid_store_date_series.reindex(keys, fill_value=False).to_numpy(dtype=bool)
        non_eq = ~dates.between("2016-04-16", "2016-05-16").to_numpy(dtype=bool)
        mask = valid_store & non_eq
        if len(self._blackout_ym_fam) > 0 and "family" in frame.columns:
            fam_arr = frame["family"].astype(str).to_numpy()
            tgt_keys = pd.MultiIndex.from_arrays([dates.dt.to_period("M"), fam_arr])
            in_blk = tgt_keys.isin(self._blackout_ym_fam)
            if "origin" in frame.columns:
                orig_dates = pd.to_datetime(frame["origin"])
                orig_keys = pd.MultiIndex.from_arrays([orig_dates.dt.to_period("M"), fam_arr])
                in_blk = in_blk | orig_keys.isin(self._blackout_ym_fam)
            mask = mask & (~in_blk)
        return mask

    def build(self, origin, horizon_days: int = 16) -> pd.DataFrame:
        """Return features in original ID order; never include target sales/masks."""
        origin = calendar_day(origin)
        targets = self.targets(origin, horizon_days)
        frame = targets[["id", "date", *self.covariates]].copy()
        if self.include_rich_calendar:
            frame = frame.merge(
                rich_calendar_features(frame["date"]),
                on="date", how="left", validate="many_to_one", sort=False,
            )
            if self._store_holiday_series is not None:
                pre_keys = pd.MultiIndex.from_arrays([
                    frame["date"] + pd.Timedelta(days=1), frame["store_nbr"],
                ])
                post_keys = pd.MultiIndex.from_arrays([
                    frame["date"] - pd.Timedelta(days=1), frame["store_nbr"],
                ])
                frame["is_pre_holiday_1d"] = (
                    self._store_holiday_series.reindex(pre_keys, fill_value=False).to_numpy(dtype=bool)
                )
                frame["is_post_holiday_1d"] = (
                    self._store_holiday_series.reindex(post_keys, fill_value=False).to_numpy(dtype=bool)
                )
            else:
                frame["is_pre_holiday_1d"] = False
                frame["is_post_holiday_1d"] = False
            frame["is_pre_or_post_holiday"] = frame["is_pre_holiday_1d"] | frame["is_post_holiday_1d"]
        frame["origin"] = origin
        frame["horizon"] = (frame["date"] - origin).dt.days.astype("int16")
        frame = frame.merge(self.snapshot(origin), on=SERIES_KEYS, how="left", validate="many_to_one", sort=False).copy()
        frame["target_dayofweek"] = frame["date"].dt.dayofweek
        frame = frame.merge(self.target_weekday_snapshot(origin), on=[*SERIES_KEYS, "target_dayofweek"],
                            how="left", validate="many_to_one", sort=False)
        frame = frame.drop(columns="target_dayofweek")
        if self.include_yoy or self.include_competition_features:
            yoy_df = self.yoy_snapshot(origin, horizon_days)
            if self.include_yoy:
                frame = frame.merge(yoy_df, on=["date", *SERIES_KEYS], how="left", validate="many_to_one", sort=False)
            else:
                frame = frame.merge(
                    yoy_df[["date", *SERIES_KEYS, "sales_yoy_log1p_mean_15"]].rename(
                        columns={"sales_yoy_log1p_mean_15": "_comp_yoy_m15"}
                    ),
                    on=["date", *SERIES_KEYS], how="left", validate="many_to_one", sort=False,
                )
        if self.include_promo_features:
            frame = frame.copy()
            frame = frame.assign(
                store_total_promo_on_date=targets.groupby(["date", "store_nbr"], observed=True)["onpromotion"]
                .transform("sum")
                .to_numpy(dtype="float64"),
                family_total_promo_on_date=targets.groupby(["date", "family"], observed=True)["onpromotion"]
                .transform("sum")
                .to_numpy(dtype="float64"),
            )
            frame = frame.merge(
                self.promo_target_snapshot(origin, horizon_days),
                on=["date", *SERIES_KEYS], how="left", validate="many_to_one", sort=False,
            )
            onpromo = frame["onpromotion"].to_numpy(dtype="float64")
            pm28 = frame["promo_mean_28"].to_numpy(dtype="float64")
            ps28 = frame["promo_std_28"].to_numpy(dtype="float64")
            pm7 = frame["promo_mean_7"].to_numpy(dtype="float64")
            pwk4 = frame["promo_same_weekday_mean_4"].to_numpy(dtype="float64")
            st_tot = frame["store_total_promo_on_date"].to_numpy(dtype="float64")
            frame = frame.copy()
            frame = frame.assign(
                promo_diff_from_mean_28=onpromo - pm28,
                promo_ratio_to_mean_28=(onpromo + 1.0) / (pm28 + 1.0),
                promo_zscore_28=(onpromo - pm28) / (ps28 + 0.5),
                promo_diff_same_weekday_4=onpromo - pwk4,
                promo_share_in_store=onpromo / (st_tot + 1.0),
                promo_is_zero=onpromo == 0,
                promo_new_surge=(onpromo > 0) & (pm7 == 0.0),
            )
        if self.include_competition_features:
            frame = frame.merge(
                self.competition_target_snapshot(origin, horizon_days),
                on=["date", *SERIES_KEYS], how="left", validate="many_to_one", sort=False,
            )
            dow_eff = (frame["_comp_wk_m8"] - frame["_comp_m56"]).to_numpy(dtype="float64")
            dow_eff_zero = np.nan_to_num(dow_eff, nan=0.0)
            des7 = frame["_deseason_ewm_7d"].to_numpy(dtype="float64") + dow_eff_zero
            des3 = frame["_deseason_ewm_3d"].to_numpy(dtype="float64") + dow_eff_zero
            des14_nh = frame["_deseason_ewm_14d_nohol"].to_numpy(dtype="float64") + dow_eff_zero
            des28_nh = frame["_deseason_ewm_28d_nohol"].to_numpy(dtype="float64") + dow_eff_zero
            eb_slot = (frame["horizon"].to_numpy(dtype=np.int64) - 1) % 7
            eb_dow_mat = frame[[f"_eb_dow_{s}" for s in range(7)]].to_numpy(dtype="float64")
            eb_dow = np.nan_to_num(eb_dow_mat[np.arange(len(frame)), eb_slot], nan=0.0)
            des_eb_7 = frame["_deseason_eb_ewm_7d_nohol"].to_numpy(dtype="float64") + eb_dow
            des_eb_14 = frame["_deseason_eb_ewm_14d_nohol"].to_numpy(dtype="float64") + eb_dow
            des_eb_28 = frame["_deseason_eb_ewm_28d_nohol"].to_numpy(dtype="float64") + eb_dow
            des_eb_56 = frame["_deseason_eb_ewm_56d_nohol"].to_numpy(dtype="float64") + eb_dow
            rec_days = (frame["date"] - frame["_latest_same_weekday_date"]).dt.days.to_numpy(dtype="int8")

            yoy_m15 = (
                frame["sales_yoy_log1p_mean_15"] if "sales_yoy_log1p_mean_15" in frame.columns
                else frame["_comp_yoy_m15"]
            ).to_numpy(dtype="float64")
            yoy_orig28 = frame["yoy_origin_log1p_mean_28"].to_numpy(dtype="float64")
            yoy_delta = yoy_m15 - yoy_orig28
            reg_grp_cols = ["date", "state", "family"] if "state" in frame.columns else ["date", "family"]
            st_fam_yoy_delta = (
                frame.assign(_yd=yoy_delta)
                .groupby(reg_grp_cols, observed=True)["_yd"]
                .transform("mean")
                .to_numpy(dtype="float64")
            )
            eff_yoy_delta = np.where(np.isfinite(yoy_delta), yoy_delta, st_fam_yoy_delta)
            comp_m28 = frame["_comp_m28"].to_numpy(dtype="float64")
            yoy_proj = np.where(
                np.isfinite(comp_m28),
                comp_m28 + np.nan_to_num(eff_yoy_delta, nan=0.0),
                np.nan,
            )

            onpromo = frame["onpromotion"].to_numpy(dtype="float64")
            log1p_onp = np.log1p(np.maximum(onpromo, 0.0))
            st_tot_p = (
                frame["store_total_promo_on_date"].to_numpy(dtype="float64")
                if "store_total_promo_on_date" in frame.columns
                else targets.groupby(["date", "store_nbr"], observed=True)["onpromotion"].transform("sum").to_numpy(dtype="float64")
            )
            is_ny = ((frame["date"].dt.month == 1) & (frame["date"].dt.day == 1)).to_numpy(dtype=bool)
            st_pm28 = frame["_store_promo_m28"].to_numpy(dtype="float64")
            is_raw_dropout = (~is_ny) & (st_tot_p <= 2.0) & np.isfinite(st_pm28) & (st_pm28 > 20.0)
            is_dropout = is_raw_dropout.copy()
            if len(self._sanitized_dropout_keys) > 0:
                ds_keys = pd.MultiIndex.from_arrays([frame["date"], frame["store_nbr"]])
                is_dropout |= ds_keys.isin(self._sanitized_dropout_keys)
            lag7_p = frame["_comp_promo_lag7"].to_numpy(dtype="float64")
            eff_raw_p = np.maximum(np.where(is_raw_dropout & np.isfinite(lag7_p), lag7_p, onpromo), 0.0)
            eff_log1p_p = np.log1p(eff_raw_p)
            ser_pm28 = np.nan_to_num(frame["_series_promo_m28"].to_numpy(dtype="float64"), nan=0.0)
            promo_cap_log1p = np.log1p(np.maximum(ser_pm28, 0.0) * 2.5 + 3.0)
            eff_log1p_p_clipped = np.minimum(eff_log1p_p, promo_cap_log1p)
            gt0_180 = (
                frame["sales_log1p_promo_gt0_mean_180d"] if "sales_log1p_promo_gt0_mean_180d" in frame.columns
                else frame["_comp_promo_gt0_m180"]
            ).to_numpy(dtype="float64")
            eq0_180 = (
                frame["sales_log1p_promo_eq0_mean_180d"] if "sales_log1p_promo_eq0_mean_180d" in frame.columns
                else frame["_comp_promo_eq0_m180"]
            ).to_numpy(dtype="float64")
            promo_regime_180 = np.where(onpromo > 0, gt0_180, eq0_180)
            fam_gt0_rate = (
                targets["onpromotion"]
                .gt(0)
                .astype("float64")
                .groupby([targets["date"], targets["family"]], observed=True)
                .transform("mean")
                .to_numpy(dtype="float64")
            )
            st_fam_p = (
                frame.assign(_ep=eff_log1p_p)
                .groupby(reg_grp_cols, observed=True)["_ep"]
                .transform("mean")
                .to_numpy(dtype="float64")
            )
            frame = frame.copy()
            frame = frame.assign(
                series_dow_effect_8w=dow_eff,
                deseason_ewm_7d_pred=des7,
                deseason_ewm_3d_pred=des3,
                deseason_ewm_14d_nohol=des14_nh,
                deseason_ewm_28d_nohol=des28_nh,
                series_dow_effect_eb_26w=eb_dow,
                deseason_eb_ewm_7d_nohol=des_eb_7,
                deseason_eb_ewm_14d_nohol=des_eb_14,
                deseason_eb_ewm_28d_nohol=des_eb_28,
                deseason_eb_ewm_56d_nohol=des_eb_56,
                same_weekday_recency_days=rec_days,
                yoy_seasonal_delta=yoy_delta,
                state_family_yoy_delta=st_fam_yoy_delta,
                yoy_projected_log1p=yoy_proj,
                log1p_onpromotion=log1p_onp,
                is_store_promo_dropout=is_dropout,
                effective_log1p_promo=eff_log1p_p,
                effective_log1p_promo_clipped=eff_log1p_p_clipped,
                promo_regime_level_180d=promo_regime_180,
                family_promo_gt0_rate_on_date=fam_gt0_rate,
                promo_diff_horizon_mean=onpromo - frame["promo_horizon_mean_16"].to_numpy(dtype="float64"),
                state_family_promo_on_date=st_fam_p,
            )
        if len(frame) != len(targets) or not frame["id"].equals(targets["id"]):
            raise AssertionError("Feature join changed target IDs/order")
        out = frame[["id", "date", "origin", *self.feature_columns]].copy()
        if self.float32_features:
            float64_cols = [c for c in self.feature_columns if out[c].dtype == "float64"]
            if float64_cols:
                out[float64_cols] = out[float64_cols].astype("float32")
                out = out.copy()
        return out

    def labels(self, origin, horizon_days: int = 16) -> pd.DataFrame:
        targets = self.targets(origin, horizon_days)
        if not targets["sales_observed"].all():
            raise ValueError("Labels unavailable for this horizon")
        return targets[["id", "sales"]].copy()


def training_origins(first_date, cutoff, horizon_days: int = 16, step_days: int = 16) -> list[pd.Timestamp]:
    """Calendar origins whose ENTIRE label horizon is known at cutoff."""
    for name, value in (("horizon_days", horizon_days), ("step_days", step_days)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    first = calendar_day(first_date) + pd.Timedelta(days=28)
    last = calendar_day(cutoff) - pd.Timedelta(days=horizon_days)
    if first > last:
        return []
    return list(reversed(pd.date_range(start=last, periods=(last - first).days // step_days + 1,
                                      freq=f"-{step_days}D")))


def prepare_feature_datasets(panel_path: Path, output_dir: Path, report_dir: Path,
                             stages: dict | None = None, horizon_days: int = 16,
                             step_days: int = 16, progress=None, include_trend: bool = False,
                             include_log_history: bool = False, include_origin_context: bool = False,
                             include_yoy: bool = False, include_promo_features: bool = False,
                             include_rich_calendar: bool = False, drop_year: bool = False,
                             clean_training_noise: bool = False, min_train_origin=None,
                             include_group_zero_features: bool = False,
                             include_aux_features: bool = False,
                             include_transactions_features: bool = False,
                             include_oil_features: bool = False,
                             clean_history_noise: bool = False,
                             clean_promo_anomalies: bool = False,
                             include_competition_features: bool = False,
                             float32_features: bool = False,
                             transactions_path: Path | None = None,
                             oil_path: Path | None = None) -> dict:
    """Stream historical training blocks to separate, cutoff-safe stage files."""
    panel_path, output_dir, report_dir = map(Path, (panel_path, output_dir, report_dir))
    stage_days = {name: calendar_day(day) for name, day in (DEFAULT_STAGES if stages is None else stages).items()}
    if set(stage_days) != {"tuning", "validation", "test"}:
        raise ValueError("Stages must be tuning, validation and test")
    if not stage_days["tuning"] < stage_days["validation"] < stage_days["test"]:
        raise ValueError("Stage origins must increase")
    min_origin_day = calendar_day(min_train_origin) if min_train_origin is not None else None
    use_tx = include_aux_features or include_transactions_features
    use_oil = include_aux_features or include_oil_features
    transactions_df = None
    oil_df = None
    aux_hashes = {}
    if use_tx:
        if transactions_path is None:
            raise ValueError("transactions_path is required when transactions features are enabled")
        transactions_path = Path(transactions_path)
        aux_hashes["transactions_sha256"] = sha256_file(transactions_path)
        transactions_df = pd.read_csv(
            transactions_path, dtype={"store_nbr": "int16", "transactions": "int32"}, parse_dates=["date"],
        )
    if use_oil:
        if oil_path is None:
            raise ValueError("oil_path is required when oil features are enabled")
        oil_path = Path(oil_path)
        aux_hashes["oil_sha256"] = sha256_file(oil_path)
        oil_df = pd.read_csv(oil_path, parse_dates=["date"])
    before = sha256_file(panel_path)
    builder = HistoryFeatureBuilder(
        pd.read_parquet(panel_path),
        include_trend=include_trend,
        include_log_history=include_log_history,
        include_origin_context=include_origin_context,
        include_yoy=include_yoy,
        include_promo_features=include_promo_features,
        include_rich_calendar=include_rich_calendar,
        drop_year=drop_year,
        include_group_zero_features=include_group_zero_features,
        include_aux_features=include_aux_features,
        include_transactions_features=include_transactions_features,
        include_oil_features=include_oil_features,
        clean_history_noise=clean_history_noise,
        clean_promo_anomalies=clean_promo_anomalies,
        include_competition_features=include_competition_features,
        float32_features=float32_features,
        transactions=transactions_df,
        oil=oil_df,
    )
    if progress is not None and builder.sanitized_promo_dates:
        progress(f"Sanitized catalog-wide promo anomaly dates: {builder.sanitized_promo_dates}")
    if progress is not None and len(builder._sanitized_dropout_keys) > 0:
        progress(f"Sanitized store promo dropout store-days: {len(builder._sanitized_dropout_keys)}")
    if progress is not None and len(builder._blackout_ym_fam) > 0:
        progress(f"Detected {len(builder._blackout_ym_fam)} post-launch family-month blackouts")
    experimental = [
        *(TREND_COLUMNS if include_trend else []),
        *(LOG_HISTORY_COLUMNS if include_log_history else []),
        *(ORIGIN_CONTEXT_COLUMNS if include_origin_context else []),
        *(YOY_COLUMNS if include_yoy else []),
        *(PROMO_COLUMNS if include_promo_features else []),
        *(RICH_CALENDAR_COLUMNS if include_rich_calendar else []),
        *(GROUP_ZERO_COLUMNS if include_group_zero_features else []),
        *(TRANSACTIONS_COLUMNS if use_tx else []),
        *(OIL_COLUMNS if use_oil else []),
        *(COMPETITION_COLUMNS if include_competition_features else []),
        *(COMPETITION_OIL_TARGET_COLUMNS if (include_competition_features and use_oil) else []),
    ]
    report = {"complete": False, "source_file": panel_path.name, "source_sha256": before, **aux_hashes,
              "horizon_days": horizon_days,
              "training_step_days": step_days, "std_ddof": 0, "windows_include_origin": True,
              "drop_year": drop_year, "clean_training_noise": clean_training_noise,
              "clean_history_noise": clean_history_noise,
              "clean_promo_anomalies": clean_promo_anomalies,
              "sanitized_promo_dates": builder.sanitized_promo_dates,
              "sanitized_dropout_store_days": int(len(builder._sanitized_dropout_keys)),
              "blackout_family_months_count": int(len(builder._blackout_ym_fam)),
              "include_competition_features": include_competition_features,
              "float32_features": float32_features,
              "min_train_origin": str(min_origin_day.date()) if min_origin_day is not None else None,
              "missing_policy": "NaN retained; statistics/zero rates use observed days only; no label imputation",
              "feature_columns": builder.feature_columns, "metadata_columns": ["id", "date", "origin"],
              "history_columns": builder.history_columns,
              "experimental_features": experimental, "stages": {},
              "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pa.__version__}}
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    partials: list[tuple[Path, Path]] = []
    job_id = uuid.uuid4().hex

    def destination(stage, name):
        folder = output_dir / stage
        folder.mkdir(parents=True, exist_ok=True)
        final = folder / name
        partial = folder / f".{name}.{job_id}.partial"
        partials.append((partial, final))
        return partial

    def write_frame(stage, name, frame):
        frame.to_parquet(destination(stage, name), index=False, engine="pyarrow")

    try:
        with ExitStack() as stack:
            writers = {}
            for name, origin in stage_days.items():
                frame = builder.build(origin, horizon_days)
                if "feature_schema" not in report:
                    report["feature_schema"] = [{"name": field.name, "type": str(field.type)}
                                                for field in pa.Table.from_pandas(frame, preserve_index=False).schema]
                targets = builder.targets(origin, horizon_days)
                if name == "test":
                    if not targets["is_test"].all():
                        raise ValueError("Test stage must refer only to original test rows")
                elif not targets["sales_observed"].all():
                    raise ValueError("Validation stages require observed labels")
                write_frame(name, "features.parquet", frame)
                if name != "test":
                    write_frame(name, "labels.parquet", builder.labels(origin, horizon_days))
                report["stages"][name] = {
                    "origin": str(origin.date()), "forecast_start": str((origin + pd.Timedelta(days=1)).date()),
                    "forecast_end": str((origin + pd.Timedelta(days=horizon_days)).date()),
                    "forecast_rows": len(frame), "train_rows": 0, "filtered_noise_rows": 0,
                    "train_origins": [], "skipped_origins": [],
                    "history_missing_cells": {c: int(frame[c].isna().sum()) for c in builder.history_columns},
                }
                # Build backwards from each cutoff, including its latest eligible origin.
                origins = training_origins(builder.sales.index.min(), origin, horizon_days, step_days)
                if min_origin_day is not None:
                    origins = [d for d in origins if d >= min_origin_day]
                report["stages"][name]["candidate_origins"] = [str(d.date()) for d in origins]
                writers[name] = (destination(name, "train.parquet"), None)
            all_origins = sorted({pd.Timestamp(day) for stage in report["stages"].values() for day in stage["candidate_origins"]})
            for number, origin in enumerate(all_origins, 1):
                eligible = [name for name in stage_days if str(origin.date()) in report["stages"][name]["candidate_origins"]]
                try:
                    labels = builder.labels(origin, horizon_days)
                    frame = builder.build(origin, horizon_days)
                except ValueError as error:
                    if "every series on every calendar day" not in str(error):
                        raise
                    for name in eligible:
                        report["stages"][name]["skipped_origins"].append(str(origin.date()))
                    continue
                frame = frame.assign(sales=labels["sales"].to_numpy(dtype="float64"))
                dropped_rows = 0
                if clean_training_noise:
                    keep = builder.clean_target_mask(frame)
                    dropped_rows = int((~keep).sum())
                    frame = frame.loc[keep].reset_index(drop=True)
                if frame.empty:
                    for name in eligible:
                        report["stages"][name]["filtered_noise_rows"] += dropped_rows
                    continue
                table = pa.Table.from_pandas(frame, preserve_index=False)
                for name in eligible:
                    if origin + pd.Timedelta(days=horizon_days) > stage_days[name]:
                        raise AssertionError("Training labels exceed stage cutoff")
                    path, writer = writers[name]
                    if writer is None:
                        writer = stack.enter_context(pq.ParquetWriter(path, table.schema, compression="snappy"))
                        writers[name] = (path, writer)
                    writer.write_table(table)
                    report["stages"][name]["train_rows"] += len(frame)
                    report["stages"][name]["filtered_noise_rows"] += dropped_rows
                    report["stages"][name]["train_origins"].append(str(origin.date()))
                if progress is not None and (number % 10 == 0 or number == len(all_origins)):
                    progress(f"Historical origins: {number}/{len(all_origins)}; latest={origin.date()}")
            if any(stage["train_rows"] == 0 for stage in report["stages"].values()):
                raise ValueError("Not enough observed history to create training samples for every stage")
        if sha256_file(panel_path) != before:
            raise RuntimeError("Base panel changed during feature generation")
        report["files"] = {}
        for partial, final in partials:
            meta = pq.read_metadata(partial)
            report["files"][final.relative_to(output_dir).as_posix()] = {
                "rows": meta.num_rows, "columns": meta.num_columns, "sha256": sha256_file(partial)}
        for partial, final in partials:
            partial.replace(final)
        report["complete"] = True
        (report_dir / "features_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        lines = ["# Bàn giao features lịch sử TV1", "", "Nguồn: bảng nền Parquet; CSV và nhãn gốc không thay đổi.", "",
                 "Mỗi dòng học/dự báo có khóa (origin, id). Features lịch sử cố định tại origin; horizon là số ngày dự báo trước.",
                 "Độ lệch chuẩn chia N (ddof=0); cửa sổ gồm origin. Ngày thiếu giữ NaN; trung bình/tỷ lệ số 0 chỉ tính trên ngày đã quan sát.",
                 "Tập features kiểm tra/test không chứa sales, is_test hay sales_observed; đáp án kiểm tra lưu riêng.", "",
                 "| Bộ | Origin | Dòng học | Dòng dự báo | Số mốc học bỏ qua do thiếu ngày đích |", "|---|---|---:|---:|---:|"]
        for name, info in report["stages"].items():
            lines.append(f"| {name} | {info['origin']} | {info['train_rows']:,} | {info['forecast_rows']:,} | {len(info['skipped_origins'])} |")
        lines += ["", f"Mốc học cách nhau {step_days} ngày, chỉ dùng các khoảng có đủ ngày/chuỗi và toàn bộ đáp án không vượt cutoff của từng bộ.",
                  "Các cột đầu vào được liệt kê trong features_manifest.json; id/date/origin là metadata, sales là đáp án của train.parquet.",
                  "TV2 tự chọn/mã hóa đầu vào; TV3 dùng bảng nền để tạo chuỗi; TV4 quản lý phép chấm và XAI."]
        (report_dir / "features_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return report
    finally:
        for partial, _ in partials:
            if partial.exists():
                partial.unlink()
