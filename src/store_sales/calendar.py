"""Calendar and store-scoped holiday features; no sales-derived features."""
from __future__ import annotations

import numpy as np
import pandas as pd


HOLIDAY_COLUMNS = [
    "is_holiday", "is_national_holiday", "is_regional_holiday",
    "is_local_holiday", "is_transfer_day", "is_bridge_day",
    "is_additional_day", "is_work_day", "is_event",
    "is_transferred_original",
]


def rich_calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Payday-distance, cyclical annual/weekly, New Year and earthquake flags."""
    frame = pd.DataFrame({"date": pd.to_datetime(dates).drop_duplicates()})
    frame = frame.sort_values("date").reset_index(drop=True)
    dt = frame["date"].dt
    day = dt.day.to_numpy(dtype="int16")
    month = dt.month.to_numpy(dtype="int16")
    dayofweek = dt.dayofweek.to_numpy(dtype="int16")
    dayofyear = dt.dayofyear.to_numpy(dtype="int16")
    days_in_month = dt.days_in_month.to_numpy(dtype="int16")
    is_month_end = dt.is_month_end.to_numpy(dtype=bool)
    is_payday = (day == 15) | is_month_end

    days_since_payday = np.where(
        is_payday, 0, np.where(day > 15, day - 15, day),
    ).astype("int8")
    days_to_payday = np.where(
        is_payday, 0, np.where(day < 15, 15 - day, days_in_month - day),
    ).astype("int8")

    frame["days_in_month"] = days_in_month.astype("int8")
    frame["is_month_start"] = day == 1
    frame["is_month_end"] = is_month_end
    frame["days_since_payday"] = days_since_payday
    frame["days_to_payday"] = days_to_payday
    frame["is_post_payday_1_2"] = (days_since_payday >= 1) & (days_since_payday <= 2)
    frame["dayofyear"] = dayofyear
    frame["weekofyear"] = dt.isocalendar().week.to_numpy(dtype="int8")
    doy_angle = 2.0 * np.pi * dayofyear / 365.25
    dow_angle = 2.0 * np.pi * dayofweek / 7.0
    frame["doy_sin"] = np.sin(doy_angle)
    frame["doy_cos"] = np.cos(doy_angle)
    frame["dow_sin"] = np.sin(dow_angle)
    frame["dow_cos"] = np.cos(dow_angle)
    frame["is_new_year_day"] = (month == 1) & (day == 1)
    frame["is_earthquake_window"] = frame["date"].between("2016-04-16", "2016-05-16")
    return frame


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    """One row per observed date. No implicit insertion of missing sales dates."""
    frame = pd.DataFrame({"date": pd.to_datetime(dates).drop_duplicates()})
    frame = frame.sort_values("date").reset_index(drop=True)
    date = frame["date"].dt
    frame["year"] = date.year.astype("int16")
    frame["month"] = date.month.astype("int8")
    frame["day"] = date.day.astype("int8")
    frame["dayofweek"] = date.dayofweek.astype("int8")
    frame["is_weekend"] = date.dayofweek.ge(5)
    frame["is_payday"] = date.day.eq(15) | date.is_month_end
    return frame


def holiday_features(holidays: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Aggregate holiday flags to (date, store_nbr) before joining sales.

    A transferred original date is recorded but is not treated as a holiday.
    Regional/local events apply only to matching state/city, respectively.
    """
    records: list[dict] = []
    for row in holidays.itertuples(index=False):
        if pd.isna(row.date) or pd.isna(row.transferred):
            raise ValueError("Holiday date and transferred must be present")
        locale = str(row.locale)
        if locale == "National":
            applicable = stores
        elif locale == "Regional":
            applicable = stores.loc[stores["state"].eq(row.locale_name)]
        elif locale == "Local":
            applicable = stores.loc[stores["city"].eq(row.locale_name)]
        else:
            raise ValueError(f"Unknown holiday locale: {locale!r}")
        raw_transferred = row.transferred
        if isinstance(raw_transferred, str) and raw_transferred.lower() not in {"true", "false"}:
            raise ValueError(f"Invalid transferred value: {raw_transferred!r}")
        transferred = (
            str(raw_transferred).lower() == "true"
            if isinstance(raw_transferred, str) else bool(raw_transferred)
        )
        kind = str(row.type)
        if kind not in {"Holiday", "Transfer", "Bridge", "Additional", "Work Day", "Event"}:
            raise ValueError(f"Unknown holiday type: {kind!r}")
        actual_holiday = kind in {"Holiday", "Transfer", "Bridge", "Additional"} and not transferred
        for store in applicable["store_nbr"]:
            flags = dict.fromkeys(HOLIDAY_COLUMNS, False)
            flags["is_holiday"] = actual_holiday
            flags[f"is_{locale.lower()}_holiday"] = actual_holiday
            flags["is_transfer_day"] = kind == "Transfer" and not transferred
            flags["is_bridge_day"] = kind == "Bridge" and not transferred
            flags["is_additional_day"] = kind == "Additional" and not transferred
            flags["is_work_day"] = kind == "Work Day" and not transferred
            flags["is_event"] = kind == "Event" and not transferred
            flags["is_transferred_original"] = transferred
            records.append({"date": pd.Timestamp(row.date), "store_nbr": store, **flags})
    columns = ["date", "store_nbr", *HOLIDAY_COLUMNS]
    if not records:
        return pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "store_nbr": pd.Series(dtype=stores["store_nbr"].dtype),
            **{name: pd.Series(dtype=bool) for name in HOLIDAY_COLUMNS},
        })[columns]
    return pd.DataFrame(records).groupby(["date", "store_nbr"], as_index=False)[HOLIDAY_COLUMNS].max()
