"""Hand-calculated calendar features, temporal isolation and handoff contracts."""
from pathlib import Path
import json
import math
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from store_sales.features import HistoryFeatureBuilder, prepare_feature_datasets, training_origins
from store_sales.ml_models import feature_columns


def sample_panel():
    # 29 history dates; store 2 makes cross-series mistakes easy to detect.
    values = [5] + [10] * 7 + [20] * 7 + [30] * 7 + [0, 20, 20, 20, 20, 20, 40]
    rows = []
    for i, day in enumerate(pd.date_range("2017-07-02", "2017-08-31")):
        for store in (1, 2):
            is_test = day > pd.Timestamp("2017-08-15")
            sales = (values[i] if i < len(values) else 5000) * store
            rows.append({"id": len(rows), "date": day, "store_nbr": store, "family": "A",
                         "sales": np.nan if is_test else sales, "is_test": is_test,
                         "sales_observed": not is_test, "onpromotion": i % 3,
                         "dayofweek": day.dayofweek})
    return pd.DataFrame(rows)


class HistoryFeatureTests(unittest.TestCase):
    def setUp(self):
        self.panel = sample_panel()
        self.origin = pd.Timestamp("2017-07-30")

    def test_hand_calculated_lags_means_std_and_zeros(self):
        snapshot = HistoryFeatureBuilder(self.panel).snapshot(self.origin).set_index("store_nbr")
        row = snapshot.loc[1]
        self.assertEqual([row["sales_at_origin"], row["sales_origin_lag_7"], row["sales_origin_lag_14"], row["sales_origin_lag_28"]], [40, 30, 20, 5])
        self.assertEqual([row[f"sales_mean_{n}"] for n in (7, 14, 28)], [20, 25, 20])
        trend_row = HistoryFeatureBuilder(self.panel, include_trend=True).snapshot(self.origin).set_index("store_nbr").loc[1]
        self.assertAlmostEqual(trend_row["sales_log_trend_7_28"], math.log1p(20) - math.log1p(20))
        self.assertNotIn("sales_log_trend_7_28", snapshot.columns)
        self.assertAlmostEqual(row["sales_std_7"], math.sqrt(800 / 7))
        self.assertAlmostEqual(row["sales_std_14"], math.sqrt(1150 / 14))
        self.assertAlmostEqual(row["sales_std_28"], math.sqrt(2200 / 28))
        self.assertAlmostEqual(row["sales_zero_rate_28"], 1 / 28)
        self.assertEqual(row["sales_observed_days_28"], 28)
        self.assertEqual(snapshot.loc[2, "sales_at_origin"], 80)
        self.assertAlmostEqual(snapshot.loc[2, "sales_std_7"], 2 * row["sales_std_7"])

    def test_missing_calendar_date_is_not_zero_or_previous_row(self):
        missing = self.panel.loc[~((self.panel.date == "2017-07-23") & (self.panel.store_nbr == 1))]
        row = HistoryFeatureBuilder(missing).snapshot(self.origin).set_index("store_nbr").loc[1]
        self.assertTrue(pd.isna(row["sales_origin_lag_7"]))
        self.assertTrue(row["sales_origin_lag_7_missing"])
        self.assertEqual(row["sales_observed_days_28"], 27)
        self.assertAlmostEqual(row["sales_mean_28"], 530 / 27)
        trend_row = HistoryFeatureBuilder(missing, include_trend=True).snapshot(self.origin).set_index("store_nbr").loc[1]
        self.assertAlmostEqual(trend_row["sales_log_trend_7_28"], math.log1p(row["sales_mean_7"]) - math.log1p(row["sales_mean_28"]))
        self.assertAlmostEqual(row["sales_zero_rate_28"], 1 / 27)

    def test_future_labels_do_not_change_any_feature_for_whole_horizon(self):
        before = self.panel.copy(deep=True)
        first = HistoryFeatureBuilder(self.panel).build(self.origin)
        changed = self.panel.copy()
        changed.loc[(changed.date > self.origin) & changed.sales_observed, "sales"] = 1e12
        second = HistoryFeatureBuilder(changed).build(self.origin)
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(before, self.panel)
        self.assertFalse({"sales", "log_sales", "is_test", "sales_observed"} & set(first.columns))
        for _, group in first.groupby("store_nbr"):
            self.assertEqual(group["sales_at_origin"].nunique(), 1)
            self.assertEqual(group["horizon"].tolist(), list(range(1, 17)))

    def test_target_weekday_history_uses_latest_known_matching_weekdays(self):
        frame = HistoryFeatureBuilder(self.panel).build(self.origin)
        monday = frame.loc[(frame.store_nbr == 1) & (frame.horizon == 1)].iloc[0]
        self.assertEqual([monday[f"sales_same_weekday_recent_{week}"] for week in range(1, 5)],
                         [0, 30, 20, 10])
        self.assertEqual(monday["sales_same_weekday_mean_4"], 15)
        self.assertEqual(monday["sales_target_weekday_observed_weeks_4"], 4)
        # For a target beyond seven days, recent history still stops at origin.
        monday_later = frame.loc[(frame.store_nbr == 1) & (frame.horizon == 8)].iloc[0]
        self.assertEqual(monday_later["sales_same_weekday_recent_1"], 0)

    def test_missing_target_weekday_date_stays_missing(self):
        missing = self.panel.loc[~((self.panel.date == "2017-07-24") & (self.panel.store_nbr == 1))]
        row = HistoryFeatureBuilder(missing).build(self.origin).loc[
            lambda frame: (frame.store_nbr == 1) & (frame.horizon == 1)
        ].iloc[0]
        self.assertTrue(pd.isna(row["sales_same_weekday_recent_1"]))
        self.assertTrue(row["sales_same_weekday_recent_1_missing"])
        self.assertEqual(row["sales_target_weekday_observed_weeks_4"], 3)
        self.assertEqual(row["sales_same_weekday_mean_4"], 20)

    def test_trend_feature_is_opt_in_and_does_not_use_future_labels(self):
        standard = HistoryFeatureBuilder(self.panel).build(self.origin)
        experimental = HistoryFeatureBuilder(self.panel, include_trend=True).build(self.origin)
        self.assertNotIn("sales_log_trend_7_28", standard.columns)
        self.assertIn("sales_log_trend_7_28", experimental.columns)
        changed = self.panel.copy()
        changed.loc[(changed.date > self.origin) & changed.sales_observed, "sales"] = 1e12
        changed_features = HistoryFeatureBuilder(changed, include_trend=True).build(self.origin)
        pd.testing.assert_frame_equal(experimental, changed_features)

    def test_step1_log_history_origin_context_and_yoy_are_exact_and_leak_free(self):
        # Default builder excludes Step 1 columns.
        standard = HistoryFeatureBuilder(self.panel).build(self.origin)
        self.assertNotIn("sales_log1p_mean_7", standard.columns)
        self.assertNotIn("origin_dayofweek", standard.columns)
        self.assertNotIn("sales_yoy_lag_364", standard.columns)

        panel_with_hol = self.panel.copy()
        panel_with_hol["is_holiday"] = panel_with_hol["date"].eq(self.origin) & panel_with_hol["store_nbr"].eq(1)
        builder = HistoryFeatureBuilder(
            panel_with_hol,
            include_log_history=True,
            include_origin_context=True,
            include_yoy=True,
        )
        snap = builder.snapshot(self.origin).set_index("store_nbr")
        # In sample_panel, store 1 last 7 days are [0, 20, 20, 20, 20, 20, 40].
        expected_7 = np.log1p([0, 20, 20, 20, 20, 20, 40])
        self.assertAlmostEqual(snap.loc[1, "sales_log1p_at_origin"], math.log1p(40))
        self.assertAlmostEqual(snap.loc[1, "sales_log1p_mean_7"], float(np.mean(expected_7)))
        self.assertAlmostEqual(snap.loc[1, "sales_log1p_std_7"], float(np.std(expected_7, ddof=0)))
        self.assertEqual(snap.loc[1, "sales_observed_days_56"], 29)
        self.assertEqual(snap.loc[1, "origin_dayofweek"], self.origin.dayofweek)
        self.assertTrue(bool(snap.loc[1, "origin_is_weekend"]))
        self.assertFalse(bool(snap.loc[1, "origin_is_jan1"]))
        self.assertTrue(bool(snap.loc[1, "origin_is_holiday"]))
        self.assertFalse(bool(snap.loc[2, "origin_is_holiday"]))
        self.assertEqual(snap.loc[1, "origin_store_zero_rate"], 0.0)

        # Verify origin_store_zero_rate when origin sales are 0 and Jan 1 flag.
        jan1_dates = pd.date_range("2016-12-20", "2017-01-17")
        jan1_rows = []
        for day in jan1_dates:
            for store, fam, val in ((1, "A", 0.0 if day == pd.Timestamp("2017-01-01") else 10.0),
                                    (1, "B", 0.0 if day == pd.Timestamp("2017-01-01") else 20.0)):
                jan1_rows.append({"id": len(jan1_rows), "date": day, "store_nbr": store, "family": fam,
                                  "sales": val, "is_test": False, "sales_observed": True})
        jan1_snap = HistoryFeatureBuilder(pd.DataFrame(jan1_rows), include_origin_context=True).snapshot("2017-01-01")
        self.assertTrue(bool(jan1_snap.iloc[0]["origin_is_jan1"]))
        self.assertEqual(jan1_snap.iloc[0]["origin_store_zero_rate"], 1.0)

        # Build long panel (> 400 days) to verify YoY lag 364 & temporal isolation.
        long_dates = pd.date_range("2016-01-01", "2017-08-31")
        long_rows = []
        for idx, day in enumerate(long_dates):
            is_test = day > pd.Timestamp("2017-08-15")
            long_rows.append({"id": idx, "date": day, "store_nbr": 1, "family": "A",
                              "sales": np.nan if is_test else float(idx + 1),
                              "is_test": is_test, "sales_observed": not is_test,
                              "is_holiday": False})
        long_panel = pd.DataFrame(long_rows)
        long_origin = pd.Timestamp("2017-07-30")
        long_builder = HistoryFeatureBuilder(
            long_panel, include_log_history=True, include_origin_context=True, include_yoy=True,
        )
        first = long_builder.build(long_origin, horizon_days=16)
        # First target is 2017-07-31; 364 days prior is 2016-07-31.
        target_0 = pd.Timestamp("2017-07-31")
        expected_lag364 = long_panel.loc[long_panel["date"].eq(target_0 - pd.Timedelta(days=364)), "sales"].iloc[0]
        self.assertEqual(first.iloc[0]["sales_yoy_lag_364"], expected_lag364)
        self.assertFalse(bool(first.iloc[0]["sales_yoy_lag_364_missing"]))
        win_yoy = long_panel.loc[
            long_panel["date"].between(target_0 - pd.Timedelta(days=371), target_0 - pd.Timedelta(days=357)),
            "sales",
        ]
        self.assertAlmostEqual(first.iloc[0]["sales_yoy_log1p_mean_15"], float(np.log1p(win_yoy).mean()))

        # Future label mutation must leave all Step 1 features identical.
        changed_long = long_panel.copy()
        changed_long.loc[(changed_long["date"] > long_origin) & changed_long["sales_observed"], "sales"] = 1e12
        second = HistoryFeatureBuilder(
            changed_long, include_log_history=True, include_origin_context=True, include_yoy=True,
        ).build(long_origin, horizon_days=16)
        pd.testing.assert_frame_equal(first, second)

    def test_step2_promo_features_are_exact_and_leak_free(self):
        # 40 days of history ending at 2017-07-30 + 16 forecast days.
        dates = pd.date_range("2017-06-20", "2017-08-15")
        origin = pd.Timestamp("2017-07-30")
        rows = []
        for idx, day in enumerate(dates):
            is_test = day > origin
            for store, fam in ((1, "A"), (1, "B"), (2, "A"), (2, "B")):
                # Series (1, A): 0 promo up to origin (sales=10), then promo=5 starting 2017-07-31.
                if (store, fam) == (1, "A"):
                    promo = 0 if day <= origin else 5
                    sales = 10.0
                    if day == pd.Timestamp("2017-06-25"):
                        promo, sales = 2, 100.0
                else:
                    promo = 1 if (day.dayofweek == 0 and store == 2) else 0
                    sales = 5.0 * store
                rows.append({
                    "id": len(rows), "date": day, "store_nbr": store, "family": fam,
                    "sales": np.nan if is_test else sales, "is_test": is_test,
                    "sales_observed": not is_test, "onpromotion": promo,
                })
        panel = pd.DataFrame(rows)
        first = HistoryFeatureBuilder(panel, include_promo_features=True).build(origin, horizon_days=16)

        # Check (1, A) on first target day 2017-07-31 (horizon=1) and day 3 (2017-08-02).
        s1a_h1 = first[(first["store_nbr"] == 1) & (first["family"] == "A") & (first["horizon"] == 1)].iloc[0]
        s1a_h3 = first[(first["store_nbr"] == 1) & (first["family"] == "A") & (first["horizon"] == 3)].iloc[0]
        self.assertEqual(s1a_h1["promo_at_origin"], 0.0)
        self.assertEqual(s1a_h1["promo_mean_7"], 0.0)
        self.assertEqual(s1a_h1["promo_mean_28"], 0.0)
        self.assertAlmostEqual(s1a_h1["sales_log1p_promo_gt0_mean_180d"], math.log1p(100.0))
        self.assertAlmostEqual(s1a_h1["sales_log1p_promo_eq0_mean_180d"], math.log1p(10.0))
        self.assertAlmostEqual(s1a_h1["sales_promo_lift_180d"], math.log1p(100.0) - math.log1p(10.0))
        self.assertEqual(s1a_h1["promo_lag_1"], 0.0)
        self.assertEqual(s1a_h1["promo_diff_1"], 5.0)
        self.assertEqual(s1a_h1["promo_streak_days"], 1)
        self.assertEqual(s1a_h3["promo_streak_days"], 3)
        self.assertTrue(bool(s1a_h1["promo_new_surge"]))
        self.assertFalse(bool(s1a_h1["promo_is_zero"]))
        # On 2017-07-31 (Monday), store 1 total promo = 5 (from A) + 0 (B) = 5; family A total = 5 + 1 = 6.
        self.assertEqual(s1a_h1["store_total_promo_on_date"], 5.0)
        self.assertEqual(s1a_h1["family_total_promo_on_date"], 6.0)

        # Mutating future sales after origin OR future onpromotion after target_date must not affect horizon 1.
        mutated = panel.copy()
        mutated["is_test"] = False
        mutated["sales_observed"] = True
        mutated["sales"] = mutated["sales"].fillna(123.0)
        mutated.loc[mutated["date"] > origin, "sales"] = 1e9
        mutated.loc[mutated["date"] > pd.Timestamp("2017-07-31"), "onpromotion"] = 999
        second = HistoryFeatureBuilder(mutated, include_promo_features=True).build(origin, horizon_days=16)
        pd.testing.assert_frame_equal(
            first.loc[first["horizon"] == 1].reset_index(drop=True),
            second.loc[second["horizon"] == 1].reset_index(drop=True),
        )

    def test_step3_rich_calendar_and_noise_filtering(self):
        # Store 1 is always open except 2017-07-02 (closed); store 2 opens on 2017-07-10.
        dates = pd.date_range("2017-05-01", "2017-08-31")
        rows = []
        for day in dates:
            is_test = day > pd.Timestamp("2017-08-15")
            for store in (1, 2):
                if store == 1:
                    sales = 0.0 if day == pd.Timestamp("2017-07-02") else 20.0
                else:
                    sales = 0.0 if day < pd.Timestamp("2017-07-10") else 30.0
                rows.append({
                    "id": len(rows), "date": day, "store_nbr": store, "family": "A",
                    "sales": np.nan if is_test else sales, "is_test": is_test,
                    "sales_observed": not is_test, "onpromotion": 0, "year": day.year,
                    "is_holiday": day == pd.Timestamp("2017-08-15") and store == 1,
                })
        panel = pd.DataFrame(rows)
        builder = HistoryFeatureBuilder(
            panel, include_rich_calendar=True, drop_year=True,
        )
        feat = builder.build("2017-08-15", horizon_days=16)
        self.assertNotIn("year", feat.columns)
        # 2017-08-16 is horizon 1: 1 day after payday (Aug 15) and post-holiday for store 1 only.
        h1_s1 = feat[(feat["horizon"] == 1) & (feat["store_nbr"] == 1)].iloc[0]
        h1_s2 = feat[(feat["horizon"] == 1) & (feat["store_nbr"] == 2)].iloc[0]
        self.assertEqual(h1_s1["days_since_payday"], 1)
        self.assertTrue(bool(h1_s1["is_post_payday_1_2"]))
        self.assertTrue(bool(h1_s1["is_post_holiday_1d"]))
        self.assertFalse(bool(h1_s2["is_post_holiday_1d"]))
        # 2017-08-31 is month-end payday (horizon 16).
        h16_s1 = feat[(feat["horizon"] == 16) & (feat["store_nbr"] == 1)].iloc[0]
        self.assertEqual(h16_s1["days_to_payday"], 0)
        self.assertTrue(bool(h16_s1["is_month_end"]))

        # Verify clean_training_noise excludes pre-opening store 2 rows & closed store 1 day (2017-07-02),
        # while keeping ALL 16*2 forecast rows intact.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "panel.parquet"
            panel.to_parquet(source, index=False)
            report = prepare_feature_datasets(
                source, root / "out", root / "rep",
                step_days=5,
                include_rich_calendar=True,
                drop_year=True,
                clean_training_noise=True,
                min_train_origin="2017-06-01",
            )
            self.assertTrue(report["complete"])
            tr = pd.read_parquet(root / "out" / "validation" / "train.parquet")
            fv = pd.read_parquet(root / "out" / "validation" / "features.parquet")
            self.assertEqual(len(fv), 32)
            self.assertFalse(((tr["store_nbr"] == 2) & (tr["date"] < pd.Timestamp("2017-07-10"))).any())
            self.assertFalse(((tr["store_nbr"] == 1) & (tr["date"] == pd.Timestamp("2017-07-02"))).any())
            self.assertGreaterEqual(pd.to_datetime(tr["origin"]).min(), pd.Timestamp("2017-06-01"))

    def test_step4_group_zero_and_aux_features_are_exact_and_leak_free(self):
        dates = pd.date_range("2017-06-20", "2017-08-15")
        origin = pd.Timestamp("2017-07-30")
        rows = []
        tx_rows = []
        oil_rows = []
        for idx, day in enumerate(dates):
            is_test = day > origin
            if day.dayofweek < 5:
                oil_rows.append({"date": day, "dcoilwtico": 50.0 + (0.5 * idx)})
            for store, city, cluster in ((1, "Quito", 1), (2, "Quito", 1)):
                if not is_test:
                    tx_rows.append({"date": day, "store_nbr": store, "transactions": 100 * store})
                for fam in ("A", "B"):
                    if (store, fam) == (1, "B"):
                        # Zero on origin and last 2 days; last positive sale was 2017-07-27 (3 days before origin).
                        sales = 10.0 if day <= pd.Timestamp("2017-07-27") else 0.0
                    else:
                        sales = 20.0 * store
                    rows.append({
                        "id": len(rows), "date": day, "store_nbr": store, "family": fam,
                        "city": city, "cluster": cluster,
                        "sales": np.nan if is_test else sales, "is_test": is_test,
                        "sales_observed": not is_test, "onpromotion": 0,
                    })
        panel = pd.DataFrame(rows)
        tx = pd.DataFrame(tx_rows)
        oil = pd.DataFrame(oil_rows)

        first = HistoryFeatureBuilder(
            panel,
            include_group_zero_features=True,
            include_aux_features=True,
            transactions=tx,
            oil=oil,
        ).build(origin, horizon_days=16)

        s1b = first[(first["store_nbr"] == 1) & (first["family"] == "B") & (first["horizon"] == 1)].iloc[0]
        self.assertEqual(s1b["days_since_last_sale"], 3.0)
        self.assertTrue(bool(s1b["has_sale_last_90d"]))
        self.assertEqual(s1b["sales_nonzero_days_28"], 25)
        self.assertAlmostEqual(s1b["sales_log1p_mean_nonzero_28"], math.log1p(10.0))
        self.assertEqual(s1b["trans_at_origin"], 100.0)
        self.assertAlmostEqual(s1b["trans_log1p_mean_28"], math.log1p(100.0))
        self.assertAlmostEqual(s1b["trans_same_weekday_log1p_mean_4"], math.log1p(100.0))
        self.assertTrue(np.isfinite(s1b["oil_diff_7_28"]))
        self.assertTrue(np.isfinite(s1b["oil_pct_change_14"]))

        # Mutate sales/transactions/oil strictly AFTER origin: all Step 4 features must stay identical.
        mut_panel = panel.copy()
        mut_panel["is_test"] = False
        mut_panel["sales_observed"] = True
        mut_panel["sales"] = mut_panel["sales"].fillna(1.0)
        mut_panel.loc[mut_panel["date"] > origin, "sales"] = 1e9
        mut_tx = pd.concat([
            tx,
            pd.DataFrame([{"date": pd.Timestamp("2017-07-31"), "store_nbr": 1, "transactions": 999999}]),
        ], ignore_index=True)
        mut_oil = oil.copy()
        mut_oil.loc[mut_oil["date"] > origin, "dcoilwtico"] = 999.0
        second = HistoryFeatureBuilder(
            mut_panel,
            include_group_zero_features=True,
            include_aux_features=True,
            transactions=mut_tx,
            oil=mut_oil,
        ).build(origin, horizon_days=16)
        pd.testing.assert_frame_equal(first, second)

        tx_only = HistoryFeatureBuilder(
            panel,
            include_group_zero_features=True,
            include_transactions_features=True,
            transactions=tx,
        ).build(origin, horizon_days=16)
        self.assertIn("trans_at_origin", tx_only.columns)
        self.assertNotIn("oil_diff_7_28", tx_only.columns)

    def test_step5_competition_features_and_history_cleaning_are_leak_free(self):
        dates = pd.date_range("2016-07-01", "2017-08-31")
        origin = pd.Timestamp("2017-08-15")
        rows = []
        oil_rows = []
        for idx, day in enumerate(dates):
            is_test = day > origin
            oil_rows.append({"date": day, "dcoilwtico": 45.0 + 0.01 * idx})
            for store, state in ((1, "Pichincha"), (25, "Pichincha"), (2, "Guayas")):
                # Store 25 closed during Aug 2016 (sales=0 across whole store), open in 2017!
                closed_2016 = store == 25 and (pd.Timestamp("2016-08-10") <= day <= pd.Timestamp("2016-09-05"))
                for fam in ("A", "B"):
                    sales = 0.0 if closed_2016 else float(20 * store + (5 if fam == "A" else 0))
                    # Simulate Store 1 promo logging dropout on 2017-08-17 (horizon=2).
                    if day == pd.Timestamp("2017-08-17") and store == 1:
                        promo = 0
                    else:
                        promo = 15 if fam == "A" else 10
                    rows.append({
                        "id": len(rows), "date": day, "store_nbr": store, "family": fam,
                        "state": state, "city": "C", "cluster": 1,
                        "sales": np.nan if is_test else sales,
                        "is_test": is_test, "sales_observed": not is_test,
                        "onpromotion": promo,
                    })
        panel = pd.DataFrame(rows)
        oil = pd.DataFrame(oil_rows)
        builder = HistoryFeatureBuilder(
            panel,
            include_log_history=True,
            include_yoy=True,
            include_promo_features=True,
            clean_history_noise=True,
            include_competition_features=True,
            include_oil_features=True,
            float32_features=True,
            oil=oil,
        )
        feat = builder.build(origin, horizon_days=16)
        # Store 25 was closed in Aug 2016: with clean_history_noise=True, YoY lag 364 MUST be NaN (missing=True), not 0.0!
        s25 = feat[(feat["store_nbr"] == 25) & (feat["family"] == "A") & (feat["horizon"] == 5)].iloc[0]
        self.assertTrue(pd.isna(s25["sales_yoy_lag_364"]))
        self.assertTrue(bool(s25["sales_yoy_lag_364_missing"]))
        self.assertTrue(bool(s25["is_sierra_region"]))
        # Store 25 still receives valid regional state_family_yoy_delta from Store 1 in Pichincha!
        self.assertTrue(np.isfinite(s25["state_family_yoy_delta"]))
        self.assertTrue(np.isfinite(s25["yoy_projected_log1p"]))

        # Store 2 in Guayas is not Sierra.
        s2 = feat[(feat["store_nbr"] == 2) & (feat["family"] == "A") & (feat["horizon"] == 1)].iloc[0]
        self.assertFalse(bool(s2["is_sierra_region"]))

        # Store 1 promo dropout on 2017-08-17 (horizon=2) is detected and repaired via lag-7 promo.
        s1_h2 = feat[(feat["store_nbr"] == 1) & (feat["family"] == "A") & (feat["horizon"] == 2)].iloc[0]
        self.assertTrue(bool(s1_h2["is_store_promo_dropout"]))
        self.assertAlmostEqual(float(s1_h2["effective_log1p_promo"]), math.log1p(15.0), places=5)
        self.assertEqual(feat["sales_log1p_mean_3"].dtype, np.float32)
        self.assertIn("yoy_projected_log1p", feat.columns)
        self.assertIn("deseason_ewm_3d_pred", feat.columns)
        self.assertIn("deseason_ewm_14d_nohol", feat.columns)
        self.assertIn("sales_log1p_ewm_14d_nohol", feat.columns)
        self.assertIn("state_family_promo_on_date", feat.columns)

        # Future sales mutation after origin must NOT change any feature.
        mut = panel.copy()
        mut["is_test"] = False
        mut["sales_observed"] = True
        mut["sales"] = mut["sales"].fillna(1.0)
        mut.loc[mut["date"] > origin, "sales"] = 9e8
        feat2 = HistoryFeatureBuilder(
            mut,
            include_log_history=True,
            include_yoy=True,
            include_promo_features=True,
            clean_history_noise=True,
            include_competition_features=True,
            include_oil_features=True,
            float32_features=True,
            oil=oil,
        ).build(origin, horizon_days=16)
        pd.testing.assert_frame_equal(feat, feat2)

    def test_unordered_input_preserves_source_ids(self):
        builder = HistoryFeatureBuilder(self.panel.sample(frac=1, random_state=42))
        frame = builder.build(self.origin)
        expected = self.panel.loc[self.panel.date.between("2017-07-31", "2017-08-15"), "id"].tolist()
        self.assertEqual(frame.id.tolist(), expected)
        self.assertEqual(len(frame), 32)

    def test_no_history_and_short_history_are_explicit(self):
        builder = HistoryFeatureBuilder(self.panel)
        row = builder.snapshot("2017-06-30").iloc[0]
        self.assertTrue(pd.isna(row.sales_mean_28))
        self.assertTrue(pd.isna(row.sales_zero_rate_28))
        self.assertEqual(row.sales_observed_days_28, 0)
        self.assertTrue(row.sales_at_origin_missing)
        row = builder.snapshot("2017-07-02").iloc[0]
        self.assertEqual(row.sales_observed_days_7, 1)
        self.assertEqual(row.sales_mean_7, 5)
        self.assertEqual(row.sales_std_7, 0)

    def test_test_features_have_no_labels_and_missing_targets_raise(self):
        builder = HistoryFeatureBuilder(self.panel)
        frame = builder.build("2017-08-15")
        self.assertEqual(len(frame), 32)
        self.assertNotIn("sales", frame)
        with self.assertRaises(ValueError):
            builder.labels("2017-08-15")
        incomplete = self.panel.loc[self.panel.id != 80]
        with self.assertRaises(ValueError):
            HistoryFeatureBuilder(incomplete).build(self.origin)

    def test_bad_keys_labels_masks_and_origin_raise(self):
        bad = pd.concat([self.panel, self.panel.iloc[:1]])
        with self.assertRaises(ValueError):
            HistoryFeatureBuilder(bad)
        for column, value in (("sales", -1), ("sales_observed", False)):
            bad = self.panel.copy()
            bad.loc[0, column] = value
            with self.assertRaises(ValueError):
                HistoryFeatureBuilder(bad)
        with self.assertRaises(ValueError):
            HistoryFeatureBuilder(self.panel).snapshot("2017-07-30 12:00")

    def test_catalog_promo_anomaly_sanitization(self):
        dates = pd.date_range("2017-08-01", "2017-08-25")
        origin = pd.Timestamp("2017-08-15")
        families = [f"F{i}" for i in range(10)]
        rows = []
        for day in dates:
            is_test = day > origin
            for store in range(1, 13):
                for f_idx, fam in enumerate(families):
                    if day == pd.Timestamp("2017-08-16"):
                        if f_idx < 6:
                            promo = 14 if store <= 10 else 13
                        elif f_idx == 6:
                            promo = 0  # Raw zero must remain 0 even if lag/lead > 0.
                        else:
                            promo = store % 4
                    else:
                        if store == 1 and f_idx == 0:
                            promo = 0  # Inactive series on lag7 & lead7 -> min(14, 0) = 0.
                        elif store == 2 and day == pd.Timestamp("2017-08-09"):
                            promo = 0  # Store-level promo dropout on lag7 (lead7 sum=30 > 20) -> falls back to lead7=3.
                        elif store == 3 and f_idx == 0:
                            promo = 2 if day <= pd.Timestamp("2017-08-15") else 6  # avg(2, 6) = 4.
                        elif day == pd.Timestamp("2017-08-18"):
                            promo = store + f_idx  # Normal non-flagged day must stay untouched.
                        else:
                            promo = store + 1
                    rows.append({
                        "id": len(rows), "date": day, "store_nbr": store, "family": fam,
                        "sales": np.nan if is_test else 10.0, "is_test": is_test,
                        "sales_observed": not is_test, "onpromotion": promo,
                    })
        panel = pd.DataFrame(rows)

        raw_builder = HistoryFeatureBuilder(panel, include_promo_features=True)
        self.assertEqual(raw_builder.sanitized_promo_dates, [])
        raw_feat = raw_builder.build(origin, horizon_days=10)
        s3_raw = raw_feat[(raw_feat["date"] == "2017-08-16") & (raw_feat["store_nbr"] == 3) & (raw_feat["family"] == "F0")].iloc[0]
        self.assertEqual(s3_raw["onpromotion"], 14)

        clean_builder = HistoryFeatureBuilder(panel, include_promo_features=True, clean_promo_anomalies=True)
        self.assertEqual(clean_builder.sanitized_promo_dates, ["2017-08-16"])
        feat = clean_builder.build(origin, horizon_days=10)

        d16 = feat[feat["date"] == "2017-08-16"]
        s1_f0 = d16[(d16["store_nbr"] == 1) & (d16["family"] == "F0")].iloc[0]
        s2_f0 = d16[(d16["store_nbr"] == 2) & (d16["family"] == "F0")].iloc[0]
        s3_f0 = d16[(d16["store_nbr"] == 3) & (d16["family"] == "F0")].iloc[0]
        s3_f6 = d16[(d16["store_nbr"] == 3) & (d16["family"] == "F6")].iloc[0]
        self.assertEqual(s1_f0["onpromotion"], 0)
        self.assertEqual(s2_f0["onpromotion"], 3)
        self.assertEqual(s3_f0["onpromotion"], 4)
        self.assertEqual(s3_f6["onpromotion"], 0)
        # family_total_promo_on_date (0 + 3 + 4 + sum(5..13)=81 -> 88) & promo_rolling_mean_7 reflect repaired values.
        self.assertEqual(s3_f0["family_total_promo_on_date"], 88.0)
        expected_roll7 = (2 * 6 + 4) / 7.0
        self.assertAlmostEqual(float(s3_f0["promo_rolling_mean_7"]), expected_roll7)
        # Normal day remains unchanged.
        s5_18 = feat[(feat["date"] == "2017-08-18") & (feat["store_nbr"] == 5) & (feat["family"] == "F0")].iloc[0]
        self.assertEqual(s5_18["onpromotion"], 5)

    def test_family_month_blackout_masking_and_filtering(self):
        dates = pd.date_range("2017-01-01", "2017-04-20")
        origin = pd.Timestamp("2017-04-15")
        rows = []
        for day in dates:
            is_test = day > origin
            for store in range(1, 11):
                for fam in ("A", "B", "C"):
                    if fam == "A":
                        sales = 10.0
                    elif fam == "B":
                        sales = 0.0 if day.month == 2 else 10.0
                    else:
                        sales = 0.0 if day.month < 3 else 10.0
                    rows.append({
                        "id": len(rows), "date": day, "store_nbr": store, "family": fam,
                        "sales": np.nan if is_test else sales, "is_test": is_test,
                        "sales_observed": not is_test, "onpromotion": 0,
                    })
        panel = pd.DataFrame(rows)
        builder = HistoryFeatureBuilder(panel, clean_history_noise=True)
        self.assertEqual(list(builder._blackout_ym_fam), [(pd.Period("2017-02", "M"), "B")])

        feb_b = builder.sales.loc[builder.sales.index.to_period("M") == pd.Period("2017-02", "M"), (slice(None), "B")]
        jan_c = builder.sales.loc[builder.sales.index.to_period("M") == pd.Period("2017-01", "M"), (slice(None), "C")]
        feb_c = builder.sales.loc[builder.sales.index.to_period("M") == pd.Period("2017-02", "M"), (slice(None), "C")]
        self.assertTrue(feb_b.isna().all().all())
        self.assertTrue((jan_c == 0.0).all().all())
        self.assertTrue((feb_c == 0.0).all().all())

        sample_train = pd.DataFrame({
            "date": pd.to_datetime(["2017-02-10", "2017-02-10", "2017-03-05", "2017-03-05"]),
            "origin": pd.to_datetime(["2017-01-31", "2017-01-31", "2017-02-20", "2017-02-20"]),
            "store_nbr": [1, 1, 1, 1],
            "family": ["B", "A", "B", "A"],
        })
        np.testing.assert_array_equal(builder.clean_target_mask(sample_train), [False, True, False, True])

        first = builder.build(origin, horizon_days=5)
        mut = panel.copy()
        mut["is_test"] = False
        mut["sales_observed"] = True
        mut["sales"] = mut["sales"].fillna(1.0)
        mut.loc[mut["date"] > origin, "sales"] = 1e6
        second = HistoryFeatureBuilder(mut, clean_history_noise=True).build(origin, horizon_days=5)
        pd.testing.assert_frame_equal(first, second)

    def test_drop_features_excludes_configured_columns(self):
        df = pd.DataFrame({
            "id": [1, 2], "date": ["2017-08-16", "2017-08-17"], "origin": ["2017-08-15", "2017-08-15"],
            "sales": [10.0, 20.0], "store_nbr": [1, 1], "family": ["A", "A"],
            "origin_is_payday": [True, True], "oil_at_target": [46.8, 47.0], "keep_col": [1.0, 2.0],
        })
        cfg = {
            "metadata_columns": ["id", "date", "origin"],
            "target_column": "sales",
            "categorical_features": ["store_nbr", "family"],
            "drop_features": ["origin_is_payday", "oil_at_target", "nonexistent_col"],
        }
        self.assertEqual(feature_columns(df, cfg), ["store_nbr", "family", "keep_col"])

        bad_cfg = {**cfg, "drop_features": ["family"]}
        with self.assertRaises(ValueError):
            feature_columns(df, bad_cfg)

    def test_store_promo_dropout_and_adaptive_catalog_sanitization(self):
        dates = pd.date_range("2017-07-01", "2017-08-25")
        origin = pd.Timestamp("2017-08-15")
        families = [f"F{i}" for i in range(10)]
        rows = []
        for day in dates:
            is_test = day > origin
            for store in range(1, 13):
                for f_idx, fam in enumerate(families):
                    if day == pd.Timestamp("2017-08-16") and f_idx < 6:
                        promo = 25
                    elif day == pd.Timestamp("2017-08-17") and store == 5:
                        promo = 0  # Store-level promo dropout on horizon=2 -> must repair to 6 via lag7/lead7.
                    elif day == pd.Timestamp("2017-08-22") and store == 4:
                        promo = 50  # Real single-store mega-promo -> must stay untouched!
                    elif fam == "F0":
                        # Weekly-cyclic family: Wednesdays high (store+10), other days store+1 -> mid7 wins!
                        promo = (store + 10) if day.dayofweek == 2 else (store + 1)
                    elif fam == "F1":
                        # Step-campaign family -> mid1 wins over mid7 on reference Wednesdays!
                        if day < pd.Timestamp("2017-07-24"):
                            base = 2
                        elif day < pd.Timestamp("2017-07-31"):
                            base = 8
                        elif day < pd.Timestamp("2017-08-14"):
                            base = 20
                        else:
                            base = 2
                        promo = store + base
                    else:
                        promo = store + 1
                    rows.append({
                        "id": len(rows), "date": day, "store_nbr": store, "family": fam,
                        "sales": np.nan if is_test else 20.0, "is_test": is_test,
                        "sales_observed": not is_test, "onpromotion": promo,
                    })
        panel = pd.DataFrame(rows)
        builder = HistoryFeatureBuilder(
            panel,
            include_promo_features=True,
            include_competition_features=True,
            clean_promo_anomalies=True,
        )
        self.assertEqual(builder.sanitized_promo_dates, ["2017-08-16"])
        self.assertIn((pd.Timestamp("2017-08-17"), 5), set(builder._sanitized_dropout_keys))
        self.assertNotIn((pd.Timestamp("2017-08-22"), 4), set(builder._sanitized_dropout_keys))

        feat = builder.build(origin, horizon_days=10)
        d16_s3_f0 = feat[(feat["date"] == "2017-08-16") & (feat["store_nbr"] == 3) & (feat["family"] == "F0")].iloc[0]
        d16_s3_f1 = feat[(feat["date"] == "2017-08-16") & (feat["store_nbr"] == 3) & (feat["family"] == "F1")].iloc[0]
        self.assertEqual(d16_s3_f0["onpromotion"], 13)  # mid7: avg(08-09=13, 08-23=13)
        self.assertEqual(d16_s3_f1["onpromotion"], 5)   # mid1: avg(08-15=5, 08-17=5)

        d17_s5 = feat[(feat["date"] == "2017-08-17") & (feat["store_nbr"] == 5)]
        self.assertTrue(bool(d17_s5["is_store_promo_dropout"].all()))
        d17_s5_f0 = d17_s5[d17_s5["family"] == "F0"].iloc[0]
        self.assertEqual(d17_s5_f0["onpromotion"], 6)
        self.assertAlmostEqual(float(d17_s5_f0["effective_log1p_promo"]), math.log1p(6.0), places=5)

        d22_s4_f0 = feat[(feat["date"] == "2017-08-22") & (feat["store_nbr"] == 4) & (feat["family"] == "F0")].iloc[0]
        self.assertEqual(d22_s4_f0["onpromotion"], 50)

    def test_eb_26w_dow_and_promo_regime_features_are_leak_free(self):
        dates = pd.date_range("2017-01-01", "2017-08-20")
        origin = pd.Timestamp("2017-08-15")
        rows = []
        for idx, day in enumerate(dates):
            is_test = day > origin
            for store in range(1, 5):
                for fam in ("A", "B"):
                    promo = 2 if ((idx + store) % 3 == 0) else 0
                    sales = 0.0 if (fam == "B" and promo == 0 and idx % 2 == 0) else float(10 + 4 * day.dayofweek + 2 * store + 3 * promo)
                    rows.append({
                        "id": len(rows), "date": day, "store_nbr": store, "family": fam,
                        "sales": np.nan if is_test else sales, "is_test": is_test,
                        "sales_observed": not is_test, "onpromotion": promo,
                    })
        panel = pd.DataFrame(rows)
        first = HistoryFeatureBuilder(
            panel,
            include_log_history=True,
            include_promo_features=True,
            include_competition_features=True,
            clean_history_noise=True,
        ).build(origin, horizon_days=5)

        expected_cols = [
            "sales_zero_rate_promo_eq0_180d",
            "series_dow_effect_eb_26w",
            "deseason_eb_ewm_7d_nohol",
            "deseason_eb_ewm_14d_nohol",
            "deseason_eb_ewm_28d_nohol",
            "deseason_eb_ewm_56d_nohol",
            "promo_regime_level_180d",
            "family_promo_gt0_rate_on_date",
        ]
        for col in expected_cols:
            self.assertIn(col, first.columns)
            self.assertTrue(np.isfinite(first[col]).all(), f"Non-finite values in {col}")

        pos_mask = first["onpromotion"] > 0
        np.testing.assert_allclose(first.loc[pos_mask, "promo_regime_level_180d"], first.loc[pos_mask, "sales_log1p_promo_gt0_mean_180d"])
        np.testing.assert_allclose(first.loc[~pos_mask, "promo_regime_level_180d"], first.loc[~pos_mask, "sales_log1p_promo_eq0_mean_180d"])
        self.assertTrue(((first["family_promo_gt0_rate_on_date"] >= 0.0) & (first["family_promo_gt0_rate_on_date"] <= 1.0)).all())

        mut = panel.copy()
        mut["is_test"] = False
        mut["sales_observed"] = True
        mut["sales"] = mut["sales"].fillna(1.0)
        mut.loc[mut["date"] > origin, "sales"] = 9e7
        second = HistoryFeatureBuilder(
            mut,
            include_log_history=True,
            include_promo_features=True,
            include_competition_features=True,
            clean_history_noise=True,
        ).build(origin, horizon_days=5)
        pd.testing.assert_frame_equal(first, second)


class HandoffTests(unittest.TestCase):
    def test_training_origins_end_before_cutoff_and_have_warmup(self):
        origins = training_origins("2013-01-01", "2017-07-14")
        self.assertEqual(origins[-1], pd.Timestamp("2017-06-28"))
        self.assertGreaterEqual(origins[0], pd.Timestamp("2013-01-29"))
        self.assertTrue(all(o + pd.Timedelta(days=16) <= pd.Timestamp("2017-07-14") for o in origins))
        self.assertTrue(all((b - a).days == 16 for a, b in zip(origins, origins[1:])))
        for step in (0, -1, True):
            with self.assertRaises(ValueError):
                training_origins("2013-01-01", "2017-07-14", step_days=step)

    def test_generated_files_have_stage_safe_labels_and_manifest(self):
        dates = pd.date_range("2017-01-01", "2017-08-31")
        panel = pd.DataFrame({"id": range(len(dates)), "date": dates, "store_nbr": 1, "family": "A",
                              "sales": np.arange(len(dates), dtype=float), "onpromotion": 0})
        panel["is_test"] = panel.date.gt("2017-08-15")
        panel["sales_observed"] = ~panel.is_test
        panel.loc[panel.is_test, "sales"] = np.nan
        # Missing target days exclude the entire affected training block, not fill labels.
        panel = panel.loc[panel.date != "2017-03-01"].copy()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "base.parquet"
            panel.to_parquet(source, index=False)
            original = source.read_bytes()
            result = prepare_feature_datasets(source, root / "features", root / "reports")
            self.assertTrue(result["complete"])
            for stage, info in result["stages"].items():
                train = pd.read_parquet(root / "features" / stage / "train.parquet")
                forecast = pd.read_parquet(root / "features" / stage / "features.parquet")
                self.assertLessEqual(train.date.max(), pd.Timestamp(info["origin"]))
                self.assertTrue((train.origin + pd.Timedelta(days=16) <= pd.Timestamp(info["origin"])).all())
                self.assertFalse(train.duplicated(["origin", "id"]).any())
                self.assertNotIn("sales", forecast)
                self.assertEqual(len(forecast), 16)
                self.assertGreater(len(info["skipped_origins"]), 0)
                if stage != "test":
                    labels = pd.read_parquet(root / "features" / stage / "labels.parquet")
                    self.assertEqual(labels.id.tolist(), forecast.id.tolist())
                    actual = panel.set_index("id").loc[labels.id, "sales"].to_numpy()
                    np.testing.assert_array_equal(labels.sales, actual)
                else:
                    self.assertFalse((root / "features" / stage / "labels.parquet").exists())
            manifest = json.loads((root / "reports/features_manifest.json").read_text(encoding="utf-8"))
            for relative, metadata in manifest["files"].items():
                self.assertEqual(pq.read_metadata(root / "features" / relative).num_rows, metadata["rows"])
            self.assertEqual(source.read_bytes(), original)
            self.assertFalse(list((root / "features").rglob("*.partial")))


if __name__ == "__main__":
    unittest.main()
