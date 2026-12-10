"""Unit tests for TV4 evaluation, extended baselines, error analysis, 6-pillar SHAP, and GRU XAI."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from store_sales.features import (  # noqa: E402
    COMPETITION_COLUMNS,
    GROUP_ZERO_COLUMNS,
    HISTORY_COLUMNS,
    KNOWN_COLUMNS,
    LOG_HISTORY_COLUMNS,
    ORIGIN_CONTEXT_COLUMNS,
    PROMO_COLUMNS,
    RICH_CALENDAR_COLUMNS,
    TRANSACTIONS_COLUMNS,
    YOY_COLUMNS,
)
from store_sales.tv4_eval import (  # noqa: E402
    SIX_PILLARS,
    explain_gru_occlusion,
    map_features_to_6_pillars,
    run_error_analysis,
    run_extended_baselines,
    summarize_shap_results,
    validate_prediction_contract,
)


class TV4ContractTests(unittest.TestCase):
    def test_prediction_contract_aligns_and_rejects_bad_inputs(self):
        expected_ids = np.array([10, 20, 30])
        good = pd.DataFrame({"id": [30, 10, 20], "sales_pred": [3.0, 1.0, 2.0]})
        aligned = validate_prediction_contract(good, expected_ids)
        self.assertEqual(aligned["id"].tolist(), [10, 20, 30])
        self.assertEqual(aligned["sales_pred"].tolist(), [1.0, 2.0, 3.0])

        bad_frames = [
            pd.DataFrame({"id": [10, 20], "sales_pred": [1.0, 2.0]}),
            pd.DataFrame({"id": [10, 10, 30], "sales_pred": [1.0, 2.0, 3.0]}),
            pd.DataFrame({"id": [10, 20, 99], "sales_pred": [1.0, 2.0, 3.0]}),
            pd.DataFrame({"id": [10, 20, 30], "sales_pred": [1.0, -0.1, 3.0]}),
            pd.DataFrame({"id": [10, 20, 30], "sales_pred": [1.0, np.nan, 3.0]}),
            pd.DataFrame({"id": [10, 20, 30], "sales_pred": [1.0, np.inf, 3.0]}),
        ]
        for bf in bad_frames:
            with self.assertRaises(ValueError):
                validate_prediction_contract(bf, expected_ids)


class TV4BaselineLadderTests(unittest.TestCase):
    def test_baselines_are_causal_and_log1p_differs_from_arithmetic(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        rows = []
        rid = 1
        # Series 1 (store 1, A): Mondays alternate 0 and 100 -> arith mean 50, log1p mean ~ exp(log1p(100)/2)-1 < 50
        # Series 2 (store 1, B): completely dead (0 sales)
        for d in dates:
            for fam in ("A", "B"):
                is_test = d > pd.Timestamp("2024-03-25")
                if fam == "B":
                    sale = 0.0
                elif d.dayofweek == 0:
                    sale = 100.0 if (d.day % 2 == 0) else 0.0
                else:
                    sale = 10.0
                rows.append({
                    "id": rid,
                    "date": d,
                    "store_nbr": 1,
                    "family": fam,
                    "sales": np.nan if is_test else sale,
                    "sales_observed": not is_test,
                    "onpromotion": 0,
                    "is_holiday": False,
                    "is_national_holiday": False,
                })
                rid += 1
        panel = pd.DataFrame(rows)
        origin = pd.Timestamp("2024-03-25")
        preds1, _ = run_extended_baselines(panel, origin, horizon_days=16)

        # Mutate future sales in panel -> predictions must stay identical
        panel_mut = panel.copy()
        panel_mut.loc[panel_mut["date"] > origin, "sales"] = 99999.0
        preds2, _ = run_extended_baselines(panel_mut, origin, horizon_days=16)
        pd.testing.assert_frame_equal(preds1, preds2)

        # For Series A on Mondays, geometric-shifted B5 must be strictly less than arithmetic B4
        mon_a = preds1.loc[(preds1["family"] == "A") & (preds1["date"].dt.dayofweek == 0)]
        self.assertTrue((mon_a["B5_same_weekday_log1p_28d"] < mon_a["B4_same_weekday_arith_28d"]).all())
        # Series B dead90 -> B6 is identically 0.0
        self.assertTrue((preds1.loc[preds1["family"] == "B", "B6_same_weekday_log1p_56d_nohol_zero"] == 0.0).all())


class TV4ErrorAndShapTests(unittest.TestCase):
    def test_error_analysis_sle_shares_sum_to_100(self):
        rng = np.random.default_rng(7)
        n = 64
        eval_df = pd.DataFrame({
            "id": np.arange(n),
            "date": pd.date_range("2017-07-31", periods=16).tolist() * 4,
            "store_nbr": [1] * 32 + [2] * 32,
            "family": (["GROCERY I"] * 16 + ["SCHOOL AND OFFICE SUPPLIES"] * 16) * 2,
            "city": ["Quito"] * n,
            "state": ["Pichincha"] * n,
            "type": ["A"] * n,
            "cluster": [1] * n,
            "onpromotion": rng.integers(0, 30, size=n),
            "is_holiday": [False] * n,
            "is_payday": [False] * n,
            "is_post_payday_1_2": [False] * n,
            "is_sierra_region": [True] * n,
            "horizon": list(range(1, 17)) * 4,
            "sales": rng.uniform(0, 100, size=n),
        })
        preds = {
            "B4_baseline": rng.uniform(1, 80, size=n),
            "ensemble": rng.uniform(1, 80, size=n),
        }
        rep = run_error_analysis(eval_df, preds, primary_model="ensemble")
        for dim in ("family", "store_nbr", "horizon", "sales_regime", "promo_bucket"):
            tot = sum(r["sle_share_pct"] for r in rep["by_dimension"][dim])
            self.assertAlmostEqual(tot, 100.0, places=5)

    def test_all_189_v6_features_map_exclusively_to_6_pillars(self):
        all_v6_active = [
            *(c for c in KNOWN_COLUMNS if c != "year"),
            *RICH_CALENDAR_COLUMNS,
            "horizon",
            *HISTORY_COLUMNS,
            *LOG_HISTORY_COLUMNS,
            *(c for c in ORIGIN_CONTEXT_COLUMNS if c != "origin_is_payday"),
            *YOY_COLUMNS,
            *PROMO_COLUMNS,
            *GROUP_ZERO_COLUMNS,
            *TRANSACTIONS_COLUMNS,
            *COMPETITION_COLUMNS,
        ]
        self.assertEqual(len(all_v6_active), 189)
        mapping = map_features_to_6_pillars(all_v6_active)
        self.assertEqual(set(mapping.keys()), set(all_v6_active))
        self.assertEqual(set(mapping.values()), set(SIX_PILLARS))

        # Verify summarize_shap_results preserves 100% shares
        rng = np.random.default_rng(11)
        shap_vals = rng.normal(0.0, 0.1, size=(20, len(all_v6_active)))
        bundle = {
            "model_type": "lightgbm",
            "artifact_name": "mock_lgb",
            "feature_columns": all_v6_active,
            "x_prepared": pd.DataFrame(0.0, index=range(20), columns=all_v6_active),
            "raw_log1p_preds": np.ones(20) + shap_vals.sum(axis=1),
            "base_values": np.ones(20),
            "shap_values": shap_vals,
            "max_additivity_error": 0.0,
            "gain_importance": {c: 1.0 for c in all_v6_active},
        }
        meta_df = pd.DataFrame({"family": ["GROCERY I"] * 10 + ["PRODUCE"] * 10})
        summ = summarize_shap_results(bundle, meta_df)
        self.assertAlmostEqual(sum(r["grouped_shap_share_pct"] for r in summ["six_pillars"]), 100.0, places=5)
        self.assertAlmostEqual(sum(r["sum_member_shap_share_pct"] for r in summ["six_pillars"]), 100.0, places=5)

    def test_gru_occlusion_identifies_relevant_channel_and_window(self):
        rng = np.random.default_rng(99)
        n, t, c = 60, 56, 3
        seq = rng.uniform(0.0, 10.0, size=(n, t, c)).astype(np.float32)
        # Target depends ONLY on channel 0 in the recent 7-day window (-7:)
        y_true = np.expm1(np.mean(seq[:, -7:, 0], axis=1) * 0.3)

        def mock_predict(s: np.ndarray, _fut) -> np.ndarray:
            return np.expm1(np.mean(s[:, -7:, 0], axis=1) * 0.3)

        res = explain_gru_occlusion(
            mock_predict, seq, None, y_true,
            seq_feature_groups={"sales_channel": [0], "unused_channels": [1, 2]},
        )
        self.assertAlmostEqual(res["baseline_rmsle"], 0.0, places=5)
        by_grp = {r["group"]: r["delta_rmsle"] for r in res["seq_feature_groups"]}
        self.assertGreater(by_grp["sales_channel"], 0.1)
        self.assertAlmostEqual(by_grp["unused_channels"], 0.0, places=6)
        by_win = {r["window"]: r["delta_rmsle"] for r in res["history_windows"]}
        self.assertGreater(by_win["recent_0_7d"], 0.1)
        self.assertAlmostEqual(by_win["mid_8_28d"], 0.0, places=6)
        self.assertAlmostEqual(by_win["far_29_56d"], 0.0, places=6)


class TV4DeepLearningHelpersTests(unittest.TestCase):
    def test_grid_log1p_and_tensor_alignment_matches_id_order(self):
        from store_sales.tv4_dl_eval import (
            BRANCH_KEYS,
            BRANCH_NAMES,
            DL_PILLAR_LABELS_VI,
            grid_log1p_to_id_frame,
            grid_tensor_to_stage_order,
        )

        self.assertEqual(len(BRANCH_KEYS), 4)
        self.assertEqual(len(BRANCH_NAMES), 4)
        self.assertEqual(len(DL_PILLAR_LABELS_VI), 6)

        dates = pd.date_range("2017-07-01", periods=40, freq="D")
        series_mi = pd.MultiIndex.from_tuples([(1, "A"), (1, "B"), (2, "A")], names=["store_nbr", "family"])
        ns = {
            "test_origin": 36,
            "series_count": 3,
            "HORIZON": 2,
            "series": series_mi,
            "dates": dates,
        }
        # offset = 2 -> cutoff = 34 -> dates[34:36] = 2017-08-04, 2017-08-05
        # Create known sales values: store*100 + fam_idx*10 + h
        raw_sales = np.array([[100.0, 101.0], [110.0, 111.0], [200.0, 201.0]], dtype=np.float64)
        pred_log1p = np.log1p(raw_sales)
        # Intentionally scrambled fc_stage order
        fc_stage = pd.DataFrame({
            "id": [10, 20, 30, 40, 50, 60],
            "date": [dates[35], dates[34], dates[35], dates[34], dates[34], dates[35]],
            "store_nbr": [2, 1, 1, 2, 1, 1],
            "family": ["A", "B", "A", "A", "A", "B"],
        })
        aligned = grid_log1p_to_id_frame(ns, offset=2, pred_log1p=pred_log1p, fc_stage=fc_stage, name="test_dl")
        self.assertEqual(aligned["id"].tolist(), [10, 20, 30, 40, 50, 60])
        np.testing.assert_allclose(aligned["sales_pred"].to_numpy(), [201.0, 110.0, 101.0, 200.0, 100.0, 111.0], rtol=1e-6)

        weights = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
        w_aligned = grid_tensor_to_stage_order(ns, offset=2, grid_arr=weights, fc_stage=fc_stage)
        self.assertEqual(w_aligned.shape, (6, 4))
        # Row 0 in fc_stage is (store=2, family=A, h=1) -> series idx 2, h idx 1
        np.testing.assert_array_equal(w_aligned[0], weights[2, 1])
        # Row 4 in fc_stage is (store=1, family=A, h=0) -> series idx 0, h idx 0
        np.testing.assert_array_equal(w_aligned[4], weights[0, 0])


if __name__ == "__main__":
    unittest.main()
