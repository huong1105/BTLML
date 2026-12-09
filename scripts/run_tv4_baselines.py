"""Run the TV4 extended baseline ladder (B0-B6) on tuning, validation, and test stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from store_sales.tv4_eval import run_extended_baselines, validate_prediction_contract  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=ROOT / "data/processed/base_panel.parquet")
    parser.add_argument("--sample-submission", type=Path, default=ROOT / "data/raw/sample_submission.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/baseline")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/tv4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(args.panel)
    panel["date"] = pd.to_datetime(panel["date"])

    stages = {
        "tuning": "2017-07-14",
        "validation": "2017-07-30",
    }
    summary: dict[str, dict] = {}
    for stage, origin in stages.items():
        origin_ts = pd.Timestamp(origin)
        lbl_mask = (
            panel["sales_observed"].to_numpy(dtype=bool)
            & panel["date"].between(origin_ts + pd.Timedelta(days=1), origin_ts + pd.Timedelta(days=16))
        )
        labels = panel.loc[lbl_mask, ["id", "sales"]].sort_values("id").reset_index(drop=True)
        preds, metrics = run_extended_baselines(panel, origin_ts, horizon_days=16, labels_df=labels)
        preds.to_parquet(args.output_dir / f"{stage}_extended_baselines.parquet", index=False)
        summary[stage] = {"origin": origin, "n_rows": len(preds), "baselines": metrics}
        print(f"\n=== Extended Baselines ({stage}, origin={origin}) ===", flush=True)
        for bname, bm in metrics.items():
            print(f"  {bname:38s}: RMSLE={bm['rmsle']:.6f} | bias={bm['log_bias']:+.4f} | zero%={bm['zero_pred_rate']*100:.2f}%", flush=True)

    # Export Kaggle baseline submissions (B4 official & B6 strongest baseline)
    test_preds, _ = run_extended_baselines(panel, "2017-08-15", horizon_days=16, labels_df=None)
    sample = pd.read_csv(args.sample_submission)
    for col, out_name in (
        ("B4_same_weekday_arith_28d", "submission_baseline_arith28.csv"),
        ("B6_same_weekday_log1p_56d_nohol_zero", "submission_baseline_log56_nohol_zero.csv"),
    ):
        sub = validate_prediction_contract(
            pd.DataFrame({"id": test_preds["id"], "sales": test_preds[col]}),
            sample["id"],
            pred_col="sales",
            name=col,
        )
        out_path = args.output_dir / out_name
        sub.to_csv(out_path, index=False)
        print(f"Saved Kaggle baseline submission: {out_path} ({len(sub):,} rows, mean={sub['sales'].mean():.3f})", flush=True)

    out_json = args.report_dir / "extended_baselines.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved summary: {out_json}", flush=True)


if __name__ == "__main__":
    main()
