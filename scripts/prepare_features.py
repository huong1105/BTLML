"""Create cutoff-safe TV1 training/validation/test features from the base panel."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from store_sales.features import prepare_feature_datasets  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=ROOT / "data/processed/base_panel.parquet")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/features")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--train-step-days", type=int, default=16, help="16 gives non-overlapping training horizons")
    parser.add_argument("--include-trend", action="store_true",
                        help="add experimental sales_log_trend_7_28; disabled in the standard feature set")
    parser.add_argument("--include-log-history", action="store_true",
                        help="add log1p sales history, EWMA, median and 8-week weekday stats")
    parser.add_argument("--include-origin-context", action="store_true",
                        help="add origin weekday, holiday/Jan1 flags and store zero rate at origin")
    parser.add_argument("--include-yoy", action="store_true",
                        help="add target-anchored year-over-year (lag 364 / +/-7d) sales features")
    parser.add_argument("--include-promo-features", action="store_true",
                        help="add onpromotion history, lift, causal lags, streaks and store/family totals")
    parser.add_argument("--include-rich-calendar", action="store_true",
                        help="add payday distances, cyclical annual/weekly, pre/post-holiday and event flags")
    parser.add_argument("--drop-year", action="store_true",
                        help="exclude raw year column from model predictors")
    parser.add_argument("--clean-train-noise", action="store_true",
                        help="filter pre-opening, whole-store closed and Manabi earthquake rows from train.parquet")
    parser.add_argument("--min-train-origin", type=str, default=None,
                        help="earliest origin YYYY-MM-DD included in train.parquet (history still uses full panel)")
    parser.add_argument("--include-group-zero-features", action="store_true",
                        help="add sparsity/days-since-last-sale and cross-series group averages at origin")
    parser.add_argument("--include-aux-features", action="store_true",
                        help="add both transactions and oil auxiliary features (see individual flags below)")
    parser.add_argument("--include-transactions-features", action="store_true",
                        help="add cutoff-safe origin transactions and basket size features")
    parser.add_argument("--include-oil-features", action="store_true",
                        help="add causal short-term oil momentum features")
    parser.add_argument("--clean-history-noise", action="store_true",
                        help="mask closed-store and pre-opening zeros as NaN in history/YoY")
    parser.add_argument("--clean-promo-anomalies", action="store_true",
                        help="sanitize dates with catalog-wide onpromotion export anomalies via same-weekday interpolation")
    parser.add_argument("--include-competition-features", action="store_true",
                        help="add deseasonalized EWMA, regional state*family, YoY lift, horizon promo window and target oil")
    parser.add_argument("--float32-features", action="store_true",
                        help="store floating-point feature columns as float32 to halve disk and RAM")
    parser.add_argument("--competition-preset", action="store_true",
                        help="enable full competition feature suite, history/target noise cleaning and float32")
    parser.add_argument("--transactions-csv", type=Path, default=ROOT / "data/raw/transactions.csv")
    parser.add_argument("--oil-csv", type=Path, default=ROOT / "data/raw/oil.csv")
    args = parser.parse_args()
    if not args.panel.is_file():
        parser.error("Base panel missing; run scripts/prepare_data.py first")
    if args.competition_preset:
        args.include_log_history = True
        args.include_origin_context = True
        args.include_yoy = True
        args.include_promo_features = True
        args.include_rich_calendar = True
        args.drop_year = True
        args.clean_train_noise = True
        args.clean_history_noise = True
        args.clean_promo_anomalies = True
        args.include_group_zero_features = True
        args.include_aux_features = True
        args.include_competition_features = True
        args.float32_features = True
    use_tx = args.include_aux_features or args.include_transactions_features
    use_oil = args.include_aux_features or args.include_oil_features
    report = prepare_feature_datasets(
        args.panel, args.output_dir, args.report_dir,
        step_days=args.train_step_days,
        include_trend=args.include_trend,
        include_log_history=args.include_log_history,
        include_origin_context=args.include_origin_context,
        include_yoy=args.include_yoy,
        include_promo_features=args.include_promo_features,
        include_rich_calendar=args.include_rich_calendar,
        drop_year=args.drop_year,
        clean_training_noise=args.clean_train_noise,
        min_train_origin=args.min_train_origin,
        include_group_zero_features=args.include_group_zero_features,
        include_aux_features=args.include_aux_features,
        include_transactions_features=args.include_transactions_features,
        include_oil_features=args.include_oil_features,
        clean_history_noise=args.clean_history_noise,
        clean_promo_anomalies=args.clean_promo_anomalies,
        include_competition_features=args.include_competition_features,
        float32_features=args.float32_features,
        transactions_path=args.transactions_csv if use_tx else None,
        oil_path=args.oil_csv if use_oil else None,
        progress=lambda message: print(message, flush=True),
    )
    print(f"Sanitized promo dates: {report['sanitized_promo_dates']}", flush=True)
    print(f"Sanitized dropout store-days: {report['sanitized_dropout_store_days']}", flush=True)
    print(f"Blackout family-months: {report['blackout_family_months_count']}", flush=True)
    for name, info in report["stages"].items():
        print(f"{name}: {info['train_rows']:,} training rows; {info['forecast_rows']:,} forecast rows; origin={info['origin']}", flush=True)
    print(f"Feature manifest: {args.report_dir / 'features_manifest.json'}")


if __name__ == "__main__":
    main()
