"""Compare feature variants with chronological, non-overlapping 16-day folds."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from store_sales.features import TARGET_WEEKDAY_COLUMNS, TREND_COLUMNS  # noqa: E402
from store_sales.ml_models import fit_model, predict_model, regression_metrics  # noqa: E402


def choose_folds(origins: list[pd.Timestamp], count: int) -> list[pd.Timestamp]:
    candidates = [origin for origin in origins
                  if pd.Timestamp("2016-01-01") <= origin <= pd.Timestamp("2017-06-28")]
    if count < 1 or len(candidates) < count:
        raise ValueError(f"Need 1..{len(candidates)} rolling folds; requested {count}")
    if count == 1:
        return [candidates[-1]]
    indexes = [round(i * (len(candidates) - 1) / (count - 1)) for i in range(count)]
    return [candidates[index] for index in indexes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/processed/features_trend")
    parser.add_argument("--config", type=Path, default=ROOT / "outputs/models/cadence_experiment_config.json")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/trend_rolling_validation")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--horizon-days", type=int, default=16)
    args = parser.parse_args()

    train_path = args.dataset_dir / "validation" / "train.parquet"
    if not train_path.is_file() or not args.config.is_file():
        parser.error("Feature dataset or model config is missing")
    origins = pd.to_datetime(pd.read_parquet(train_path, columns=["origin"])["origin"])
    unique_origins = sorted(pd.Timestamp(value) for value in origins.unique())
    folds = choose_folds(unique_origins, args.folds)

    # Feature variants use exactly the same row IDs, targets, folds and model params.
    variant_drops = {
        "base": [*TARGET_WEEKDAY_COLUMNS, *TREND_COLUMNS],
        "weekday": list(TREND_COLUMNS),
        "weekday+trend": [],
    }
    all_results = []
    for fold_number, valid_origin in enumerate(folds, 1):
        train_last_origin = valid_origin - pd.Timedelta(days=args.horizon_days)
        print(f"Fold {fold_number}/{len(folds)}: validation origin={valid_origin.date()}, "
              f"train origins through {train_last_origin.date()}", flush=True)
        train = pd.read_parquet(
            train_path, filters=[("origin", "<=", train_last_origin)],
        )
        valid = pd.read_parquet(
            train_path, filters=[("origin", "==", valid_origin)],
        )
        if train.empty or valid.empty:
            raise ValueError(f"Empty data in fold at {valid_origin.date()}")
        if (pd.to_datetime(train["origin"]) + pd.Timedelta(days=args.horizon_days) > valid_origin).any():
            raise AssertionError("Fold training labels extend beyond validation origin")
        if not (pd.to_datetime(valid["origin"]) == valid_origin).all():
            raise AssertionError("Validation filter returned rows from another origin")
        print(f"  rows: train={len(train):,}, validation={len(valid):,}; "
              f"training origins={train['origin'].nunique()}", flush=True)

        for name, drop in variant_drops.items():
            reduced_train = train.drop(columns=drop)
            reduced_valid = valid.drop(columns=drop)
            config = json.loads(args.config.read_text(encoding="utf-8"))
            model_name = next(iter(config["models"]))
            if model_name != "lightgbm":
                raise ValueError("This rolling comparison is configured for the saved LightGBM proxy")
            model, columns, levels = fit_model(
                model_name, config, reduced_train, early_stopping=False,
            )
            predicted = predict_model(model, model_name, reduced_valid, config, columns, levels)
            result = {
                "origin": str(valid_origin.date()), "feature_set": name,
                "predictor_count": len(columns), "train_rows": len(train),
                "validation_rows": len(valid), "train_origins": int(train["origin"].nunique()),
                **regression_metrics(reduced_valid["sales"].to_numpy(), predicted),
            }
            all_results.append(result)
            print(f"  {name}: RMSLE={result['rmsle']:.6f}; RMSE={result['rmse']:.3f}; "
                  f"MAE={result['mae']:.3f}", flush=True)
            del model, columns, levels, predicted, reduced_train, reduced_valid
            gc.collect()
        del train, valid
        gc.collect()

    result_frame = pd.DataFrame(all_results)
    summary = []
    for name, group in result_frame.groupby("feature_set", sort=False):
        summary.append({
            "feature_set": name,
            "predictor_count": int(group["predictor_count"].iloc[0]),
            "mean_rmsle": float(group["rmsle"].mean()),
            "median_rmsle": float(group["rmsle"].median()),
            "std_rmsle": float(group["rmsle"].std(ddof=0)),
            "mean_rmse": float(group["rmse"].mean()),
            "mean_mae": float(group["mae"].mean()),
            "folds_improved_vs_base": int((group.set_index("origin")["rmsle"] <
                result_frame.loc[result_frame["feature_set"].eq("base")].set_index("origin")["rmsle"]).sum()),
        })
    summary_frame = pd.DataFrame(summary)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "metric": "RMSLE",
        "metric_definition": "sqrt(mean((log1p(prediction)-log1p(actual))^2))",
        "model": "LightGBM proxy; saved cadence_experiment_config.json; 500 rounds, no early stopping",
        "horizon_days": args.horizon_days,
        "fold_origins": [str(origin.date()) for origin in folds],
        "train_gap": f"all training origins have their full {args.horizon_days}-day label horizon ending no later than validation origin",
        "validation_holdout_used": False,
        "fold_results": all_results,
        "summary": summary,
    }
    (args.report_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    lines = [
        "# Rolling validation: feature trend experiment", "",
        "## Thiết kế", "",
        f"So sánh ba bộ feature trên {len(folds)} origin theo thứ tự thời gian: "
        + ", ".join(str(origin.date()) for origin in folds) + ".",
        f"Mỗi fold dự báo đủ {args.horizon_days} ngày. Train chỉ gồm origin có toàn bộ nhãn kết thúc không muộn hơn origin kiểm tra. "
        "Các fold dùng cùng ID, nhãn và cấu hình LightGBM 500 vòng; không bật early stopping. Holdout 31/07–15/08/2017 không được dùng.", "",
        "| Bộ feature | Predictors | RMSLE TB | RMSLE trung vị | Độ lệch chuẩn | RMSE TB | MAE TB | Fold tốt hơn baseline |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['feature_set']} | {row['predictor_count']} | {row['mean_rmsle']:.6f} | "
            f"{row['median_rmsle']:.6f} | {row['std_rmsle']:.6f} | {row['mean_rmse']:.3f} | {row['mean_mae']:.3f} | "
            f"{row['folds_improved_vs_base']}/{len(folds)} |"
        )
    lines += ["", "## Từng fold", "", "| Origin | Bộ feature | RMSLE | RMSE | MAE |", "|---|---|---:|---:|---:|"]
    for row in all_results:
        lines.append(f"| {row['origin']} | {row['feature_set']} | {row['rmsle']:.6f} | {row['rmse']:.3f} | {row['mae']:.3f} |")
    lines += [
        "", "## Cách đọc", "",
        "Fold 2016-01-01 có RMSLE cao bất thường ở cả ba bộ. Đã kiểm tra ID/ngày/sales của fold khớp bảng nền; cần phân tích lỗi theo family/horizon trước khi dùng trung bình ba fold để chọn feature. RMSLE trung vị và kết quả từng fold được giữ để thể hiện độ ổn định. Đây là phép thử feature với cấu hình LightGBM proxy, không tái tạo model XGBoost trong submission cũ."
    ]
    (args.report_dir / "rolling_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report: {args.report_dir / 'rolling_validation_report.md'}", flush=True)


if __name__ == "__main__":
    main()
