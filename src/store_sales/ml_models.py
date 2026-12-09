"""Training and evaluation helpers for XGBoost, LightGBM, and CatBoost models."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from .metrics import evaluate_by_id, rmsle


def read_config(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("target_transform") not in {"log1p", "none"}:
        raise ValueError("target_transform must be 'log1p' or 'none'")
    return config


def feature_columns(frame: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    excluded = (
        set(config["metadata_columns"])
        | {config["target_column"]}
        | set(config.get("drop_features", ()))
    )
    columns = [name for name in frame.columns if name not in excluded]
    if not columns:
        raise ValueError("No model features found")
    categorical = set(config["categorical_features"])
    missing = categorical.difference(columns)
    if missing:
        raise ValueError(f"Categorical columns missing from features: {sorted(missing)}")
    return columns


def prepare_features(
    frame: pd.DataFrame,
    columns: list[str],
    categorical_features: list[str],
    category_levels: dict[str, list],
) -> pd.DataFrame:
    """Use compact dtypes and stable train-derived category mappings."""
    needs_cast = False
    for name in categorical_features:
        dt = frame[name].dtype
        if not isinstance(dt, pd.CategoricalDtype) or list(dt.categories) != category_levels[name]:
            needs_cast = True
            break
    if not needs_cast:
        for name in columns:
            if name in categorical_features:
                continue
            dt = frame[name].dtype
            if pd.api.types.is_bool_dtype(dt) or dt == np.float64 or not (
                pd.api.types.is_integer_dtype(dt) or pd.api.types.is_float_dtype(dt)
            ):
                needs_cast = True
                break
    if not needs_cast:
        return frame if list(frame.columns) == columns else frame[columns]

    x = frame[columns].copy()
    for name in categorical_features:
        levels = category_levels[name]
        x[name] = pd.Categorical(x[name], categories=levels, ordered=False)
    for name in x.columns:
        if name in categorical_features:
            continue
        if pd.api.types.is_bool_dtype(x[name].dtype):
            x[name] = x[name].astype("uint8")
        elif pd.api.types.is_integer_dtype(x[name].dtype):
            x[name] = pd.to_numeric(x[name], downcast="integer")
        elif pd.api.types.is_float_dtype(x[name].dtype):
            if x[name].dtype != np.float32:
                x[name] = x[name].astype("float32")
        else:
            raise ValueError(f"Unsupported non-numeric feature {name!r}: {x[name].dtype}")
    return x


def categories_from_train(frame: pd.DataFrame, categorical_features: list[str]) -> dict[str, list]:
    categories = {}
    for name in categorical_features:
        values = frame[name].dropna().unique().tolist()
        categories[name] = sorted(values, key=str)
        if not categories[name]:
            raise ValueError(f"Categorical feature {name!r} has no training values")
    return categories


def target_values(values, transform: str) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Training sales must be finite and nonnegative")
    return np.log1p(y) if transform == "log1p" else y


def inverse_target(values, transform: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.expm1(values) if transform == "log1p" else values
    if not np.isfinite(result).all():
        raise ValueError("Model produced non-finite sales predictions")
    return np.maximum(result, 0.0)


def _xgboost_progress_callback(total_rounds: int, log_period: int):
    from xgboost.callback import TrainingCallback

    class ProgressCallback(TrainingCallback):
        def before_training(self, model):
            self.started = time.perf_counter()
            return model

        def after_iteration(self, model, epoch, evals_log):
            iteration = epoch + 1
            if iteration % log_period == 0 or iteration == total_rounds:
                elapsed = time.perf_counter() - self.started
                print(f"[xgboost] iteration {iteration:,}/{total_rounds:,}; elapsed={elapsed:.1f}s", flush=True)
            return False

    return ProgressCallback()


def _lightgbm_progress_callback(log_period: int):
    def callback(env):
        iteration = env.iteration + 1
        total_rounds = env.end_iteration
        if iteration % log_period == 0 or iteration == total_rounds:
            elapsed = time.perf_counter() - callback.started
            print(f"[lightgbm] iteration {iteration:,}/{total_rounds:,}; elapsed={elapsed:.1f}s", flush=True)

    callback.order = 30
    callback.before_iteration = False
    callback.started = time.perf_counter()
    return callback


def _cuda_available() -> bool:
    try:
        import subprocess
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return False
        cap = float(res.stdout.strip().splitlines()[0])
        return cap >= 6.0
    except Exception:
        return False


_HAS_CUDA: bool | None = None


def _ensure_cuda_checked() -> bool:
    global _HAS_CUDA
    if _HAS_CUDA is None:
        _HAS_CUDA = _cuda_available()
        print(f"[device] CUDA GPU available: {_HAS_CUDA}", flush=True)
    return _HAS_CUDA


def _prepare_catboost_frame(
    x: pd.DataFrame,
    categoricals: list[str],
    *,
    extra_cat_cols: tuple[str, ...] = ("dayofweek",),
) -> tuple[pd.DataFrame, list[str]]:
    """Build a memory-light CatBoost DataFrame using compact int32 category codes (no Python strings)."""
    eff_cats = list(categoricals)
    for extra in extra_cat_cols:
        if extra in x.columns and extra not in eff_cats:
            eff_cats.append(extra)
    cb_x = x.copy(deep=False)
    for col in eff_cats:
        s = cb_x[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cb_x[col] = (s.cat.codes.to_numpy(dtype=np.int32) + 1)
        elif pd.api.types.is_integer_dtype(s.dtype):
            cb_x[col] = s.to_numpy(dtype=np.int32)
        else:
            cb_x[col] = pd.Categorical(s).codes.astype(np.int32) + 1
    return cb_x, eff_cats


def create_model(name: str, config: dict[str, Any], *, early_stopping: bool,
                 log_period: int, show_iteration_progress: bool,
                 params_override: dict[str, Any] | None = None):
    source_params = params_override if params_override is not None else config["models"][name]
    params = dict(source_params)
    rounds = params.pop("early_stopping_rounds", 100)
    if name == "xgboost":
        from xgboost import XGBRegressor

        if params.get("device") == "cuda" and not _ensure_cuda_checked():
            params.pop("device", None)
        params.setdefault("objective", "reg:squarederror")
        params.setdefault("eval_metric", "rmse")
        params.update({
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": params.get("random_state", config["random_state"]),
            "verbosity": 0,
        })
        if early_stopping:
            params["early_stopping_rounds"] = rounds
        if show_iteration_progress:
            params["callbacks"] = [_xgboost_progress_callback(params["n_estimators"], log_period)]
        return XGBRegressor(**params)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        params.setdefault("objective", "regression")
        params.setdefault("metric", "rmse")
        params.update({
            "random_state": params.get("random_state", config["random_state"]),
            "verbosity": -1,
        })
        return LGBMRegressor(**params)
    if name == "catboost":
        from catboost import CatBoostRegressor

        seed = int(params.pop("random_state", params.pop("random_seed", config["random_state"])))
        params.pop("n_jobs", None)
        task_type = str(params.get("task_type", "GPU")).upper()
        if task_type == "GPU" and not _ensure_cuda_checked():
            task_type = "CPU"
        params["task_type"] = task_type
        if task_type == "GPU":
            params.pop("rsm", None)
            params.pop("colsample_bylevel", None)
            params.pop("thread_count", None)
            params.setdefault("border_count", 128)
            params.setdefault("gpu_ram_part", 0.85)
        else:
            params.pop("gpu_ram_part", None)
            params.pop("devices", None)
            params.setdefault("thread_count", -1)
        params.setdefault("one_hot_max_size", 10)
        params.setdefault("max_ctr_complexity", 2)
        params.setdefault("loss_function", "RMSE")
        params.setdefault("eval_metric", "RMSE")
        params["random_seed"] = seed
        params["allow_writing_files"] = False
        params["verbose"] = int(log_period) if (show_iteration_progress and log_period > 0) else False
        if early_stopping:
            params["early_stopping_rounds"] = rounds
        return CatBoostRegressor(**params)
    raise ValueError(f"Unknown model: {name}")


def compute_sample_weights(frame: pd.DataFrame, weight_cfg: dict[str, Any] | None) -> np.ndarray | None:
    """Recency exponential decay combined with seasonal late-July/August emphasis."""
    if not weight_cfg or not weight_cfg.get("enabled", False):
        return None
    dates = pd.to_datetime(frame["date"])
    max_date = dates.max()
    halflife = float(weight_cfg.get("halflife_days", 450.0))
    age_days = (max_date - dates).dt.days.to_numpy(dtype=np.float64)
    weights = 0.5 ** (np.maximum(age_days, 0.0) / halflife)
    min_weight = float(weight_cfg.get("min_weight", 0.2))
    weights = np.maximum(weights, min_weight)
    aug_boost = float(weight_cfg.get("august_window_boost", 1.0))
    if aug_boost != 1.0:
        month = dates.dt.month.to_numpy()
        day = dates.dt.day.to_numpy()
        in_window = (month == 8) | ((month == 7) & (day >= 20)) | ((month == 9) & (day <= 10))
        weights = np.where(in_window, weights * aug_boost, weights)
    return weights.astype(np.float32)


def fit_model(
    name: str,
    config: dict[str, Any],
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame | None = None,
    *,
    early_stopping: bool = True,
    log_period: int = 100,
    params_override: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
    exclude_columns: set[str] | None = None,
):
    columns = [c for c in feature_columns(train_frame, config) if not exclude_columns or c not in exclude_columns]
    categoricals = [c for c in config["categorical_features"] if c in columns]
    levels = categories_from_train(train_frame, categoricals)
    x_train = prepare_features(train_frame, columns, categoricals, levels)
    y_train = target_values(train_frame[config["target_column"]], config["target_transform"])
    if sample_weight is None:
        sample_weight = compute_sample_weights(train_frame, config.get("sample_weighting"))
    eff_params = params_override if params_override is not None else config["models"][name]
    model = create_model(
        name, config, early_stopping=early_stopping and validation_frame is not None,
        log_period=log_period, show_iteration_progress=validation_frame is None and log_period > 0,
        params_override=eff_params,
    )
    eval_set = None
    x_valid = None
    if validation_frame is not None:
        x_valid = prepare_features(validation_frame, columns, categoricals, levels)
        y_valid = target_values(validation_frame[config["target_column"]], config["target_transform"])
        eval_set = [(x_valid, y_valid)]
    if name == "lightgbm":
        from lightgbm import early_stopping as lgb_early_stopping, log_evaluation

        callbacks = []
        if log_period > 0:
            callbacks.append(
                log_evaluation(period=log_period) if eval_set is not None
                else _lightgbm_progress_callback(log_period)
            )
        if early_stopping and eval_set is not None:
            callbacks.append(lgb_early_stopping(
                int(eff_params.get("early_stopping_rounds", 100)), verbose=False,
            ))
        model.fit(
            x_train, y_train, sample_weight=sample_weight, eval_set=eval_set,
            categorical_feature=categoricals, callbacks=callbacks,
        )
    elif name == "catboost":
        from catboost import Pool

        cb_train, cb_cats = _prepare_catboost_frame(x_train, categoricals)
        train_pool = Pool(cb_train, label=y_train, weight=sample_weight, cat_features=cb_cats)
        valid_pool = None
        if validation_frame is not None and x_valid is not None:
            cb_valid, _ = _prepare_catboost_frame(x_valid, categoricals)
            valid_pool = Pool(cb_valid, label=y_valid, cat_features=cb_cats)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=bool(early_stopping and valid_pool is not None))
    else:
        model.fit(
            x_train, y_train, sample_weight=sample_weight, eval_set=eval_set,
            verbose=log_period if (eval_set is not None and log_period > 0) else False,
        )
    return model, columns, levels


def predict_model(model, name: str, frame: pd.DataFrame, config: dict[str, Any],
                  columns: list[str], levels: dict[str, list]) -> np.ndarray:
    categoricals = [c for c in config["categorical_features"] if c in columns]
    x = prepare_features(frame, columns, categoricals, levels)
    if name == "catboost":
        from catboost import Pool

        cb_x, cb_cats = _prepare_catboost_frame(x, categoricals)
        preds = model.predict(Pool(cb_x, cat_features=cb_cats))
    else:
        preds = model.predict(x)
    return inverse_target(preds, config["target_transform"])


def fit_predict_horizon_buckets(
    name: str,
    config: dict[str, Any],
    train_frame: pd.DataFrame,
    forecast_frame: pd.DataFrame,
    buckets: list[tuple[int, int]],
    *,
    params_override: dict[str, Any] | None = None,
    log_period: int = 200,
) -> np.ndarray:
    """Fit separate global models per horizon bucket (e.g. near 1..7 vs far 8..16)."""
    import gc

    predictions = np.zeros(len(forecast_frame), dtype=np.float64)
    covered = np.zeros(len(forecast_frame), dtype=bool)
    tr_h = train_frame["horizon"].to_numpy()
    fc_h = forecast_frame["horizon"].to_numpy()
    all_weights = compute_sample_weights(train_frame, config.get("sample_weighting"))

    for h_min, h_max in buckets:
        fc_mask = (fc_h >= h_min) & (fc_h <= h_max)
        if not fc_mask.any():
            continue
        tr_mask = (tr_h >= h_min) & (tr_h <= h_max)
        sub_train = train_frame.loc[tr_mask]
        sub_w = all_weights[tr_mask] if all_weights is not None else None
        print(f"  [{name} horizon {h_min}..{h_max}] train={len(sub_train):,}, forecast={int(fc_mask.sum()):,}", flush=True)
        t0 = time.perf_counter()
        model, cols, levels = fit_model(
            name, config, sub_train, validation_frame=None,
            early_stopping=False, log_period=log_period,
            params_override=params_override, sample_weight=sub_w,
        )
        predictions[fc_mask] = predict_model(model, name, forecast_frame.loc[fc_mask], config, cols, levels)
        covered[fc_mask] = True
        print(f"  [{name} horizon {h_min}..{h_max}] done in {time.perf_counter()-t0:.1f}s", flush=True)
        del model, cols, levels, sub_train, sub_w
        gc.collect()
    if not covered.all():
        raise ValueError("Horizon buckets did not cover every forecast row")
    return predictions


def create_classifier(name: str, config: dict[str, Any], *, log_period: int = 100,
                      show_iteration_progress: bool = False,
                      params_override: dict[str, Any] | None = None):
    """Create XGBClassifier, LGBMClassifier, or CatBoostClassifier for Stage-1 Hurdle prediction."""
    source_params = params_override if params_override is not None else config["models"][name]
    params = dict(source_params)
    params.pop("early_stopping_rounds", None)
    if name == "xgboost":
        from xgboost import XGBClassifier

        if params.get("device") == "cuda" and not _ensure_cuda_checked():
            params.pop("device", None)
        params.update({
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": params.get("random_state", config["random_state"]),
            "verbosity": 0,
        })
        if show_iteration_progress:
            params["callbacks"] = [_xgboost_progress_callback(params["n_estimators"], log_period)]
        return XGBClassifier(**params)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        params.update({
            "objective": "binary",
            "metric": "binary_logloss",
            "random_state": params.get("random_state", config["random_state"]),
            "verbosity": -1,
        })
        return LGBMClassifier(**params)
    if name == "catboost":
        from catboost import CatBoostClassifier

        seed = int(params.pop("random_state", params.pop("random_seed", config["random_state"])))
        params.pop("n_jobs", None)
        task_type = str(params.get("task_type", "GPU")).upper()
        if task_type == "GPU" and not _ensure_cuda_checked():
            task_type = "CPU"
        params["task_type"] = task_type
        if task_type == "GPU":
            params.pop("rsm", None)
            params.pop("colsample_bylevel", None)
            params.pop("thread_count", None)
            params.setdefault("border_count", 128)
            params.setdefault("gpu_ram_part", 0.85)
        else:
            params.pop("gpu_ram_part", None)
            params.pop("devices", None)
            params.setdefault("thread_count", -1)
        params.setdefault("one_hot_max_size", 10)
        params.setdefault("max_ctr_complexity", 2)
        params.setdefault("loss_function", "Logloss")
        params.setdefault("eval_metric", "Logloss")
        params["random_seed"] = seed
        params["allow_writing_files"] = False
        params["verbose"] = int(log_period) if (show_iteration_progress and log_period > 0) else False
        return CatBoostClassifier(**params)
    raise ValueError(f"Unknown model: {name}")


def fit_predict_multi_seed(
    name: str,
    config: dict[str, Any],
    train_frame: pd.DataFrame,
    forecast_frame: pd.DataFrame,
    *,
    seeds: list[int] | None = None,
    params_override: dict[str, Any] | None = None,
    residual_base_col: str | None = None,
    raw_target: bool = False,
    log_period: int = 200,
    exclude_columns: set[str] | None = None,
    save_dir: Path | None = None,
    artifact_name: str | None = None,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Fit one or more random seeds (Direct log1p, Residual log1p, or Raw Tweedie) and average in log1p space."""
    import gc

    seed_list = list(seeds) if seeds else [int(config.get("random_state", 42))]
    columns = [c for c in feature_columns(train_frame, config) if not exclude_columns or c not in exclude_columns]
    categoricals = [c for c in config["categorical_features"] if c in columns]
    levels = categories_from_train(train_frame, categoricals)
    x_train = prepare_features(train_frame, columns, categoricals, levels)
    x_fc = prepare_features(forecast_frame, columns, categoricals, levels)
    sample_weight = compute_sample_weights(train_frame, config.get("sample_weighting"))

    if raw_target:
        base_fc = None
        y_fit = target_values(train_frame[config["target_column"]], "none")
    else:
        y_log = target_values(train_frame[config["target_column"]], "log1p")
        if residual_base_col is not None:
            if residual_base_col not in train_frame.columns or residual_base_col not in forecast_frame.columns:
                raise ValueError(f"Residual base column '{residual_base_col}' missing from dataset")
            base_tr = np.nan_to_num(train_frame[residual_base_col].to_numpy(dtype=np.float64), nan=0.0)
            base_fc = np.nan_to_num(forecast_frame[residual_base_col].to_numpy(dtype=np.float64), nan=0.0)
            y_fit = y_log - base_tr
        else:
            base_fc = None
            y_fit = y_log

    cb_train_pool = None
    cb_fc_pool = None
    cb_columns = columns
    cb_cats: list[str] = []
    if name == "catboost":
        from catboost import Pool

        cb_train, cb_cats = _prepare_catboost_frame(x_train, categoricals)
        cb_fc, _ = _prepare_catboost_frame(x_fc, categoricals)
        cb_columns = list(cb_train.columns)
        cb_train_pool = Pool(cb_train, label=y_fit, weight=sample_weight, cat_features=cb_cats)
        cb_fc_pool = Pool(cb_fc, cat_features=cb_cats)
        del cb_train, cb_fc

    base_params = dict(params_override if params_override is not None else config["models"][name])
    acc_log = np.zeros(len(forecast_frame), dtype=np.float64)
    top_gain: list[tuple[str, float]] = []

    for s_idx, seed in enumerate(seed_list, start=1):
        seed_params = {**base_params, "random_state": int(seed)}
        seed_cfg = {**config, "random_state": int(seed)}
        model = create_model(
            name, seed_cfg, early_stopping=False,
            log_period=log_period, show_iteration_progress=log_period > 0,
            params_override=seed_params,
        )
        if name == "lightgbm":
            callbacks = [_lightgbm_progress_callback(log_period)] if log_period > 0 else []
            model.fit(
                x_train, y_fit, sample_weight=sample_weight,
                categorical_feature=categoricals, callbacks=callbacks,
            )
            if s_idx == 1:
                gain = model.booster_.feature_importance(importance_type="gain")
                tot = float(gain.sum()) or 1.0
                top_gain = [
                    (k, round(100.0 * float(v) / tot, 2))
                    for k, v in sorted(zip(columns, gain), key=lambda kv: kv[1], reverse=True)[:12]
                ]
            pred_raw = np.asarray(model.predict(x_fc), dtype=np.float64)
        elif name == "catboost":
            model.fit(cb_train_pool)
            if s_idx == 1:
                try:
                    imp = model.get_feature_importance()
                    tot = float(np.sum(imp)) or 1.0
                    top_gain = [
                        (k, round(100.0 * float(v) / tot, 2))
                        for k, v in sorted(zip(cb_columns, imp), key=lambda kv: kv[1], reverse=True)[:12]
                    ]
                except Exception:
                    top_gain = []
            pred_raw = np.asarray(model.predict(cb_fc_pool), dtype=np.float64)
        else:
            model.fit(x_train, y_fit, sample_weight=sample_weight, verbose=False)
            if s_idx == 1:
                gain = model.get_booster().get_score(importance_type="gain")
                tot = sum(gain.values()) or 1.0
                top_gain = [
                    (k, round(100.0 * v / tot, 2))
                    for k, v in sorted(gain.items(), key=lambda kv: kv[1], reverse=True)[:12]
                ]
            pred_raw = np.asarray(model.predict(x_fc), dtype=np.float64)

        if raw_target:
            pred_log = np.log1p(np.maximum(pred_raw, 0.0))
        else:
            pred_log = np.maximum((base_fc + pred_raw) if base_fc is not None else pred_raw, 0.0)
        acc_log += pred_log / len(seed_list)
        if s_idx == 1 and save_dir is not None:
            art_label = artifact_name or name
            folder = Path(save_dir) / art_label
            folder.mkdir(parents=True, exist_ok=True)
            if name == "xgboost":
                model.save_model(str(folder / "model.json"))
            elif name == "lightgbm":
                model_text = model.booster_.model_to_string()
                (folder / "model.txt").write_text(model_text, encoding="utf-8", newline="\n")
            elif name == "catboost":
                model.save_model(str(folder / "model.cbm"))
            metadata = {
                "model_type": name,
                "artifact_name": art_label,
                "seed": int(seed),
                "feature_columns": columns,
                "categorical_features": categoricals,
                "category_levels": levels,
                "target_transform": config["target_transform"],
                "residual_base_col": residual_base_col,
                "raw_target": bool(raw_target),
                "catboost_extra_cat_cols": [c for c in cb_cats if c not in categoricals] if name == "catboost" else [],
            }
            (folder / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        del model
        gc.collect()
    del cb_train_pool, cb_fc_pool
    return np.maximum(np.expm1(acc_log), 0.0), top_gain


def fit_predict_hurdle(
    name: str,
    config: dict[str, Any],
    train_frame: pd.DataFrame,
    forecast_frame: pd.DataFrame,
    *,
    clf_params: dict[str, Any] | None = None,
    reg_params: dict[str, Any] | None = None,
    log_period: int = 200,
) -> np.ndarray:
    """Bayes-optimal two-stage Hurdle model for RMSLE: expm1(P(Y>0) * E[log1p(Y) | Y>0])."""
    import gc

    columns = feature_columns(train_frame, config)
    categoricals = [c for c in config["categorical_features"] if c in columns]
    levels = categories_from_train(train_frame, categoricals)
    x_train = prepare_features(train_frame, columns, categoricals, levels)
    x_fc = prepare_features(forecast_frame, columns, categoricals, levels)
    raw_y = train_frame[config["target_column"]].to_numpy(dtype=np.float64)
    y_pos = (raw_y > 0.0).astype(np.int8)
    y_log = np.log1p(np.maximum(raw_y, 0.0))
    sample_weight = compute_sample_weights(train_frame, config.get("sample_weighting"))

    # Stage 1: Binary classifier P(Y > 0)
    clf = create_classifier(
        name, config, log_period=log_period, show_iteration_progress=log_period > 0,
        params_override=clf_params,
    )
    if name == "lightgbm":
        callbacks = [_lightgbm_progress_callback(log_period)] if log_period > 0 else []
        clf.fit(x_train, y_pos, sample_weight=sample_weight, categorical_feature=categoricals, callbacks=callbacks)
        prob_pos = np.clip(clf.predict_proba(x_fc)[:, 1].astype(np.float64), 0.0, 1.0)
    elif name == "catboost":
        from catboost import Pool

        cb_train, cb_cats = _prepare_catboost_frame(x_train, categoricals)
        cb_fc, _ = _prepare_catboost_frame(x_fc, categoricals)
        clf_pool = Pool(cb_train, label=y_pos, weight=sample_weight, cat_features=cb_cats)
        fc_pool = Pool(cb_fc, cat_features=cb_cats)
        clf.fit(clf_pool)
        prob_pos = np.clip(clf.predict_proba(fc_pool)[:, 1].astype(np.float64), 0.0, 1.0)
        del clf_pool
    else:
        clf.fit(x_train, y_pos, sample_weight=sample_weight, verbose=False)
        prob_pos = np.clip(clf.predict_proba(x_fc)[:, 1].astype(np.float64), 0.0, 1.0)
    del clf
    gc.collect()

    # Stage 2: Positive-only log1p regressor E[log1p(Y) | Y > 0]
    pos_mask = y_pos == 1
    y_pos_log = y_log[pos_mask]
    w_pos = sample_weight[pos_mask] if sample_weight is not None else None
    reg = create_model(
        name, config, early_stopping=False,
        log_period=log_period, show_iteration_progress=log_period > 0,
        params_override=reg_params,
    )
    if name == "lightgbm":
        x_pos = x_train.loc[pos_mask]
        callbacks = [_lightgbm_progress_callback(log_period)] if log_period > 0 else []
        reg.fit(x_pos, y_pos_log, sample_weight=w_pos, categorical_feature=categoricals, callbacks=callbacks)
        mu_pos = np.maximum(np.asarray(reg.predict(x_fc), dtype=np.float64), 0.0)
        del x_pos
    elif name == "catboost":
        from catboost import Pool

        reg_pool = Pool(cb_train.loc[pos_mask], label=y_pos_log, weight=w_pos, cat_features=cb_cats)
        reg.fit(reg_pool)
        mu_pos = np.maximum(np.asarray(reg.predict(fc_pool), dtype=np.float64), 0.0)
        del reg_pool, fc_pool, cb_train, cb_fc
    else:
        x_pos = x_train.loc[pos_mask]
        reg.fit(x_pos, y_pos_log, sample_weight=w_pos, verbose=False)
        mu_pos = np.maximum(np.asarray(reg.predict(x_fc), dtype=np.float64), 0.0)
        del x_pos
    del reg
    gc.collect()
    return np.maximum(np.expm1(prob_pos * mu_pos), 0.0)


def fit_predict_per_family(
    name: str,
    config: dict[str, Any],
    train_frame: pd.DataFrame,
    forecast_frame: pd.DataFrame,
    *,
    params_override: dict[str, Any] | None = None,
) -> np.ndarray:
    """Fit 33 dedicated per-family models using O(N) single-pass index grouping."""
    import gc

    predictions = np.zeros(len(forecast_frame), dtype=np.float64)
    covered = np.zeros(len(forecast_frame), dtype=bool)
    tr_groups = train_frame.groupby("family", observed=True, sort=False).indices
    fc_groups = forecast_frame.groupby("family", observed=True, sort=False).indices
    all_weights = compute_sample_weights(train_frame, config.get("sample_weighting"))
    t_all = time.perf_counter()

    for idx, (fam, fc_pos) in enumerate(fc_groups.items(), start=1):
        fc_pos = np.asarray(fc_pos, dtype=np.int64)
        tr_pos = tr_groups.get(fam)
        if tr_pos is None or len(tr_pos) == 0:
            predictions[fc_pos] = 0.0
            covered[fc_pos] = True
            continue
        tr_pos = np.asarray(tr_pos, dtype=np.int64)
        sub_train = train_frame.iloc[tr_pos]
        pos_sales = int((sub_train[config["target_column"]].to_numpy() > 0).sum())
        if pos_sales < 15:
            predictions[fc_pos] = 0.0
            covered[fc_pos] = True
            continue
        sub_w = all_weights[tr_pos] if all_weights is not None else None
        model, cols, levels = fit_model(
            name, config, sub_train, validation_frame=None,
            early_stopping=False, log_period=0,
            params_override=params_override, sample_weight=sub_w,
            exclude_columns={"family"},
        )
        predictions[fc_pos] = predict_model(model, name, forecast_frame.iloc[fc_pos], config, cols, levels)
        covered[fc_pos] = True
        if idx % 11 == 0 or idx == len(fc_groups):
            print(f"  [{name} per-family] {idx}/{len(fc_groups)} families done ({time.perf_counter()-t_all:.1f}s)", flush=True)
        del model, cols, levels, sub_train
    gc.collect()
    if not covered.all():
        raise ValueError("Per-family models did not cover every forecast row")
    return predictions


def blend_log1p(predictions_list: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted geometric-shifted blend optimal for RMSLE (MSE in log1p space)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    acc = np.zeros_like(predictions_list[0], dtype=np.float64)
    for pred, weight in zip(predictions_list, w):
        acc += weight * np.log1p(np.maximum(np.asarray(pred, dtype=np.float64), 0.0))
    return np.maximum(np.expm1(acc), 0.0)


def optimize_log1p_weights(
    actual: np.ndarray,
    predictions_list: list[np.ndarray],
    *,
    step: float = 0.05,
    prior_shrinkage: float = 0.15,
) -> list[float]:
    """Find nonnegative simplex weights minimizing RMSLE with mild uniform shrinkage."""
    n_models = len(predictions_list)
    if n_models == 1:
        return [1.0]
    log_actual = np.log1p(np.asarray(actual, dtype=np.float64))
    log_preds = np.vstack([
        np.log1p(np.maximum(np.asarray(p, dtype=np.float64), 0.0))
        for p in predictions_list
    ])
    uniform = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    try:
        from scipy.optimize import minimize

        def _loss(w: np.ndarray) -> float:
            diff = w @ log_preds - log_actual
            return float(np.mean(diff * diff))

        def _grad(w: np.ndarray) -> np.ndarray:
            diff = w @ log_preds - log_actual
            return (2.0 / len(log_actual)) * (log_preds @ diff)

        res = minimize(
            _loss,
            uniform.copy(),
            jac=_grad,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"ftol": 1e-10, "maxiter": 300},
        )
        best_w = np.clip(res.x, 0.0, 1.0) if res.success and np.isfinite(res.x).all() else uniform.copy()
        best_w = best_w / best_w.sum() if best_w.sum() > 0 else uniform.copy()
    except Exception:
        grid_n = int(round(1.0 / step))
        best_mse = float("inf")
        best_w = uniform.copy()

        def _search(idx: int, remaining: int, current: list[int]):
            nonlocal best_mse, best_w
            if idx == n_models - 1:
                vec = np.asarray([*current, remaining], dtype=np.float64) / grid_n
                pred_log = vec @ log_preds
                mse = float(np.mean((pred_log - log_actual) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_w = vec
                return
            for k in range(remaining + 1):
                _search(idx + 1, remaining - k, [*current, k])

        _search(0, grid_n, [])
    shrunk = (1.0 - prior_shrinkage) * best_w + prior_shrinkage * uniform
    shrunk = shrunk / shrunk.sum()
    return [round(float(x), 6) for x in shrunk]


def postprocess_predictions(frame: pd.DataFrame, predicted: np.ndarray) -> np.ndarray:
    """Zero-threshold inactive series and micro-noise predictions safely for RMSLE."""
    out = np.maximum(np.asarray(predicted, dtype=np.float64).copy(), 0.0)
    # 1. Series inactive for full 365 days (days_since_last_sale is NaN) -> always 0.
    if "days_since_last_sale" in frame.columns:
        never_sold_365 = frame["days_since_last_sale"].isna().to_numpy()
        out[never_sold_365] = 0.0
    # 2. Series with 0 sales in 90 days and no active promotion -> 0.
    if "sales_nonzero_days_90" in frame.columns and "onpromotion" in frame.columns:
        dead_90 = (frame["sales_nonzero_days_90"].to_numpy() <= 0) & (frame["onpromotion"].to_numpy() == 0)
        out[dead_90] = 0.0
    # 3. Micro-noise thresholding on heavily zero-inflated series.
    if "sales_zero_rate_28" in frame.columns:
        zr = frame["sales_zero_rate_28"].fillna(0.0).to_numpy()
        micro = (zr >= 0.85) & (out < 0.04)
        out[micro] = 0.0
    return out


def regression_metrics(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    return {
        "rmsle": rmsle(actual, predicted),
        "rmse": float(np.sqrt(np.mean((actual - predicted) ** 2))),
        "mae": float(np.mean(np.abs(actual - predicted))),
    }


def rolling_origin_folds(frame: pd.DataFrame, horizon_days: int, n_folds: int) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    origins = pd.to_datetime(frame["origin"]).drop_duplicates().sort_values().tolist()
    if n_folds <= 0:
        return []
    if len(origins) < n_folds + 1:
        raise ValueError(f"Need at least {n_folds + 1} origins; found {len(origins)}")
    folds = []
    for validation_origin in origins[-n_folds:]:
        validation_origin = pd.Timestamp(validation_origin)
        train_mask = pd.to_datetime(frame["origin"]) + pd.to_timedelta(horizon_days, unit="D") <= validation_origin
        valid_mask = pd.to_datetime(frame["origin"]).eq(validation_origin)
        fold_train = frame.loc[train_mask]
        fold_valid = frame.loc[valid_mask]
        if fold_train.empty or fold_valid.empty:
            raise ValueError(f"Empty rolling-origin fold at {validation_origin.date()}")
        folds.append((fold_train, fold_valid))
    return folds


def subgroup_metrics(frame: pd.DataFrame, predicted: np.ndarray) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for column in ("family", "horizon"):
        if column not in frame:
            continue
        groups = {}
        for value, indices in frame.groupby(column, observed=True, sort=True).groups.items():
            positions = np.asarray(list(indices), dtype=np.int64)
            groups[str(value)] = regression_metrics(frame.loc[positions, "sales"], predicted[positions])
        result[column] = groups
    return result


def aligned_predictions(features: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"id": features["id"].to_numpy(), "sales_pred": predicted})


def score_by_id(labels: pd.DataFrame, features: pd.DataFrame, predicted: np.ndarray) -> dict:
    scores = evaluate_by_id(labels[["id", "sales"]], aligned_predictions(features, predicted))
    scores.update(regression_metrics(
        labels.set_index("id").loc[features["id"], "sales"].to_numpy(), predicted,
    ))
    return scores
