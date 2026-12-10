"""TV4 Deep Learning evaluation, GBDT+DL blending audit, and Deep Learning XAI for TV3's PyTorch models."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from store_sales.tv4_eval import (
    compute_metrics_bundle,
    rmsle,
    validate_prediction_contract,
)

BRANCH_NAMES: tuple[str, ...] = (
    "CampaignNet (2-seed)",
    "PeerNet (Cross-Store)",
    "ChainPanel (33-Family)",
    "MissingPromoNet (Dual)",
)

BRANCH_KEYS: tuple[str, ...] = (
    "dl_branch1_campaign_net",
    "dl_branch2_peer_net",
    "dl_branch3_chain_panel",
    "dl_branch4_missing_promo_net",
)

DL_PILLAR_LABELS_VI: dict[str, str] = {
    "sales_history_baseline": "Lịch sử bán & Đường nền",
    "promotions": "Khuyến mãi (Promo)",
    "calendar_holiday_payday": "Lịch, Lễ & Kỳ lương",
    "store_family_embeddings": "Embedding Cửa hàng & Nhóm",
    "transactions_yoy": "Giao dịch & Mùa vụ YoY",
    "zero_sparsity_state": "Trạng thái 0 & Độ thưa",
}


# ---------------------------------------------------------------------------
# 1. Faithful Loader for TV3's store_sales_v14_deep.ipynb
# ---------------------------------------------------------------------------

def load_tv3_notebook_namespace(
    notebook_path: Path,
    data_dir: Path,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Execute definitions and feature prep from TV3's notebook without modifying it."""
    import torch

    if device_str == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device_str

    os.environ["STORE_SALES_DATA"] = str(Path(data_dir).resolve())
    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    ns: dict[str, Any] = {"__name__": "tv3_v14_deep"}

    # Execute Cells 1..25 (data, features, 4 branch architectures & trainers),
    # Cell 29 (BlendNet & fit_blend defs), Cell 30 (post-processing defs),
    # Cell 32 (HistoricalAttention & analogue_inputs defs), Cell 34 (choose_weights & combine defs).
    code_cell_indices = [*range(1, 26), 29, 30, 32, 34]
    cpu_threads = 2 if resolved_device == "cuda" else min(8, os.cpu_count() or 4)

    for idx in code_cell_indices:
        cell = nb["cells"][idx]
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))

        if idx == 1:
            src = src.replace(
                'device = torch.device("cpu")',
                f'device = torch.device("{resolved_device}")',
            )
            src = src.replace(
                "torch.set_num_threads(min(3, torch.get_num_threads()))",
                f"torch.set_num_threads({cpu_threads})",
            )
            src = src.replace("torch.set_num_threads(2)", f"torch.set_num_threads({cpu_threads})")

        elif idx == 17:
            src = src.replace("def context_forecast(", "@torch.no_grad()\ndef context_forecast(")

        elif idx == 29:
            # Keep definitions only; move BlendNet & indices to active device
            src = src.replace("net = BlendNet()", "net = BlendNet().to(device)")
            src = src.replace(
                "idx = torch.randint(len(labels),(768,))",
                "idx = torch.randint(len(labels),(768,),device=device)",
            )
            lines = [ln for ln in src.splitlines() if not ln.strip().startswith("network = fit_blend(")]
            src = "\n".join(lines)

        elif idx == 30:
            src = src.replace("flat.numpy()", "flat.detach().cpu().numpy()")

        elif idx == 34:
            # Keep helper definitions (fold_pair, choose_weights, combine, report) only
            kept = []
            for ln in src.splitlines():
                if ln.startswith(("base, candidate =", "base,candidate =", "weights =", "report(")):
                    break
                kept.append(ln)
            src = "\n".join(kept)

        exec(compile(src, f"store_sales_v14_deep.ipynb::cell_{idx}", "exec"), ns)

    ns["_resolved_device"] = resolved_device
    return ns


# ---------------------------------------------------------------------------
# 2. Training / Caching TV3's 4 Neural Branches, BlendNet & HistoricalAttention
# ---------------------------------------------------------------------------

def train_or_load_v13_branches(
    ns: dict[str, Any],
    cache_path: Path,
    offsets: tuple[int, ...] = (364, 64, 48, 32, 16, 0),
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Train or load TV3's 4 PyTorch base branches for each requested fold offset."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    folds: dict[int, np.ndarray] = {}
    timings: dict[str, dict[str, float]] = {}

    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as loaded:
            for k in loaded.files:
                if k.startswith("fold_"):
                    folds[int(k.split("_", 1)[1])] = loaded[k].astype(np.float32)

    test_origin = int(ns["test_origin"])
    dates = ns["dates"]
    series_count = int(ns["series_count"])
    horizon = int(ns["HORIZON"])

    for offset in offsets:
        if offset in folds:
            print(f"[v13 cache] Loaded fold_{offset} ({dates[test_origin - offset].date()})", flush=True)
            continue

        cutoff = test_origin - offset
        fold_t0 = time.perf_counter()
        print(f"[v13 train] Starting fold_{offset} (cutoff={dates[cutoff].date()}) on {ns['_resolved_device']} ...", flush=True)

        t0 = time.perf_counter()
        d1 = ns["dense_fit"](cutoff, seed=1371)
        t_d1 = time.perf_counter() - t0
        print(f"  branch1a CampaignNet(seed=1371): {t_d1:.1f}s", flush=True)

        t0 = time.perf_counter()
        d2 = ns["dense_fit"](cutoff, seed=6079)
        t_d2 = time.perf_counter() - t0
        print(f"  branch1b CampaignNet(seed=6079): {t_d2:.1f}s", flush=True)
        dense = 0.5 * (d1 + d2)

        t0 = time.perf_counter()
        peers = ns["forecast_campaign"](cutoff, ns["peer_inputs"], seed=607, steps=5700, recent_divisor=2)
        t_peer = time.perf_counter() - t0
        print(f"  branch2 PeerNet(seed=607): {t_peer:.1f}s", flush=True)

        t0 = time.perf_counter()
        chain = ns["fit_chain"](cutoff)
        t_chain = time.perf_counter() - t0
        print(f"  branch3 ChainPanel(seed=732): {t_chain:.1f}s", flush=True)

        t0 = time.perf_counter()
        masked = ns["masked_fit"](cutoff)
        t_mask = time.perf_counter() - t0
        print(f"  branch4 MissingPromoNet(seed=211): {t_mask:.1f}s", flush=True)

        stacked = np.stack([dense, peers, chain, masked], axis=-1).astype(np.float32)
        assert stacked.shape == (series_count, horizon, 4) and np.isfinite(stacked).all()
        folds[offset] = stacked

        timings[f"fold_{offset}"] = {
            "campaign_seed1371_sec": round(t_d1, 2),
            "campaign_seed6079_sec": round(t_d2, 2),
            "peer_net_sec": round(t_peer, 2),
            "chain_panel_sec": round(t_chain, 2),
            "missing_promo_sec": round(t_mask, 2),
            "total_fold_sec": round(time.perf_counter() - fold_t0, 2),
        }

        # Save incrementally after every fold so no training work is ever lost
        tmp_path = cache_path.with_name(cache_path.stem + "_tmp.npz")
        np.savez_compressed(tmp_path, **{f"fold_{k}": v for k, v in sorted(folds.items())})
        tmp_path.replace(cache_path)
        print(f"[v13 train] Saved fold_{offset} to {cache_path.name} ({time.perf_counter() - fold_t0:.1f}s)", flush=True)

    # Bind cached components(offset) into TV3 namespace for BlendNet
    def _cached_components(offset: int) -> np.ndarray:
        return folds[int(offset)]

    ns["components"] = _cached_components
    return folds, timings


def _apply_tv3_postprocessing_stages(
    ns: dict[str, Any],
    cutoff: int,
    raw_log1p: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run TV3's exact post-processing step-by-step for clean ablation tracking."""
    after_gap = ns["repair_store_gap"](cutoff, raw_log1p)
    plan = ns["clean_promotion_schedule"](cutoff)[0][-ns["HORIZON"]:].reshape(ns["HORIZON"], -1).T
    history = ns["log_y"][cutoff - 90 : cutoff]
    inactive = (np.nan_to_num(history).max(0) == 0) & (np.isfinite(history).sum(0) >= 60)
    after_inactive = np.where(inactive[:, None] & (plan == 0), 0.0, after_gap)
    final_pred = np.maximum(after_inactive, plan)
    return {
        "raw": raw_log1p.astype(np.float32),
        "after_gap_repair": after_gap.astype(np.float32),
        "after_inactive_zero": after_inactive.astype(np.float32),
        "final": final_pred.astype(np.float32),
        "clean_promo_plan": plan.astype(np.float32),
        "inactive_mask": inactive.astype(bool),
    }


def train_blend_net_and_extract(
    ns: dict[str, Any],
    train_offsets: tuple[int, ...] = (364, 64, 48),
    eval_offsets: tuple[int, ...] = (32, 16, 0),
    save_path: Path | None = None,
) -> tuple[Any, dict[int, dict[str, Any]]]:
    """Train TV3's BlendNet gating network and extract predictions, weights, and ablations."""
    import torch

    net = ns["fit_blend"](list(train_offsets))
    ns["network"] = net
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), save_path)

    test_origin = int(ns["test_origin"])
    series_count = int(ns["series_count"])
    horizon = int(ns["HORIZON"])
    outputs: dict[int, dict[str, Any]] = {}

    with torch.no_grad():
        for offset in eval_offsets:
            cutoff = test_origin - offset
            args = ns["gate_inputs"](offset)
            flat_pred, flat_w, flat_adj = net(*args)
            raw_blend = flat_pred.detach().cpu().numpy().reshape(series_count, horizon)
            gating_w = flat_w.detach().cpu().numpy().reshape(series_count, horizon, 4)
            gating_adj = flat_adj.detach().cpu().numpy().reshape(series_count, horizon)
            stages = _apply_tv3_postprocessing_stages(ns, cutoff, raw_blend)
            branches = ns["components"](offset)
            outputs[offset] = {
                "cutoff": cutoff,
                "branches_log1p": branches,
                "gating_weights": gating_w,
                "gating_adjustment": gating_adj,
                "post_stages": stages,
                "v13_final_log1p": stages["final"],
            }
    return net, outputs


def train_attention_with_model(
    ns: dict[str, Any],
    cutoff: int,
    steps: int = 1800,
    seed: int = 1414,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Exact replica of TV3's attention_forecast(cutoff) that also returns the trained model."""
    import torch
    from torch import nn

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = ns["device"]
    T = int(ns["T"])
    HORIZON = int(ns["HORIZON"])
    series_count = int(ns["series_count"])
    observed_day = ns["observed_day"]
    log_y = ns["log_y"]
    analogue_inputs = ns["analogue_inputs"]
    tensor = ns["tensor"]

    days = np.flatnonzero(observed_day & (np.arange(T) >= max(410, cutoff - 970)) & (np.arange(T) < cutoff))
    probe = analogue_inputs(np.array([cutoff]), np.array([0]), np.array([0]))
    model = ns["HistoricalAttention"](probe[3].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    snapshots = []
    final_snapshot = None

    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = 0.001 if step < steps * 0.5 else (0.0004 if step < steps * 0.8 else 0.00015)
        target = rng.choice(days, 384)
        target[:128] = rng.choice(days[-224:], 128)
        sid = rng.integers(series_count, size=len(target))
        origin = np.minimum(target - rng.integers(HORIZON, size=len(target)), cutoff - HORIZON)
        label = tensor(log_y[target, sid])
        pred, prob = model(*analogue_inputs(origin, sid, target - origin))
        loss = (pred - label).square().mean() + 0.06 * nn.functional.binary_cross_entropy(
            prob.clamp(1e-6, 1 - 1e-6), (label > 0).float()
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        if step in (int(steps * 0.75), steps):
            model.eval()
            with torch.no_grad():
                series_idx, lead = np.indices((series_count, HORIZON)).reshape(2, -1)
                pieces = []
                for ix in np.array_split(np.arange(len(lead)), 32):
                    args = analogue_inputs(np.full(len(ix), cutoff), series_idx[ix], lead[ix])
                    pieces.append(model(*args)[0].clamp_min(0).cpu().numpy())
                snap = np.concatenate(pieces).reshape(series_count, HORIZON)
                snapshots.append(snap)
                if step == steps:
                    final_snapshot = snap
            model.train()

    model.eval()
    raw_avg = np.mean(snapshots, axis=0)
    post_stages = _apply_tv3_postprocessing_stages(ns, cutoff, raw_avg)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)

    return {
        "cutoff": cutoff,
        "raw_avg_log1p": raw_avg.astype(np.float32),
        "raw_final_step_log1p": final_snapshot.astype(np.float32),
        "post_stages": post_stages,
        "final_log1p": post_stages["final"],
        "model": model,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


def grid_log1p_to_id_frame(
    ns: dict[str, Any],
    offset: int,
    pred_log1p: np.ndarray,
    fc_stage: pd.DataFrame,
    name: str,
) -> pd.DataFrame:
    """Convert TV3 (series_count, HORIZON) log1p grid into contract-validated (id, sales_pred)."""
    cutoff = int(ns["test_origin"]) - int(offset)
    series_count = int(ns["series_count"])
    horizon = int(ns["HORIZON"])
    series_mi = ns["series"]
    dates = ns["dates"]

    sales_grid = np.maximum(np.expm1(np.asarray(pred_log1p, dtype=np.float64)), 0.0)
    rows = series_mi.to_frame(index=False).iloc[np.repeat(np.arange(series_count), horizon)].reset_index(drop=True)
    rows["date"] = np.tile(dates[cutoff : cutoff + horizon].to_numpy(), series_count)
    rows["sales_pred"] = sales_grid.ravel()

    ref = fc_stage[["id", "date", "store_nbr", "family"]].copy()
    ref["date"] = pd.to_datetime(ref["date"])
    ref["family"] = ref["family"].astype(str)
    rows["family"] = rows["family"].astype(str)

    merged = ref.merge(rows, on=["date", "store_nbr", "family"], how="left", validate="one_to_one")
    return validate_prediction_contract(merged[["id", "sales_pred"]], fc_stage["id"], name=name)


def grid_tensor_to_stage_order(
    ns: dict[str, Any],
    offset: int,
    grid_arr: np.ndarray,
    fc_stage: pd.DataFrame,
) -> np.ndarray:
    """Align a (series_count, HORIZON, ...) array to fc_stage row order."""
    cutoff = int(ns["test_origin"]) - int(offset)
    series_count = int(ns["series_count"])
    horizon = int(ns["HORIZON"])
    series_mi = ns["series"]
    dates = ns["dates"]

    rows = series_mi.to_frame(index=False).iloc[np.repeat(np.arange(series_count), horizon)].reset_index(drop=True)
    rows["date"] = np.tile(dates[cutoff : cutoff + horizon].to_numpy(), series_count)
    rows["family"] = rows["family"].astype(str)
    rows["_grid_idx"] = np.arange(len(rows))

    ref = fc_stage[["id", "date", "store_nbr", "family"]].copy()
    ref["date"] = pd.to_datetime(ref["date"])
    ref["family"] = ref["family"].astype(str)
    merged = ref.merge(rows, on=["date", "store_nbr", "family"], how="left", validate="one_to_one")
    idx = merged["_grid_idx"].to_numpy(dtype=np.int64)
    flat = grid_arr.reshape(series_count * horizon, *grid_arr.shape[2:])
    return flat[idx]


# ---------------------------------------------------------------------------
# 3. Deep Learning XAI Suite (Attention + Gating + Permutation + Occlusion + Gradients + Local Cases)
# ---------------------------------------------------------------------------

def run_dl_xai_suite(
    *,
    ns: dict[str, Any],
    attention_model: Any,
    val_blend_bundle: dict[str, Any],
    fc_val: pd.DataFrame,
    y_val: np.ndarray,
    gbdt_ens_val: np.ndarray,
    dl_v13_val: np.ndarray,
    dl_v14_val: np.ndarray,
    dl_att_val: np.ndarray,
    blend_oos_val: np.ndarray,
    local_case_specs: list[tuple[str, int]],
) -> dict[str, Any]:
    """Run authentic Deep Learning XAI on TV3's trained PyTorch HistoricalAttention & BlendNet."""
    import torch

    device = ns["device"]
    cutoff = int(ns["test_origin"]) - 16  # validation = 2017-07-31
    series_count = int(ns["series_count"])
    horizon = int(ns["HORIZON"])
    week_lags = ns["week_lags"].astype(int)
    dates = ns["dates"]
    analogue_inputs = ns["analogue_inputs"]

    # Map fc_val row order -> (sid, h) for exact alignment with fc_val / y_val
    series_mi = ns["series"]
    series_df = series_mi.to_frame(index=False)
    series_df["family"] = series_df["family"].astype(str)
    series_df["_sid"] = np.arange(series_count)
    date_to_h = {pd.Timestamp(dates[cutoff + h]): h for h in range(horizon)}

    ref = fc_val[["id", "date", "store_nbr", "family", "onpromotion", "is_holiday", "horizon"]].copy()
    ref["date"] = pd.to_datetime(ref["date"])
    ref["family"] = ref["family"].astype(str)
    ref = ref.merge(series_df, on=["store_nbr", "family"], how="left", validate="many_to_one")
    ref["_h"] = ref["date"].map(date_to_h).astype(np.int64)
    sid_arr = ref["_sid"].to_numpy(dtype=np.int64)
    h_arr = ref["_h"].to_numpy(dtype=np.int64)
    origin_arr = np.full(len(ref), cutoff, dtype=np.int64)

    # Assemble full validation input tensors for HistoricalAttention in fc_val order
    tokens_t, observed_t, valid_t, features_t, base_t, st_t, fam_t = analogue_inputs(origin_arr, sid_arr, h_arr)
    n_rows = len(ref)
    n_lags = tokens_t.shape[1]

    # Helper to run HistoricalAttention forward & return (pred_log1p, prob, attention_weights (N, 26, 4))
    @torch.no_grad()
    def _eval_attention(
        tok: torch.Tensor,
        obs: torch.Tensor,
        val_m: torch.Tensor,
        feat: torch.Tensor,
        bs: torch.Tensor,
        st: torch.Tensor,
        fam: torch.Tensor,
        return_weights: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        attention_model.eval()
        preds_list = []
        w_list = []
        batch_sz = 2048
        for i in range(0, len(st), batch_sz):
            sl = slice(i, i + batch_sz)
            tk, ob, vm, ft, b0, s0, f0 = tok[sl], obs[sl], val_m[sl], feat[sl], bs[sl], st[sl], fam[sl]
            ctx = attention_model.context(
                torch.cat([ft, attention_model.store(s0), attention_model.family(f0), attention_model.series(s0 * int(ns["F"]) + f0)], 1)
            )
            keys = attention_model.keys(tk).reshape(len(s0), -1, 4, 4)
            queries = attention_model.query(ctx).reshape(len(s0), 1, 4, 4)
            logits = (keys * queries).sum(-1) * 0.5 - tk[:, :, 0, None] * 1.5 - tk[:, :, 1, None].abs() * 0.4
            w = logits.masked_fill(vm[:, :, None] == 0, -1e4).softmax(1) * vm[:, :, None]
            positive = (ob > 0).float()
            means = (w * ob[:, :, None]).sum(1)
            rates = (w * positive[:, :, None]).sum(1)
            spread = (w * (ob[:, :, None] - means[:, None, :]).square()).sum(1).clamp_min(1e-6).sqrt()
            correction, logit, positive_delta = attention_model.readout(
                torch.cat([ctx, means - b0[:, None], rates, spread], 1)
            ).unbind(1)
            prob = (torch.logit(rates.mean(1).clamp(0.03, 0.97)) + logit).sigmoid()
            size = (means.mean(1) / rates.mean(1).clamp_min(0.1) + positive_delta).clamp_min(0)
            pred = (0.5 * (b0 + correction) + 0.5 * prob * size).clamp_min(0.0)
            preds_list.append(pred.cpu().numpy())
            if return_weights:
                w_list.append(w.cpu().numpy())
        preds_log = np.concatenate(preds_list)
        w_all = np.concatenate(w_list, axis=0) if return_weights else None
        return preds_log, w_all

    base_att_log, attn_w = _eval_attention(
        tokens_t, observed_t, valid_t, features_t, base_t, st_t, fam_t, return_weights=True
    )
    assert attn_w is not None
    base_att_sales = np.maximum(np.expm1(base_att_log), 0.0)
    base_att_rmsle = rmsle(y_val, base_att_sales)

    # --- XAI-1: Native 4-Head Attention Weight Analysis ---
    # Normalize per-row across lags just in case all lags were invalid (rare)
    mean_w_heads = attn_w.mean(axis=0)  # (26, 4)
    mean_w_overall = attn_w.mean(axis=(0, 2))  # (26,)
    w_mean_row = attn_w.mean(axis=2)  # (N, 26)
    row_sum = np.maximum(w_mean_row.sum(axis=1, keepdims=True), 1e-12)
    p_row = np.clip(w_mean_row / row_sum, 1e-12, 1.0)
    entropy_rows = -np.sum(p_row * np.log(p_row), axis=1)
    eff_k_rows = np.exp(entropy_rows)

    # Temporal buckets over week_lags = [0..19, 49..54]
    lag_buckets = {
        "recent_1_4w": np.where(week_lags <= 3)[0].tolist(),
        "mid_5_12w": np.where((week_lags >= 4) & (week_lags <= 11))[0].tolist(),
        "far_13_20w": np.where((week_lags >= 12) & (week_lags <= 19))[0].tolist(),
        "yoy_50_55w": np.where(week_lags >= 49)[0].tolist(),
    }

    bucket_mass_overall = {}
    for bname, b_idx in lag_buckets.items():
        per_head = [round(float(mean_w_heads[b_idx, hh].sum()), 5) for hh in range(4)]
        bucket_mass_overall[bname] = {
            "mean_mass": round(float(mean_w_overall[b_idx].sum()), 5),
            "per_head_mass": per_head,
            "n_refs": len(b_idx),
            "week_lags_actual": [int(week_lags[i] + 1) for i in b_idx],
        }

    # Attention temporal mass by key families
    key_families = [
        "GROCERY I", "BEVERAGES", "PRODUCE", "DAIRY", "CLEANING",
        "SCHOOL AND OFFICE SUPPLIES", "CELEBRATION", "MAGAZINES", "BABY CARE",
    ]
    attn_by_family = {}
    fam_series = ref["family"].to_numpy()
    for fname in key_families:
        m = fam_series == fname
        if not m.any():
            continue
        sub_w = w_mean_row[m]
        attn_by_family[fname] = {
            **{bname: round(float(sub_w[:, b_idx].sum(axis=1).mean()), 5) for bname, b_idx in lag_buckets.items()},
            "effective_refs": round(float(eff_k_rows[m].mean()), 2),
        }

    # Attention mass on holiday 2017-08-11 vs non-holiday
    hol_mask = ref["date"] == pd.Timestamp("2017-08-11")
    attn_holiday_vs_normal = {}
    for lbl, m in [("holiday_2017_08_11", hol_mask.to_numpy()), ("non_holiday", (~hol_mask).to_numpy())]:
        sub_w = w_mean_row[m]
        attn_holiday_vs_normal[lbl] = {
            **{bname: round(float(sub_w[:, b_idx].sum(axis=1).mean()), 5) for bname, b_idx in lag_buckets.items()},
            "effective_refs": round(float(eff_k_rows[m].mean()), 2),
        }

    attention_summary = {
        "model_rmsle_final_step_raw": round(float(base_att_rmsle), 6),
        "n_rows": int(n_rows),
        "n_reference_lags": int(n_lags),
        "week_lags_weeks_ago": [int(x + 1) for x in week_lags],
        "mean_effective_reference_days": round(float(eff_k_rows.mean()), 2),
        "mean_entropy_nats": round(float(entropy_rows.mean()), 4),
        "per_lag_mean_weight": [round(float(x), 6) for x in mean_w_overall],
        "per_lag_per_head_weight": [[round(float(mean_w_heads[k, hh]), 6) for hh in range(4)] for k in range(n_lags)],
        "temporal_buckets_overall": bucket_mass_overall,
        "temporal_buckets_by_family": attn_by_family,
        "temporal_buckets_holiday_vs_normal": attn_holiday_vs_normal,
    }

    # --- XAI-2: BlendNet Gating Attribution & Leave-One-Branch-Out Ablation ---
    gating_w_aligned = grid_tensor_to_stage_order(ns, 16, val_blend_bundle["gating_weights"], fc_val)  # (N, 4)
    gating_adj_aligned = grid_tensor_to_stage_order(ns, 16, val_blend_bundle["gating_adjustment"], fc_val)  # (N,)
    branches_aligned = grid_tensor_to_stage_order(ns, 16, val_blend_bundle["branches_log1p"], fc_val)  # (N, 4)

    gating_overall = {
        BRANCH_NAMES[i]: {
            "mean_weight": round(float(gating_w_aligned[:, i].mean()), 5),
            "std_weight": round(float(gating_w_aligned[:, i].std()), 5),
            "min_weight": round(float(gating_w_aligned[:, i].min()), 5),
            "max_weight": round(float(gating_w_aligned[:, i].max()), 5),
        }
        for i in range(4)
    }
    gating_adj_stats = {
        "mean": round(float(gating_adj_aligned.mean()), 5),
        "std": round(float(gating_adj_aligned.std()), 5),
        "mean_abs": round(float(np.abs(gating_adj_aligned).mean()), 5),
        "min": round(float(gating_adj_aligned.min()), 5),
        "max": round(float(gating_adj_aligned.max()), 5),
    }

    # Gating weights by horizon (1..16)
    gating_by_horizon = []
    for h_val in range(1, 17):
        m = ref["horizon"].to_numpy() == h_val
        gating_by_horizon.append({
            "horizon": int(h_val),
            **{BRANCH_NAMES[i]: round(float(gating_w_aligned[m, i].mean()), 5) for i in range(4)},
            "mean_adj": round(float(gating_adj_aligned[m].mean()), 5),
        })

    # Gating weights by promo bucket
    promo_vals = ref["onpromotion"].to_numpy()
    promo_buckets = [
        ("promo_0", promo_vals == 0),
        ("promo_1_5", (promo_vals >= 1) & (promo_vals <= 5)),
        ("promo_6_20", (promo_vals >= 6) & (promo_vals <= 20)),
        ("promo_gt_20", promo_vals > 20),
    ]
    gating_by_promo = []
    for plbl, m in promo_buckets:
        gating_by_promo.append({
            "promo_bucket": plbl,
            "n_rows": int(m.sum()),
            **{BRANCH_NAMES[i]: round(float(gating_w_aligned[m, i].mean()), 5) for i in range(4)},
            "mean_adj": round(float(gating_adj_aligned[m].mean()), 5),
        })

    # Gating weights by all 33 families
    gating_by_family = []
    for fname in sorted(ref["family"].unique()):
        m = fam_series == fname
        gating_by_family.append({
            "family": fname,
            **{BRANCH_NAMES[i]: round(float(gating_w_aligned[m, i].mean()), 5) for i in range(4)},
            "mean_adj": round(float(gating_adj_aligned[m].mean()), 5),
        })

    # Leave-one-branch-out ablation on validation (renormalizing remaining BlendNet weights + same postproc)
    base_v13_rmsle = rmsle(y_val, dl_v13_val)
    raw_blend_log_full = (gating_w_aligned * branches_aligned).sum(axis=1) + gating_adj_aligned
    raw_blend_rmsle = rmsle(y_val, np.maximum(np.expm1(raw_blend_log_full), 0.0))
    branch_ablation = []
    for drop_i in range(4):
        keep = [j for j in range(4) if j != drop_i]
        w_sub = gating_w_aligned[:, keep]
        w_sub = w_sub / np.maximum(w_sub.sum(axis=1, keepdims=True), 1e-8)
        pred_log_drop = (w_sub * branches_aligned[:, keep]).sum(axis=1) + gating_adj_aligned
        pred_sales_drop = np.maximum(np.expm1(pred_log_drop), 0.0)
        r_drop = rmsle(y_val, pred_sales_drop)
        # Also test post-processed grid version
        grid_w = val_blend_bundle["gating_weights"][:, :, keep]
        grid_w = grid_w / np.maximum(grid_w.sum(axis=-1, keepdims=True), 1e-8)
        grid_log_drop = (grid_w * val_blend_bundle["branches_log1p"][:, :, keep]).sum(axis=-1) + val_blend_bundle["gating_adjustment"]
        post_drop = _apply_tv3_postprocessing_stages(ns, cutoff, grid_log_drop)["final"]
        post_drop_df = grid_log1p_to_id_frame(ns, 16, post_drop, fc_val, name=f"drop_{drop_i}")
        r_post_drop = rmsle(y_val, post_drop_df["sales_pred"].to_numpy())
        branch_ablation.append({
            "dropped_branch": BRANCH_NAMES[drop_i],
            "branch_key": BRANCH_KEYS[drop_i],
            "raw_blend_rmsle_without": round(float(r_drop), 6),
            "delta_raw_rmsle": round(float(r_drop - raw_blend_rmsle), 6),
            "post_v13_rmsle_without": round(float(r_post_drop), 6),
            "delta_post_v13_rmsle": round(float(r_post_drop - base_v13_rmsle), 6),
            "mean_abs_log_shift": round(float(np.mean(np.abs(pred_log_drop - raw_blend_log_full))), 5),
        })

    gating_summary = {
        "raw_blendnet_rmsle": round(float(raw_blend_rmsle), 6),
        "post_v13_rmsle": round(float(base_v13_rmsle), 6),
        "weights_overall": gating_overall,
        "adjustment_stats": gating_adj_stats,
        "by_horizon": gating_by_horizon,
        "by_promo_bucket": gating_by_promo,
        "by_family": gating_by_family,
        "leave_one_branch_out": sorted(branch_ablation, key=lambda r: r["delta_post_v13_rmsle"], reverse=True),
    }

    # --- XAI-3: 6-Pillar Feature-Group Permutation & Reference-Window Occlusion on HistoricalAttention ---
    # Exact dynamic column slices for `features_t` (matching Cell 32 analogue_inputs):
    # [0..4]: recent (5), [5..7]: typical (3), [8]: local_level (1),
    # [9]: hist_rate (1), [10]: hist_pos (1),
    # [11..16]: promo_now, national_plan, neural_plan_ref, relative_plan, p.mean, p.max (6),
    # [17..21]: txn_week, txn_28, recent_open, annual_target, annual_origin (5),
    # [22..end]: cal (calendar14 + holiday_flags + lead_holiday + lag_holiday + pay_clock + h/15)
    n_hist = int(ns["history_level"].shape[-1])  # 5
    n_dow = int(ns["dow_level"].shape[-1])       # 3
    idx_sales_end = n_hist + n_dow + 1           # 9 -> 0..8
    idx_zero_cols = [idx_sales_end, idx_sales_end + 1]  # 9, 10
    idx_promo_cols = list(range(idx_sales_end + 2, idx_sales_end + 8))  # 11..16
    idx_txnyoy_cols = list(range(idx_sales_end + 8, idx_sales_end + 13))  # 17..21
    idx_cal_cols = list(range(idx_sales_end + 13, features_t.shape[1]))  # 22..end

    pillar_specs = {
        "sales_history_baseline": {
            "tok_cols": [5, 7],
            "feat_cols": list(range(0, idx_sales_end)),
            "permute_observed": True,
            "permute_base": True,
            "permute_ids": False,
        },
        "promotions": {
            "tok_cols": [1, 2],
            "feat_cols": idx_promo_cols,
            "permute_observed": False,
            "permute_base": False,
            "permute_ids": False,
        },
        "calendar_holiday_payday": {
            "tok_cols": [3, 4],
            "feat_cols": idx_cal_cols,
            "permute_observed": False,
            "permute_base": False,
            "permute_ids": False,
        },
        "store_family_embeddings": {
            "tok_cols": [],
            "feat_cols": [],
            "permute_observed": False,
            "permute_base": False,
            "permute_ids": True,
        },
        "transactions_yoy": {
            "tok_cols": [],
            "feat_cols": idx_txnyoy_cols,
            "permute_observed": False,
            "permute_base": False,
            "permute_ids": False,
        },
        "zero_sparsity_state": {
            "tok_cols": [6],
            "feat_cols": idx_zero_cols,
            "permute_observed": False,
            "permute_base": False,
            "permute_ids": False,
        },
    }

    perm_results = []
    seeds = (42, 101, 2024)
    for pname, pspec in pillar_specs.items():
        deltas = []
        shifts = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            perm = torch.from_numpy(rng.permutation(n_rows)).to(device)
            tok_m = tokens_t.clone()
            obs_m = observed_t.clone()
            feat_m = features_t.clone()
            base_m = base_t.clone()
            st_m = st_t.clone()
            fam_m = fam_t.clone()

            if pspec["tok_cols"]:
                tok_m[:, :, pspec["tok_cols"]] = tokens_t[perm][:, :, pspec["tok_cols"]]
            if pspec["feat_cols"]:
                feat_m[:, pspec["feat_cols"]] = features_t[perm][:, pspec["feat_cols"]]
            if pspec["permute_observed"]:
                obs_m = observed_t[perm]
            if pspec["permute_base"]:
                base_m = base_t[perm]
            if pspec["permute_ids"]:
                st_m = st_t[perm]
                fam_m = fam_t[perm]

            pred_mod_log, _ = _eval_attention(tok_m, obs_m, valid_t, feat_m, base_m, st_m, fam_m, False)
            pred_mod_sales = np.maximum(np.expm1(pred_mod_log), 0.0)
            deltas.append(rmsle(y_val, pred_mod_sales) - base_att_rmsle)
            shifts.append(float(np.mean(np.abs(pred_mod_log - base_att_log))))

        perm_results.append({
            "pillar": pname,
            "label_vi": DL_PILLAR_LABELS_VI[pname],
            "delta_rmsle_mean": float(np.mean(deltas)),
            "delta_rmsle_std": float(np.std(deltas)),
            "mean_abs_log_shift": float(np.mean(shifts)),
        })

    total_shift = sum(max(r["mean_abs_log_shift"], 0.0) for r in perm_results) or 1.0
    total_delta = sum(max(r["delta_rmsle_mean"], 0.0) for r in perm_results) or 1.0
    for r in perm_results:
        r["shift_share_pct"] = round(100.0 * max(r["mean_abs_log_shift"], 0.0) / total_shift, 2)
        r["delta_rmsle_share_pct"] = round(100.0 * max(r["delta_rmsle_mean"], 0.0) / total_delta, 2)
        r["delta_rmsle_mean"] = round(r["delta_rmsle_mean"], 6)
        r["delta_rmsle_std"] = round(r["delta_rmsle_std"], 6)
        r["mean_abs_log_shift"] = round(r["mean_abs_log_shift"], 5)
    perm_results.sort(key=lambda r: r["mean_abs_log_shift"], reverse=True)

    # Reference-Window Occlusion (both Attention Masking valid=0 and Permutation Occlusion)
    window_occlusion = []
    rng_occ = np.random.default_rng(77)
    perm_occ = torch.from_numpy(rng_occ.permutation(n_rows)).to(device)
    for bname, b_idx in lag_buckets.items():
        # Mask occlusion: set valid[:, b_idx] = 0 so attention cannot attend to these lags
        val_mask_mod = valid_t.clone()
        val_mask_mod[:, b_idx] = 0.0
        pred_mask_log, _ = _eval_attention(tokens_t, observed_t, val_mask_mod, features_t, base_t, st_t, fam_t, False)
        r_mask = rmsle(y_val, np.maximum(np.expm1(pred_mask_log), 0.0))

        # Permutation occlusion: shuffle reference tokens & observed sales in this window
        tok_occ = tokens_t.clone()
        obs_occ = observed_t.clone()
        tok_occ[:, b_idx, :] = tokens_t[perm_occ][:, b_idx, :]
        obs_occ[:, b_idx] = observed_t[perm_occ][:, b_idx]
        pred_perm_log, _ = _eval_attention(tok_occ, obs_occ, valid_t, features_t, base_t, st_t, fam_t, False)
        r_perm = rmsle(y_val, np.maximum(np.expm1(pred_perm_log), 0.0))

        window_occlusion.append({
            "window": bname,
            "n_refs": len(b_idx),
            "attention_mass": bucket_mass_overall[bname]["mean_mass"],
            "mask_occluded_rmsle": round(float(r_mask), 6),
            "mask_delta_rmsle": round(float(r_mask - base_att_rmsle), 6),
            "mask_mean_abs_log_shift": round(float(np.mean(np.abs(pred_mask_log - base_att_log))), 5),
            "perm_occluded_rmsle": round(float(r_perm), 6),
            "perm_delta_rmsle": round(float(r_perm - base_att_rmsle), 6),
            "perm_mean_abs_log_shift": round(float(np.mean(np.abs(pred_perm_log - base_att_log))), 5),
        })

    # Input-Gradient Saliency on HistoricalAttention's 8 token channels (sampled 4,096 rows)
    rng_g = np.random.default_rng(2024)
    g_idx = torch.from_numpy(rng_g.choice(n_rows, size=min(4096, n_rows), replace=False)).to(device)
    tok_g = tokens_t[g_idx].detach().clone().requires_grad_(True)
    obs_g = observed_t[g_idx].detach().clone().requires_grad_(True)
    feat_g = features_t[g_idx].detach().clone().requires_grad_(True)
    base_g = base_t[g_idx].detach().clone().requires_grad_(True)
    attention_model.eval()
    pred_g, _ = attention_model(tok_g, obs_g, valid_t[g_idx], feat_g, base_g, st_t[g_idx], fam_t[g_idx])
    pred_g.sum().backward()
    tok_grad_abs = tok_g.grad.abs().mean(dim=(0, 1)).detach().cpu().numpy()
    token_channel_names = [
        "log_lag_distance",
        "promo_diff",
        "national_promo_diff",
        "holiday_diff",
        "day_of_month_diff",
        "observed_sales_dev",
        "ref_is_zero",
        "level_drift",
    ]
    token_saliency = [
        {"channel": token_channel_names[c], "mean_abs_grad": round(float(tok_grad_abs[c]), 6)}
        for c in range(len(token_channel_names))
    ]
    token_saliency.sort(key=lambda r: r["mean_abs_grad"], reverse=True)

    # --- XAI-4: Local Case-Study Explanations (Exact same 4 rows as TreeSHAP Fig 09) ---
    local_cases_out = []
    obs_np = observed_t.detach().cpu().numpy()
    tok_np = tokens_t.detach().cpu().numpy()
    for ctitle, r_idx in local_case_specs:
        r_idx = int(r_idx)
        row_meta = ref.iloc[r_idx]
        w_row = w_mean_row[r_idx]  # (26,)
        top_k = np.argsort(w_row)[::-1][:5]
        h_val = int(h_arr[r_idx])
        ref_day_idx = cutoff - 7 + (h_val % 7)
        top_refs = []
        for k in top_k:
            rd_i = int(ref_day_idx - 7 * week_lags[k])
            top_refs.append({
                "lag_weeks": int(week_lags[k] + 1),
                "ref_date": str(dates[rd_i].date()),
                "attention_weight": round(float(w_row[k]), 4),
                "ref_sales": round(float(np.expm1(obs_np[r_idx, k])), 2),
                "promo_diff_log1p": round(float(tok_np[r_idx, k, 1]), 3),
                "holiday_diff": round(float(tok_np[r_idx, k, 3]), 2),
            })
        local_cases_out.append({
            "case_title": ctitle,
            "row_idx": r_idx,
            "id": int(row_meta["id"]),
            "date": str(row_meta["date"])[:10],
            "store_nbr": int(row_meta["store_nbr"]),
            "family": str(row_meta["family"]),
            "onpromotion": int(row_meta["onpromotion"]),
            "is_holiday": bool(row_meta["is_holiday"]),
            "true_sales": round(float(y_val[r_idx]), 2),
            "pred_gbdt_v6": round(float(gbdt_ens_val[r_idx]), 2),
            "pred_dl_v13": round(float(dl_v13_val[r_idx]), 2),
            "pred_dl_attention": round(float(dl_att_val[r_idx]), 2),
            "pred_dl_v14": round(float(dl_v14_val[r_idx]), 2),
            "pred_gbdt_dl_blend": round(float(blend_oos_val[r_idx]), 2),
            "blendnet_branch_preds": {
                BRANCH_NAMES[i]: round(float(np.maximum(np.expm1(branches_aligned[r_idx, i]), 0.0)), 2)
                for i in range(4)
            },
            "blendnet_gating_weights": {
                BRANCH_NAMES[i]: round(float(gating_w_aligned[r_idx, i]), 4)
                for i in range(4)
            },
            "blendnet_log_adjustment": round(float(gating_adj_aligned[r_idx]), 4),
            "attention_effective_refs": round(float(eff_k_rows[r_idx]), 2),
            "attention_top5_refs": top_refs,
            "attention_lag_weights_26": [round(float(x), 5) for x in w_row],
        })

    return {
        "attention_xai": attention_summary,
        "gating_xai": gating_summary,
        "permutation_6pillars": perm_results,
        "reference_window_occlusion": window_occlusion,
        "token_gradient_saliency": token_saliency,
        "local_cases": local_cases_out,
    }


# ---------------------------------------------------------------------------
# 4. Publication-Quality Deep Learning Evaluation & XAI Figures (Figs 10-12)
# ---------------------------------------------------------------------------

def save_tv4_dl_figures(
    *,
    figures_dir: Path,
    dl_eval: dict[str, Any],
    dl_xai: dict[str, Any],
    shap_lgb_pillars: list[dict[str, Any]],
) -> list[str]:
    """Generate Figs 10, 11, and 12 covering GBDT vs DL comparison, Blending, and DL XAI."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    saved: list[str] = []

    # --- Fig 10: GBDT vs Deep Learning Comparison, Error Correlation & OOS Blend Curve ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    # Panel A: Validation RMSLE progression across Baselines, DL Branches, DL v13/v14, GBDT v6 & Blend
    comp_rows = dl_eval["comparison_bar_models"]
    comp_sorted = sorted(comp_rows, key=lambda r: r["validation_rmsle"], reverse=True)
    c_names = [r["label"] for r in comp_sorted]
    c_vals = [r["validation_rmsle"] for r in comp_sorted]
    c_cols = []
    for r in comp_sorted:
        cat = r["category"]
        if cat == "baseline":
            c_cols.append("#8c96a5")
        elif cat == "dl_branch":
            c_cols.append("#9467bd")
        elif cat == "dl_ensemble":
            c_cols.append("#e377c2")
        elif cat == "gbdt":
            c_cols.append("#1f77b4")
        else:
            c_cols.append("#2ca02c")
    bars = axes[0, 0].barh(c_names, c_vals, color=c_cols)
    axes[0, 0].set_xlim(0.35, max(c_vals) * 1.07)
    axes[0, 0].set_xlabel("Validation RMSLE (lower is better)")
    axes[0, 0].set_title("Validation RMSLE: Baselines vs TV3 Deep Learning vs GBDT v6 vs Blend")
    axes[0, 0].tick_params(axis="y", labelsize=8.5)
    for b, v in zip(bars, c_vals):
        axes[0, 0].text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.5f}", va="center", fontsize=8)

    # Panel B: Log-error correlation matrix (GBDT pillars vs DL models)
    corr_dict = dl_eval["gbdt_vs_dl_error_correlation"]
    c_keys = list(corr_dict.keys())
    c_mat = np.array([[corr_dict[k1][k2] for k2 in c_keys] for k1 in c_keys], dtype=np.float64)
    im = axes[0, 1].imshow(c_mat, cmap="YlOrRd", vmin=0.70, vmax=1.0)
    axes[0, 1].set_xticks(range(len(c_keys)))
    axes[0, 1].set_yticks(range(len(c_keys)))
    axes[0, 1].set_xticklabels(c_keys, rotation=35, ha="right", fontsize=8)
    axes[0, 1].set_yticklabels(c_keys, fontsize=8)
    axes[0, 1].set_title("Log-Error Correlation: GBDT v6 vs TV3 Deep Learning (Validation)")
    for i in range(len(c_keys)):
        for j in range(len(c_keys)):
            axes[0, 1].text(j, i, f"{c_mat[i, j]:.3f}", ha="center", va="center", fontsize=7.5,
                            color="white" if c_mat[i, j] > 0.90 else "black")
    fig.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # Panel C: GBDT v6 + DL v13 Log1p Blend Curve (Tuning vs Validation OOS)
    blend_info = dl_eval["gbdt_dl_blend"]["ensemble_v6_plus_v13"]
    ws = [p["w_dl"] for p in blend_info["curve"]]
    val_curve = [p["validation_rmsle"] for p in blend_info["curve"]]
    tun_curve = [p["tuning_rmsle"] for p in blend_info["curve"]]
    w_star_tun = blend_info["tuning_optimal_w_dl"]
    val_at_star = blend_info["oos_validation_rmsle"]

    ax_l = axes[1, 0]
    ax_r = ax_l.twinx()
    l1 = ax_l.plot(ws, val_curve, color="#2ca02c", marker="o", markersize=3, linewidth=2, label="Validation RMSLE (left)")
    l2 = ax_r.plot(ws, tun_curve, color="#ff7f0e", linestyle="--", marker="s", markersize=2.5, label="Tuning RMSLE (right)")
    ax_l.axvline(w_star_tun, color="#d62728", linestyle=":", linewidth=1.5)
    ax_l.scatter([w_star_tun], [val_at_star], color="#d62728", s=60, zorder=5)
    ax_l.annotate(
        f"OOS w*={w_star_tun:.2f}\nVal={val_at_star:.6f}",
        xy=(w_star_tun, val_at_star),
        xytext=(max(w_star_tun - 0.34, 0.08), val_at_star + (max(val_curve) - min(val_curve)) * 0.22),
        arrowprops={"arrowstyle": "->", "color": "#d62728"},
        fontsize=8.5, color="#d62728",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d62728", "alpha": 0.9},
    )
    ax_l.set_xlabel("Deep Learning Weight w_DL in log1p Blend")
    ax_l.set_ylabel("Validation RMSLE", color="#2ca02c")
    ax_r.set_ylabel("Tuning RMSLE", color="#ff7f0e")
    ax_l.set_title("GBDT (Ensemble v6) + Deep Learning (v13) Out-of-Sample Blend Curve")
    lines_comb = l1 + l2
    ax_l.legend(lines_comb, [ln.get_label() for ln in lines_comb], fontsize=8, loc="upper left")

    # Panel D: Validation RMSLE by Horizon (1..16): GBDT v6 vs DL v13 vs DL v14 vs OOS Blend
    hor_rows = dl_eval["gbdt_vs_dl_by_horizon"]
    hs = [r["horizon"] for r in hor_rows]
    axes[1, 1].plot(hs, [r["ensemble_v6"] for r in hor_rows], marker="o", color="#1f77b4", label="Ensemble v6 (GBDT)")
    axes[1, 1].plot(hs, [r["dl_v13_neural_blend"] for r in hor_rows], marker="s", color="#9467bd", label="TV3 DL v13 (BlendNet)")
    axes[1, 1].plot(hs, [r["dl_v14_deep_ensemble"] for r in hor_rows], marker="^", linestyle="--", color="#e377c2", label="TV3 DL v14 (v13+Attn)")
    axes[1, 1].plot(hs, [r["gbdt_dl_oos_blend"] for r in hor_rows], marker="D", color="#2ca02c", linewidth=2, label=f"GBDT+DL OOS Blend (w={w_star_tun:.2f})")
    axes[1, 1].set_xticks(range(1, 17))
    axes[1, 1].set_xlabel("Forecast Horizon (days ahead from 2017-07-30)")
    axes[1, 1].set_ylabel("Validation RMSLE")
    axes[1, 1].set_title("Validation RMSLE by Forecast Horizon: GBDT vs Deep Learning vs Blend")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    p10 = figures_dir / "10_gbdt_vs_dl_comparison_and_blend.png"
    fig.savefig(p10, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p10))

    # --- Fig 11: Native Deep Learning XAI — 4-Head Historical Attention & BlendNet Gating ---
    att_xai = dl_xai["attention_xai"]
    gate_xai = dl_xai["gating_xai"]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # Panel A: 4-Head Attention Weight Profile over 26 Same-Weekday Reference Weeks
    lags = att_xai["week_lags_weeks_ago"]
    x_pos = np.arange(len(lags))
    per_head = np.array(att_xai["per_lag_per_head_weight"])  # (26, 4)
    head_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for hh in range(4):
        axes[0, 0].plot(x_pos, per_head[:, hh], marker="o", markersize=3.5, color=head_colors[hh], alpha=0.85, label=f"Head {hh+1}")
    axes[0, 0].axvline(19.5, color="black", linestyle="--", linewidth=1)
    axes[0, 0].text(20.0, per_head.max() * 0.88, "Prior-Year\nYoY (50-55w)", fontsize=8, color="#333333")
    axes[0, 0].set_xticks(x_pos[::2])
    axes[0, 0].set_xticklabels([f"-{lags[i]}w" for i in range(0, len(lags), 2)], rotation=35, fontsize=8)
    axes[0, 0].set_ylabel("Mean Softmax Attention Weight")
    axes[0, 0].set_xlabel("Historical Same-Weekday Reference Lag (weeks before target)")
    axes[0, 0].set_title(f"HistoricalAttention 4-Head Profile (Eff. Refs = {att_xai['mean_effective_reference_days']:.1f} / 26)")
    axes[0, 0].legend(fontsize=8)

    # Panel B: Attention Mass across 4 Temporal Buckets by Key Product Families
    fam_att = att_xai["temporal_buckets_by_family"]
    f_names = list(fam_att.keys())
    b_keys = ["recent_1_4w", "mid_5_12w", "far_13_20w", "yoy_50_55w"]
    b_lbls = ["Recent 1-4w", "Mid 5-12w", "Far 13-20w", "YoY 50-55w"]
    b_cols = ["#1f77b4", "#17becf", "#bcbd22", "#d62728"]
    bottom = np.zeros(len(f_names))
    y_f = np.arange(len(f_names))
    for bk, bl, bc in zip(b_keys, b_lbls, b_cols):
        vals = np.array([fam_att[f][bk] * 100.0 for f in f_names])
        axes[0, 1].barh(y_f, vals, left=bottom, color=bc, label=bl)
        bottom += vals
    axes[0, 1].set_yticks(y_f)
    axes[0, 1].set_yticklabels(f_names, fontsize=8)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Attention Weight Mass (%)")
    axes[0, 1].set_title("HistoricalAttention Temporal Allocation by Product Family")
    axes[0, 1].legend(fontsize=8, loc="lower right")

    # Panel C: BlendNet 4-Branch Gating Weights across Forecast Horizon 1..16
    gh = gate_xai["by_horizon"]
    hs_g = [r["horizon"] for r in gh]
    br_cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for bname, bc in zip(BRANCH_NAMES, br_cols):
        axes[1, 0].plot(hs_g, [r[bname] * 100.0 for r in gh], marker="o", markersize=4, color=bc, label=bname)
    axes[1, 0].set_xticks(range(1, 17))
    axes[1, 0].set_xlabel("Forecast Horizon (days ahead)")
    axes[1, 0].set_ylabel("Mean Softmax Gating Weight (%)")
    axes[1, 0].set_title("BlendNet Dynamic Gating Weights Across Forecast Horizon")
    axes[1, 0].legend(fontsize=8)

    # Panel D: BlendNet Gating Weights across 10 Representative Families
    fam_gate_map = {r["family"]: r for r in gate_xai["by_family"]}
    rep_fams = [f for f in [
        "GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY",
        "SCHOOL AND OFFICE SUPPLIES", "CELEBRATION", "LIQUOR,WINE,BEER", "MAGAZINES", "BABY CARE",
    ] if f in fam_gate_map]
    bottom_g = np.zeros(len(rep_fams))
    y_fg = np.arange(len(rep_fams))
    for bname, bc in zip(BRANCH_NAMES, br_cols):
        vals = np.array([fam_gate_map[f][bname] * 100.0 for f in rep_fams])
        axes[1, 1].barh(y_fg, vals, left=bottom_g, color=bc, label=bname)
        bottom_g += vals
    axes[1, 1].set_yticks(y_fg)
    axes[1, 1].set_yticklabels(rep_fams, fontsize=8)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Softmax Gating Weight (%)")
    axes[1, 1].set_title("BlendNet Neural Branch Specialization by Product Family")
    axes[1, 1].legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    p11 = figures_dir / "11_dl_xai_attention_and_gating.png"
    fig.savefig(p11, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p11))

    # --- Fig 12: DL Perturbation XAI — 6-Pillar Comparison (DL vs TreeSHAP), Occlusion, Ablation & Local Cases ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # Panel A: 6-Pillar Feature-Group Permutation (HistoricalAttention) vs TreeSHAP (LightGBM)
    perm_rows = dl_xai["permutation_6pillars"]
    p_lbls = [r["label_vi"] for r in perm_rows]
    y_p = np.arange(len(perm_rows))
    axes[0, 0].barh(y_p, [r["mean_abs_log_shift"] for r in perm_rows], color="#9467bd")
    axes[0, 0].set_yticks(y_p)
    axes[0, 0].set_yticklabels(p_lbls, fontsize=8.5)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("Mean |Δlog1p_pred| under Group Permutation")
    axes[0, 0].set_title("HistoricalAttention 6-Pillar Permutation Sensitivity (Validation)")
    for idx, r in enumerate(perm_rows):
        axes[0, 0].text(
            r["mean_abs_log_shift"] + 0.004, idx,
            f"ΔRMSLE={r['delta_rmsle_mean']:+.4f} ({r['shift_share_pct']:.1f}%)",
            va="center", fontsize=8,
        )
    axes[0, 0].set_xlim(0, max(r["mean_abs_log_shift"] for r in perm_rows) * 1.48)

    # Panel B: Reference-Window Occlusion (Dual Y-axis: Mask valid=0 left, Permutation right)
    occ_rows = dl_xai["reference_window_occlusion"]
    x_w = np.arange(len(occ_rows))
    ax_occ_l = axes[0, 1]
    ax_occ_r = ax_occ_l.twinx()
    b_mask = ax_occ_l.bar(x_w - 0.18, [r["mask_delta_rmsle"] for r in occ_rows], width=0.35, color="#1f77b4", label="Attention Mask valid=0 (left)")
    b_perm = ax_occ_r.bar(x_w + 0.18, [r["perm_delta_rmsle"] for r in occ_rows], width=0.35, color="#d62728", alpha=0.85, label="Permutation Occlusion (right)")
    ax_occ_l.set_xticks(x_w)
    ax_occ_l.set_xticklabels([f"{r['window']}\n(mass={r['attention_mass']*100:.1f}%)" for r in occ_rows], fontsize=8.5)
    ax_occ_l.set_ylabel("Mask Occlusion ΔRMSLE (valid=0)", color="#1f77b4")
    ax_occ_r.set_ylabel("Permutation Occlusion ΔRMSLE", color="#d62728")
    ax_occ_l.set_ylim(0, max(r["mask_delta_rmsle"] for r in occ_rows) * 1.28)
    ax_occ_r.set_ylim(0, max(r["perm_delta_rmsle"] for r in occ_rows) * 1.22)
    for bar, r in zip(b_mask, occ_rows):
        ax_occ_l.text(bar.get_x() + bar.get_width() / 2, r["mask_delta_rmsle"] + 0.00008, f"+{r['mask_delta_rmsle']:.4f}", ha="center", va="bottom", fontsize=7.5, color="#1f77b4")
    for bar, r in zip(b_perm, occ_rows):
        ax_occ_r.text(bar.get_x() + bar.get_width() / 2, r["perm_delta_rmsle"] + 0.012, f"+{r['perm_delta_rmsle']:.3f}", ha="center", va="bottom", fontsize=7.5, color="#d62728")
    ax_occ_l.set_title("HistoricalAttention Reference-Window Occlusion Sensitivity")
    ax_occ_r.grid(False)
    ax_occ_l.legend([b_mask, b_perm], ["Attention Mask valid=0 (left)", "Permutation Occlusion (right)"], fontsize=8, loc="upper right")

    # Panel C: Leave-One-Branch-Out Ablation on TV3 v13 (BlendNet)
    abl_rows = gate_xai["leave_one_branch_out"]
    y_a = np.arange(len(abl_rows))
    axes[1, 0].barh(y_a - 0.18, [r["delta_raw_rmsle"] for r in abl_rows], height=0.35, color="#ff7f0e", label="Raw BlendNet ΔRMSLE")
    axes[1, 0].barh(y_a + 0.18, [r["delta_post_v13_rmsle"] for r in abl_rows], height=0.35, color="#2ca02c", label="Post-Processed v13 ΔRMSLE")
    axes[1, 0].axvline(0.0, color="black", linewidth=0.8)
    axes[1, 0].set_yticks(y_a)
    axes[1, 0].set_yticklabels([r["dropped_branch"] for r in abl_rows], fontsize=8.5)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("ΔRMSLE When Branch Removed (positive = branch helps)")
    axes[1, 0].set_title("Leave-One-Branch-Out Ablation on TV3 v13 Neural Ensemble")
    axes[1, 0].legend(fontsize=8)

    # Panel D: Local Case-Study Attention Profiles (Exact 4 Cases from TreeSHAP Fig 09)
    lcases = dl_xai["local_cases"]
    case_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for lc, cc in zip(lcases, case_colors):
        short_lbl = f"{lc['case_title']} (S{lc['store_nbr']} | True={lc['true_sales']:.0f}, DL={lc['pred_dl_v13']:.0f})"
        axes[1, 1].plot(x_pos, lc["attention_lag_weights_26"], marker="o", markersize=3, color=cc, alpha=0.85, label=short_lbl)
    axes[1, 1].axvline(19.5, color="black", linestyle="--", linewidth=1)
    axes[1, 1].set_xticks(x_pos[::2])
    axes[1, 1].set_xticklabels([f"-{lags[i]}w" for i in range(0, len(lags), 2)], rotation=35, fontsize=8)
    axes[1, 1].set_xlabel("Reference Lag (weeks before target)")
    axes[1, 1].set_ylabel("Mean Attention Weight (4 Heads)")
    axes[1, 1].set_title("Local Attention Attribution on 4 Diagnostic Validation Cases")
    axes[1, 1].legend(fontsize=7.2, loc="upper right")

    fig.tight_layout()
    p12 = figures_dir / "12_dl_xai_permutation_occlusion_and_cases.png"
    fig.savefig(p12, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p12))

    return saved
