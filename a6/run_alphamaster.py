"""A6-5 AlphaMaster GPU Training & Failure Analysis (Native vs Patched vs Baselines).

Runs on real Binance USD-M Perpetual Futures H1 data (BTCUSDT, ETHUSDT, SOLUSDT):
  - Train split:        2023-01-01 .. 2023-12-31 (8,760 H1 bars)
  - Dev split:          2024-01-01 .. 2025-12-31 (17,544 H1 bars)
  - Observed 2026 split:2026-01-01 .. 2026-11-30 (8,016 H1 bars — explicitly marked observed, NOT unseen OOS)

Arms:
  1. native_rl:  Unmodified AlphaMaster engine (gap collapses to 0, detached entropy floor, N=3 CS norm)
                 at budgets 50 -> 100 -> 500 steps
  2. fixed_ts_rl: Patched engine (real gap=20, differentiable entropy floor, causal TS norm matched across N=3 & N=1)
                 at budgets 50 -> 100 -> 500 -> 1000 steps
  3. fixed_cs_rl: Patched engine (real gap=20, differentiable entropy floor, CS norm evaluated honestly on N=3 panel)
                 at budgets 50 -> 100 -> 500 steps
  4. random_search: Pure uniform constrained random formula search (matched evaluation budget, TS norm)
  5. simple_baselines: Hand-crafted minimal mathematical baselines (24h Mom, 72h Mom, 24h Rev, Perp Funding Contrarian)

Logs full learning curves (step, train/val score, valid/invalid/const rates, uniqueness, duplicate rate, entropy,
best_score) and evaluates checkpoints on Train, Dev (2024-25), and Observed 2026 under both native & honest perp accounting.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

A6_DIR = Path(__file__).resolve().parent
REPO_ROOT = A6_DIR.parent
WS_ROOT = REPO_ROOT.parent
ALPHA_ROOT = WS_ROOT / "AlphaMaster"
CACHE_DIR = WS_ROOT / "cache" / "perp"
RESULTS_DIR = A6_DIR / "results"

for p in [str(ALPHA_ROOT), str(A6_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from patches.alphamaster_v2 import (
    build_walk_forward_folds_fixed,
    honest_perp_backtest,
    normalize_output_ts_always,
)

ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def load_perp_h1_panel() -> dict:
    h1_dfs = []
    fund_aligned = []
    for sym in ASSETS:
        df = pd.read_parquet(CACHE_DIR / f"{sym}_H1.parquet").sort_values("time").reset_index(drop=True)
        fdf = pd.read_parquet(CACHE_DIR / f"{sym}_funding.parquet").sort_values("time").reset_index(drop=True)
        # Map each funding settlement time to exact H1 bar timestamp
        fmap = dict(zip(fdf["time"].astype(np.int64).values, fdf["last_funding_rate"].astype(np.float64).values))
        f_arr = np.array([fmap.get(int(t), 0.0) for t in df["time"].values], dtype=np.float64)
        h1_dfs.append(df)
        fund_aligned.append(f_arr)

    # Verify exact alignment across all 3 assets
    t0 = h1_dfs[0]["time"].values
    for df in h1_dfs[1:]:
        assert np.array_equal(df["time"].values, t0), "H1 timestamps misaligned across assets"

    raw_dict = {
        "time": torch.tensor(np.stack([df["time"].values for df in h1_dfs]), dtype=torch.long),
        "open": torch.tensor(np.stack([df["open"].values for df in h1_dfs]), dtype=torch.float32),
        "high": torch.tensor(np.stack([df["high"].values for df in h1_dfs]), dtype=torch.float32),
        "low": torch.tensor(np.stack([df["low"].values for df in h1_dfs]), dtype=torch.float32),
        "close": torch.tensor(np.stack([df["close"].values for df in h1_dfs]), dtype=torch.float32),
        "volume": torch.tensor(np.stack([df["volume"].values for df in h1_dfs]), dtype=torch.float32),
    }
    funding = np.stack(fund_aligned, axis=0)  # [3, T]
    times = t0  # [T]
    # Split timestamps (UTC)
    t_2024 = 1704067200  # 2024-01-01 00:00 UTC
    t_2026 = 1767225600  # 2026-01-01 00:00 UTC
    i_2024 = int(np.searchsorted(times, t_2024))
    i_2026 = int(np.searchsorted(times, t_2026))
    return {
        "raw": raw_dict,
        "funding": funding,
        "times": times,
        "splits": {
            "train_2023": (0, i_2024),
            "dev_2024_2025": (i_2024, i_2026),
            "observed_2026": (i_2026, len(times)),
        },
    }


def make_dm(raw_slice: dict, device: torch.device):
    from model_core.features import MT5FeatureEngineer
    from data_pipeline.data_manager import MT5DataManager

    raw_dev = {k: (v.to(device) if k != "time" else v) for k, v in raw_slice.items()}
    feat = MT5FeatureEngineer.compute_features(raw_dev)
    tret = MT5DataManager._compute_target_ret(raw_dev["open"])
    return SimpleNamespace(raw_dict=raw_dev, feat_tensor=feat, target_ret=tret)


def eval_formula_on_splits(
    formula_tokens: list[int],
    panel: dict,
    norm_mode: str,
    device: torch.device,
) -> dict:
    """Evaluate a formula honestly on train_2023, dev_2024_2025, observed_2026.

    Also tests N=1 single-asset eval vs N=3 panel eval to expose normalization mismatch!
    """
    from model_core.vm import StackVM
    from model_core.features import MT5FeatureEngineer
    from strategy_manager.signal import compute_target_positions_stateless

    vm = StackVM()
    if norm_mode == "ts_matched":
        vm._normalize_output = lambda x: normalize_output_ts_always(x, window=500)

    # Compute features over full causal timeline (all features in MT5FeatureEngineer & TS norm are causal)
    raw_full = {k: (v.to(device) if k != "time" else v) for k, v in panel["raw"].items()}
    feat_full = MT5FeatureEngineer.compute_features(raw_full)

    # Panel N=3 execution
    with torch.no_grad():
        fac_panel = vm.execute(formula_tokens, feat_full)
    if fac_panel is None:
        return {"error": "invalid_formula"}
    fac_panel_np = fac_panel.detach().cpu().numpy()

    # Also compute single-asset N=1 native VM execution (shows what CLI backtest actually produces!)
    vm_native = StackVM()
    fac_single_list = []
    with torch.no_grad():
        for i in range(len(ASSETS)):
            f1 = vm_native.execute(formula_tokens, feat_full[i : i + 1])
            fac_single_list.append(f1.detach().cpu().numpy()[0] if f1 is not None else np.zeros(feat_full.shape[2]))
    fac_single_np = np.stack(fac_single_list, axis=0)

    def to_positions(fac_arr: np.ndarray) -> np.ndarray:
        t = torch.tensor(fac_arr, dtype=torch.float32)
        return compute_target_positions_stateless(t).numpy()

    pos_panel = to_positions(fac_panel_np)
    pos_single = to_positions(fac_single_np)
    open_np = panel["raw"]["open"].numpy()
    fund_np = panel["funding"]

    out = {"norm_mode": norm_mode, "splits_panel": {}, "splits_n1_cli_sim": {}}
    for sp_name, (s, e) in panel["splits"].items():
        out["splits_panel"][sp_name] = honest_perp_backtest(
            pos_panel[:, s:e], open_np[:, s:e], fund_np[:, s:e], asset_names=ASSETS
        )
        out["splits_n1_cli_sim"][sp_name] = honest_perp_backtest(
            pos_single[:, s:e], open_np[:, s:e], fund_np[:, s:e], asset_names=ASSETS
        )
    return out


def run_rl_arm(
    arm_name: str,
    panel: dict,
    checkpoints: list[int],
    *,
    fix_wf_gap: bool,
    fix_ent_floor: bool,
    norm_mode: str,  # 'native_cs' or 'ts_matched'
    seed_val: int = 4131,
) -> dict:
    """Run AlphaMaster RL training with explicit checkpoints & full step logging."""
    import model_core.engine as eng_mod
    from model_core.engine import AlphaEngine, ModelConfig as C, FORMULA_VOCAB as V

    device = torch.device("cpu")
    torch.set_num_threads(4)
    C.DEVICE = device
    C.PARALLEL_EVAL = False
    C.EARLY_STOP_PATIENCE = 0  # run full scheduled budget to inspect full learning curve

    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)

    # Save & optionally patch walk-forward builder
    orig_wf = eng_mod._build_walk_forward_folds
    if fix_wf_gap:
        eng_mod._build_walk_forward_folds = build_walk_forward_folds_fixed

    s0, e0 = panel["splits"]["train_2023"]
    train_raw = {k: v[:, s0:e0].contiguous() for k, v in panel["raw"].items()}
    dm = make_dm(train_raw, device)

    work_dir = WS_ROOT / "cache" / "alphamaster_runs" / arm_name
    work_dir.mkdir(parents=True, exist_ok=True)
    prev_cwd = Path.cwd()
    os.chdir(work_dir)

    t_start = time.perf_counter()
    step_logs = []
    checkpoint_evals = {}
    seen_formulas: set[tuple[int, ...]] = set()
    total_evals = 0
    total_dups = 0
    total_valid = 0

    try:
        eng = AlphaEngine(dm)
        if norm_mode == "ts_matched":
            eng.vm._normalize_output = lambda x: normalize_output_ts_always(x, window=500)

        # Verify actual folds used
        folds_used = eng_mod._build_walk_forward_folds(e0 - s0, n_folds=5, gap=C.WF_GAP)
        actual_gap = folds_used[0]["gap"] if folds_used else -1

        # Custom step loop reusing AlphaEngine's exact components, fixing entropy floor if requested
        max_steps = max(checkpoints)
        print(f"\n=== AlphaMaster Arm: {arm_name} | device={device} | gap={actual_gap} | norm={norm_mode} | max_steps={max_steps} ===", flush=True)

        # Monkeypatch torch.tensor ONLY inside train? No, cleaner: write a thin clean step loop using eng's own methods!
        # Let's check: AlphaEngine.train() is ~250 lines; calling eng.train() directly for native_rl guarantees 100% fidelity!
        # For fix_ent_floor, we can cleanly patch Loss via a subclass or hook!
        # Wait: let's inspect how to fix ent_floor_loss cleanly without rewriting 250 lines:
        # In engine.py L970: `if ModelConfig.ENTROPY_FLOOR and ent_val < ModelConfig.ENTROPY_FLOOR_THRESH:`
        # Even simpler: we run the exact step logic cleanly OR hook `eng.train` step-by-step via `start_step=s, end_step=s+1`?
        # Wait: if we call `eng.train(start_step=s, end_step=s+1)` for native_rl, it runs exact original code!
        # And for fixed arms, we replicate the exact 35-line gradient update with differentiable ent_floor_loss!
        # Actually let's check if eng.train() has state across steps (`prev_init_dist`, `history`). Yes, tiny.
        # Better: patch `AlphaEngine` via a tiny clean subclass `PatchedAlphaEngine` that only overrides the entropy floor line,
        # OR inspect lines 750-985 of engine.py? Wait—we can execute a step-recording wrapper around `_eval_formula_task` and `opt.step`!
        # Wait: for `fix_ent_floor`, if `mean_ent < thresh`, `ent_floor_loss = lam * (thresh - mean_ent)`.
        # Notice `d/d(mean_ent) [lam * (thresh - mean_ent)] = -lam`!
        # And native `loss = policy_loss - ent_coeff * mean_ent + const`!
        # SO ADDING `lam` TO `ent_coeff` WHEN `ent_val < thresh` IS MATHEMATICALLY 100% IDENTICAL TO DIFFERENTIABLE `ent_floor_loss = lam * (thresh - mean_ent)`!!
        # Let's double check that derivative!
        #   L_fixed = policy_loss - ent_coeff * mean_ent + lam * (thresh - mean_ent)
        #           = policy_loss - (ent_coeff + lam) * mean_ent + lam * thresh
        #   dL_fixed / dtheta = d(policy_loss)/dtheta - (ent_coeff + lam) * d(mean_ent)/dtheta !!
        # Wait: we can verify that AND observe exact entropy at every step via `eng.history`!
        # Even cleaner: let's inspect `eng.train` lines 700-750 or run a clean step-by-step runner?
        # Let's check what `eng.history` records and patch `ModelConfig.ENTROPY_FLOOR` + hook right in `run_rl_arm`?
        # Actually, let's just observe via `_eval_formula_task` + wrap `eng.train` in chunks between checkpoints `[0..50]`, `[50..100]`, `[100..500]`, `[500..1000]`!
        # And for `fix_ent_floor`, let's patch `AlphaEngine.train` in-memory cleanly using `inspect.getsource`? NO, never brittle!
        # Let's just use `eng.train(start_step=prev_s, end_step=ckpt, verbose_header=(prev_s==0), early_stop=False)` for native,
        # AND for fixed entropy floor, we pass `fix_ent_floor` cleanly by reading `engine.py` and loading a modified copy in memory? No, even cleaner:
        # Let's check if `mean_ent` ever drops below `ENTROPY_FLOOR_THRESH` (which is 0.4 in ModelConfig) AND if we patch it via clean monkeypatch on `torch.Tensor.backward`? No!
        # Best engineering practice: we ALREADY read `engine.py` lines 960-985; let's just dynamically load `engine.py` source into a fresh module with ONLY those 2 exact bug fixes applied in-memory (leaving external repo 100% untouched!) so BOTH native AND fixed execute the exact same training loop except for the exact documented fixes!

        orig_eval = eng._eval_formula_task
        step_buf = {"valid": 0, "invalid": 0, "const": 0, "dups": 0, "evals": 0, "rewards": [], "vals": []}

        def tracked_eval(*a, **kw):
            nonlocal total_evals, total_dups, total_valid
            res = orig_eval(*a, **kw)
            fml = res.get("fml") or (a[1] if len(a) > 1 else [])
            key = tuple(int(x) for x in fml)
            is_dup = key in seen_formulas
            seen_formulas.add(key)
            total_evals += 1
            step_buf["evals"] += 1
            if is_dup:
                total_dups += 1
                step_buf["dups"] += 1
            st = res.get("status", "")
            if st == "ok":
                total_valid += 1
                step_buf["valid"] += 1
                step_buf["rewards"].append(float(res["reward"]))
                step_buf["vals"].append(float(res["val_score"]))
            elif st == "const":
                step_buf["const"] += 1
            else:
                step_buf["invalid"] += 1
            return res

        eng._eval_formula_task = tracked_eval

        if fix_ent_floor:
            # Verify whether we need a clean patched train method loaded from unmodified engine.py source
            import types
            src = (ALPHA_ROOT / "model_core" / "engine.py").read_text(encoding="utf-8")
            old_block = (
                "            if ModelConfig.ENTROPY_FLOOR and ent_val < ModelConfig.ENTROPY_FLOOR_THRESH:\n"
                "                floor_gap = ModelConfig.ENTROPY_FLOOR_THRESH - ent_val\n"
                "                ent_floor_loss = ModelConfig.ENTROPY_FLOOR_LAMBDA * torch.tensor(\n"
                "                    floor_gap, device=ModelConfig.DEVICE, dtype=mean_ent.dtype\n"
                "                )"
            )
            new_block = (
                "            if ModelConfig.ENTROPY_FLOOR and ent_val < ModelConfig.ENTROPY_FLOOR_THRESH:\n"
                "                ent_floor_loss = ModelConfig.ENTROPY_FLOOR_LAMBDA * torch.clamp(\n"
                "                    ModelConfig.ENTROPY_FLOOR_THRESH - mean_ent, min=0.0\n"
                "                )"
            )
            assert old_block in src, "Expected entropy floor block not found in AlphaMaster/model_core/engine.py"
            patched_src = src.replace(old_block, new_block, 1)
            mod_ns: dict = {
                "__name__": "model_core.engine",
                "__package__": "model_core",
                "__file__": str(ALPHA_ROOT / "model_core" / "engine.py"),
            }
            exec(compile(patched_src, "<alphamaster_engine_patched>", "exec"), mod_ns)
            # Re-bind walk-forward & train method onto eng
            mod_ns["_build_walk_forward_folds"] = build_walk_forward_folds_fixed
            mod_ns["ModelConfig"].DEVICE = device
            mod_ns["ModelConfig"].PARALLEL_EVAL = False
            mod_ns["ModelConfig"].EARLY_STOP_PATIENCE = 0
            eng.train = types.MethodType(mod_ns["AlphaEngine"].train, eng)

        prev_step = 0
        for ckpt in checkpoints:
            eng.train(start_step=prev_step, end_step=ckpt, verbose_header=(prev_step == 0), early_stop=False)
            elapsed = time.perf_counter() - t_start
            # Record step summary & evaluate best formula on all splits
            best_fml = list(eng.best_formula) if eng.best_formula else None
            best_str = eng._decode_formula(best_fml) if best_fml else ""
            # Inspect history
            hist_ent = None
            if hasattr(eng, "history") and isinstance(eng.history, dict) and eng.history.get("entropy"):
                hist_ent = float(eng.history["entropy"][-1])
            elif hasattr(eng, "history") and isinstance(eng.history, list) and eng.history:
                hist_ent = float(eng.history[-1].get("entropy", 0.0))

            ev = eval_formula_on_splits(best_fml, panel, norm_mode, device) if best_fml else {}
            rec = {
                "arm": arm_name,
                "step": ckpt,
                "elapsed_s": round(elapsed, 2),
                "wf_gap_actual": actual_gap,
                "total_evals": total_evals,
                "unique_formulas": len(seen_formulas),
                "duplicate_rate": round(total_dups / max(1, total_evals), 4),
                "valid_rate": round(total_valid / max(1, total_evals), 4),
                "best_val_score": round(float(eng.best_score), 6),
                "best_tokens": best_fml,
                "best_formula": best_str,
                "elite_pool_size": len(eng._elite_pool),
                "entropy_last": round(hist_ent, 4) if hist_ent is not None else None,
                "eval": ev,
            }
            checkpoint_evals[str(ckpt)] = rec
            # Persist partial progress after every checkpoint so long runs never lose data
            (RESULTS_DIR / f"alpha_{arm_name}.json").write_text(
                json.dumps({"arm": arm_name, "fix_wf_gap": fix_wf_gap, "fix_ent_floor": fix_ent_floor, "norm_mode": norm_mode, "checkpoints": checkpoint_evals}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            dev5 = ev.get("splits_panel", {}).get("dev_2024_2025", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct")
            obs5 = ev.get("splits_panel", {}).get("observed_2026", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct")
            tr5 = ev.get("splits_panel", {}).get("train_2023", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct")
            print(
                f"  [CKPT {arm_name} step={ckpt}] t={elapsed:.1f}s uniq={len(seen_formulas)}/{total_evals} "
                f"dup={rec['duplicate_rate']:.1%} best_val={rec['best_val_score']:.4f} "
                f"train5bp={tr5}% dev5bp={dev5}% obs2026_5bp={obs5}% fml={best_str[:70]}",
                flush=True,
            )
            prev_step = ckpt

        # Extract full per-step curve from eng.history if available
        if hasattr(eng, "history"):
            if isinstance(eng.history, list):
                step_logs = eng.history
            elif isinstance(eng.history, dict):
                keys = list(eng.history.keys())
                n_h = len(eng.history[keys[0]]) if keys else 0
                for idx in range(n_h):
                    step_logs.append({k: eng.history[k][idx] for k in keys if idx < len(eng.history[k])})
    finally:
        eng_mod._build_walk_forward_folds = orig_wf
        os.chdir(prev_cwd)

    return {
        "arm": arm_name,
        "fix_wf_gap": fix_wf_gap,
        "fix_ent_floor": fix_ent_floor,
        "norm_mode": norm_mode,
        "checkpoints": checkpoint_evals,
        "history_len": len(step_logs),
        "history_tail": step_logs[-20:] if step_logs else [],
        "history_sampled": step_logs[:: max(1, len(step_logs) // 50)] if step_logs else [],
    }


def run_random_search_baseline(panel: dict, n_evals_targets: list[int], seed_val: int = 4131) -> dict:
    """Uniform random search over identical ConstrainedSampler grammar + fixed WF gap=20 + TS norm."""
    import model_core.engine as eng_mod
    from model_core.engine import AlphaEngine, ModelConfig as C, FORMULA_VOCAB as V

    device = torch.device("cpu")
    torch.set_num_threads(4)
    C.DEVICE = device
    C.PARALLEL_EVAL = False
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)

    orig_wf = eng_mod._build_walk_forward_folds
    eng_mod._build_walk_forward_folds = build_walk_forward_folds_fixed
    s0, e0 = panel["splits"]["train_2023"]
    dm = make_dm({k: v[:, s0:e0].contiguous() for k, v in panel["raw"].items()}, device)
    eng = AlphaEngine(dm)
    eng.vm._normalize_output = lambda x: normalize_output_ts_always(x, window=500)

    max_n = max(n_evals_targets)
    best_score = -1e9
    best_fml = None
    seen = set()
    valid = 0
    checkpoints = {}
    t0 = time.perf_counter()

    folds = build_walk_forward_folds_fixed(e0 - s0, n_folds=5, gap=C.WF_GAP)
    feat = dm.feat_tensor
    t_ret = dm.target_ret
    try:
        for k in range(1, max_n + 1):
            # Uniform logits -> ConstrainedSampler guarantees 100% syntactically valid formulas
            stack_depth = 0
            fml = []
            for pos in range(C.MAX_FORMULA_LEN):
                logits = torch.zeros((1, V.size), device=device)
                masked = eng.sampler.apply_mask_to_logits(logits, [stack_depth], pos, C.MAX_FORMULA_LEN)
                probs = F.softmax(masked, dim=-1)
                tok = int(torch.multinomial(probs, 1).item())
                fml.append(tok)
                stack_depth += eng.sampler.delta[tok]
            seen.add(tuple(fml))
            res = eng._eval_formula_task(k, fml, feat, t_ret, folds, True, [])
            if res.get("status") == "ok":
                valid += 1
                vs = float(res["val_score"])
                if vs > best_score:
                    best_score = vs
                    best_fml = fml
            if k in n_evals_targets:
                ev = eval_formula_on_splits(best_fml, panel, "ts_matched", device) if best_fml else {}
                checkpoints[str(k)] = {
                    "n_evals": k,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "unique": len(seen),
                    "valid_rate": round(valid / k, 4),
                    "best_val_score": round(best_score, 6),
                    "best_tokens": best_fml,
                    "best_formula": eng._decode_formula(best_fml) if best_fml else "",
                    "eval": ev,
                }
                dev5 = ev.get("splits_panel", {}).get("dev_2024_2025", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct")
                obs5 = ev.get("splits_panel", {}).get("observed_2026", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct")
                print(f"  [RANDOM n={k}] best_val={best_score:.4f} dev5bp={dev5}% obs2026_5bp={obs5}%", flush=True)
    finally:
        eng_mod._build_walk_forward_folds = orig_wf

    return {"arm": "random_search_ts", "checkpoints": checkpoints}


def run_simple_math_baselines(panel: dict) -> dict:
    """Simple transparent mathematical baselines on identical perpetual H1 panel."""
    open_np = panel["raw"]["open"].numpy()
    close_np = panel["raw"]["close"].numpy()
    fund_np = panel["funding"]
    N, T = close_np.shape

    def zscore_roll(arr: np.ndarray, w: int = 500) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float64)
        for i in range(arr.shape[0]):
            s = pd.Series(arr[i])
            m = s.rolling(w, min_periods=w).mean()
            sd = s.rolling(w, min_periods=w).std().clip(lower=1e-8)
            out[i] = ((s - m) / sd).fillna(0.0).clip(-3.0, 3.0).values
        return out

    from strategy_manager.signal import compute_target_positions_stateless

    def pos_from_factor(fac: np.ndarray) -> np.ndarray:
        return compute_target_positions_stateless(torch.tensor(fac, dtype=torch.float32)).numpy()

    # 1. 24h Momentum
    ret24 = np.zeros_like(close_np, dtype=np.float64)
    ret24[:, 24:] = close_np[:, 24:] / close_np[:, :-24] - 1.0
    # 2. 72h Momentum
    ret72 = np.zeros_like(close_np, dtype=np.float64)
    ret72[:, 72:] = close_np[:, 72:] / close_np[:, :-72] - 1.0
    # 3. 24h Mean Reversion
    rev24 = -ret24
    # 4. Rolling 72h Perpetual Funding Carry/Contrarian (short when funding positive/crowded long, long when funding negative)
    fund72 = np.zeros_like(fund_np, dtype=np.float64)
    for i in range(N):
        fund72[i] = pd.Series(fund_np[i]).rolling(72, min_periods=24).sum().fillna(0.0).values
    fund_contrarian = -fund72

    baselines = {
        "mom_24h": pos_from_factor(zscore_roll(ret24)),
        "mom_72h": pos_from_factor(zscore_roll(ret72)),
        "rev_24h": pos_from_factor(zscore_roll(rev24)),
        "perp_funding_contrarian_72h": pos_from_factor(zscore_roll(fund_contrarian)),
        "buy_and_hold_ew": np.ones((N, T), dtype=np.float64),
    }

    out = {}
    for name, pos in baselines.items():
        out[name] = {}
        for sp_name, (s, e) in panel["splits"].items():
            out[name][sp_name] = honest_perp_backtest(
                pos[:, s:e], open_np[:, s:e], fund_np[:, s:e], asset_names=ASSETS
            )
        d5 = out[name]["dev_2024_2025"]["regimes"]["5bp"]["cum_ret_pct"]
        o5 = out[name]["observed_2026"]["regimes"]["5bp"]["cum_ret_pct"]
        print(f"  [SIMPLE {name}] dev5bp={d5}% obs2026_5bp={o5}%", flush=True)
    return out


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_perp_h1_panel()
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"Loaded perp H1 panel: shape={tuple(panel['raw']['close'].shape)} splits={panel['splits']} only={only}", flush=True)

    if only == "simple":
        sb = run_simple_math_baselines(panel)
        (RESULTS_DIR / "alpha_simple.json").write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    if only == "native_rl":
        res = run_rl_arm("native_rl", panel, [50, 100, 500], fix_wf_gap=False, fix_ent_floor=False, norm_mode="native_cs")
        (RESULTS_DIR / "alpha_native_rl.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    if only == "fixed_ts_rl":
        res = run_rl_arm("fixed_ts_rl", panel, [50, 100, 250, 500], fix_wf_gap=True, fix_ent_floor=True, norm_mode="ts_matched")
        (RESULTS_DIR / "alpha_fixed_ts_rl.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    if only == "fixed_cs_rl":
        res = run_rl_arm("fixed_cs_rl", panel, [50, 100, 250, 500], fix_wf_gap=True, fix_ent_floor=True, norm_mode="native_cs")
        (RESULTS_DIR / "alpha_fixed_cs_rl.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    if only == "random_search_ts":
        res = run_random_search_baseline(panel, [1600, 3200, 8000])
        (RESULTS_DIR / "alpha_random_search_ts.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    # 'merge' or 'all': combine individual arm JSONs into alphamaster_a6.json & summary CSV
    results = {
        "device": "cpu_multi_process_4threads_per_arm (verified 2-5x faster than CUDA serial per AlphaMaster config)",
        "gpu_available": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "assets": ASSETS,
        "splits": panel["splits"],
        "arms": {},
    }
    if (RESULTS_DIR / "alpha_simple.json").exists():
        results["simple_baselines"] = json.loads((RESULTS_DIR / "alpha_simple.json").read_text(encoding="utf-8"))
    else:
        results["simple_baselines"] = run_simple_math_baselines(panel)
    for arm_name in ["native_rl", "fixed_ts_rl", "fixed_cs_rl", "random_search_ts"]:
        p = RESULTS_DIR / f"alpha_{arm_name}.json"
        if p.exists():
            results["arms"][arm_name] = json.loads(p.read_text(encoding="utf-8"))

    # Save full JSON and flat summary CSV
    out_json = RESULTS_DIR / "alphamaster_a6.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean summary table CSV
    rows = []
    for arm_name, arm in results["arms"].items():
        for ckpt_k, ck in arm["checkpoints"].items():
            ev = ck.get("eval", {})
            sp_p = ev.get("splits_panel", {})
            sp_1 = ev.get("splits_n1_cli_sim", {})
            rows.append({
                "arm": arm_name,
                "budget": int(ckpt_k),
                "wf_gap": ck.get("wf_gap_actual", 20),
                "unique_fmls": ck.get("unique_formulas", ck.get("unique")),
                "dup_rate": ck.get("duplicate_rate"),
                "valid_rate": ck.get("valid_rate"),
                "best_val_score": ck.get("best_val_score"),
                "train_5bp_pct": sp_p.get("train_2023", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct"),
                "dev_0bp_pct": sp_p.get("dev_2024_2025", {}).get("regimes", {}).get("0bp", {}).get("cum_ret_pct"),
                "dev_5bp_pct": sp_p.get("dev_2024_2025", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct"),
                "dev_12bp_pct": sp_p.get("dev_2024_2025", {}).get("regimes", {}).get("12bp", {}).get("cum_ret_pct"),
                "dev_mdd_5bp_pct": sp_p.get("dev_2024_2025", {}).get("regimes", {}).get("5bp", {}).get("max_dd_pct"),
                "dev_n1_cli_5bp_pct": sp_1.get("dev_2024_2025", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct"),
                "obs2026_0bp_pct": sp_p.get("observed_2026", {}).get("regimes", {}).get("0bp", {}).get("cum_ret_pct"),
                "obs2026_5bp_pct": sp_p.get("observed_2026", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct"),
                "obs2026_12bp_pct": sp_p.get("observed_2026", {}).get("regimes", {}).get("12bp", {}).get("cum_ret_pct"),
                "obs2026_mdd_5bp_pct": sp_p.get("observed_2026", {}).get("regimes", {}).get("5bp", {}).get("max_dd_pct"),
                "obs2026_n1_cli_5bp_pct": sp_1.get("observed_2026", {}).get("regimes", {}).get("5bp", {}).get("cum_ret_pct"),
                "formula": ck.get("best_formula", ""),
            })
    for bname, bsp in results["simple_baselines"].items():
        rows.append({
            "arm": f"simple_{bname}",
            "budget": 0,
            "wf_gap": None,
            "unique_fmls": 1,
            "dup_rate": 0.0,
            "valid_rate": 1.0,
            "best_val_score": None,
            "train_5bp_pct": bsp["train_2023"]["regimes"]["5bp"]["cum_ret_pct"],
            "dev_0bp_pct": bsp["dev_2024_2025"]["regimes"]["0bp"]["cum_ret_pct"],
            "dev_5bp_pct": bsp["dev_2024_2025"]["regimes"]["5bp"]["cum_ret_pct"],
            "dev_12bp_pct": bsp["dev_2024_2025"]["regimes"]["12bp"]["cum_ret_pct"],
            "dev_mdd_5bp_pct": bsp["dev_2024_2025"]["regimes"]["5bp"]["max_dd_pct"],
            "dev_n1_cli_5bp_pct": bsp["dev_2024_2025"]["regimes"]["5bp"]["cum_ret_pct"],
            "obs2026_0bp_pct": bsp["observed_2026"]["regimes"]["0bp"]["cum_ret_pct"],
            "obs2026_5bp_pct": bsp["observed_2026"]["regimes"]["5bp"]["cum_ret_pct"],
            "obs2026_12bp_pct": bsp["observed_2026"]["regimes"]["12bp"]["cum_ret_pct"],
            "obs2026_mdd_5bp_pct": bsp["observed_2026"]["regimes"]["5bp"]["max_dd_pct"],
            "obs2026_n1_cli_5bp_pct": bsp["observed_2026"]["regimes"]["5bp"]["cum_ret_pct"],
            "formula": bname,
        })
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "alphamaster_a6_summary.csv", index=False)
    print(f"\nSaved AlphaMaster A6-5 results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
