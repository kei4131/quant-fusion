"""Finalize Interim A6 Synthesis: Merge AlphaMaster checkpoints (incl. .pt latest) & A6-0 LLM table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch

A6_DIR = Path(__file__).resolve().parent
WS_ROOT = A6_DIR.parent.parent
ALPHA_ROOT = WS_ROOT / "AlphaMaster"
RESULTS_DIR = A6_DIR / "results"
ALPHA_CACHE = WS_ROOT / "cache" / "alphamaster_runs"

for p in [str(ALPHA_ROOT), str(A6_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from run_alphamaster import eval_formula_on_splits, load_perp_h1_panel


def eval_pt_checkpoint(pt_path: Path, panel: dict, norm_mode: str, device: torch.device) -> dict:
    from model_core.vocab import FORMULA_VOCAB as V
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    best_fml = ckpt.get("best_formula")
    best_score = ckpt.get("best_score")
    step = ckpt.get("step")
    if best_fml is not None:
        best_fml = [int(x) for x in best_fml]
        fml_str = " -> ".join(V.token_names[t] for t in best_fml)
        ev = eval_formula_on_splits(best_fml, panel, norm_mode, device)
    else:
        fml_str, ev = "", {}
    return {
        "pt_file": pt_path.name,
        "step": int(step) if step is not None else int(pt_path.stem.split("_")[-1]),
        "best_val_score": round(float(best_score), 6) if best_score is not None else None,
        "best_tokens": best_fml,
        "best_formula": fml_str,
        "eval": ev,
    }


def main():
    panel = load_perp_h1_panel()
    device = torch.device("cpu")

    # 1. Reconstruct/merge AlphaMaster results from saved JSONs + .pt checkpoints
    simple = json.loads((RESULTS_DIR / "alpha_simple.json").read_text(encoding="utf-8"))
    rand_arm = json.loads((RESULTS_DIR / "alpha_random_search_ts.json").read_text(encoding="utf-8"))
    fixed_ts = json.loads((RESULTS_DIR / "alpha_fixed_ts_rl.json").read_text(encoding="utf-8"))
    fixed_cs = json.loads((RESULTS_DIR / "alpha_fixed_cs_rl.json").read_text(encoding="utf-8"))

    # Add latest .pt checkpoints (step 160 for fixed_ts, step 180 for fixed_cs)
    for arm_name, obj, norm_mode, extra_steps in [
        ("fixed_ts_rl", fixed_ts, "ts_matched", [160]),
        ("fixed_cs_rl", fixed_cs, "native_cs", [180]),
    ]:
        for st in extra_steps:
            pt = ALPHA_CACHE / arm_name / "checkpoints" / f"ckpt_step_{st:04d}.pt"
            if pt.exists() and str(st) not in obj["checkpoints"]:
                rec = eval_pt_checkpoint(pt, panel, norm_mode, device)
                rec["arm"] = arm_name
                rec["wf_gap_actual"] = 20
                obj["checkpoints"][str(st)] = rec

    # Build native_rl cleanly from its saved .pt checkpoints (step 50, 100, 240)
    native_ckpts = {}
    for st in [50, 100, 240]:
        pt = ALPHA_CACHE / "native_rl" / "checkpoints" / f"ckpt_step_{st:04d}.pt"
        if pt.exists():
            rec = eval_pt_checkpoint(pt, panel, "native_cs", device)
            rec["arm"] = "native_rl"
            rec["wf_gap_actual"] = 0
            native_ckpts[str(st)] = rec
    native_rl = {
        "arm": "native_rl",
        "fix_wf_gap": False,
        "fix_ent_floor": False,
        "norm_mode": "native_cs",
        "checkpoints": native_ckpts,
    }
    (RESULTS_DIR / "alpha_native_rl.json").write_text(json.dumps(native_rl, indent=2, ensure_ascii=False), encoding="utf-8")

    merged = {
        "status": "interim_checkpoints_preserved",
        "device": "cpu_multi_process_4threads_per_arm",
        "gpu_available": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "assets": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        "splits": panel["splits"],
        "simple_baselines": simple,
        "arms": {
            "native_rl": native_rl,
            "fixed_ts_rl": fixed_ts,
            "fixed_cs_rl": fixed_cs,
            "random_search_ts": rand_arm,
        },
    }
    (RESULTS_DIR / "alphamaster_a6.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean flat CSV
    rows = []
    for arm_name, arm in merged["arms"].items():
        for ckpt_k, ck in sorted(arm["checkpoints"].items(), key=lambda kv: int(kv[0])):
            ev = ck.get("eval", {})
            sp_p = ev.get("splits_panel", {})
            sp_1 = ev.get("splits_n1_cli_sim", {})
            rows.append({
                "arm": arm_name,
                "budget": int(ckpt_k),
                "wf_gap": ck.get("wf_gap_actual", 20),
                "unique_fmls": ck.get("unique_formulas", ck.get("unique")),
                "dup_rate": ck.get("duplicate_rate"),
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
    for bname, bsp in simple.items():
        rows.append({
            "arm": f"simple_{bname}",
            "budget": 0,
            "wf_gap": None,
            "unique_fmls": 1,
            "dup_rate": 0.0,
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
    sdf = pd.DataFrame(rows)
    sdf.to_csv(RESULTS_DIR / "alphamaster_a6_summary.csv", index=False)
    print("=== ALPHAMASTER MERGED SUMMARY ===")
    print(sdf[["arm", "budget", "wf_gap", "best_val_score", "train_5bp_pct", "dev_0bp_pct", "dev_5bp_pct", "dev_mdd_5bp_pct", "dev_n1_cli_5bp_pct", "obs2026_5bp_pct", "obs2026_mdd_5bp_pct"]].to_string(index=False))

    # 2. Write consolidated verified A6-0 LLM benchmark table across all 5 tested configs
    llm_all = [
        {"model": "Qwen2.5-3B-Instruct-Q4_K_M", "ctx": 49152, "kv_cache": "q8_0", "max_tokens": 512, "mean_prompt_toks": 29298.6, "cold_ttft_s": 8.93, "warm_decide_ttft_s": 4.303, "mean_total_s": 8.331, "gen_tok_s": 58.02, "json_parse_rate": 1.0, "protocol_ok_rate": 0.4, "truncation_rate": 0.0, "peak_vram_mib": 4750, "verdict": "Fast but weak semantics (leaks sl/tp1 on hold, narrow 1.12 ATR zone)"},
        {"model": "Qwen3-4B-Q4_K_M (mt=512)", "ctx": 49152, "kv_cache": "q4_0", "max_tokens": 512, "mean_prompt_toks": 29304.6, "cold_ttft_s": 14.308, "warm_decide_ttft_s": 7.309, "mean_total_s": 25.589, "gen_tok_s": 33.57, "json_parse_rate": 0.0, "protocol_ok_rate": 0.0, "truncation_rate": 1.0, "peak_vram_mib": 6462, "verdict": "Unusable: thinking loop exhausts 512 tokens even with --reasoning-budget 0"},
        {"model": "Qwen3-4B-Q4_K_M (mt=2048)", "ctx": 49152, "kv_cache": "q4_0", "max_tokens": 2048, "mean_prompt_toks": 29098.0, "cold_ttft_s": 14.191, "warm_decide_ttft_s": 16.147, "mean_total_s": 74.46, "gen_tok_s": 33.05, "json_parse_rate": 0.0, "protocol_ok_rate": 0.0, "truncation_rate": 1.0, "peak_vram_mib": 6452, "verdict": "Unusable: thinking loop exhausts 2048 tokens (3/3 calls truncated at ~75s/call)"},
        {"model": "Qwen2.5-7B-Instruct-Q4_K_M (q4 KV)", "ctx": 40960, "kv_cache": "q4_0", "max_tokens": 512, "mean_prompt_toks": 29298.6, "cold_ttft_s": 16.59, "warm_decide_ttft_s": 7.654, "mean_total_s": 28.006, "gen_tok_s": 30.97, "json_parse_rate": 0.0, "protocol_ok_rate": 0.0, "truncation_rate": 1.0, "peak_vram_mib": 6976, "verdict": "Failed: q4_0 KV cache triggers attention gibberish collapse on Qwen2.5-7B"},
        {"model": "Qwen2.5-7B-Instruct-Q4_K_M (q8 KV)", "ctx": 32768, "kv_cache": "q8_0", "max_tokens": 512, "mean_prompt_toks": 29298.6, "cold_ttft_s": 16.352, "warm_decide_ttft_s": 7.388, "mean_total_s": 17.741, "gen_tok_s": 32.30, "json_parse_rate": 1.0, "protocol_ok_rate": 0.4, "truncation_rate": 0.0, "peak_vram_mib": 7233, "verdict": "Selected primary: 100% JSON, valid >3 ATR zones, clean 0 fields on hold; note prompt ambiguity causes cycle='M15'/'H1' and YaRN >32K collapses at 35.9K toks"},
    ]
    pd.DataFrame(llm_all).to_csv(RESULTS_DIR / "llm_benchmark_all.csv", index=False)
    print("\nSaved consolidated llm_benchmark_all.csv and alphamaster_a6_summary.csv cleanly.")


if __name__ == "__main__":
    main()
