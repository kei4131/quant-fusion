"""A6-0 Local Open-Source LLM Benchmark on Real Original Self-Evolving_Trader Prompts.

Tests candidate GGUF models via llama-server.exe (CUDA 12.4 on local RTX 4060 8GB):
  - qwen2.5-3b-instruct-q4_k_m.gguf
  - qwen3-4b-q4_k_m.gguf (tested with /no_think to avoid unbounded thinking tokens, and native)
  - qwen2.5-7b-instruct-q4_k_m.gguf

Measures on exact original sim.prompt.build_plan_prompt & build_decide_prompt:
  - Input context length (chars & exact tokens)
  - Cold TTFT vs Warm prefix-cached TTFT
  - Generation tok/s & total call latency
  - JSON parse rate & trading protocol compliance rate
  - Truncation rate (finish_reason == 'length')
  - Peak GPU VRAM (MiB via nvidia-smi) & host RAM (MB)
  - 5-call consecutive stability
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

A6_DIR = Path(__file__).resolve().parent
REPO_ROOT = A6_DIR.parent
WS_ROOT = REPO_ROOT.parent
SELF_ROOT = WS_ROOT / "Self-Evolving_Trader"
CACHE_DIR = WS_ROOT / "cache" / "perp"
MODELS_DIR = WS_ROOT / "models"
LLAMA_SERVER = WS_ROOT / "tools" / "llama" / "llama-server.exe"
RESULTS_DIR = A6_DIR / "results"

if str(SELF_ROOT) not in sys.path:
    sys.path.insert(0, str(SELF_ROOT))


def query_gpu_mem_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def setup_self_data(symbol: str = "BTCUSDT") -> pd.DataFrame:
    from sim import config as C, data as D
    C.M15_PATH = CACHE_DIR / f"{symbol}_M15.parquet"
    C.H1_PATH = CACHE_DIR / f"{symbol}_H1.parquet"
    C.USE_TICK_FOR_SAME_BAR = False
    D._m15_cache = None
    D._h1_cache = None
    return D.load_m15()


def build_real_prompts(df: pd.DataFrame) -> list[dict]:
    from sim import config as C, prompt as P
    from sim.engine import EpisodeState

    sched = json.loads((RESULTS_DIR / "episode_schedule.json").read_text(encoding="utf-8"))
    prompts = []
    # 2 plan prompts + 3 decide prompts from pre-registered starts
    for k, ep in enumerate(sched["BTCUSDT"][:5]):
        i0 = int(ep["start_index"])
        if k < 2:
            warmup = df.iloc[i0 - C.WARMUP_BARS : i0].reset_index(drop=True)
            atr = float(warmup["atr"].iloc[-1])
            sys_p, usr_p = P.build_plan_prompt(warmup, min_gap=C.MIN_TP1_ATR * atr, atr=atr)
            prompts.append({
                "name": f"plan_{k+1}",
                "phase": "plan",
                "system": sys_p,
                "user": usr_p,
                "close": float(warmup["close"].iloc[-1]),
                "atr": atr,
            })
        else:
            ctx = df.iloc[i0 - C.CONTEXT_BARS + 1 : i0 + 1].reset_index(drop=True)
            atr = float(ctx["atr"].iloc[-1])
            st = EpisodeState()
            sys_p, usr_p = P.build_decide_prompt(
                ctx, P.state_to_text(st), "震荡区间", "", min_tp1_pts=C.MIN_TP1_ATR * atr, atr=atr
            )
            prompts.append({
                "name": f"decide_{k-1}",
                "phase": "decide",
                "system": sys_p,
                "user": usr_p,
                "close": float(ctx["close"].iloc[-1]),
                "atr": atr,
            })
    return prompts


def validate_protocol(phase: str, raw: str, close: float, atr: float) -> dict:
    from sim import config as C, llm, rules
    from sim.ai_decider import _parse_plan_json

    res = {"json_ok": False, "protocol_ok": False, "action": "", "note": ""}
    try:
        d = _parse_plan_json(raw) if phase == "plan" else llm.extract_json(raw)
        res["json_ok"] = True
    except Exception as e:
        res["note"] = f"json_err:{str(e)[:80]}"
        return res

    if phase == "plan":
        cyc = d.get("cycle", "")
        up = float(d.get("upper", 0) or 0)
        lo = float(d.get("lower", 0) or 0)
        skip = int(d.get("skip", 0) or 0)
        ok = (cyc in C.CYCLES) and (up > lo > 0) and (skip >= 0)
        res["protocol_ok"] = bool(ok)
        res["action"] = f"plan:{cyc}:skip={skip}"
        res["note"] = f"width_atr={(up - lo) / max(atr, 1e-6):.2f}"
        return res

    act = d.get("action", "")
    cyc = d.get("cycle", "")
    res["action"] = str(act)
    if act not in ("hold", "place_stop", "place_limit", "cancel", "modify"):
        res["note"] = f"bad_action:{act}"
        return res
    if act in ("hold", "cancel"):
        up = float(d.get("upper", 0) or 0)
        lo = float(d.get("lower", 0) or 0)
        res["protocol_ok"] = bool(cyc in C.CYCLES and up > lo > 0)
        res["note"] = "ok" if res["protocol_ok"] else f"bad_zone_or_cyc:{cyc}"
        return res
    if act in ("place_stop", "place_limit"):
        try:
            side = d.get("side", "")
            entry = float(d.get("entry") or 0)
            sl = float(d.get("sl") or 0)
            tp1 = float(d.get("tp1") or 0)
            tp2 = float(d.get("tp2") or 0)
            rules.enforce(side, entry, sl, tp1, tp2)
            crossed = (
                (act == "place_stop" and side == "buy" and entry <= close)
                or (act == "place_stop" and side == "sell" and entry >= close)
            )
            res["protocol_ok"] = not crossed
            res["note"] = "crossed_stop" if crossed else "valid_order"
        except Exception as e:
            res["note"] = f"rule_err:{e}"
        return res
    res["protocol_ok"] = False
    res["note"] = "modify_without_position"
    return res


def start_server(model_path: Path, ctx_size: int, port: int, kv_type: str = "q8_0", ngl: int = 99, no_think: bool = False) -> subprocess.Popen:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(model_path),
        "-c", str(ctx_size),
        "-ngl", str(ngl),
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "--cache-reuse", "256",
        "-np", "1",
        "--port", str(port),
        "--host", "127.0.0.1",
        "-b", "1024",
        "-ub", "512",
    ]
    if no_think:
        cmd.extend(["--reasoning-budget", "0"])
    log_path = WS_ROOT / "cache" / f"llama_bench_{model_path.stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    # Wait for health
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            fh.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n" + log_path.read_text(encoding="utf-8", errors="ignore")[-800:])
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("llama-server startup timed out")


def stream_call(port: int, system: str, user: str, *, max_tokens: int = 512, temperature: float = 0.3, no_think: bool = False) -> dict:
    usr = (user + "\n/no_think") if no_think else user
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": usr},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": 4131,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage = {}
    finish_reason = None
    with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=payload, timeout=300.0) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            obj = json.loads(s)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                if ch.get("finish_reason") is not None:
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece and ttft is None:
                    ttft = time.perf_counter() - t0
                if delta.get("content"):
                    chunks.append(delta["content"])
    total_s = time.perf_counter() - t0
    raw = "".join(chunks)
    # Strip <think>...</think> if present for Qwen3
    clean = raw
    if "</think>" in clean:
        clean = clean.split("</think>", 1)[1].strip()
    comp_toks = int(usage.get("completion_tokens", 0))
    gen_s = max(0.01, total_s - (ttft or total_s))
    return {
        "raw": raw,
        "clean": clean,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft if ttft is not None else total_s, 3),
        "total_s": round(total_s, 3),
        "gen_tok_s": round(comp_toks / gen_s, 2) if comp_toks > 0 else 0.0,
        "finish_reason": finish_reason,
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = setup_self_data("BTCUSDT")
    prompts = build_real_prompts(df)

    configs = [
        {"label": "Qwen2.5-3B-Instruct-Q4_K_M", "file": "qwen2.5-3b-instruct-q4_k_m.gguf", "ctx": 49152, "kv": "q8_0", "ngl": 99, "no_think": False, "max_tokens": 512},
        {"label": "Qwen3-4B-Q4_K_M-mt512", "file": "qwen3-4b-q4_k_m.gguf", "ctx": 49152, "kv": "q4_0", "ngl": 99, "no_think": True, "max_tokens": 512},
        {"label": "Qwen3-4B-Q4_K_M-think2048", "file": "qwen3-4b-q4_k_m.gguf", "ctx": 49152, "kv": "q4_0", "ngl": 99, "no_think": False, "max_tokens": 2048},
        {"label": "Qwen2.5-7B-Instruct-Q4_K_M-q8kv", "file": "qwen2.5-7b-instruct-q4_k_m.gguf", "ctx": 36864, "kv": "q8_0", "ngl": 99, "no_think": False, "max_tokens": 512},
    ]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:
        configs = [c for c in configs if c["label"] == only]

    all_rows = []
    summaries = []
    port = 18089

    for cfg in configs:
        mpath = MODELS_DIR / cfg["file"]
        if not mpath.exists():
            print(f"[skip missing] {mpath}", flush=True)
            continue
        print(f"\n=== Benchmarking {cfg['label']} (ctx={cfg['ctx']}, kv={cfg['kv']}) ===", flush=True)
        proc = None
        try:
            proc = start_server(mpath, cfg["ctx"], port, kv_type=cfg["kv"], ngl=cfg["ngl"], no_think=cfg["no_think"])
            vram_loaded = query_gpu_mem_mib()
            print(f"  Server ready | VRAM={vram_loaded} MiB", flush=True)
            model_rows = []
            for p in prompts:
                out = stream_call(port, p["system"], p["user"], max_tokens=cfg.get("max_tokens", 512), temperature=0.3, no_think=cfg["no_think"])
                vram_after = query_gpu_mem_mib()
                val = validate_protocol(p["phase"], out["clean"], p["close"], p["atr"])
                row = {
                    "model": cfg["label"],
                    "ctx_configured": cfg["ctx"],
                    "kv_cache": cfg["kv"],
                    "prompt_name": p["name"],
                    "phase": p["phase"],
                    "prompt_chars": len(p["system"]) + len(p["user"]),
                    "prompt_tokens": out["prompt_tokens"],
                    "completion_tokens": out["completion_tokens"],
                    "ttft_s": out["ttft_s"],
                    "total_s": out["total_s"],
                    "gen_tok_s": out["gen_tok_s"],
                    "finish_reason": out["finish_reason"],
                    "truncated": out["finish_reason"] == "length",
                    "json_ok": val["json_ok"],
                    "protocol_ok": val["protocol_ok"],
                    "action": val["action"],
                    "note": val["note"],
                    "vram_mib": max(vram_loaded, vram_after),
                    "raw_preview": out["clean"][:160].replace("\n", " "),
                }
                model_rows.append(row)
                all_rows.append(row)
                print(
                    f"  [{p['name']}] tok={row['prompt_tokens']}+{row['completion_tokens']} "
                    f"ttft={row['ttft_s']}s total={row['total_s']}s gen={row['gen_tok_s']}tok/s "
                    f"json={row['json_ok']} proto={row['protocol_ok']} act={row['action']} vram={row['vram_mib']}MiB",
                    flush=True,
                )
            mdf = pd.DataFrame(model_rows)
            summaries.append({
                "model": cfg["label"],
                "file": cfg["file"],
                "ctx_configured": cfg["ctx"],
                "kv_cache": cfg["kv"],
                "calls": len(model_rows),
                "mean_prompt_tokens": round(float(mdf["prompt_tokens"].mean()), 1),
                "cold_ttft_s": float(mdf["ttft_s"].iloc[0]),
                "warm_decide_ttft_s": round(float(mdf[mdf["phase"] == "decide"]["ttft_s"].iloc[1:].mean()), 3),
                "mean_total_s": round(float(mdf["total_s"].mean()), 3),
                "mean_gen_tok_s": round(float(mdf["gen_tok_s"].mean()), 2),
                "json_parse_rate": round(float(mdf["json_ok"].mean()), 4),
                "protocol_ok_rate": round(float(mdf["protocol_ok"].mean()), 4),
                "truncation_rate": round(float(mdf["truncated"].mean()), 4),
                "peak_vram_mib": int(mdf["vram_mib"].max()),
                "stable_5_calls": len(model_rows) == 5,
            })
        except Exception as e:
            print(f"  [ERROR] {cfg['label']}: {e}", flush=True)
            summaries.append({"model": cfg["label"], "error": str(e)})
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
            time.sleep(2)

    pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "llm_benchmark.csv", index=False)
    (RESULTS_DIR / "llm_benchmark.json").write_text(
        json.dumps({"summaries": summaries, "calls": all_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n=== BENCHMARK SUMMARY ===")
    for s in summaries:
        print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
