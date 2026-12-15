"""Tier B only. Original sim.runner and prompt. No remote API."""

from common import *
import argparse, os

p = argparse.ArgumentParser()
p.add_argument("--gguf", type=Path)
p.add_argument("--replay", type=Path)
p.add_argument("--market", action="store_true", help="use flow.py Binance database")
p.add_argument("--asset", choices=coins, default="BTC")
p.add_argument("--start", type=int, default=960)
p.add_argument("--count", type=int, default=1)
p.add_argument("--threads", type=int, default=3)
p.add_argument("--ctx", type=int, default=32768)
p.add_argument("--out", type=Path, default=K / "local")
p.add_argument("--max-calls", type=int, default=0)
p.add_argument("--gpu-layers", type=int, default=0)
args = p.parse_args()
assert bool(args.gguf) != bool(args.replay)
for key in ["TRADER_REPLAY_SOURCE", "TRADER_REPLAY_SYMBOL", "TRADER_SNAPSHOT_DB"]:
    os.environ.pop(key, None)
if args.market:
    db = K / "market.sqlite3"
    assert db.is_file(), "run a5/flow.py first"
    os.environ.update(
        TRADER_SNAPSHOT_DB=str(db.absolute()),
        TRADER_REPLAY_SOURCE="binance_spot",
        TRADER_REPLAY_SYMBOL=args.asset + "USDT",
    )
df = trader(args.asset)
assert len(df) == 103596 and df.time.iat[-1] + 900 == 1797303600
from sim import llm, runner

if args.gguf:
    from llama_cpp import Llama

    model = Llama(
        model_path=str(args.gguf),
        n_gpu_layers=args.gpu_layers,
        n_ctx=args.ctx,
        n_threads=args.threads,
        n_threads_batch=args.threads,
        seed=4131,
        verbose=False,
    )
    source = sha(args.gguf)
else:
    logs = [json.loads(x) for x in args.replay.read_text().splitlines()]
    source = logs[0]["model"]
llm.MODEL = "B-" + source
args.out.mkdir(exist_ok=True, parents=True)
if (args.out / "calls.jsonl").exists():
    raise FileExistsError("Choose a new --out directory")
calls = []


def chat(system, user, max_tokens=None, temperature=0.3, **kw):
    key = hashlib.sha256(
        json.dumps([system, user], ensure_ascii=False).encode()
    ).hexdigest()
    if args.max_calls and len(calls) == args.max_calls:
        if args.replay:
            assert len(logs) == len(calls)
        (args.out / "partial.json").write_text(
            json.dumps(
                dict(
                    status="incomplete",
                    next_input=key,
                    calls=len(calls),
                    next_phase="plan" if kw.get("candidate_parser") else "decide",
                )
            )
        )
        raise SystemExit(0)
    if args.gguf:
        v = model.create_chat_completion(
            messages=[
                dict(role="system", content=system),
                dict(role="user", content=user),
            ],
            temperature=temperature,
            max_tokens=max_tokens or 512,
            seed=4131 + len(calls),
        )
        raw = v["choices"][0]["message"]["content"]
        usage = v["usage"]
    else:
        rec = logs[len(calls)]
        assert rec["input"] == key and rec["model"] == source
        raw, usage = rec["response"], rec["usage"]
    calls.append(dict(model=source, input=key, usage=usage, response=raw))
    with (args.out / "calls.jsonl").open("a") as f:
        print(json.dumps(calls[-1], ensure_ascii=False), file=f)
    print(len(calls), usage, raw[:100])
    return raw, usage


llm.chat = chat


def run():
    storage(args.out / "private")
    for i in range(args.count):
        start = args.start + i * 336
        assert 200 <= start < len(df) - 330
        r = runner.run_one(f"B_{args.asset}_{start}", seed=4131, start_index=start)
        d = json.loads(Path(r.pop("path")).read_text())
        r["actions"] = [s["decision"]["action"] for s in d["steps"] if "decision" in s]
        print(r)
        (args.out / f"{start}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=2) + "\n"
        )
    if args.replay:
        assert len(logs) == len(calls)


run()
