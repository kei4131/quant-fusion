#!/usr/bin/env bash
# Run in a disposable quant-fusion checkout. No keys, GUI or live adapters.
set -euo pipefail
export PYTHONHASHSEED=4131 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TRADER_REPLAY_SYMBOL TRADER_REPLAY_SOURCE TRADER_SNAPSHOT_DB
python a5/lock.py
bash a4/prepare.sh
python a5/common.py
replay_dir=$(mktemp -d cache/a5/replay.XXXXXXXX)
python a5/local.py --replay a5/results/B_plan.jsonl --max-calls 2 --out "$replay_dir"
cmp a5/results/B_partial.json "$replay_dir/partial.json"
cmp a5/results/B_plan.jsonl "$replay_dir/calls.jsonl"
python a5/stocks.py
python a5/levels.py
python a5/sr_score.py
python a5/pa.py
python a5/stability.py
python a5/gold.py
for asset in BTC ETH SOL; do python a5/trader.py "$asset"; done
python a5/guard.py
python a5/exit_test.py
python a5/cards_test.py
python a5/flow.py
python a5/lifecycle.py
python a5/engine_metrics.py
python a5/range_check.py
python a5/parallel.py
for model in original random A1 T32 T64 T128 pg evolve plain gold; do
  python a5/alpha.py "$model" 12
done
python a5/valuation.py
python a5/replace.py
for name in seed_4132 seed_4133; do python a5/alpha.py "$name" 12; done
python a5/valuation.py seed_4132 seed_4133
python a5/native.py
python a5/figure.py
python a5/check.py --cache
