"""Run from quant-fusion with a1/env.sh sourced. Keep local profiling output out of committed results."""

import subprocess, sys, time
from pathlib import Path

stages = [
    "experiments/download.py",
    "a1/data.py",
    "a1/prep.py",
    "../quant-ai/a1/train.py",
    "a1/eth.py",
    "a1/btc.py",
    "a1/sol.py",
    "a1/short.py",
    "a1/portfolio.py",
    "a1/check.py",
]
for stage in stages:
    start = time.monotonic()
    subprocess.run([sys.executable, stage], check=True)
    print(stage, round(time.monotonic() - start, 2), "wall seconds", flush=True)
