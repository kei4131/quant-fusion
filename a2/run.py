"""From quant-fusion. Set A2_FORCE=1 to train every model from scratch."""

from pathlib import Path
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

os.environ["PYTHONPATH"] = os.pathsep.join(
    [
        "a2",
        "../quant-ai/a2",
        "../quant-math/a2",
        "a1",
        "src",
        "../quant-ai/a1",
        "../quant-ai/src",
        "../quant-math/a1",
        "../quant-math/src",
        os.getenv("PYTHONPATH", ""),
    ]
)
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
ai = "../quant-ai/a2/"


def call(line):
    start = time.perf_counter()
    subprocess.run([sys.executable, *line.split()], check=True)
    print(line, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    for script in [
        "experiments/download.py",
        "a1/data.py",
        "a1/prep.py",
        "a2/ticks.py",
    ]:
        call(script)
    jobs = [
        ai + "search.py " + m
        for m in ["T128", "T64", "T32", "random", "pg", "evolve", "gru"]
    ] + [ai + "anchor.py " + m for m in ["T32", "pg", "random"]]
    with ThreadPoolExecutor(1 if os.getenv("A2_DEVICE") == "cuda" else 3) as executor:
        list(executor.map(call, jobs))
    for script in [
        ai + "economic.py",
        ai + "anchored_eval.py",
        "a2/study.py",
        "a2/candidates.py",
        "a2/ablation.py",
        "a2/perp.py",
        "a2/allocate.py",
        "a2/verify.py",
    ]:
        call(script)
