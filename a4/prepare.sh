#!/usr/bin/env bash
# Optional cold-cache preparation, in quant-fusion.
set -euo pipefail
source a4/env.sh
python experiments/download.py
python a1/data.py
python a1/prep.py
mkdir -p cache/a4/snapshot
cp a3/results/asof.json cache/a4/snapshot/
sed 's|output = Path("a3/results")|output = Path("cache/a4/snapshot")|' a3/data.py > cache/a4/snapshot/rebuild.py
grep -q 'output = Path("cache/a4/snapshot")' cache/a4/snapshot/rebuild.py
python cache/a4/snapshot/rebuild.py
cmp a3/results/data.csv cache/a4/snapshot/data.csv
