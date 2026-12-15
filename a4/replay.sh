#!/usr/bin/env bash
set -euo pipefail
source a4/env.sh
mkdir -p cache/a4
python a4/history.py
python a4/streams.py
python a4/run.py
python a4/second.py
python a4/fixed.py
python a4/support.py
python a4/thin.py
python ../quant-math/a4/attribution.py
python a4/verify.py
