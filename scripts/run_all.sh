#!/usr/bin/env bash
# Train and evaluate all twelve models from Table 3.
set -euo pipefail
DATA=${DATA:-data/reddit}
python scripts/analyze.py --data "$DATA"
python scripts/run.py --family ml --data "$DATA"
python scripts/run.py --family dl --data "$DATA"
python scripts/run.py --family tl --data "$DATA"
