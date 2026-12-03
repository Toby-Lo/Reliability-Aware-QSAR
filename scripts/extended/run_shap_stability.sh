#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PYTHON=${PYTHON:-python}
"$PYTHON" scripts/revision/R16_shap_stability.py --seeds 4,9,26,123,256,999,2026,12345,26535,31415 --background-n 100 --background-seed 42 --nsamples auto --l1-reg 'num_features(10)' --output results/revision/additional_tables/shap_stability "$@"
