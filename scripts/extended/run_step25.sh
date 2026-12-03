#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PYTHON=${PYTHON:-python}
OUT=results/revision/additional_tables/shap_step25_rerun
mkdir -p "$OUT"
"$PYTHON" -c 'import json,sys,inspect,shap,numpy,pandas,sklearn; print(json.dumps({"python":sys.version,"shap":shap.__version__,"numpy":numpy.__version__,"pandas":pandas.__version__,"sklearn":sklearn.__version__,"link":"KernelExplainer default; inspect installed signature","kernel_signature":str(inspect.signature(shap.KernelExplainer)),"shap_values_signature":str(inspect.signature(shap.KernelExplainer.shap_values)),"l1_reg":"not specified by step25; installed SHAP default","random_state":"42: background selection; coalition RNG is not explicitly seeded","nsamples":"auto"},indent=2))' > "$OUT/environment.json"
printf '%s\n' "$PYTHON scripts/qsar/step25_interpretations_kernel.py --run-dir results/qsar/qsar_ml_20260412_162829 --split-seed 12345 --models SVC --background-sampling-n 100 --explain-sampling-n 111 --random-state 42 --nsamples auto --output-dir $OUT" > "$OUT/command.txt"
"$PYTHON" scripts/qsar/step25_interpretations_kernel.py --run-dir results/qsar/qsar_ml_20260412_162829 --split-seed 12345 --models SVC --background-sampling-n 100 --explain-sampling-n 111 --random-state 42 --nsamples auto --output-dir "$OUT"
