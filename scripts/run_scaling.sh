#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
$PYTHON -m src.data.make_math500_split --config configs/exp_scaling.yaml
$PYTHON -m src.eval.inference_scaling --config configs/exp_scaling.yaml
