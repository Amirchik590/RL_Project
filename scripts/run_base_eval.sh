#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
$PYTHON -m src.data.make_math500_split --config configs/exp_eval_base.yaml
$PYTHON -m src.eval.evaluate_math --config configs/exp_eval_base.yaml
