#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
$PYTHON -m src.data.make_math500_split --config configs/exp_scaling_6h.yaml
$PYTHON -m src.eval.inference_scaling --config configs/exp_scaling_6h.yaml --adapter-checkpoint outputs/exp_full_score/checkpoint_best
$PYTHON -m src.analysis.build_report_assets --root outputs_full500
