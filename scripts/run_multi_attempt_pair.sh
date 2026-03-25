#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
$PYTHON -m src.eval.evaluate_multi_attempt --config configs/exp_multi_attempt_base.yaml --num-attempts 5
$PYTHON -m src.eval.evaluate_multi_attempt --config configs/exp_multi_attempt_full_score.yaml --adapter-checkpoint outputs/exp_full_score/checkpoint_best --num-attempts 5
$PYTHON -m src.analysis.build_report_assets --root outputs_full500
