#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
$PYTHON -m src.data.make_math500_split --config configs/exp_no_stage1.yaml
$PYTHON -m src.rl.trainer_stage2 --config configs/exp_no_stage1.yaml
