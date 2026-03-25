#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
$PYTHON -m src.data.make_math500_split --config configs/exp_no_reward_shaping.yaml
$PYTHON -m src.rl.trainer_stage1 --config configs/exp_no_reward_shaping.yaml
$PYTHON -m src.rl.trainer_stage2 --config configs/exp_no_reward_shaping.yaml
