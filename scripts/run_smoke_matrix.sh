#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"

$PYTHON -m src.data.make_math500_split --config configs/exp_full_score_smoke.yaml
$PYTHON -m src.eval.evaluate_math --config configs/exp_eval_base_smoke.yaml
$PYTHON -m src.rl.trainer_stage1 --config configs/exp_full_score_smoke.yaml
$PYTHON -m src.rl.trainer_stage2 --config configs/exp_full_score_smoke.yaml
$PYTHON -m src.rl.trainer_stage2 --config configs/exp_no_stage1_smoke.yaml
$PYTHON -m src.rl.trainer_stage1 --config configs/exp_no_reward_shaping_smoke.yaml
$PYTHON -m src.rl.trainer_stage2 --config configs/exp_no_reward_shaping_smoke.yaml
$PYTHON -m src.analysis.build_report_assets --root outputs
