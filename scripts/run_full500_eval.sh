#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p outputs_full500/logs

run_eval() {
  local exp_name="$1"
  local config_path="$2"
  local adapter_checkpoint="${3:-}"
  local log_path="outputs_full500/logs/${exp_name}.log"

  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting ${exp_name}" | tee -a "$log_path"
  if [[ -n "$adapter_checkpoint" ]]; then
    python -m src.eval.evaluate_math --config "$config_path" --adapter-checkpoint "$adapter_checkpoint" 2>&1 | tee -a "$log_path"
  else
    python -m src.eval.evaluate_math --config "$config_path" 2>&1 | tee -a "$log_path"
  fi
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Finished ${exp_name}" | tee -a "$log_path"
}

run_eval "exp_eval_base" "configs/exp_eval_base_full500.yaml"
run_eval "exp_full_score" "configs/exp_full_score_full500.yaml" "outputs/exp_full_score/checkpoint_best"
run_eval "exp_no_stage1" "configs/exp_no_stage1_full500.yaml" "outputs/exp_no_stage1/checkpoint_best"
run_eval "exp_no_reward_shaping" "configs/exp_no_reward_shaping_full500.yaml" "outputs/exp_no_reward_shaping/checkpoint_best"

python -m src.analysis.build_report_assets --root outputs_full500
