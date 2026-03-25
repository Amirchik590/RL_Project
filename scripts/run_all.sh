#!/usr/bin/env bash
set -euo pipefail

bash scripts/run_debug.sh
bash scripts/run_base_eval.sh
bash scripts/run_full_score.sh
bash scripts/run_no_stage1.sh
bash scripts/run_no_reward_shaping.sh
bash scripts/run_scaling.sh || true
python -m src.analysis.build_report_assets --root outputs
