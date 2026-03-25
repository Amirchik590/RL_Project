PYTHON ?= python

.PHONY: test split debug base full no-stage1 no-reward scaling assets

test:
	$(PYTHON) -m pytest -q

split:
	$(PYTHON) -m src.data.make_math500_split --config configs/base.yaml

debug:
	bash scripts/run_debug.sh

base:
	bash scripts/run_base_eval.sh

full:
	bash scripts/run_full_score.sh

no-stage1:
	bash scripts/run_no_stage1.sh

no-reward:
	bash scripts/run_no_reward_shaping.sh

scaling:
	bash scripts/run_scaling.sh

assets:
	$(PYTHON) -m src.analysis.build_report_assets --root outputs
