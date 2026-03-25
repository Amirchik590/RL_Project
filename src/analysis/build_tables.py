from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis.paper_reference_numbers import PAPER_REFERENCE_NUMBERS
from src.utils.io import read_json


EXPERIMENT_ORDER = [
    "exp_eval_base",
    "exp_full_score",
    "exp_no_stage1",
    "exp_no_reward_shaping",
]


def load_experiment_metrics(root: str | Path) -> pd.DataFrame:
    rows = []
    root = Path(root)
    for exp_name in EXPERIMENT_ORDER:
        metrics_path = root / exp_name / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = read_json(metrics_path)
        rows.append({"experiment": exp_name, **metrics})
    return pd.DataFrame(rows)


def build_main_results(root: str | Path) -> pd.DataFrame:
    return load_experiment_metrics(root)


def build_paper_comparison(root: str | Path) -> pd.DataFrame:
    ours = load_experiment_metrics(root)
    paper_rows = [
        {"experiment": "exp_eval_base", **PAPER_REFERENCE_NUMBERS["math_base"]},
        {"experiment": "exp_full_score", **PAPER_REFERENCE_NUMBERS["math_score"]},
        {"experiment": "exp_no_stage1", **PAPER_REFERENCE_NUMBERS["math_no_stage1"]},
        {"experiment": "exp_no_reward_shaping", **PAPER_REFERENCE_NUMBERS["math_no_reward_shaping"]},
    ]
    paper = pd.DataFrame(paper_rows)
    if ours.empty:
        return paper
    return paper.merge(ours, on="experiment", how="outer", suffixes=("_paper", "_ours"))
