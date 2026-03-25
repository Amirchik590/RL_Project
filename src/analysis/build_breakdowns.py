from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.analysis.build_plots import plot_breakdown_delta
from src.analysis.build_tables import EXPERIMENT_ORDER
from src.eval.qualitative_examples import load_prediction_records
from src.metrics.self_correction_metrics import aggregate_metrics
from src.utils.io import ensure_dir


def _table_text(df: pd.DataFrame, empty_fallback: str) -> str:
    if df.empty:
        return empty_fallback
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def _load_predictions(root: Path, experiment: str) -> list | None:
    path = root / experiment / "predictions.jsonl"
    if not path.exists():
        return None
    return load_prediction_records(path)


def _build_group_rows(root: Path, group_key: str) -> pd.DataFrame:
    rows: list[dict] = []
    for experiment in EXPERIMENT_ORDER:
        records = _load_predictions(root, experiment)
        if not records:
            continue
        groups: dict[str, list] = {}
        for record in records:
            value = getattr(record, group_key) or "unknown"
            groups.setdefault(str(value), []).append(record)
        for group_value, group_records in sorted(groups.items(), key=lambda item: item[0]):
            metrics = aggregate_metrics(group_records)
            rows.append(
                {
                    "experiment": experiment,
                    group_key: group_value,
                    "count": metrics["count"],
                    "acc_t1": metrics["acc_t1"],
                    "acc_t2": metrics["acc_t2"],
                    "delta_t1_t2": metrics["delta_t1_t2"],
                    "incorrect_to_correct_rate": metrics["incorrect_to_correct_rate"],
                    "correct_to_incorrect_rate": metrics["correct_to_incorrect_rate"],
                    "answer_changed_rate": metrics["answer_changed_rate"],
                    "identical_output_rate": metrics["identical_output_rate"],
                }
            )
    return pd.DataFrame(rows)


def build_breakdowns(root: Path) -> None:
    summary_dir = ensure_dir(root / "summary")

    level_df = _build_group_rows(root, "level")
    subject_df = _build_group_rows(root, "subject")

    level_df.to_csv(summary_dir / "level_breakdown.csv", index=False)
    subject_df.to_csv(summary_dir / "subject_breakdown.csv", index=False)
    (summary_dir / "level_breakdown.md").write_text(_table_text(level_df, "No level breakdown available.\n"))
    (summary_dir / "subject_breakdown.md").write_text(_table_text(subject_df, "No subject breakdown available.\n"))

    plot_breakdown_delta(level_df, "level", summary_dir / "level_breakdown_delta.png")
    plot_breakdown_delta(subject_df, "subject", summary_dir / "subject_breakdown_delta.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    build_breakdowns(Path(args.root))


if __name__ == "__main__":
    main()
