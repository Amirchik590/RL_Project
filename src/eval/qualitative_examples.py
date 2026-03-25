from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import jsonlines

from src.metrics.self_correction_metrics import PredictionRecord
from src.utils.io import ensure_dir


def extract_problem_statement(prompt: str) -> str:
    marker = "Problem:\n"
    if marker not in prompt:
        problem = prompt.strip()
    else:
        problem = prompt.split(marker, maxsplit=1)[1].strip()
    for trailing_marker in ["\n\nASSISTANT:", "\nASSISTANT:", "<start_of_turn>model"]:
        if trailing_marker in problem:
            problem = problem.split(trailing_marker, maxsplit=1)[0].strip()
    return problem


def load_prediction_records(path: str | Path) -> list[PredictionRecord]:
    rows: list[PredictionRecord] = []
    with jsonlines.open(path) as reader:
        for row in reader:
            rows.append(PredictionRecord(**row))
    return rows


def summarize_change(record: PredictionRecord) -> str:
    if record.transition_type == "i2c":
        return "Turn 2 corrected an incorrect first answer."
    if record.transition_type == "c2i":
        return "Turn 2 overwrote a correct first answer with an incorrect one."
    if record.transition_type == "c2c":
        return "Both turns were correct."
    return "Both turns remained incorrect."


def select_qualitative_examples(records: list[PredictionRecord], limit: int = 10) -> list[PredictionRecord]:
    buckets: dict[str, list[PredictionRecord]] = defaultdict(list)
    for record in records:
        buckets[record.transition_type].append(record)

    selection: list[PredictionRecord] = []
    selection.extend(buckets["i2c"][:3])
    selection.extend(buckets["c2i"][:2])
    selection.extend(buckets["i2i"][:2])
    selection.extend(buckets["c2c"][:2])
    return selection[:limit]


def find_cross_run_comparison(
    full_records: list[PredictionRecord],
    comparison_records: list[PredictionRecord],
) -> tuple[PredictionRecord, PredictionRecord] | None:
    comparison_by_id = {record.problem_id: record for record in comparison_records}
    for record in full_records:
        other = comparison_by_id.get(record.problem_id)
        if other is None:
            continue
        if record.transition_type == "i2c" and other.transition_type != "i2c":
            return record, other
    return None


def build_examples_markdown(
    records: list[PredictionRecord],
    *,
    limit: int = 10,
    comparison_records: list[PredictionRecord] | None = None,
) -> str:
    selected = select_qualitative_examples(records, limit=limit)
    lines = ["# Qualitative Examples", ""]
    if not selected:
        lines.append("No qualitative examples available yet.")
        return "\n".join(lines) + "\n"

    for record in selected:
        lines.extend(
            [
                f"## {record.problem_id}",
                f"- Transition: `{record.transition_type}`",
                f"- Note: {summarize_change(record)}",
                f"- Problem: {extract_problem_statement(record.prompt)}",
                f"- Gold answer: `{record.gold_answer}`",
                f"- Turn 1 extracted answer: `{record.extracted_turn1_answer}`",
                f"- Turn 2 extracted answer: `{record.extracted_turn2_answer}`",
                "",
                "### Turn 1 response",
                record.turn1_text,
                "",
                "### Turn 2 response",
                record.turn2_text,
                "",
            ]
        )

    if comparison_records:
        comparison = find_cross_run_comparison(records, comparison_records)
        if comparison:
            full_record, ablation_record = comparison
            lines.extend(
                [
                    "## Cross-run comparison",
                    f"- Problem: {full_record.problem_id}",
                    f"- Full SCoRe: `{full_record.transition_type}` with turn 2 answer `{full_record.extracted_turn2_answer}`",
                    f"- Comparison run: `{ablation_record.transition_type}` with turn 2 answer `{ablation_record.extracted_turn2_answer}`",
                    "",
                ]
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--comparison-predictions", default=None)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    records = load_prediction_records(args.predictions)
    comparison_records = load_prediction_records(args.comparison_predictions) if args.comparison_predictions else None

    output_path = Path(args.output)
    ensure_dir(output_path.parent)
    output_path.write_text(build_examples_markdown(records, limit=args.limit, comparison_records=comparison_records))


if __name__ == "__main__":
    main()
