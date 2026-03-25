from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
import yaml

from src.analysis.build_plots import (
    plot_breakdown_delta,
    plot_ablation_delta,
    plot_collapse_diagnostics,
    plot_main_math_results,
    plot_multi_attempt_curve,
    plot_scaling_curve,
    plot_transition_breakdown,
)
from src.analysis.build_breakdowns import build_breakdowns
from src.analysis.build_tables import build_main_results, build_paper_comparison
from src.eval.qualitative_examples import build_examples_markdown, load_prediction_records
from src.utils.io import ensure_dir, read_json


def _table_text(df: pd.DataFrame, empty_fallback: str) -> str:
    if df.empty:
        return empty_fallback
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def _load_run_manifest(root: Path) -> dict[str, dict]:
    path = root / "summary" / "run_manifest.json"
    if not path.exists():
        return {}
    payload = read_json(path)
    rows = payload if isinstance(payload, list) else [payload]
    return {row["experiment_name"]: row for row in rows}


def _smoke_status(root: Path) -> tuple[bool, str]:
    manifest = _load_run_manifest(root)
    relevant = [
        manifest.get("exp_eval_base"),
        manifest.get("exp_full_score:stage2"),
        manifest.get("exp_no_stage1:stage2"),
        manifest.get("exp_no_reward_shaping:stage2"),
    ]
    relevant = [row for row in relevant if row]
    if not relevant:
        return False, ""

    smoke_only = any(
        any("smoke fallback" in deviation.lower() or "gemma access unavailable" in deviation.lower() for deviation in row.get("deviations", []))
        or not str(row.get("model_name", "")).startswith("google/gemma")
        for row in relevant
    )
    if not smoke_only:
        return False, ""

    models = sorted({row.get("model_name", "unknown") for row in relevant})
    note = (
        "Current completed experiment outputs are smoke-only infrastructure-validation runs, not real Gemma "
        "reproduction runs. The environment could not access the gated Gemma weights, so the executed runs used "
        f"fallback model(s): {', '.join(models)}."
    )
    return True, note


def _pilot_status(root: Path) -> tuple[bool, str]:
    pilot_experiments: list[str] = []
    for exp_name in ["exp_eval_base", "exp_full_score", "exp_no_stage1", "exp_no_reward_shaping"]:
        config_path = root / exp_name / "config_resolved.yaml"
        if not config_path.exists():
            continue
        payload = yaml.safe_load(config_path.read_text()) or {}
        tags = payload.get("experiment", {}).get("tags", []) or []
        if "pilot" in tags:
            pilot_experiments.append(exp_name)
    if not pilot_experiments:
        return False, ""
    note = (
        "Current completed real-Gemma results are pilot-scale runs rather than full paper-scale runs. "
        "They use reduced train/eval budgets and shorter decode lengths to fit the available single-GPU compute."
    )
    return True, note


def _qualitative_markdown(root: Path) -> str:
    pred_path = root / "exp_full_score" / "predictions.jsonl"
    if not pred_path.exists():
        return "# Qualitative Examples\n\nNo full SCoRe predictions available yet.\n"

    records = load_prediction_records(pred_path)
    comparison_path = root / "exp_no_stage1" / "predictions.jsonl"
    comparison_records = load_prediction_records(comparison_path) if comparison_path.exists() else None
    return build_examples_markdown(records, limit=10, comparison_records=comparison_records)


def _find_scaling_metrics_path(root: Path) -> Path | None:
    direct = root / "exp_scaling" / "scaling_metrics.json"
    if direct.exists():
        return direct

    candidates = sorted(root.glob("exp_scaling*/scaling_metrics.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if candidates:
        return candidates[0]
    return None


def _find_multi_attempt_metrics(root: Path) -> list[Path]:
    return sorted(root.glob("exp_multi_attempt*/multi_attempt_metrics.json"))


def _ordering_verdict(df: pd.DataFrame, *, smoke_only: bool) -> str:
    if smoke_only:
        return (
            "Qualitative ordering was not assessed on real Gemma runs because the completed outputs are "
            "smoke-only fallback runs used to validate the pipeline."
        )
    if df.empty:
        return "Ordering not evaluable because required experiment metrics are missing."

    rows = {row["experiment"]: row for _, row in df.iterrows()}
    needed = {"exp_eval_base", "exp_full_score", "exp_no_stage1", "exp_no_reward_shaping"}
    if not needed.issubset(rows):
        return "Ordering not evaluable because one or more required experiments are missing."

    full_delta = rows["exp_full_score"]["delta_t1_t2"]
    reproduced = (
        full_delta > rows["exp_eval_base"]["delta_t1_t2"]
        and full_delta > rows["exp_no_stage1"]["delta_t1_t2"]
        and full_delta > rows["exp_no_reward_shaping"]["delta_t1_t2"]
    )
    return (
        f"Qualitative ordering reproduced: {reproduced}. "
        f"Full SCoRe delta={full_delta:.4f}, "
        f"base delta={rows['exp_eval_base']['delta_t1_t2']:.4f}, "
        f"no-Stage-I delta={rows['exp_no_stage1']['delta_t1_t2']:.4f}, "
        f"no-reward-shaping delta={rows['exp_no_reward_shaping']['delta_t1_t2']:.4f}."
    )


def build_assets(root: Path) -> None:
    summary_dir = ensure_dir(root / "summary")
    report_dir = ensure_dir(Path("report"))
    presentation_dir = ensure_dir(Path("presentation"))
    presentation_fig_dir = ensure_dir(presentation_dir / "figures")

    smoke_only, smoke_note = _smoke_status(root)
    pilot_scale, pilot_note = _pilot_status(root)
    main_df = build_main_results(root)
    paper_df = build_paper_comparison(root)

    main_df.to_csv(summary_dir / "main_results.csv", index=False)
    paper_df.to_csv(summary_dir / "paper_vs_ours.csv", index=False)
    (summary_dir / "main_results.md").write_text(_table_text(main_df, "No results yet.\n"))
    (summary_dir / "paper_vs_ours.md").write_text(_table_text(paper_df, "No comparison yet.\n"))
    (summary_dir / "qualitative_examples.md").write_text(_qualitative_markdown(root))
    build_breakdowns(root)

    plot_main_math_results(main_df, summary_dir / "main_math_results.png")
    plot_ablation_delta(main_df, summary_dir / "ablation_delta.png")
    plot_transition_breakdown(main_df, summary_dir / "transition_breakdown.png")

    train_logs: dict[str, pd.DataFrame] = {}
    for exp_name in ["exp_full_score", "exp_no_stage1", "exp_no_reward_shaping"]:
        for candidate in [root / exp_name / "train_log.csv", root / exp_name / "stage1" / "train_log.csv"]:
            if candidate.exists():
                train_logs[f"{exp_name}:{candidate.parent.name}"] = pd.read_csv(candidate)
    plot_collapse_diagnostics(train_logs, summary_dir / "collapse_diagnostics.png")

    scaling_path = _find_scaling_metrics_path(root)
    if scaling_path and scaling_path.exists():
        scaling_df = pd.DataFrame(read_json(scaling_path))
        plot_scaling_curve(scaling_df, summary_dir / "scaling_curve.png")

    multi_attempt_rows: list[dict] = []
    for path in _find_multi_attempt_metrics(root):
        payload = read_json(path)
        experiment = path.parent.name
        for attempt_index, accuracy in enumerate(payload.get("attempt_accs", []), start=1):
            multi_attempt_rows.append({"experiment": experiment, "attempt": attempt_index, "accuracy": accuracy})
    if multi_attempt_rows:
        multi_attempt_df = pd.DataFrame(multi_attempt_rows)
        multi_attempt_df.to_csv(summary_dir / "multi_attempt_results.csv", index=False)
        (summary_dir / "multi_attempt_results.md").write_text(_table_text(multi_attempt_df, "No multi-attempt results.\n"))
        plot_multi_attempt_curve(multi_attempt_df, summary_dir / "multi_attempt_curve.png")

    deviation_text = [
        "This repo creates a deterministic approximation of the MATH500 split with seed 42. Any compute, environment, or model-access deviations are recorded in outputs/summary/run_manifest.json.",
    ]
    if smoke_note:
        deviation_text.append(smoke_note)
    if pilot_note:
        deviation_text.append(pilot_note)

    report_text = "\n".join(
        [
            "# SCoRe Reproduction Report",
            "",
            "## 1. Problem framing",
            "We reproduce SCoRe on MATH only, focusing on two-turn intrinsic self-correction.",
            "",
            "## 2. What SCoRe is",
            "SCoRe uses two-stage RL to teach a model to improve a second attempt without collapsing the first attempt into a non-correcting strategy.",
            "",
            "## 3. Our implementation choices",
            "We use a custom two-turn REINFORCE trainer with modular rollout, reward, and KL components.",
            "",
            "## 4. Deviations from the paper",
            "\n".join(deviation_text),
            "",
            "## 5. Experimental setup",
            "Default model is google/gemma-2-2b-it with LoRA by default and optional QLoRA.",
            "",
            "## 6. Main results",
            _table_text(main_df, "No main results available yet."),
            "",
            "## 7. Ablation results",
            _ordering_verdict(main_df, smoke_only=smoke_only),
            "",
            "## 8. Behavior-collapse diagnostics",
            "See outputs/summary/collapse_diagnostics.png and qualitative examples for edit and transition behavior.",
            "",
            "## 9. Comparison to official paper numbers",
            _table_text(paper_df, "No side-by-side comparison available yet."),
            "",
            "## 10. Limitations and next steps",
            "Real Gemma experiments require authenticated access to the gated model weights."
            if smoke_only
            else (
                "Main limitations are remaining compute and the deterministic, approximate MATH500 split."
                if not pilot_scale
                else "Main limitations are remaining compute, pilot-scale budgets, and the deterministic, approximate MATH500 split."
            ),
            "",
            "## Commands used",
            "See outputs/summary/run_manifest.json.",
            "",
        ]
    )
    (report_dir / "report.md").write_text(report_text)

    slide_outline = "\n".join(
        [
            "# Slide Outline",
            "",
            "1. Intrinsic self-correction and why it matters",
            "2. Why prompting alone is weak",
            "3. SCoRe Stage I",
            "4. SCoRe Stage II with reward shaping",
            "5. Official paper numbers",
            "6. Our setup and deviations",
            "7. E0/E1/E2/E3 results",
            "8. Behavior-collapse diagnostics",
            "9. Qualitative examples",
            "10. Practical takeaways and limitations",
        ]
    )
    (presentation_dir / "slide_outline.md").write_text(slide_outline)
    (presentation_dir / "video_outline_10min.md").write_text(slide_outline)

    talking_points = _ordering_verdict(main_df, smoke_only=smoke_only)
    if smoke_note:
        talking_points = f"{smoke_note}\n\n{talking_points}"
    (presentation_dir / "talking_points.md").write_text(talking_points)
    (presentation_dir / "one_slide_method_summary.md").write_text(
        "Stage I improves turn 2 while keeping turn 1 near the base model. Stage II optimizes both turns and shapes turn-2 reward with alpha*(r2-r1) to reward progress."
    )
    main_df.to_csv(presentation_dir / "results_table_for_slides.csv", index=False)
    (presentation_dir / "qualitative_examples_for_slides.md").write_text(_qualitative_markdown(root))

    for fig_name in [
        "main_math_results.png",
        "ablation_delta.png",
        "transition_breakdown.png",
        "collapse_diagnostics.png",
        "scaling_curve.png",
        "level_breakdown_delta.png",
        "subject_breakdown_delta.png",
        "multi_attempt_curve.png",
    ]:
        src = summary_dir / fig_name
        if src.exists():
            shutil.copy2(src, presentation_fig_dir / fig_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    build_assets(Path(args.root))


if __name__ == "__main__":
    main()
