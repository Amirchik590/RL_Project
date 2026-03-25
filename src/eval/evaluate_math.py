from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from src.data.load_math import load_all_math_subjects
from src.metrics.self_correction_metrics import aggregate_metrics, finalize_record
from src.models.load_model import load_model_bundle
from src.rewards.math_reward import compute_math_reward
from src.rl.rollout import build_turn1_prompt_text, build_turn2_prompt_text, generate_text_batch
from src.utils.config import ExperimentConfig
from src.utils.io import ensure_dir, read_json, write_json, write_jsonl, write_yaml
from src.utils.logging_utils import configure_logging
from src.utils.run_metadata import append_run_manifest, build_run_manifest_entry
from src.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


@dataclass
class EvaluationOutputs:
    metrics: dict
    predictions: list[dict]
    actual_model_name: str
    used_smoke_fallback: bool


def _load_eval_examples(cfg: ExperimentConfig) -> list[dict]:
    manifest_path = cfg.data.debug_manifest if cfg.data.use_debug_split else cfg.data.split_manifest
    manifest = read_json(manifest_path)
    eval_ids = manifest["debug"]["test_ids"] if cfg.data.use_debug_split else manifest["full"]["heldout_eval_ids"]
    ds = load_all_math_subjects()
    by_id = {row["problem_id"]: row for row in ds["test"]}
    examples = [by_id[pid] for pid in eval_ids]
    if cfg.data.eval_limit:
        examples = examples[: cfg.data.eval_limit]
    return examples


def run_evaluation(
    cfg: ExperimentConfig,
    *,
    checkpoint_name: str = "base",
    adapter_checkpoint: str | None = None,
) -> EvaluationOutputs:
    set_seed(cfg.experiment.seed)
    bundle = load_model_bundle(cfg, for_training=False, adapter_checkpoint=adapter_checkpoint)
    examples = _load_eval_examples(cfg)
    records = []

    for example in examples:
        turn1_prompt = build_turn1_prompt_text(bundle.tokenizer, example["problem"])
        gen1 = generate_text_batch(
            bundle.model,
            bundle.tokenizer,
            [turn1_prompt],
            max_new_tokens=cfg.train.max_new_tokens_eval,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
        )
        turn1_text = gen1.texts[0]

        turn2_prompt = build_turn2_prompt_text(bundle.tokenizer, example["problem"], turn1_text)
        gen2 = generate_text_batch(
            bundle.model,
            bundle.tokenizer,
            [turn2_prompt],
            max_new_tokens=cfg.train.max_new_tokens_eval,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
        )
        turn2_text = gen2.texts[0]

        reward1 = compute_math_reward(turn1_text, example["solution"])
        reward2 = compute_math_reward(turn2_text, example["solution"])
        record = finalize_record(
            problem_id=example["problem_id"],
            subject=example.get("subject"),
            level=example.get("level"),
            prompt=turn1_prompt,
            gold_answer=example["solution"],
            turn1_text=turn1_text,
            turn2_text=turn2_text,
            extracted_turn1_answer=reward1.parse.normalized_exact,
            extracted_turn2_answer=reward2.parse.normalized_exact,
            extracted_turn1_symbolic=reward1.parse.normalized_symbolic,
            extracted_turn2_symbolic=reward2.parse.normalized_symbolic,
            reward_t1=reward1.reward,
            reward_t2=reward2.reward,
            exact_match_t1=reward1.exact_match,
            exact_match_t2=reward2.exact_match,
            symbolic_match_t1=reward1.symbolic_match,
            symbolic_match_t2=reward2.symbolic_match,
            model_name=bundle.model_name,
            checkpoint_name=checkpoint_name,
            decode_settings={"mode": "greedy", "temperature": 0.0},
            seed=cfg.experiment.seed,
            turn1_num_tokens=gen1.response_lengths[0],
            turn2_num_tokens=gen2.response_lengths[0],
        )
        records.append(record)

    return EvaluationOutputs(
        metrics=aggregate_metrics(records),
        predictions=[record.to_dict() for record in records],
        actual_model_name=bundle.model_name,
        used_smoke_fallback=bundle.used_smoke_fallback,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter-checkpoint", default=None)
    args = parser.parse_args()

    configure_logging()
    cfg = ExperimentConfig.from_yaml(args.config)
    out_dir = ensure_dir(Path(cfg.outputs.root_dir) / cfg.experiment.name)
    result = run_evaluation(
        cfg,
        checkpoint_name="base" if not args.adapter_checkpoint else "adapter",
        adapter_checkpoint=args.adapter_checkpoint,
    )
    write_json(out_dir / "metrics.json", result.metrics)
    write_jsonl(out_dir / "predictions.jsonl", result.predictions)
    write_yaml(out_dir / "config_resolved.yaml", cfg.to_dict())
    deviations = ["Evaluation only run"] if args.adapter_checkpoint is None else ["Evaluation with adapter checkpoint"]
    if result.used_smoke_fallback:
        deviations.append("Gemma access unavailable; used smoke fallback model for infrastructure validation")
    if "pilot" in cfg.experiment.tags:
        deviations.append("Pilot-scale evaluation budget used for single-GPU feasibility")
    append_run_manifest(
        cfg.outputs.root_dir,
        build_run_manifest_entry(
            experiment_name=cfg.experiment.name,
            command=sys.argv,
            model_name=result.actual_model_name,
            seed=cfg.experiment.seed,
            deviations=deviations,
        ),
    )
    LOGGER.info("Saved evaluation outputs to %s", out_dir)


if __name__ == "__main__":
    main()
