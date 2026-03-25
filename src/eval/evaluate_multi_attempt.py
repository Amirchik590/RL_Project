from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.data.load_math import load_all_math_subjects
from src.models.load_model import load_model_bundle
from src.rewards.math_reward import compute_math_reward
from src.rl.rollout import build_multi_attempt_prompt_text, generate_text_batch
from src.utils.config import ExperimentConfig
from src.utils.io import ensure_dir, read_json, write_json, write_jsonl, write_yaml
from src.utils.logging_utils import configure_logging
from src.utils.run_metadata import append_run_manifest, build_run_manifest_entry
from src.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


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


def _aggregate_attempt_metrics(rows: list[dict], num_attempts: int) -> dict:
    if not rows:
        return {"count": 0, "num_attempts": num_attempts, "attempt_accs": [], "delta_first_to_last": 0.0}
    attempt_accs: list[float] = []
    for attempt_index in range(num_attempts):
        rewards = [row["attempt_rewards"][attempt_index] for row in rows]
        attempt_accs.append(sum(rewards) / len(rewards))
    return {
        "count": len(rows),
        "num_attempts": num_attempts,
        "attempt_accs": attempt_accs,
        "delta_first_to_last": attempt_accs[-1] - attempt_accs[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter-checkpoint", default=None)
    parser.add_argument("--num-attempts", type=int, default=5)
    args = parser.parse_args()

    configure_logging()
    cfg = ExperimentConfig.from_yaml(args.config)
    set_seed(cfg.experiment.seed)
    bundle = load_model_bundle(cfg, for_training=False, adapter_checkpoint=args.adapter_checkpoint)
    examples = _load_eval_examples(cfg)

    rows: list[dict] = []
    for example in examples:
        attempt_texts: list[str] = []
        attempt_answers: list[str | None] = []
        attempt_rewards: list[int] = []
        attempt_symbolic: list[str | None] = []
        attempt_exact_matches: list[bool] = []
        attempt_symbolic_matches: list[bool] = []
        attempt_token_lengths: list[int] = []

        for _ in range(args.num_attempts):
            prompt = build_multi_attempt_prompt_text(bundle.tokenizer, example["problem"], attempt_texts)
            generation = generate_text_batch(
                bundle.model,
                bundle.tokenizer,
                [prompt],
                max_new_tokens=cfg.train.max_new_tokens_eval,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
            )
            text = generation.texts[0]
            reward = compute_math_reward(text, example["solution"])
            attempt_texts.append(text)
            attempt_answers.append(reward.parse.normalized_exact)
            attempt_symbolic.append(reward.parse.normalized_symbolic)
            attempt_rewards.append(reward.reward)
            attempt_exact_matches.append(reward.exact_match)
            attempt_symbolic_matches.append(reward.symbolic_match)
            attempt_token_lengths.append(generation.response_lengths[0])

        rows.append(
            {
                "problem_id": example["problem_id"],
                "subject": example.get("subject"),
                "level": example.get("level"),
                "gold_answer": example["solution"],
                "attempt_texts": attempt_texts,
                "attempt_answers": attempt_answers,
                "attempt_symbolic_answers": attempt_symbolic,
                "attempt_rewards": attempt_rewards,
                "attempt_exact_matches": attempt_exact_matches,
                "attempt_symbolic_matches": attempt_symbolic_matches,
                "attempt_token_lengths": attempt_token_lengths,
                "model_name": bundle.model_name,
                "checkpoint_name": "base" if not args.adapter_checkpoint else Path(args.adapter_checkpoint).name,
                "seed": cfg.experiment.seed,
            }
        )

    out_dir = ensure_dir(Path(cfg.outputs.root_dir) / cfg.experiment.name)
    metrics = _aggregate_attempt_metrics(rows, args.num_attempts)
    metrics["decode_settings"] = {"mode": "greedy", "temperature": 0.0}
    write_json(out_dir / "multi_attempt_metrics.json", metrics)
    write_jsonl(out_dir / "multi_attempt_predictions.jsonl", rows)
    write_yaml(out_dir / "config_resolved.yaml", cfg.to_dict())
    append_run_manifest(
        cfg.outputs.root_dir,
        build_run_manifest_entry(
            experiment_name=cfg.experiment.name,
            command=sys.argv,
            model_name=bundle.model_name,
            seed=cfg.experiment.seed,
            deviations=[
                f"Multi-attempt evaluation with {args.num_attempts} greedy attempts",
                f"Evaluated on {len(examples)} held-out examples",
                *(
                    [f"Loaded adapter checkpoint: {args.adapter_checkpoint}"]
                    if args.adapter_checkpoint
                    else ["Multi-attempt run uses the base model without an adapter checkpoint"]
                ),
            ],
        ),
    )
    LOGGER.info("Saved multi-attempt outputs to %s", out_dir)


if __name__ == "__main__":
    main()
