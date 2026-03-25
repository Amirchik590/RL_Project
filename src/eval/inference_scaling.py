from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

from src.data.load_math import load_all_math_subjects
from src.models.load_model import load_model_bundle
from src.rewards.math_reward import compute_math_reward
from src.rl.rollout import build_turn1_prompt_text, build_turn2_prompt_text, generate_text_batch
from src.utils.config import ExperimentConfig
from src.utils.io import ensure_dir, read_json, write_json, write_yaml
from src.utils.run_metadata import append_run_manifest, build_run_manifest_entry
from src.utils.seed import set_seed


def _majority_vote(answers: list[str | None]) -> str | None:
    filtered = [answer for answer in answers if answer]
    if not filtered:
        return None
    return Counter(filtered).most_common(1)[0][0]


def _extract_normalized_answers(texts: list[str], gold_solution: str) -> list[str | None]:
    return [compute_math_reward(text, gold_solution).parse.normalized_exact for text in texts]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter-checkpoint", default=None)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    set_seed(cfg.experiment.seed)
    bundle = load_model_bundle(cfg, for_training=False, adapter_checkpoint=args.adapter_checkpoint)
    manifest = read_json(cfg.data.split_manifest)
    eval_ids = manifest["full"]["heldout_eval_ids"]
    ds = load_all_math_subjects()
    by_id = {row["problem_id"]: row for row in ds["test"]}
    examples = [by_id[pid] for pid in eval_ids[: (cfg.data.eval_limit or len(eval_ids))]]
    rows = []

    for k in cfg.decode.scaling_budgets_k:
        direct_correct = 0
        sequential_correct = 0
        for example in examples:
            prompt = build_turn1_prompt_text(bundle.tokenizer, example["problem"])
            direct_batch = generate_text_batch(
                bundle.model,
                bundle.tokenizer,
                [prompt] * (2 * k),
                max_new_tokens=cfg.train.max_new_tokens_eval,
                do_sample=True,
                temperature=cfg.decode.scaling_temperature,
                top_p=1.0,
            )
            direct_answers = _extract_normalized_answers(direct_batch.texts, example["solution"])

            turn1_batch = generate_text_batch(
                bundle.model,
                bundle.tokenizer,
                [prompt] * k,
                max_new_tokens=cfg.train.max_new_tokens_eval,
                do_sample=True,
                temperature=cfg.decode.scaling_temperature,
                top_p=1.0,
            )
            sequential_answers = _extract_normalized_answers(turn1_batch.texts, example["solution"])
            turn2_prompts = [
                build_turn2_prompt_text(bundle.tokenizer, example["problem"], turn1_text)
                for turn1_text in turn1_batch.texts
            ]
            turn2_batch = generate_text_batch(
                bundle.model,
                bundle.tokenizer,
                turn2_prompts,
                max_new_tokens=cfg.train.max_new_tokens_eval,
                do_sample=True,
                temperature=cfg.decode.scaling_temperature,
                top_p=1.0,
            )
            sequential_answers.extend(_extract_normalized_answers(turn2_batch.texts, example["solution"]))

            direct_vote = _majority_vote(direct_answers)
            sequential_vote = _majority_vote(sequential_answers)
            gold = compute_math_reward(example["solution"], example["solution"]).parse.normalized_exact
            direct_correct += int(direct_vote == gold and direct_vote is not None)
            sequential_correct += int(sequential_vote == gold and sequential_vote is not None)

        total = max(len(examples), 1)
        rows.append(
            {
                "K": k,
                "num_examples": total,
                "parallel_only_acc": direct_correct / total,
                "parallel_plus_self_correction_acc": sequential_correct / total,
            }
        )

    out_dir = ensure_dir(Path(cfg.outputs.root_dir) / cfg.experiment.name)
    write_json(out_dir / "scaling_metrics.json", rows)
    write_yaml(out_dir / "config_resolved.yaml", cfg.to_dict())
    append_run_manifest(
        cfg.outputs.root_dir,
        build_run_manifest_entry(
            experiment_name=cfg.experiment.name,
            command=sys.argv,
            model_name=bundle.model_name,
            seed=cfg.experiment.seed,
            deviations=[
                "Inference scaling run",
                f"Scaling evaluated on {len(examples)} held-out examples",
                *(
                    [f"Loaded adapter checkpoint: {args.adapter_checkpoint}"]
                    if args.adapter_checkpoint
                    else ["Scaling run uses the base model without an adapter checkpoint"]
                ),
            ],
        ),
    )


if __name__ == "__main__":
    main()
