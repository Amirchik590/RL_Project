from __future__ import annotations

import argparse
import random
from pathlib import Path

from src.data.load_math import load_all_math_subjects
from src.utils.config import ExperimentConfig
from src.utils.io import write_json
from src.utils.seed import set_seed


def build_split_manifest(seed: int = 42) -> dict:
    ds = load_all_math_subjects()
    train_ids = list(ds["train"]["problem_id"])
    test_ids = list(ds["test"]["problem_id"])

    rng = random.Random(seed)
    shuffled_test_ids = list(test_ids)
    rng.shuffle(shuffled_test_ids)

    train_extra = shuffled_test_ids[:4500]
    eval_ids = shuffled_test_ids[4500:]

    if len(eval_ids) != 500:
        raise ValueError(f"Expected 500 eval ids, got {len(eval_ids)}")

    debug_train = train_ids[:64]
    debug_val = shuffled_test_ids[:32]
    debug_test = shuffled_test_ids[32:64]

    return {
        "seed": seed,
        "dataset_name": "EleutherAI/hendrycks_math",
        "notes": [
            "This is a deterministic approximation of the paper's MATH500 split.",
            "4500 original test examples are moved into training; the remaining 500 are used for evaluation.",
        ],
        "full": {
            "base_train_ids": train_ids,
            "augmented_train_ids": train_ids + train_extra,
            "heldout_eval_ids": eval_ids,
        },
        "debug": {
            "train_ids": debug_train,
            "val_ids": debug_val,
            "test_ids": debug_test,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    seed = args.seed if args.seed is not None else cfg.experiment.seed
    set_seed(seed)
    manifest = build_split_manifest(seed=seed)

    full_path = Path("data_splits") / f"math500_seed_{seed}.json"
    debug_path = Path("data_splits") / f"debug_seed_{seed}.json"
    write_json(full_path, manifest)
    write_json(debug_path, {"seed": seed, "debug": manifest["debug"]})
    print(f"Wrote split manifests to {full_path} and {debug_path}")


if __name__ == "__main__":
    main()
