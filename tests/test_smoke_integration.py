from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from datasets import Dataset, DatasetDict

from src.data import make_math500_split
from src.eval import evaluate_math
from src.rl.rollout import GeneratedBatch


def _dummy_math_dataset() -> DatasetDict:
    train = Dataset.from_dict(
        {
            "problem": [f"train problem {i}" for i in range(100)],
            "level": ["Level 1"] * 100,
            "type": ["algebra"] * 100,
            "solution": ["Final Answer: The final answer is 0. I hope it is correct."] * 100,
            "subject": ["algebra"] * 100,
            "source_split": ["train"] * 100,
            "source_index": list(range(100)),
            "problem_id": [f"algebra/train/{i}" for i in range(100)],
        }
    )
    test = Dataset.from_dict(
        {
            "problem": [f"test problem {i}" for i in range(5000)],
            "level": ["Level 1"] * 5000,
            "type": ["algebra"] * 5000,
            "solution": ["Final Answer: The final answer is 0. I hope it is correct."] * 5000,
            "subject": ["algebra"] * 5000,
            "source_split": ["test"] * 5000,
            "source_index": list(range(5000)),
            "problem_id": [f"algebra/test/{i}" for i in range(5000)],
        }
    )
    return DatasetDict(train=train, test=test)


@dataclass
class DummyBundle:
    model: object
    tokenizer: object
    model_name: str
    used_smoke_fallback: bool = True


class DummyTokenizer:
    chat_template = None


def test_split_and_eval_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data_splits").mkdir()
    (tmp_path / "outputs").mkdir()

    dummy_ds = _dummy_math_dataset()
    monkeypatch.setattr(make_math500_split, "load_all_math_subjects", lambda: dummy_ds)
    monkeypatch.setattr(evaluate_math, "load_all_math_subjects", lambda: dummy_ds)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "experiment:",
                "  name: smoke_eval",
                "  seed: 42",
                "data:",
                "  split_manifest: data_splits/math500_seed_42.json",
                "  debug_manifest: data_splits/debug_seed_42.json",
                "  use_debug_split: true",
                "  eval_limit: 4",
                "model:",
                "  name_or_path: google/gemma-2-2b-it",
                "  use_smoke_model_if_gemma_unavailable: true",
                "adapter:",
                "  use_lora: false",
                "train:",
                "  max_new_tokens_eval: 16",
                "outputs:",
                "  root_dir: outputs",
            ]
        )
    )

    sys.argv = ["make_math500_split", "--config", str(config_path)]
    make_math500_split.main()

    def fake_load_model_bundle(cfg, for_training, adapter_checkpoint=None):
        return DummyBundle(model=object(), tokenizer=DummyTokenizer(), model_name="dummy")

    def fake_generate_text_batch(model, tokenizer, prompt_texts, max_new_tokens, do_sample, temperature, top_p):
        return GeneratedBatch(
            texts=["Final Answer: The final answer is 0. I hope it is correct."] * len(prompt_texts),
            input_ids=None,
            attention_mask=None,
            prompt_lengths=[1] * len(prompt_texts),
            response_lengths=[5] * len(prompt_texts),
            response_token_ids=None,
        )

    monkeypatch.setattr(evaluate_math, "load_model_bundle", fake_load_model_bundle)
    monkeypatch.setattr(evaluate_math, "generate_text_batch", fake_generate_text_batch)

    sys.argv = ["evaluate_math", "--config", str(config_path)]
    evaluate_math.main()

    out_dir = tmp_path / "outputs" / "smoke_eval"
    assert (tmp_path / "data_splits" / "math500_seed_42.json").exists()
    assert (tmp_path / "data_splits" / "debug_seed_42.json").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "predictions.jsonl").exists()
    assert (out_dir / "config_resolved.yaml").exists()
