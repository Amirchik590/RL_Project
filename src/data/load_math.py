from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset

SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


@dataclass
class MathExample:
    problem_id: str
    problem: str
    solution: str
    subject: str
    level: str | None
    type: str | None
    source_split: str
    source_index: int


def _annotate_subject(subject: str, split_name: str, dataset: Dataset) -> Dataset:
    def add_fields(example: dict, idx: int) -> dict:
        example = dict(example)
        example["subject"] = subject
        example["source_split"] = split_name
        example["source_index"] = idx
        example["problem_id"] = f"{subject}/{split_name}/{idx}"
        return example

    return dataset.map(add_fields, with_indices=True)


def load_all_math_subjects(dataset_name: str = "EleutherAI/hendrycks_math") -> DatasetDict:
    train_parts = []
    test_parts = []
    for subject in SUBJECTS:
        ds = load_dataset(dataset_name, subject)
        train_parts.append(_annotate_subject(subject, "train", ds["train"]))
        test_parts.append(_annotate_subject(subject, "test", ds["test"]))
    return DatasetDict(
        train=concatenate_datasets(train_parts),
        test=concatenate_datasets(test_parts),
    )


def dataset_to_examples(dataset: Dataset) -> list[MathExample]:
    return [
        MathExample(
            problem_id=row["problem_id"],
            problem=row["problem"],
            solution=row["solution"],
            subject=row["subject"],
            level=row.get("level"),
            type=row.get("type"),
            source_split=row["source_split"],
            source_index=row["source_index"],
        )
        for row in dataset
    ]


def filter_by_problem_ids(dataset: Dataset, problem_ids: Iterable[str]) -> Dataset:
    problem_id_set = set(problem_ids)
    return dataset.filter(lambda x: x["problem_id"] in problem_id_set)
