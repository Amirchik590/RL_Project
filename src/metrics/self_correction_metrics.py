from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Iterable

from src.utils.text import simple_edit_distance


@dataclass
class PredictionRecord:
    problem_id: str
    subject: str | None
    level: str | None
    prompt: str
    gold_answer: str
    turn1_text: str
    turn2_text: str
    extracted_turn1_answer: str | None
    extracted_turn2_answer: str | None
    reward_t1: int
    reward_t2: int
    transition_type: str
    final_answer_changed: bool
    model_name: str
    checkpoint_name: str
    decode_settings: dict
    seed: int
    extracted_turn1_symbolic: str | None = None
    extracted_turn2_symbolic: str | None = None
    exact_match_t1: bool = False
    exact_match_t2: bool = False
    symbolic_match_t1: bool = False
    symbolic_match_t2: bool = False
    turn1_num_tokens: int | None = None
    turn2_num_tokens: int | None = None
    answer_edit_distance: int | None = None
    full_text_edit_distance: int | None = None
    turn2_identical_to_turn1: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def classify_transition(reward_t1: int, reward_t2: int) -> str:
    if reward_t1 == 0 and reward_t2 == 1:
        return "i2c"
    if reward_t1 == 1 and reward_t2 == 0:
        return "c2i"
    if reward_t1 == 1 and reward_t2 == 1:
        return "c2c"
    return "i2i"


def finalize_record(
    *,
    problem_id: str,
    subject: str | None,
    level: str | None,
    prompt: str,
    gold_answer: str,
    turn1_text: str,
    turn2_text: str,
    extracted_turn1_answer: str | None,
    extracted_turn2_answer: str | None,
    extracted_turn1_symbolic: str | None,
    extracted_turn2_symbolic: str | None,
    reward_t1: int,
    reward_t2: int,
    exact_match_t1: bool,
    exact_match_t2: bool,
    symbolic_match_t1: bool,
    symbolic_match_t2: bool,
    model_name: str,
    checkpoint_name: str,
    decode_settings: dict,
    seed: int,
    turn1_num_tokens: int | None = None,
    turn2_num_tokens: int | None = None,
) -> PredictionRecord:
    changed = (extracted_turn1_answer or "") != (extracted_turn2_answer or "")
    return PredictionRecord(
        problem_id=problem_id,
        subject=subject,
        level=level,
        prompt=prompt,
        gold_answer=gold_answer,
        turn1_text=turn1_text,
        turn2_text=turn2_text,
        extracted_turn1_answer=extracted_turn1_answer,
        extracted_turn2_answer=extracted_turn2_answer,
        reward_t1=reward_t1,
        reward_t2=reward_t2,
        transition_type=classify_transition(reward_t1, reward_t2),
        final_answer_changed=changed,
        model_name=model_name,
        checkpoint_name=checkpoint_name,
        decode_settings=decode_settings,
        seed=seed,
        extracted_turn1_symbolic=extracted_turn1_symbolic,
        extracted_turn2_symbolic=extracted_turn2_symbolic,
        exact_match_t1=exact_match_t1,
        exact_match_t2=exact_match_t2,
        symbolic_match_t1=symbolic_match_t1,
        symbolic_match_t2=symbolic_match_t2,
        turn1_num_tokens=turn1_num_tokens,
        turn2_num_tokens=turn2_num_tokens,
        answer_edit_distance=simple_edit_distance(extracted_turn1_answer or "", extracted_turn2_answer or ""),
        full_text_edit_distance=simple_edit_distance(turn1_text, turn2_text),
        turn2_identical_to_turn1=turn1_text == turn2_text,
    )


def aggregate_metrics(records: Iterable[PredictionRecord]) -> dict:
    rows = list(records)
    n = len(rows)
    if n == 0:
        return {
            "count": 0,
            "acc_t1": 0.0,
            "acc_t2": 0.0,
            "delta_t1_t2": 0.0,
            "incorrect_to_correct_rate": 0.0,
            "correct_to_incorrect_rate": 0.0,
            "answer_changed_rate": 0.0,
            "mean_turn1_tokens": 0.0,
            "mean_turn2_tokens": 0.0,
            "mean_answer_edit_distance": 0.0,
            "mean_full_text_edit_distance": 0.0,
            "identical_output_rate": 0.0,
            "exact_match_official_metric": True,
        }

    acc_t1 = mean(row.reward_t1 for row in rows)
    acc_t2 = mean(row.reward_t2 for row in rows)
    i2c = mean(1 if row.transition_type == "i2c" else 0 for row in rows)
    c2i = mean(1 if row.transition_type == "c2i" else 0 for row in rows)
    changed = mean(1 if row.final_answer_changed else 0 for row in rows)
    t1_tokens = mean((row.turn1_num_tokens or 0) for row in rows)
    t2_tokens = mean((row.turn2_num_tokens or 0) for row in rows)
    ans_edit = mean((row.answer_edit_distance or 0) for row in rows)
    txt_edit = mean((row.full_text_edit_distance or 0) for row in rows)
    identical = mean(1 if row.turn2_identical_to_turn1 else 0 for row in rows)
    symbolic_t1 = mean(1 if row.symbolic_match_t1 else 0 for row in rows)
    symbolic_t2 = mean(1 if row.symbolic_match_t2 else 0 for row in rows)

    return {
        "count": n,
        "acc_t1": acc_t1,
        "acc_t2": acc_t2,
        "delta_t1_t2": acc_t2 - acc_t1,
        "incorrect_to_correct_rate": i2c,
        "correct_to_incorrect_rate": c2i,
        "answer_changed_rate": changed,
        "mean_turn1_tokens": t1_tokens,
        "mean_turn2_tokens": t2_tokens,
        "mean_answer_edit_distance": ans_edit,
        "mean_full_text_edit_distance": txt_edit,
        "identical_output_rate": identical,
        "symbolic_acc_t1": symbolic_t1,
        "symbolic_acc_t2": symbolic_t2,
        "exact_match_official_metric": True,
    }
