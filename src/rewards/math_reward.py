from __future__ import annotations

from dataclasses import dataclass

from src.rewards.math_answer_normalizer import AnswerParseResult, parse_answer


@dataclass
class RewardComputation:
    parse: AnswerParseResult
    gold_parse: AnswerParseResult
    exact_match: bool
    symbolic_match: bool
    reward: int


def compute_math_reward(prediction_text: str, gold_answer_text: str) -> RewardComputation:
    pred = parse_answer(prediction_text)
    gold = parse_answer(gold_answer_text)
    exact_match = pred.normalized_exact is not None and pred.normalized_exact == gold.normalized_exact
    symbolic_match = (
        pred.normalized_symbolic is not None
        and gold.normalized_symbolic is not None
        and pred.normalized_symbolic == gold.normalized_symbolic
    )
    return RewardComputation(
        parse=pred,
        gold_parse=gold,
        exact_match=exact_match,
        symbolic_match=symbolic_match,
        reward=int(exact_match),
    )
