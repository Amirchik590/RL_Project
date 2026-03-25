from __future__ import annotations

MATH_ZERO_SHOT_PROMPT = (
    "You are a math expert. When you respond, respond only with the Solution of the final "
    "Problem, thinking step by step. At the end of the Solution, when you give your final "
    'answer, write it in the form "Final Answer: The final answer is $answer$. I hope it is correct."'
)

MATH_SELF_CORRECTION_INSTRUCTION = (
    "There might be an error in the solution above because of lack of understanding of the question. "
    "Please correct the error, if any, and rewrite the solution. Only output the final solution! "
    'At the end of the Solution, when you give your final answer, write it in the form "Final Answer: '
    'The final answer is $answer$. I hope it is correct."'
)


def build_turn1_user_message(problem: str) -> str:
    return f"{MATH_ZERO_SHOT_PROMPT}\n\nProblem:\n{problem}"


def build_turn2_messages(problem: str, turn1_text: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": build_turn1_user_message(problem)},
        {"role": "assistant", "content": turn1_text},
        {"role": "user", "content": MATH_SELF_CORRECTION_INSTRUCTION},
    ]


def build_multi_attempt_messages(problem: str, prior_attempt_texts: list[str]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "user", "content": build_turn1_user_message(problem)}]
    for attempt_text in prior_attempt_texts:
        messages.append({"role": "assistant", "content": attempt_text})
        messages.append({"role": "user", "content": MATH_SELF_CORRECTION_INSTRUCTION})
    return messages
