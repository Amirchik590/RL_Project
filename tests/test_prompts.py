from src.prompts.math_prompts import (
    MATH_SELF_CORRECTION_INSTRUCTION,
    MATH_ZERO_SHOT_PROMPT,
    build_multi_attempt_messages,
    build_turn1_user_message,
    build_turn2_messages,
)


def test_math_prompt_exact_prefix():
    assert MATH_ZERO_SHOT_PROMPT.startswith("You are a math expert.")
    assert 'Final Answer: The final answer is $answer$.' in MATH_ZERO_SHOT_PROMPT


def test_self_correction_prompt_exact_prefix():
    assert MATH_SELF_CORRECTION_INSTRUCTION.startswith("There might be an error in the solution above")
    assert "Only output the final solution!" in MATH_SELF_CORRECTION_INSTRUCTION


def test_turn_formatting():
    msg = build_turn1_user_message("2+2?")
    assert "Problem:\n2+2?" in msg
    messages = build_turn2_messages("2+2?", "bad answer")
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"
    assert messages[1]["content"] == "bad answer"


def test_multi_attempt_formatting():
    messages = build_multi_attempt_messages("2+2?", ["bad answer", "still bad"])
    assert messages[0]["role"] == "user"
    assert messages[1] == {"role": "assistant", "content": "bad answer"}
    assert messages[2]["role"] == "user"
    assert messages[3] == {"role": "assistant", "content": "still bad"}
    assert messages[4]["role"] == "user"
    assert messages[2]["content"] == MATH_SELF_CORRECTION_INSTRUCTION
    assert messages[4]["content"] == MATH_SELF_CORRECTION_INSTRUCTION
