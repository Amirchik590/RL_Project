from src.rewards.math_answer_normalizer import extract_final_answer, normalize_exact_answer, parse_answer


def test_extract_final_answer_prefers_template():
    text = "work\nFinal Answer: The final answer is 42. I hope it is correct."
    raw, source = extract_final_answer(text)
    assert raw == "42"
    assert source == "final_answer"


def test_extract_boxed_answer():
    text = "We get x=1 so \\boxed{\\frac{1}{2}}"
    raw, source = extract_final_answer(text)
    assert raw == "\\frac{1}{2}"
    assert source == "boxed"


def test_normalize_fraction():
    assert normalize_exact_answer("\\frac{2}{4}") == "(2)/(4)"


def test_parse_symbolic():
    parsed = parse_answer("Final Answer: The final answer is {2/4}. I hope it is correct.")
    assert parsed.normalized_exact == "(2)/(4)"
    assert parsed.normalized_symbolic == "1/2"


def test_parse_markdown_final_answer():
    parsed = parse_answer("**Final Answer: The final answer is 78 inches.**")
    assert parsed.raw_extracted == "78 inches"
    assert parsed.normalized_exact == "78 inches"
