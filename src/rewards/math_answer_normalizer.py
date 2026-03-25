from __future__ import annotations

import re
from dataclasses import dataclass

from sympy import SympifyError, sympify

from src.utils.text import normalize_whitespace

FINAL_ANSWER_RE = re.compile(
    r"Final Answer:\s*The final answer is\s*(.+?)(?:\.\s*I hope it is correct\.?\s*$|$)",
    flags=re.IGNORECASE | re.DOTALL,
)
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
FRAC_RE = re.compile(r"\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}")


@dataclass
class AnswerParseResult:
    raw_extracted: str | None
    normalized_exact: str | None
    normalized_symbolic: str | None
    extraction_source: str


def _strip_outer_braces(text: str) -> str:
    while len(text) >= 2 and text[0] == "{" and text[-1] == "}":
        text = text[1:-1].strip()
    return text


def _replace_frac(text: str) -> str:
    previous = None
    current = text
    while previous != current:
        previous = current
        current = FRAC_RE.sub(r"(\1)/(\2)", current)
    return current


def _extract_last_boxed(text: str) -> str | None:
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start == -1:
        return None
    i = start + len(marker)
    depth = 1
    chars: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars)
        chars.append(ch)
        i += 1
    return None


def _cleanup_latex(text: str) -> str:
    text = text.strip()
    text = text.strip("$")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\!", "")
    text = text.replace("\\,", "")
    text = text.replace("\\ ", " ")
    text = text.replace("\n", " ")
    text = _replace_frac(text)
    text = _strip_outer_braces(text)
    return normalize_whitespace(text)


def _strip_markdown_wrappers(text: str) -> str:
    current = text.strip()
    previous = None
    while previous != current:
        previous = current
        for marker in ("**", "__", "*", "_", "`"):
            if current.startswith(marker) and current.endswith(marker) and len(current) >= 2 * len(marker):
                current = current[len(marker) : -len(marker)].strip()
    return current


def _trim_trailing_punctuation(text: str) -> str:
    cleaned = _strip_markdown_wrappers(text)
    cleaned = cleaned.strip().strip(" \n\t\r.,;:!?'\"`*_")
    cleaned = _strip_markdown_wrappers(cleaned)
    return cleaned.strip()


def extract_final_answer(text: str) -> tuple[str | None, str]:
    match = FINAL_ANSWER_RE.search(text)
    if match:
        return _trim_trailing_punctuation(match.group(1)), "final_answer"

    boxed = _extract_last_boxed(text)
    if boxed:
        return _trim_trailing_punctuation(boxed), "boxed"

    answer_like = re.findall(r"(?:answer is|answer:)\s*(.+)", text, flags=re.IGNORECASE)
    if answer_like:
        return _trim_trailing_punctuation(answer_like[-1]), "answer_like"

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        return _trim_trailing_punctuation(lines[-1]), "last_line"
    return None, "missing"


def normalize_exact_answer(answer: str | None) -> str | None:
    if answer is None:
        return None
    text = _cleanup_latex(answer)
    if not text:
        return None
    text = re.sub(r"\s*=\s*", "=", text)
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s*/\s*", "/", text)
    text = text.replace(",", "")
    if re.fullmatch(r"[-+]?\d+/[-+]?\d+", text):
        num, den = text.split("/", maxsplit=1)
        text = f"({num})/({den})"

    numeric_candidate = text
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", numeric_candidate):
        if "." in numeric_candidate:
            numeric_candidate = numeric_candidate.rstrip("0").rstrip(".")
        return numeric_candidate

    return text


def normalize_symbolic_answer(answer: str | None) -> str | None:
    exact = normalize_exact_answer(answer)
    if exact is None:
        return None
    try:
        expr = sympify(exact)
    except (SympifyError, TypeError, ValueError):
        return exact
    return str(expr)


def parse_answer(text: str) -> AnswerParseResult:
    raw, source = extract_final_answer(text)
    return AnswerParseResult(
        raw_extracted=raw,
        normalized_exact=normalize_exact_answer(raw),
        normalized_symbolic=normalize_symbolic_answer(raw),
        extraction_source=source,
    )
