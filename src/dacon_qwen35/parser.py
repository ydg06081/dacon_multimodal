from __future__ import annotations

import re
from typing import Final

from dacon_qwen35.errors import LabelParseError
from dacon_qwen35.records import AnswerOptions, Label

SPACES_RE: Final = re.compile(r"\s+")
LABEL_PREFIX_RE: Final = re.compile(r"^(\d+)\s*[:.)]")
MIN_WRAPPED_TEXT_LENGTH: Final = 2
WRAPPING_QUOTES: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ('"', '"'),
        ("'", "'"),
        ("`", "`"),
    },
)


def parse_generation(raw_text: str, answers: AnswerOptions) -> Label:
    label = _parse_leading_label(raw_text, len(answers.values))
    if label is not None:
        return label

    cleaned = _normalize_answer_text(raw_text)
    matches = [
        Label(index)
        for index, answer in enumerate(answers.values)
        if _normalize_answer_text(answer) == cleaned
    ]

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        msg = f"model output matched multiple answer options: {raw_text[:200]}"
        raise LabelParseError(msg)

    msg = f"model output did not match an answer option: {raw_text[:200]}"
    raise LabelParseError(msg)


def _parse_leading_label(raw_text: str, option_count: int) -> Label | None:
    # The prompt asks for a bare option number, so a leading "0/1/2" (optionally
    # followed by a ":", ".", or ")" separator) is the primary, paraphrase-proof
    # signal and takes precedence over verbatim option-text matching.
    cleaned = _strip_wrapping_quotes(raw_text.strip()).strip()
    candidate = _leading_label_value(cleaned)
    if candidate is not None and 0 <= candidate < option_count:
        return Label(candidate)
    return None


def _leading_label_value(cleaned: str) -> int | None:
    if cleaned.isdigit():
        return int(cleaned)
    match = LABEL_PREFIX_RE.match(cleaned)
    if match is not None:
        return int(match.group(1))
    return None


def _normalize_answer_text(text: str) -> str:
    return SPACES_RE.sub(" ", _strip_wrapping_quotes(text.strip())).strip()


def _strip_wrapping_quotes(text: str) -> str:
    if len(text) < MIN_WRAPPED_TEXT_LENGTH:
        return text
    if (text[0], text[-1]) in WRAPPING_QUOTES:
        return text[1:-1].strip()
    return text
