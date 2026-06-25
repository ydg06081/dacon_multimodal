from __future__ import annotations

import re
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from dacon_qwen35.errors import LabelParseError
from dacon_qwen35.records import VALID_LABELS, Label

JSON_LABEL_RE: Final = re.compile(r'"label"\s*:\s*([0-2])')
PLAIN_LABEL_RE: Final = re.compile(r"(?<!\d)([0-2])(?!\d)")


class LabelResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: int


def parse_generation(raw_text: str) -> Label:
    cleaned = raw_text.strip()
    try:
        response = LabelResponse.model_validate_json(cleaned)
        return _coerce_label(response.label, raw_text)
    except ValidationError:
        return _parse_with_regex(cleaned, raw_text)


def _parse_with_regex(cleaned: str, raw_text: str) -> Label:
    for pattern in (JSON_LABEL_RE, PLAIN_LABEL_RE):
        match = pattern.search(cleaned)
        if match is not None:
            return _coerce_label(int(match.group(1)), raw_text)
    msg = f"model output did not contain a parseable label: {raw_text[:200]}"
    raise LabelParseError(msg)


def _coerce_label(value: int, raw_text: str) -> Label:
    if value not in VALID_LABELS:
        msg = f"model output label outside 0,1,2: {raw_text[:200]}"
        raise LabelParseError(msg)
    return Label(value)
