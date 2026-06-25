from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NewType

from pydantic import TypeAdapter, ValidationError

from dacon_qwen35.errors import DataContractError, SubmissionError

SampleId = NewType("SampleId", str)
Label = NewType("Label", int)

VALID_LABELS: Final[frozenset[int]] = frozenset({0, 1, 2})
ANSWER_COUNT: Final = 3
ANSWER_TUPLE_ADAPTER: Final[TypeAdapter[tuple[str, str, str]]] = TypeAdapter(
    tuple[str, str, str],
)
ANSWER_DICT_ADAPTER: Final[TypeAdapter[dict[str, str]]] = TypeAdapter(dict[str, str])


@dataclass(frozen=True, slots=True)
class AnswerOptions:
    values: tuple[str, str, str]

    def numbered_text(self) -> str:
        return "\n".join(f"{index}: {value}" for index, value in enumerate(self.values))


@dataclass(frozen=True, slots=True)
class CompetitionRow:
    sample_id: SampleId
    image_path: Path
    context: str
    question: str
    answers: AnswerOptions


def parse_label_value(raw: str) -> Label:
    try:
        value = int(raw)
    except ValueError as exc:
        msg = f"label must be an integer 0,1,2: {raw}"
        raise SubmissionError(msg) from exc
    if value not in VALID_LABELS:
        msg = f"label must be one of 0,1,2: {raw}"
        raise SubmissionError(msg)
    return Label(value)


def parse_answer_options(raw: str) -> AnswerOptions:
    try:
        return AnswerOptions(ANSWER_TUPLE_ADAPTER.validate_json(raw))
    except ValidationError:
        return _parse_answer_dict(raw)


def _parse_answer_dict(raw: str) -> AnswerOptions:
    try:
        data = ANSWER_DICT_ADAPTER.validate_json(raw)
    except ValidationError as exc:
        msg = f"answers must be JSON list or object with exactly 3 strings: {raw[:120]}"
        raise DataContractError(msg) from exc

    if len(data) != ANSWER_COUNT:
        msg = f"answers JSON object must contain exactly 3 entries: {raw[:120]}"
        raise DataContractError(msg)

    sorted_values = tuple(value for _key, value in sorted(data.items()))
    return AnswerOptions(ANSWER_TUPLE_ADAPTER.validate_python(sorted_values))


def read_competition_rows(data_dir: Path, limit: int | None = None) -> list[CompetitionRow]:
    test_csv = data_dir / "test.csv"
    if not test_csv.exists():
        msg = f"missing test.csv: {test_csv}"
        raise DataContractError(msg)

    rows: list[CompetitionRow] = []
    with test_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, raw_row in enumerate(reader):
            if limit is not None and index >= limit:
                break
            rows.append(_parse_row(data_dir, raw_row, index))
    return rows


def _parse_row(data_dir: Path, raw_row: dict[str, str | None], index: int) -> CompetitionRow:
    try:
        sample_id = _required(raw_row, "sample_id", index)
        image_path = _required(raw_row, "image_path", index)
        context = _required(raw_row, "context", index)
        question = _required(raw_row, "question", index)
        answers = _required(raw_row, "answers", index)
    except KeyError as exc:
        msg = f"missing required column {exc.args[0]!r} at row {index}"
        raise DataContractError(msg) from exc

    resolved_image = data_dir / image_path
    if not resolved_image.exists():
        msg = f"image_path does not exist at row {index}: {resolved_image}"
        raise DataContractError(msg)

    return CompetitionRow(
        sample_id=SampleId(sample_id),
        image_path=resolved_image,
        context=context,
        question=question,
        answers=parse_answer_options(answers),
    )


def _required(raw_row: dict[str, str | None], key: str, index: int) -> str:
    value = raw_row[key]
    if value is None or value.strip() == "":
        msg = f"empty required value for {key!r} at row {index}"
        raise DataContractError(msg)
    return value.strip()
