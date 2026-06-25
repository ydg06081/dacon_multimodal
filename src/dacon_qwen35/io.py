from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from dacon_qwen35.errors import SubmissionError
from dacon_qwen35.records import Label, SampleId, parse_label_value


@dataclass(frozen=True, slots=True)
class Prediction:
    sample_id: SampleId
    label: Label
    raw_text: str
    seconds: float


def write_submission(path: Path, predictions: list[Prediction]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "label"])
        writer.writeheader()
        for prediction in predictions:
            writer.writerow({"sample_id": prediction.sample_id, "label": int(prediction.label)})


def write_audit(path: Path, predictions: list[Prediction]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "label", "seconds", "raw_text"],
        )
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(
                {
                    "sample_id": prediction.sample_id,
                    "label": int(prediction.label),
                    "seconds": f"{prediction.seconds:.6f}",
                    "raw_text": prediction.raw_text,
                },
            )


def validate_submission(test_csv: Path, submission_csv: Path) -> None:
    expected_ids = _read_sample_ids(test_csv)
    seen_ids: set[SampleId] = set()

    with submission_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["sample_id", "label"]:
            msg = f"submission columns must be exactly sample_id,label: {reader.fieldnames}"
            raise SubmissionError(msg)
        for row in reader:
            sample_id = SampleId(_required_submission(row, "sample_id"))
            _ = parse_label_value(_required_submission(row, "label"))
            if sample_id in seen_ids:
                msg = f"duplicate sample_id in submission: {sample_id}"
                raise SubmissionError(msg)
            seen_ids.add(sample_id)

    if seen_ids != expected_ids:
        missing = len(expected_ids - seen_ids)
        extra = len(seen_ids - expected_ids)
        msg = f"submission ID mismatch: missing={missing}, extra={extra}"
        raise SubmissionError(msg)


def _read_sample_ids(test_csv: Path) -> set[SampleId]:
    ids: set[SampleId] = set()
    with test_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ids.add(SampleId(_required_submission(row, "sample_id")))
    return ids


def _required_submission(row: dict[str, str | None], key: str) -> str:
    value = row[key]
    if value is None or value.strip() == "":
        msg = f"empty submission field: {key}"
        raise SubmissionError(msg)
    return value.strip()
