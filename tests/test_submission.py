from pathlib import Path

from dacon_qwen35.io import Prediction, validate_submission, write_submission
from dacon_qwen35.records import Label, SampleId


def test_write_and_validate_submission(tmp_path: Path) -> None:
    test_csv = tmp_path / "test.csv"
    submission = tmp_path / "submission.csv"
    test_csv.write_text(
        'sample_id,image_path,context,question,answers\ns1,img.jpg,ctx,q,"[""a"", ""b"", ""c""]"\n',
        encoding="utf-8",
    )

    write_submission(
        submission,
        [Prediction(SampleId("s1"), Label(0), raw_text='{"label": 0}', seconds=0.1)],
    )

    validate_submission(test_csv, submission)
