from pathlib import Path

from dacon_qwen35.records import parse_answer_options, read_competition_rows


def test_parse_answer_options_from_list_json() -> None:
    parsed = parse_answer_options('["a", "b", "c"]')
    assert parsed.values == ("a", "b", "c")


def test_parse_answer_options_from_dict_json() -> None:
    parsed = parse_answer_options('{"0": "a", "1": "b", "2": "c"}')
    assert parsed.values == ("a", "b", "c")


def test_read_rows_resolves_images(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_file = image_dir / "sample.jpg"
    image_file.write_bytes(b"fake")
    (tmp_path / "test.csv").write_text(
        "sample_id,image_path,context,question,answers\n"
        's1,images/sample.jpg,ctx,q,"[""a"", ""b"", ""c""]"\n',
        encoding="utf-8",
    )

    rows = read_competition_rows(tmp_path)

    assert len(rows) == 1
    assert rows[0].image_path == image_file
