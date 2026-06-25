import pytest

from dacon_qwen35.errors import LabelParseError
from dacon_qwen35.parser import parse_generation


def test_parse_json_label() -> None:
    assert int(parse_generation('{"label": 2}')) == 2


def test_parse_label_inside_text() -> None:
    assert int(parse_generation("final label: 1")) == 1


def test_parse_failure_raises() -> None:
    with pytest.raises(LabelParseError):
        parse_generation("I cannot decide.")
