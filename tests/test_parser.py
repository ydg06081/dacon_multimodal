import pytest

from dacon_qwen35.errors import LabelParseError
from dacon_qwen35.parser import parse_generation
from dacon_qwen35.records import AnswerOptions

ANSWERS = AnswerOptions(("red umbrella", "blue umbrella", "Cannot be determined"))


def test_parse_bare_numeric_label() -> None:
    assert int(parse_generation("1", ANSWERS)) == 1


def test_parse_numeric_label_takes_precedence_over_trailing_text() -> None:
    assert int(parse_generation("1: red umbrella", ANSWERS)) == 1


def test_parse_numeric_label_with_dot_separator() -> None:
    assert int(parse_generation("0.", ANSWERS)) == 0


def test_parse_out_of_range_number_is_unparseable() -> None:
    with pytest.raises(LabelParseError):
        parse_generation("5", ANSWERS)


def test_parse_answer_option_text_to_label() -> None:
    assert int(parse_generation("blue umbrella", ANSWERS)) == 1


def test_parse_answer_option_text_ignores_wrapping_whitespace_and_quotes() -> None:
    assert int(parse_generation('  "Cannot be determined"  ', ANSWERS)) == 2


def test_parse_failure_raises() -> None:
    with pytest.raises(LabelParseError):
        parse_generation("I cannot decide.", ANSWERS)
