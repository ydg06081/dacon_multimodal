from pathlib import Path

from dacon_qwen35.prompt import (
    PromptConfig,
    build_message,
    build_system_text,
    build_user_text,
)
from dacon_qwen35.records import AnswerOptions, CompetitionRow, SampleId


def _row() -> CompetitionRow:
    return CompetitionRow(
        sample_id=SampleId("s1"),
        image_path=Path("sample.jpg"),
        context="A person holds a red umbrella.",
        question="What color is the umbrella?",
        answers=AnswerOptions(("red", "blue", "Cannot be determined")),
    )


def test_system_prompt_conditions_abstention_on_missing_evidence() -> None:
    system = build_system_text(PromptConfig())

    assert "evidence" in system
    assert "enough evidence" in system
    assert "cannot be determined from" in system
    assert "gender" in system
    assert "ethnicity" in system


def test_system_prompt_requests_numeric_output_only() -> None:
    system = build_system_text(PromptConfig())

    assert "number (0, 1, or 2)" in system
    assert "selected answer option text" not in system
    assert "Do not return its numeric label" not in system


def test_user_prompt_carries_only_case_fields() -> None:
    user = build_user_text(_row(), PromptConfig())

    assert "Context: A person holds a red umbrella." in user
    assert "Question: What color is the umbrella?" in user
    assert "0: red\n1: blue\n2: Cannot be determined" in user
    assert "evidence" not in user
    assert "number (0, 1, or 2)" not in user


def test_build_message_splits_system_and_user_roles_with_image() -> None:
    message = build_message(_row(), PromptConfig())

    assert [m["role"] for m in message] == ["system", "user"]
    assert {"type": "image", "image": "sample.jpg"} in message[1]["content"]


def test_prompt_templates_are_editable(tmp_path: Path) -> None:
    system_path = tmp_path / "system.md"
    user_path = tmp_path / "user.md"
    system_path.write_text("Pick one.\nOutput: {output_rule}\n", encoding="utf-8")
    user_path.write_text(
        "Context: {context}\nQuestion: {question}\nOptions:\n{answer_options}\n",
        encoding="utf-8",
    )
    config = PromptConfig(
        system_template_path=system_path,
        user_template_path=user_path,
    )

    assert "Output: only the number (0, 1, or 2)" in build_system_text(config)
    assert "Options:\n0: red\n1: blue\n2: Cannot be determined" in build_user_text(_row(), config)
