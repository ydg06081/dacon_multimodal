from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypedDict

from dacon_qwen35.records import CompetitionRow

_PROMPTS_DIR: Final = Path(__file__).resolve().parents[2] / "prompts"
DEFAULT_SYSTEM_PROMPT_PATH: Final = _PROMPTS_DIR / "system_prompt.md"
DEFAULT_USER_PROMPT_PATH: Final = _PROMPTS_DIR / "user_prompt.md"

DEFAULT_OUTPUT_RULE: Final = (
    "only the number (0, 1, or 2) of the chosen option, with no explanation or other text."
)


class ImageContent(TypedDict):
    type: Literal["image"]
    image: str


class TextContent(TypedDict):
    type: Literal["text"]
    text: str


class SystemMessage(TypedDict):
    role: Literal["system"]
    content: list[TextContent]


class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[ImageContent | TextContent]


ChatMessage = SystemMessage | UserMessage


@dataclass(frozen=True, slots=True)
class PromptConfig:
    output_rule: str = DEFAULT_OUTPUT_RULE
    system_template_path: Path = DEFAULT_SYSTEM_PROMPT_PATH
    user_template_path: Path = DEFAULT_USER_PROMPT_PATH


def build_system_text(config: PromptConfig) -> str:
    template = config.system_template_path.read_text(encoding="utf-8")
    return template.format(output_rule=config.output_rule).strip()


def build_user_text(row: CompetitionRow, config: PromptConfig) -> str:
    template = config.user_template_path.read_text(encoding="utf-8")
    return template.format(
        context=row.context,
        question=row.question,
        answer_options=row.answers.numbered_text(),
    ).strip()


def build_message(row: CompetitionRow, config: PromptConfig) -> list[ChatMessage]:
    messages: list[ChatMessage] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": build_system_text(config)}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(row.image_path)},
                {"type": "text", "text": build_user_text(row, config)},
            ],
        },
    ]
    return messages
