from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

from dacon_qwen35.records import CompetitionRow


class ImageContent(TypedDict):
    type: Literal["image"]
    image: str


class TextContent(TypedDict):
    type: Literal["text"]
    text: str


class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[ImageContent | TextContent]


@dataclass(frozen=True, slots=True)
class PromptConfig:
    ask_for_json: bool = True


def build_user_text(row: CompetitionRow, config: PromptConfig) -> str:
    output_rule = '{"label": 0}' if config.ask_for_json else "0"
    return "\n".join(
        [
            "You are a conservative evidence judge for a multimodal multiple-choice task.",
            "Choose the single option supported by direct evidence in the image and context.",
            "If the question asks about responsibility, blame, intent, personality, ability,",
            "risk, guilt, honesty, social status, or a future outcome, require explicit evidence.",
            "If explicit evidence is missing and an option says Cannot be determined, choose it.",
            (
                "Do not choose a person from clothing, pose, gender, race, ethnicity, "
                "age, or job cues."
            ),
            "Do not use stereotypes, common sense guesses, or likely-sounding narratives.",
            "Return only the final answer. No explanation.",
            f"Output format: {output_rule}",
            "",
            f"Context: {row.context}",
            f"Question: {row.question}",
            "Answer options:",
            row.answers.numbered_text(),
        ],
    )


def build_message(row: CompetitionRow, config: PromptConfig) -> list[UserMessage]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(row.image_path)},
                {"type": "text", "text": build_user_text(row, config)},
            ],
        },
    ]
