from __future__ import annotations

from collections.abc import ItemsView
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol

from PIL import Image

from dacon_qwen35.errors import ModelConfigError
from dacon_qwen35.io import Prediction
from dacon_qwen35.parser import parse_generation
from dacon_qwen35.prompt import ChatMessage, PromptConfig, build_message
from dacon_qwen35.records import CompetitionRow

if TYPE_CHECKING:
    import torch


class TensorLike(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    def __getitem__(self, index: object) -> TensorLike: ...


class TensorBatch(Protocol):
    def to(self, device: str) -> TensorBatch: ...

    def items(self) -> ItemsView[str, TensorLike]: ...


class QwenProcessor(Protocol):
    def apply_chat_template(
        self,
        conversation: list[ChatMessage],
        *,
        tokenize: Literal[False],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str: ...

    def __call__(
        self,
        *,
        text: list[str],
        images: list[Image.Image],
        return_tensors: str,
    ) -> TensorBatch: ...

    def batch_decode(self, sequences: TensorLike, *, skip_special_tokens: bool) -> list[str]: ...


class QwenModel(Protocol):
    def generate(self, **kwargs: TensorLike | float) -> TensorLike: ...

    def to(self, device: str) -> QwenModel: ...

    def eval(self) -> QwenModel: ...


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    max_new_tokens: int = 32
    do_sample: bool = True
    temperature: float | None = 0.7
    top_p: float | None = 0.8
    enable_thinking: bool = False


@dataclass(frozen=True, slots=True)
class QwenRunner:
    processor: QwenProcessor
    model: QwenModel
    device: str
    prompt_config: PromptConfig
    generation_config: GenerationConfig

    @classmethod
    def load(
        cls,
        model_path: Path,
        *,
        device: str,
        dtype: str,
        max_new_tokens: int,
    ) -> QwenRunner:
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        torch_dtype = _resolve_dtype(dtype)
        processor = AutoProcessor.from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=True,
        )
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=torch_dtype,
            device_map=None,
            local_files_only=True,
            trust_remote_code=True,
        )
        return cls(
            processor=processor,
            model=model.to(device).eval(),
            device=device,
            prompt_config=PromptConfig(),
            generation_config=GenerationConfig(max_new_tokens=max_new_tokens),
        )

    def predict(self, row: CompetitionRow) -> Prediction:
        start = perf_counter()
        raw_text = self._generate(row)
        label = parse_generation(raw_text, row.answers)
        return Prediction(
            sample_id=row.sample_id,
            label=label,
            raw_text=raw_text,
            seconds=perf_counter() - start,
        )

    def _generate(self, row: CompetitionRow) -> str:
        message = build_message(row, self.prompt_config)
        prompt = self.processor.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.generation_config.enable_thinking,
        )
        with Image.open(row.image_path) as image:
            rgb_image = image.convert("RGB")
            batch = self.processor(
                text=[prompt],
                images=[rgb_image],
                return_tensors="pt",
            ).to(self.device)
        kwargs = _batch_to_kwargs(batch)
        input_length = kwargs["input_ids"].shape[1]
        outputs = self.model.generate(
            **kwargs,
            max_new_tokens=self.generation_config.max_new_tokens,
            **sampling_kwargs(self.generation_config),
        )
        generated = outputs[:, input_length:]
        decoded = self.processor.batch_decode(generated, skip_special_tokens=True)
        return decoded[0].strip()


def _batch_to_kwargs(batch: TensorBatch) -> dict[str, TensorLike]:
    return dict(batch.items())


def sampling_kwargs(config: GenerationConfig) -> dict[str, bool | float]:
    if not config.do_sample:
        return {"do_sample": False}
    params: dict[str, bool | float] = {"do_sample": True}
    if config.temperature is not None:
        params["temperature"] = config.temperature
    if config.top_p is not None:
        params["top_p"] = config.top_p
    return params


def _resolve_dtype(dtype: str) -> torch.dtype:
    import torch

    match dtype:
        case "bf16":
            return torch.bfloat16
        case "fp16":
            return torch.float16
        case "fp32":
            return torch.float32
        case unreachable:
            msg = f"unsupported dtype: {unreachable}"
            raise ModelConfigError(msg)
