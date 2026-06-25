from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DaconError(Exception):
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True, slots=True)
class DataContractError(DaconError):
    pass


@dataclass(frozen=True, slots=True)
class LabelParseError(DaconError):
    pass


@dataclass(frozen=True, slots=True)
class SubmissionError(DaconError):
    pass


@dataclass(frozen=True, slots=True)
class ModelConfigError(DaconError):
    pass
