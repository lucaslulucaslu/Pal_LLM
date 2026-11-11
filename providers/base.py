from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Protocol, Union

from ..config import PRICES
from ..schemas import Decision


@dataclass
class ImagePart:
    png: bytes

    @property
    def b64(self) -> str:
        return base64.standard_b64encode(self.png).decode("ascii")


Part = Union[str, ImagePart]


@dataclass
class Usage:
    input_tokens: int = 0  # uncached input
    output_tokens: int = 0  # includes reasoning/thinking tokens
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class Result:
    decision: Decision
    usage: Usage
    model: str  # model that actually served the request
    seconds: float = 0.0
    cost_usd: float | None = field(default=None)


def estimate_cost(model: str, u: Usage) -> float | None:
    p = PRICES.get(model)
    if not p:
        return None
    pin, pout, pcache = p
    return (
        u.input_tokens * pin
        + u.cache_write_tokens * pin * 1.25
        + u.cache_read_tokens * pcache
        + u.output_tokens * pout
    ) / 1_000_000


class Provider(Protocol):
    name: str
    model: str

    def decide(self, system: str, parts: list[Part]) -> Result: ...


class ProviderError(RuntimeError):
    pass
