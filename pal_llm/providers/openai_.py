from __future__ import annotations

import time

import openai

from ..config import MAX_RETRIES, REQUEST_TIMEOUT_S
from ..schemas import Decision
from .base import ImagePart, Part, ProviderError, Result, Usage, estimate_cost


class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str, effort: str = "medium"):
        self.model = model
        self.effort = effort
        self.client = openai.OpenAI(timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES)

    def decide(self, system: str, parts: list[Part]) -> Result:
        content = []
        for p in parts:
            if isinstance(p, ImagePart):
                content.append(
                    {"type": "input_image", "image_url": f"data:image/png;base64,{p.b64}", "detail": "high"}
                )
            else:
                content.append({"type": "input_text", "text": p})

        t0 = time.perf_counter()
        resp = self.client.responses.parse(
            model=self.model,
            instructions=system,
            input=[{"role": "user", "content": content}],
            text_format=Decision,
            reasoning={"effort": self.effort},
            max_output_tokens=16000,
            store=False,
        )
        secs = time.perf_counter() - t0

        decision = resp.output_parsed
        if decision is None:
            raise ProviderError(f"No parsable output (status={resp.status}, details={resp.incomplete_details})")

        u = resp.usage
        cached = (u.input_tokens_details.cached_tokens or 0) if u.input_tokens_details else 0
        usage = Usage(
            input_tokens=(u.input_tokens or 0) - cached,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=cached,
        )
        return Result(decision, usage, resp.model, secs, estimate_cost(resp.model, usage))
