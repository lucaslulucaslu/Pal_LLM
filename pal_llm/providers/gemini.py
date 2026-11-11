from __future__ import annotations

import os
import time

from google import genai
from google.genai import types

from ..config import MAX_RETRIES, REQUEST_TIMEOUT_S
from ..schemas import Decision
from .base import ImagePart, Part, ProviderError, Result, Usage, estimate_cost

_LEVELS = {"low": types.ThinkingLevel.LOW, "medium": types.ThinkingLevel.MEDIUM, "high": types.ThinkingLevel.HIGH}


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str, effort: str = "medium"):
        self.model = model
        self.effort = effort
        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(
                timeout=int(REQUEST_TIMEOUT_S * 1000),  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=MAX_RETRIES + 1),
            ),
        )

    def decide(self, system: str, parts: list[Part]) -> Result:
        gparts = [
            types.Part.from_bytes(data=p.png, mime_type="image/png") if isinstance(p, ImagePart) else types.Part.from_text(text=p)
            for p in parts
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=Decision,
            thinking_config=types.ThinkingConfig(thinking_level=_LEVELS.get(self.effort, types.ThinkingLevel.MEDIUM)),
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            max_output_tokens=16000,
        )

        t0 = time.perf_counter()
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[types.Content(role="user", parts=gparts)],
            config=config,
        )
        secs = time.perf_counter() - t0

        decision = resp.parsed
        if not isinstance(decision, Decision):
            reason = resp.candidates[0].finish_reason if resp.candidates else resp.prompt_feedback
            raise ProviderError(f"No parsable output (finish_reason={reason})")

        m = resp.usage_metadata
        cached = m.cached_content_token_count or 0
        usage = Usage(
            input_tokens=(m.prompt_token_count or 0) - cached,
            output_tokens=(m.candidates_token_count or 0) + (m.thoughts_token_count or 0),
            cache_read_tokens=cached,
        )
        return Result(decision, usage, self.model, secs, estimate_cost(self.model, usage))
