from __future__ import annotations

import os
import time

import anthropic

from ..config import MAX_RETRIES, REQUEST_TIMEOUT_S
from ..schemas import Decision
from .base import ImagePart, Part, ProviderError, Result, Usage, estimate_cost

# Models that accept server-side refusal fallbacks (Haiku 5.5 does not).
_FALLBACK_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5")


class ClaudeProvider:
    name = "claude"

    def __init__(self, model: str, effort: str = "medium"):
        self.model = model
        self.effort = effort
        headers = {}
        if ws := os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip():
            # API keys not scoped to a workspace must name one on every request.
            headers["anthropic-workspace-id"] = ws
        self.client = anthropic.Anthropic(
            default_headers=headers or None, timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES
        )

    def decide(self, system: str, parts: list[Part]) -> Result:
        content = []
        for p in parts:
            if isinstance(p, ImagePart):
                content.append(
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": p.b64}}
                )
            else:
                content.append({"type": "text", "text": p})

        kwargs = {}
        if self.model in _FALLBACK_MODELS:
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            kwargs = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

        t0 = time.perf_counter()
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            # Static system prompt first, cached; thinking stays adaptive (the default).
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}],
            output_format=Decision,
            output_config={"effort": self.effort},
            **kwargs,
        )
        secs = time.perf_counter() - t0

        if resp.stop_reason == "refusal":
            raise ProviderError(f"Claude refused: {resp.stop_details}")
        if resp.stop_reason == "max_tokens" or resp.parsed_output is None:
            raise ProviderError(f"No parsable output (stop_reason={resp.stop_reason})")

        u = resp.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
        )
        return Result(resp.parsed_output, usage, resp.model, secs, estimate_cost(resp.model, usage))
