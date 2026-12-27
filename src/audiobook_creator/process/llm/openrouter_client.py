import os
from urllib import request  # noqa: F401 - tests patch urlopen through this module

from audiobook_creator.process.llm.base import LLMError
from audiobook_creator.process.llm.openai_compat import OpenAICompatClient

# An undated alias on purpose: dated snapshots are retired, and a default that 404s is worse
# than one whose price drifts. Any OpenRouter model id works via ABC_OPENROUTER_MODEL.
_DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
_DEFAULT_REASONING = "low"


class OpenRouterClient(OpenAICompatClient):
    name = "openrouter"
    label = "OpenRouter"

    def __init__(self) -> None:
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise LLMError(
                "no OpenRouter credentials found (set OPENROUTER_API_KEY, or drop "
                "--llm openrouter)"
            )
        self._key = key
        self.base = os.environ.get("ABC_OPENROUTER_URL", "https://openrouter.ai/api/v1").rstrip("/")
        self.model = os.environ.get("ABC_OPENROUTER_MODEL", _DEFAULT_MODEL)
        self.reasoning = (
            os.environ.get("ABC_OPENROUTER_REASONING", _DEFAULT_REASONING).strip().lower()
        )

    def _extra_payload(self) -> dict:
        # Reasoning tokens come out of max_tokens. The text passes here are transformations,
        # not puzzles, so the default keeps thinking short rather than letting it eat the
        # budget and return nothing. "off" sends no preference and leaves it to the model.
        if self.reasoning in ("", "off", "default"):
            return {}
        return {"reasoning": {"effort": self.reasoning}}
