import os
from urllib import request  # noqa: F401 - tests patch urlopen through this module

from audiobook_creator.process.llm.base import LLMError
from audiobook_creator.process.llm.openai_compat import OpenAICompatClient

_DEFAULT_MODEL = "kimi-k2.6"


class KimiClient(OpenAICompatClient):
    name = "kimi"
    label = "Kimi"

    def __init__(self) -> None:
        key = os.environ.get("MOONSHOT_API_KEY", "").strip()
        if not key:
            raise LLMError("no Kimi credentials found (set MOONSHOT_API_KEY, or drop --llm kimi)")
        self._key = key
        self.base = os.environ.get("ABC_KIMI_URL", "https://api.moonshot.ai/v1").rstrip("/")
        self.model = os.environ.get("ABC_KIMI_MODEL", _DEFAULT_MODEL)
