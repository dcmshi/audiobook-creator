"""One client for every provider that speaks the OpenAI chat-completions wire format.

Kimi and OpenRouter differ only in endpoint, credentials, and a few request fields, so the
containment below — every transport and shape failure becomes an LLMError — is written once.
"""

import base64
import http.client
import json
from pathlib import Path
from urllib import request

from audiobook_creator.process.llm.base import LLMError

_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


class OpenAICompatClient:
    name: str
    label: str  # how the provider is named in error messages
    base: str
    model: str
    _key: str

    def _extra_payload(self) -> dict:
        """Provider-specific request fields, merged into every chat call."""
        return {}

    def _chat(self, messages: list[dict], max_tokens: int) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "stream": False,
                **self._extra_payload(),
            }
        ).encode("utf-8")
        try:
            # Request() is inside the try: a schemeless or malformed base URL raises
            # ValueError here, before any socket is opened.
            req = request.Request(
                f"{self.base}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._key}",
                },
                method="POST",
            )
            with request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        # HTTPError subclasses OSError (auth, rate limits); a non-JSON or mis-encoded body raises
        # ValueError; a truncated one raises HTTPException. All must degrade to the rule-based path.
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise LLMError(f"{self.label} call failed: {exc}") from exc
        if not isinstance(data, dict):  # valid JSON, wrong shape: `null`, a bare string, a list
            raise LLMError(
                f"{self.label} call failed: response body was {type(data).__name__}, not an object"
            )
        # Every level is type-checked: a well-formed JSON object can still carry wrong types
        # inside ({"choices": [42]}), and an AttributeError here would kill the whole run.
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            # Aggregators report upstream failures as a 200 with an error object and no choices.
            error = data.get("error")
            detail = error.get("message") if isinstance(error, dict) else None
            raise LLMError(
                f"{self.label} call failed: {detail or 'response contained no choices'}"
            )
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if text is None and choice.get("finish_reason") == "length":
            text = ""  # reported below, with the reason
        if not isinstance(text, str):
            raise LLMError(
                f"{self.label} call failed: malformed choice, content was {type(text).__name__}"
            )
        if not text.strip():
            if choice.get("finish_reason") == "length":
                # A reasoning model can spend the whole budget thinking and answer nothing.
                raise LLMError(
                    f"{self.label} returned no text: the {max_tokens}-token budget ran out "
                    "before the answer started (reasoning tokens share it)"
                )
            raise LLMError(f"{self.label} returned no text")
        return text

    def complete(self, user: str, *, system: str | None = None, max_tokens: int = 2048) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        return self._chat(messages, max_tokens)

    def describe_image(self, image_path: Path, prompt: str, *, max_tokens: int = 1024) -> str:
        media_type = _MEDIA_TYPES.get(image_path.suffix.lower())
        if media_type is None:
            raise LLMError(f"unsupported image type: {image_path.suffix}")
        # A figure recorded at ingest can be gone or unreadable by the time it is described;
        # that is this layer's failure to report, not an OSError for the caller to trip over.
        try:
            raw = image_path.read_bytes()
        except OSError as exc:
            raise LLMError(f"{self.label} call failed: cannot read {image_path}: {exc}") from exc
        data = base64.standard_b64encode(raw).decode("ascii")
        content = [
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}},
            {"type": "text", "text": prompt},
        ]
        return self._chat([{"role": "user", "content": content}], max_tokens)
