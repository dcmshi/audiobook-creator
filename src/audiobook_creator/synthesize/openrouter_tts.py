"""Hosted voices through OpenRouter's speech endpoint.

A network backend: it is registered as non-local, so a `local_only` job can never construct
it, and it is used only when a job names it. One OpenRouter key reaches several vendors'
voices, which is the point — more natural voices and real regional accents than the local
model has, without another account.

A voice id is "<model>::<voice>", e.g.
"microsoft/mai-voice-2.1-flash::en-GB-Emily:MAI-Voice-2.1-Flash".
"""

import http.client
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from urllib import request

from audiobook_creator.synthesize.base import register_backend

logger = logging.getLogger(__name__)

SEPARATOR = "::"
DEFAULT_MODELS = (
    "microsoft/mai-voice-2.1-flash",  # English locales, plus Chinese and Korean speakers
    "elevenlabs/eleven-flash-v2.5",
    "google/gemini-3.8-flash-tts",
    "inworld/inworld-tts-2-flash",  # the Japanese speakers
)
# Containers ffmpeg can identify from the bytes alone, best first. Raw "pcm" is left out on
# purpose: its sample rate differs by vendor and is not reported, so decoding it is a guess.
_FORMATS = ("wav", "mp3", "flac", "opus")
_CATALOG_TTL_SECONDS = 3600.0

# What the picker offers from each default model: natural English voices, plus native
# Chinese, Korean and Japanese speakers, who read English text with that accent. The
# catalog publishes voice ids only, so the accent has to be read from the id: a locale
# prefix for MAI ("zh-CN-Mei:..."), a name list for Inworld. A model added through
# ABC_OPENROUTER_TTS_MODELS that is not listed here offers every voice it has.
_MAI_LOCALES = {
    "en-US": "English (US)",
    "en-GB": "English (UK)",
    "en-AU": "English (Australia)",
    "zh-CN": "Chinese accent",
    "ko-KR": "Korean accent",
}
_INWORLD_JAPANESE = ("Asuka", "Haruto", "Hina", "Hiroshi", "Kenji", "Yui", "Yuki")
_GROUP_ORDER = (
    "English (US)", "English (UK)", "English (Australia)", "English",
    "Chinese accent", "Japanese accent", "Korean accent",
)  # fmt: skip


def _curate(model: str, voice: str) -> tuple[str, str] | None:
    """(display name, group) for a voice the picker should offer; None to leave it out."""
    if model.startswith("microsoft/mai-voice"):
        group = _MAI_LOCALES.get(voice[:5])
        return (voice[6:].split(":")[0], group) if group else None
    if model.startswith("inworld/"):
        return (voice, "Japanese accent") if voice in _INWORLD_JAPANESE else None
    return voice.replace("_", " ").title(), "English"


def base_url() -> str:
    return os.environ.get("ABC_OPENROUTER_URL", "https://openrouter.ai/api/v1").rstrip("/")


def models() -> list[str]:
    raw = os.environ.get("ABC_OPENROUTER_TTS_MODELS", "")
    chosen = [m.strip() for m in raw.split(",") if m.strip()]
    return chosen or list(DEFAULT_MODELS)


def split_voice(voice: str) -> tuple[str, str]:
    """("model", "voice") from a voice id; a bare voice name belongs to the first model."""
    model, sep, name = voice.partition(SEPARATOR)
    if not sep:
        return models()[0], voice
    return model, name


def status() -> str:
    """"OK", or why this backend cannot run — written to be shown to a person."""
    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        return "set OPENROUTER_API_KEY to use OpenRouter voices"
    if shutil.which("ffmpeg") is None:
        return "ffmpeg is needed to decode OpenRouter audio"
    return "OK"


_catalog_lock = threading.Lock()
_catalog: tuple[float, str, dict[str, dict]] | None = None


def _fetch_catalog() -> dict[str, dict]:
    """The public speech catalog, keyed by model id. No key is sent: it is a public listing."""
    req = request.Request(f"{base_url()}/audio/speech/models", method="GET")
    with request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows = data.get("data") if isinstance(data, dict) else data
    return {m["id"]: m for m in rows or [] if isinstance(m, dict) and isinstance(m.get("id"), str)}


def catalog() -> dict[str, dict]:
    """Cached for an hour; an unreachable catalog yields {} rather than an exception."""
    global _catalog
    with _catalog_lock:
        now = time.monotonic()
        if _catalog and _catalog[1] == base_url() and now - _catalog[0] < _CATALOG_TTL_SECONDS:
            return _catalog[2]
        try:
            fetched = _fetch_catalog()
        except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
            logger.warning("could not load the OpenRouter voice catalog: %s", exc)
            return _catalog[2] if _catalog else {}
        _catalog = (now, base_url(), fetched)
        return fetched


def _speech_params(entry: dict) -> dict:
    for out in entry.get("output_modalities") or []:
        if isinstance(out, dict) and out.get("type") == "speech":
            params = out.get("supported_parameters")
            return params if isinstance(params, dict) else {}
    return {}


def _enum(params: dict, key: str) -> list[str]:
    field = params.get(key)
    values = field.get("values") if isinstance(field, dict) else None
    return [v for v in values or [] if isinstance(v, str)]


def list_voice_info() -> list[dict]:
    """The curated voices of the configured models: English first, then the accents."""
    known = catalog()
    voices: list[dict] = []
    for model in models():
        entry = known.get(model)
        if entry is None:
            continue
        vendor = str(entry.get("name") or model).split(":")[0]
        for voice in _enum(_speech_params(entry), "voice"):
            curated = _curate(model, voice)
            if curated is None:
                continue
            name, group = curated
            voices.append(
                {
                    "id": f"{model}{SEPARATOR}{voice}",
                    "name": name,
                    "group": f"{group} · {vendor}",
                    "language": group,
                    "gender": "",
                    # False means "reads English with an accent", which is what was asked
                    # for here; the frontends say so next to the voice.
                    "english": group.startswith("English"),
                }
            )

    def rank(voice: dict) -> tuple[int, str, str]:
        group = voice["language"]
        order = _GROUP_ORDER.index(group) if group in _GROUP_ORDER else len(_GROUP_ORDER)
        return order, voice["group"], voice["name"]

    return sorted(voices, key=rank)


def price_note() -> str:
    """Per-model list prices, for the form. Empty when the catalog could not be read."""
    try:
        req = request.Request(f"{base_url()}/models?output_modalities=speech", method="GET")
        with request.urlopen(req, timeout=20) as resp:
            rows = json.loads(resp.read().decode("utf-8")).get("data") or []
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return ""
    prices = {m.get("id"): m.get("pricing") or {} for m in rows if isinstance(m, dict)}
    parts = []
    for model in models():
        pricing = prices.get(model) or {}
        try:
            per_char, other = float(pricing.get("prompt", 0)), float(pricing.get("completion", 0))
        except (TypeError, ValueError):
            continue
        short = model.split("/")[-1]
        if per_char and not other:
            parts.append(f"{short} ${per_char * 1e6:,.0f} per million characters")
        elif per_char or other:
            parts.append(f"{short} priced per token")
    return "; ".join(parts)


def _decode(audio: bytes, sample_rate: int) -> bytes:
    """Any container ffmpeg recognises -> raw mono 16-bit PCM at `sample_rate`."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
         "-ar", str(sample_rate), "pipe:1"],
        input=audio, capture_output=True, check=False,
    )  # fmt: skip
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", "replace").strip()[:200]
        raise RuntimeError(f"could not decode OpenRouter audio: {detail or 'no audio returned'}")
    return proc.stdout


class OpenRouterTTS:
    name = "openrouter"
    sample_rate = 24000

    def __init__(self) -> None:
        problem = status()
        if problem != "OK":
            raise RuntimeError(problem)
        self._key = os.environ["OPENROUTER_API_KEY"].strip()
        self._formats: dict[str, str] = {}

    def _format_for(self, model: str) -> str:
        if model not in self._formats:
            offered = _enum(_speech_params(catalog().get(model) or {}), "response_format")
            # An unknown model (catalog unreachable) gets mp3, which most vendors accept.
            self._formats[model] = next((f for f in _FORMATS if f in offered), "mp3")
        return self._formats[model]

    def synthesize(self, text: str, voice: str) -> bytes:
        model, voice_name = split_voice(voice)
        if model not in models():
            raise RuntimeError(
                f"OpenRouter speech model {model!r} is not enabled "
                "(add it to ABC_OPENROUTER_TTS_MODELS)"
            )
        payload = json.dumps(
            {
                "model": model,
                "input": text,
                "voice": voice_name,
                "response_format": self._format_for(model),
            }
        ).encode("utf-8")
        req = request.Request(
            f"{base_url()}/audio/speech",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=300) as resp:
                content_type = resp.headers.get("Content-Type", "")
                body = resp.read()
        except OSError as exc:
            # HTTPError carries the JSON error body; its message is the useful part.
            detail = str(exc)
            reader = getattr(exc, "read", None)
            if reader is not None:
                try:
                    error = json.loads(reader().decode("utf-8")).get("error") or {}
                    detail = f"{detail}: {error.get('message') or ''}".rstrip(": ")
                except (ValueError, AttributeError, OSError):
                    pass
            raise RuntimeError(f"OpenRouter speech call failed: {detail}") from exc
        except http.client.HTTPException as exc:
            raise RuntimeError(f"OpenRouter speech call failed: {exc}") from exc
        if "json" in content_type:  # an error relayed with a 200
            raise RuntimeError(f"OpenRouter speech call failed: {body[:200]!r}")
        return _decode(body, self.sample_rate)


register_backend("openrouter", OpenRouterTTS, is_local=False)
