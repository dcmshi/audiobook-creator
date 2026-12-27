"""What each TTS backend offers, for the frontends: its voices, and whether it can run.

Kept apart from the backends themselves so listing never constructs one — building the
Kokoro backend loads a 300 MB model, and building the OpenRouter one needs a key.
"""

from audiobook_creator.synthesize import base, kokoro, openrouter_tts

_OPENROUTER_EXAMPLE = "microsoft/mai-voice-2.1-flash::en-GB-Emily:MAI-Voice-2.1-Flash"


def list_voice_info(backend: str) -> list[dict]:
    """Voices as {id, name, group, language, gender, english}; [] when any name is accepted."""
    if backend == "kokoro":
        return [kokoro.describe_voice(v) for v in kokoro.list_voices()]
    if backend == "openrouter":
        return openrouter_tts.list_voice_info()
    return []


def default_voice(backend: str) -> str | None:
    if backend == "kokoro":
        return "af_heart"
    if backend == "openrouter":
        model = openrouter_tts.models()[0]
        for voice in openrouter_tts.list_voice_info():
            if voice["id"].startswith(model) and voice["english"]:
                return voice["id"]
    return None


def backend_status(backend: str) -> str:
    """"OK", or the reason a job using this backend would be refused."""
    if backend == "kokoro":
        return kokoro.model_files_status()
    if backend == "openrouter":
        return openrouter_tts.status()
    return "OK"


def check_voice(backend: str, voice: str) -> str | None:
    """A message when `voice` cannot work on `backend`; None when it can or cannot be told."""
    if backend == "openrouter":
        model, _ = openrouter_tts.split_voice(voice)
        # A bare name is almost always another backend's default ("af_heart") left in place.
        if openrouter_tts.SEPARATOR not in voice or model not in openrouter_tts.models():
            return (
                f"unknown OpenRouter voice {voice!r}: expected '<model>::<voice>', for example "
                f"'{_OPENROUTER_EXAMPLE}', with a model from {', '.join(openrouter_tts.models())}"
            )
        return None  # the voice list needs the network; a wrong name fails in synthesis
    known = [v["id"] for v in list_voice_info(backend)]
    if known and voice not in known:
        return f"unknown {backend} voice {voice!r} (for example: {', '.join(known[:4])})"
    return None


def backends_info() -> list[dict]:
    notes = {
        "kokoro": "Runs on this machine. Free.",
        "openrouter": "Hosted voices with regional accents. Paid per character; text is sent "
        "to OpenRouter.",
        "stub": "A test tone, not speech.",
    }
    labels = {"kokoro": "Kokoro (local)", "openrouter": "OpenRouter voices", "stub": "Test tone"}
    order = {"kokoro": 0, "openrouter": 1}
    rows = []
    for name in sorted(base._REGISTRY, key=lambda n: (order.get(n, 2), n)):
        local = base._REGISTRY[name][1]
        state = backend_status(name)
        rows.append(
            {
                "id": name,
                "label": labels.get(name, name),
                "local": local,
                "paid": not local,
                "available": state == "OK",
                "note": notes.get(name, "") if state == "OK" else state,
            }
        )
    return rows
