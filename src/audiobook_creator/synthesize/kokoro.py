import os
from pathlib import Path

import numpy as np

from audiobook_creator.synthesize.base import register_backend

MODEL_FILE = "kokoro-v1.0.onnx"
VOICES_FILE = "voices-v1.0.bin"


def models_dir() -> Path:
    return Path(os.environ.get("ABC_MODELS_DIR", "models"))


def model_files_status() -> str:
    missing = [f for f in (MODEL_FILE, VOICES_FILE) if not (models_dir() / f).is_file()]
    if not missing:
        return "OK"
    return (
        f"missing {', '.join(missing)} in {models_dir()}/ - download from "
        "https://github.com/thewh1teagle/kokoro-onnx/releases (or set ABC_MODELS_DIR)"
    )


# Voice ids are "<language><gender>_<name>": af_heart is an American English female voice.
_LANGUAGES = {
    "a": "American English",
    "b": "British English",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Brazilian Portuguese",
    "z": "Mandarin Chinese",
}
_GENDERS = {"f": "female", "m": "male"}
# Languages whose voices are in the file but not offered: the owner does not want
# Hindi-accented English among the choices.
_HIDDEN_LANGUAGES = frozenset({"h"})


def list_voices() -> list[str]:
    """Voice ids in the installed voices file; empty when it is missing or unreadable.

    Read from the archive's index rather than through the backend: listing voices for a
    form must not cost loading a 300 MB model.
    """
    path = models_dir() / VOICES_FILE
    try:
        with np.load(path) as archive:
            return sorted(v for v in archive.files if v[:1] not in _HIDDEN_LANGUAGES)
    except (OSError, ValueError):
        return []


def describe_voice(voice: str) -> dict:
    prefix, _, name = voice.partition("_")
    language = _LANGUAGES.get(prefix[:1], "Other")
    gender = _GENDERS.get(prefix[1:2], "")
    return {
        "id": voice,
        "name": (name or voice).replace("_", " ").title(),
        "group": f"{language} · {gender}" if gender else language,
        "language": language,
        "gender": gender,
        # The pipeline reads English text; the other voices will read it with an accent.
        "english": language.endswith("English"),
    }


def _lang_for(voice: str) -> str:
    # British voices phonemized as American lose the accent they were trained on.
    return "en-gb" if voice.startswith("b") else "en-us"


class KokoroBackend:
    name = "kokoro"
    sample_rate = 24000

    def __init__(self) -> None:
        onnx_path = models_dir() / MODEL_FILE
        voices_path = models_dir() / VOICES_FILE
        if not onnx_path.is_file() or not voices_path.is_file():
            raise RuntimeError(model_files_status())
        # Imported lazily: constructing the backend is what needs onnxruntime, and the
        # registry must stay importable on a machine with no model files.
        from kokoro_onnx import Kokoro

        self._kokoro = Kokoro(str(onnx_path), str(voices_path))

    def synthesize(self, text: str, voice: str) -> bytes:
        samples, sample_rate = self._kokoro.create(
            text, voice=voice, speed=1.0, lang=_lang_for(voice)
        )
        if sample_rate != self.sample_rate:
            raise RuntimeError(f"unexpected kokoro sample rate {sample_rate}")
        clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        return (clipped * 32767).astype("<i2").tobytes()


register_backend("kokoro", KokoroBackend, is_local=True)
