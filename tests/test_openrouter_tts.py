import io
import json

import pytest

from audiobook_creator.core.privacy import PrivacyError
from audiobook_creator.synthesize import openrouter_tts as tts
from audiobook_creator.synthesize import voices
from audiobook_creator.synthesize.base import check_backend

_MAI = "microsoft/mai-voice-2.1-flash"
_CATALOG = {
    _MAI: {
        "id": _MAI,
        "name": "Microsoft AI: MAI-Voice-2.1-Flash",
        "output_modalities": [
            {
                "type": "speech",
                "supported_parameters": {
                    "voice": {
                        "type": "enum",
                        "values": [
                            "en-GB-Emily:MAI-Voice-2.1-Flash",
                            "en-IN-Priya:MAI-Voice-2.1-Flash",
                            "zh-CN-Mei:MAI-Voice-2.1-Flash",
                            "ko-KR-Haena:MAI-Voice-2.1-Flash",
                            "de-DE-Klaus:MAI-Voice-2.1-Flash",
                        ],
                    },
                    "response_format": {"type": "enum", "values": ["mp3", "pcm"]},
                },
            }
        ],
    },
    "inworld/inworld-tts-2-flash": {
        "id": "inworld/inworld-tts-2-flash",
        "name": "Inworld: TTS-2 Flash",
        "output_modalities": [
            {
                "type": "speech",
                "supported_parameters": {
                    "voice": {"type": "enum", "values": ["Hina", "Abby"]},
                    "response_format": {"type": "enum", "values": ["pcm", "wav", "mp3"]},
                },
            }
        ],
    },
}


@pytest.fixture(autouse=True)
def fake_catalog(monkeypatch):
    monkeypatch.delenv("ABC_OPENROUTER_TTS_MODELS", raising=False)
    monkeypatch.setattr(tts, "catalog", lambda: _CATALOG)


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(tts.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(tts, "_decode", lambda audio, rate: b"PCM:" + audio)


class _FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, content_type: str):
        super().__init__(body)
        self.headers = {"Content-Type": content_type}


def test_picker_offers_english_and_the_three_asian_accents_only():
    by_group: dict[str, list[str]] = {}
    for voice in voices.list_voice_info("openrouter"):
        by_group.setdefault(voice["language"], []).append(voice["name"])
    assert by_group == {
        "English (UK)": ["Emily"],
        "Chinese accent": ["Mei"],
        "Japanese accent": ["Hina"],
        "Korean accent": ["Haena"],
    }  # no Indian English, no German, no unrelated Inworld voices
    assert list(by_group) == ["English (UK)", "Chinese accent", "Japanese accent", "Korean accent"]


def test_accent_voices_are_flagged_as_accented():
    info = {v["name"]: v for v in voices.list_voice_info("openrouter")}
    assert info["Emily"]["english"] is True
    assert info["Mei"]["english"] is False
    assert info["Mei"]["id"] == f"{_MAI}::zh-CN-Mei:MAI-Voice-2.1-Flash"
    assert info["Mei"]["group"] == "Chinese accent · Microsoft AI"


def test_synthesize_posts_the_model_and_voice_and_decodes(monkeypatch, ready):
    seen = []

    def fake_urlopen(req, timeout=None):
        seen.append(req)
        return _FakeResponse(b"MP3BYTES", "audio/mpeg")

    monkeypatch.setattr(tts.request, "urlopen", fake_urlopen)
    pcm = tts.OpenRouterTTS().synthesize("Hello there.", f"{_MAI}::zh-CN-Mei:MAI-Voice-2.1-Flash")
    assert pcm == b"PCM:MP3BYTES"
    req = seen[-1]
    assert req.full_url == "https://openrouter.ai/api/v1/audio/speech"
    assert req.headers["Authorization"] == "Bearer sk-or-test"
    assert json.loads(req.data) == {
        "model": _MAI,
        "input": "Hello there.",
        "voice": "zh-CN-Mei:MAI-Voice-2.1-Flash",
        # mp3, not pcm: raw PCM's sample rate differs by vendor and is not reported.
        "response_format": "mp3",
    }


def test_wav_is_preferred_where_a_model_offers_it(monkeypatch, ready):
    seen = []

    def fake_urlopen(req, timeout=None):
        seen.append(json.loads(req.data))
        return _FakeResponse(b"RIFF", "audio/wav")

    monkeypatch.setattr(tts.request, "urlopen", fake_urlopen)
    tts.OpenRouterTTS().synthesize("Hi.", "inworld/inworld-tts-2-flash::Hina")
    assert seen[-1]["response_format"] == "wav"


def test_a_model_that_is_not_enabled_is_refused_before_any_request(monkeypatch, ready):
    def fake_urlopen(req, timeout=None):
        raise AssertionError("must fail before any request")

    monkeypatch.setattr(tts.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="not enabled"):
        tts.OpenRouterTTS().synthesize("Hi.", "someone/expensive-model::voice")


def test_json_error_body_is_a_failure_not_audio(monkeypatch, ready):
    monkeypatch.setattr(
        tts.request,
        "urlopen",
        lambda req, timeout=None: _FakeResponse(
            b'{"error": {"message": "no credits"}}', "application/json"
        ),
    )
    with pytest.raises(RuntimeError, match="OpenRouter speech call failed"):
        tts.OpenRouterTTS().synthesize("Hi.", f"{_MAI}::en-GB-Emily:MAI-Voice-2.1-Flash")


def test_needs_a_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert "OPENROUTER_API_KEY" in tts.status()
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        tts.OpenRouterTTS()


def test_is_a_network_backend():
    check_backend("openrouter")  # known
    with pytest.raises(PrivacyError):
        check_backend("openrouter", local_only=True)


def test_voice_check_names_the_enabled_models():
    assert voices.check_voice("openrouter", f"{_MAI}::en-GB-Emily:MAI-Voice-2.1-Flash") is None
    # A bare name is another backend's default left in place, e.g. Kokoro's "af_heart".
    assert "<model>::<voice>" in (voices.check_voice("openrouter", "af_heart") or "")
    assert "not-enabled/model" in (voices.check_voice("openrouter", "not-enabled/model::x") or "")


def test_extra_models_from_the_environment_offer_every_voice(monkeypatch):
    monkeypatch.setenv("ABC_OPENROUTER_TTS_MODELS", "acme/tts")
    extra = {
        "acme/tts": {
            "id": "acme/tts",
            "name": "Acme: TTS",
            "output_modalities": [
                {"type": "speech", "supported_parameters": {"voice": {"values": ["nova", "bo"]}}}
            ],
        }
    }
    monkeypatch.setattr(tts, "catalog", lambda: extra)
    assert [v["id"] for v in voices.list_voice_info("openrouter")] == [
        "acme/tts::bo",
        "acme/tts::nova",
    ]
