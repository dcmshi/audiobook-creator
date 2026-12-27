import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from helpers import requires_ffmpeg

from audiobook_creator.core.job import Job
from audiobook_creator.models import STAGES, JobConfig, Mode, StageStatus
from audiobook_creator.web import app as web_app
from audiobook_creator.web.app import create_app
from audiobook_creator.web.runner import JobRunner


class InlineRunner(JobRunner):
    """Executes submissions synchronously so tests are deterministic."""

    def submit(self, job_id, fn):
        fn()


@pytest.fixture
def client(tmp_path: Path):
    app = create_app(tmp_path / "jobs", runner=InlineRunner())
    with TestClient(app) as c:
        yield c, tmp_path / "jobs"


def test_jobs_empty(client):
    c, _ = client
    assert c.get("/api/jobs").json() == []


def test_jobs_lists_existing(client):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    rows = c.get("/api/jobs").json()
    assert rows[0]["id"] == job.state.id
    assert rows[0]["stages"]["ingest"] == "pending"


def test_corrupt_job_row_does_not_abort(client):
    c, jobs_dir = client
    Job.create(jobs_dir, JobConfig(source="x.epub"))
    bad = jobs_dir / "deadbeef"
    bad.mkdir()
    (bad / "job.json").write_text("{not json", encoding="utf-8")
    rows = c.get("/api/jobs").json()
    assert len(rows) == 2
    assert any(r.get("corrupt") for r in rows)


def test_bad_job_id_is_404(client):
    c, _ = client
    assert c.get("/api/jobs/../etc").status_code == 404
    assert c.get("/api/jobs/zzzzzzzz").status_code == 404


def test_job_detail_reports_files_and_activity(client):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    (job.processed_dir / "000.txt").write_text("narration", encoding="utf-8")
    (job.output_dir / "book.m4b").write_bytes(b"audio")
    body = c.get(f"/api/jobs/{job.state.id}").json()
    assert body["id"] == job.state.id
    assert body["processed"] == ["000.txt"]
    assert body["outputs"] == ["book.m4b"]
    assert body["active"] is False


def test_listing_reports_output_presence(client):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    assert c.get("/api/jobs").json()[0]["has_output"] is False
    (job.output_dir / "book.m4b").write_bytes(b"audio")
    assert c.get("/api/jobs").json()[0]["has_output"] is True


def test_runner_shuts_down_with_the_app(tmp_path: Path):
    """The lifespan owns the pool: leaving the context must release the worker thread."""

    class SpyRunner(JobRunner):
        def __init__(self):
            super().__init__()
            self.shut_down = False

        def shutdown(self):
            self.shut_down = True
            super().shutdown()

    runner = SpyRunner()
    with TestClient(create_app(tmp_path / "jobs", runner=runner)):
        pass
    assert runner.shut_down is True


def test_runner_survives_a_failing_pipeline():
    """job.json carries the failure; a raising pipeline must not kill the worker thread."""
    runner = JobRunner()
    second_ran = threading.Event()
    try:
        runner.submit("deadbeef", lambda: (_ for _ in ()).throw(RuntimeError("stage exploded")))
        runner.submit("deadbee0", second_ran.set)
        assert second_ran.wait(timeout=5) is True  # the worker took the next job regardless
        assert runner.is_active("deadbeef") is False
    finally:
        runner.shutdown()


def _upload(c, epub_bytes: bytes, **form):
    files = {"file": ("book.epub", epub_bytes, "application/epub+zip")}
    data = {
        "mode": "verbatim",
        "tts_backend": "stub",
        "voice": "af_heart",
        "formats": "m4b",
        "local_only": "false",
        "use_llm": "false",
        **form,
    }
    return c.post("/api/jobs", files=files, data=data)


@requires_ffmpeg
def test_upload_creates_and_runs_job(client, make_epub_bytes):
    c, jobs_dir = client
    resp = _upload(c, make_epub_bytes())
    assert resp.status_code == 202
    job_id = resp.json()["id"]
    detail = c.get(f"/api/jobs/{job_id}").json()
    # InlineRunner ran the pipeline synchronously before the response was returned.
    assert detail["stages"]["package"] in ("done", "failed")
    assert (jobs_dir / job_id / "source" / "book.epub").exists()


def test_preflight_failure_leaves_no_job(client, make_epub_bytes):
    c, jobs_dir = client
    resp = _upload(c, make_epub_bytes(), tts_backend="nope")
    assert resp.status_code == 400
    assert "unknown" in resp.json()["detail"].lower()
    assert list(jobs_dir.glob("*/job.json")) == []


def test_bad_format_rejected(client, make_epub_bytes):
    c, jobs_dir = client
    assert _upload(c, make_epub_bytes(), formats="wav").status_code == 400
    assert list(jobs_dir.glob("*/job.json")) == []


def test_bad_mode_rejected(client, make_epub_bytes):
    c, jobs_dir = client
    assert _upload(c, make_epub_bytes(), mode="interpretive-dance").status_code == 400
    assert list(jobs_dir.glob("*/job.json")) == []


def test_unknown_llm_provider_rejected(client, make_epub_bytes):
    c, jobs_dir = client
    resp = _upload(c, make_epub_bytes(), use_llm="true", llm_provider="gpt")
    assert resp.status_code == 400
    assert list(jobs_dir.glob("*/job.json")) == []


@requires_ffmpeg
def test_llm_provider_is_persisted(client, make_epub_bytes, monkeypatch):
    """Plan 2 gave jobs a provider; the upload form must not silently drop it."""
    from audiobook_creator.process import llm as llm_pkg

    class _Kimi:
        name = "kimi"

    monkeypatch.setattr(llm_pkg, "resolve_llm", lambda **kw: _Kimi())
    c, jobs_dir = client
    resp = _upload(c, make_epub_bytes(), use_llm="true", llm_provider="kimi")
    assert resp.status_code == 202
    job = Job.load(jobs_dir, resp.json()["id"])
    assert job.state.config.llm_provider == "kimi"


@requires_ffmpeg
def test_upload_source_is_recorded_as_the_job_source(client, make_epub_bytes):
    c, jobs_dir = client
    job_id = _upload(c, make_epub_bytes()).json()["id"]
    job = Job.load(jobs_dir, job_id)
    assert Path(job.state.config.source).name == "book.epub"
    assert Path(job.state.config.source).is_file()


@requires_ffmpeg
def test_hostile_upload_filename_is_contained(client, make_epub_bytes):
    """The filename is attacker-controlled; it must not escape the job's source directory."""
    c, jobs_dir = client
    files = {"file": ("../../evil.epub", make_epub_bytes(), "application/epub+zip")}
    data = {"mode": "verbatim", "tts_backend": "stub", "formats": "m4b", "use_llm": "false"}
    resp = c.post("/api/jobs", files=files, data=data)
    assert resp.status_code == 202
    job = Job.load(jobs_dir, resp.json()["id"])
    source = Path(job.state.config.source).resolve()
    assert source.is_relative_to((jobs_dir / job.state.id).resolve())
    assert not (jobs_dir.parent / "evil.epub").exists()


@requires_ffmpeg
def test_dot_only_upload_filename_does_not_target_the_directory(client, make_epub_bytes):
    """safe_filename keeps dots, so ".." would resolve onto the source directory itself."""
    c, jobs_dir = client
    files = {"file": ("..", make_epub_bytes(), "application/epub+zip")}
    data = {"mode": "verbatim", "tts_backend": "stub", "formats": "m4b", "use_llm": "false"}
    resp = c.post("/api/jobs", files=files, data=data)
    assert resp.status_code == 202
    job = Job.load(jobs_dir, resp.json()["id"])
    assert Path(job.state.config.source).name == "upload.bin"
    assert Path(job.state.config.source).is_file()


# --- events stream ---


def _events(c, job_id: str) -> list[dict]:
    with c.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


def _job_with_stages(jobs_dir: Path, **stages: StageStatus) -> Job:
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    job.state.stages.update(stages)
    job.save()
    return job


@requires_ffmpeg
def test_events_stream_terminates_with_final_state(client, make_epub_bytes, monkeypatch):
    monkeypatch.setattr(web_app, "_POLL_SECONDS", 0)
    c, _ = client
    job_id = _upload(c, make_epub_bytes()).json()["id"]  # InlineRunner: already terminal
    events = _events(c, job_id)
    assert events
    assert events[-1]["stages"]["package"] in ("done", "failed")
    assert events[-1]["active"] is False


def test_events_stream_ends_on_a_failed_stage(client, monkeypatch):
    monkeypatch.setattr(web_app, "_POLL_SECONDS", 0)
    c, jobs_dir = client
    job = _job_with_stages(jobs_dir, ingest=StageStatus.FAILED)
    job.state.errors["ingest"] = "ValueError: not a book"
    job.save()
    events = _events(c, job.state.id)
    assert len(events) == 1
    assert events[0]["stages"]["ingest"] == "failed"
    assert events[0]["errors"] == {"ingest": "ValueError: not a book"}


def test_events_stream_keeps_going_while_the_runner_is_active(client, monkeypatch):
    """A failed stage is not the end while the worker still holds the job."""
    monkeypatch.setattr(web_app, "_POLL_SECONDS", 0)
    c, jobs_dir = client
    job = _job_with_stages(jobs_dir, ingest=StageStatus.FAILED)
    answers = iter([True, True, False])
    monkeypatch.setattr(c.app.state.runner, "is_active", lambda jid: next(answers))
    events = _events(c, job.state.id)
    assert [e["active"] for e in events] == [True, True, False]


def test_events_stream_follows_progress_to_completion(client, monkeypatch):
    c, jobs_dir = client
    job = _job_with_stages(jobs_dir, ingest=StageStatus.RUNNING)

    def finish_instead_of_sleeping(_seconds):
        for name in STAGES:
            job.state.stages[name] = StageStatus.DONE
        job.save()

    monkeypatch.setattr(web_app.time, "sleep", finish_instead_of_sleeping)
    events = _events(c, job.state.id)
    assert events[0]["stages"]["ingest"] == "running"
    assert set(events[-1]["stages"].values()) == {"done"}


def test_events_stream_has_a_hard_stop(client, monkeypatch):
    """A job nobody is running never turns terminal; the cap is what ends the stream."""
    monkeypatch.setattr(web_app, "_POLL_SECONDS", 0)
    monkeypatch.setattr(web_app, "_MAX_POLLS", 3)
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    assert len(_events(c, job.state.id)) == 3


def test_events_stream_ends_when_the_job_disappears(client, monkeypatch):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    monkeypatch.setattr(
        web_app.time, "sleep", lambda _s: (job.dir / "job.json").unlink(missing_ok=True)
    )
    assert len(_events(c, job.state.id)) == 1


def test_events_tolerates_one_unreadable_read(tmp_path: Path, monkeypatch):
    """The writer's rename window: one failed read is retried, not treated as a lost job."""
    monkeypatch.setattr(web_app.time, "sleep", lambda _s: None)
    job = Job.create(tmp_path, JobConfig(source="x.epub"))
    real_load = Job.load
    calls = []

    def flaky(jobs_dir, job_id):
        calls.append(job_id)
        if len(calls) == 1:
            raise ValueError("truncated")
        return real_load(jobs_dir, job_id)

    monkeypatch.setattr(Job, "load", flaky)
    loaded = web_app._load_tolerant(tmp_path, job.state.id)
    assert loaded is not None and loaded.state.id == job.state.id
    assert len(calls) == 2


def test_events_unknown_job_is_404(client):
    c, _ = client
    assert c.get("/api/jobs/deadbeef/events").status_code == 404
    assert c.get("/api/jobs/nothexid/events").status_code == 404


# --- processed text, resume, downloads ---


def _job_with_chapter(jobs_dir: Path, text: str = "Original narration.") -> Job:
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    (job.processed_dir / "000.txt").write_text(text, encoding="utf-8")
    return job


def test_processed_text_round_trips(client):
    c, jobs_dir = client
    job = _job_with_chapter(jobs_dir)
    url = f"/api/jobs/{job.state.id}/processed/000"
    r = c.get(url)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert r.text == "Original narration."
    edited = "Edited — naïve café.\r\nSecond line."
    r = c.put(url, content=edited.encode("utf-8"))
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert c.get(url).text == "Edited — naïve café.\nSecond line."
    assert (job.processed_dir / "000.txt").read_text(encoding="utf-8").startswith("Edited — naïve")


def test_processed_rejects_bad_stems_and_missing_chapters(client):
    c, jobs_dir = client
    job = _job_with_chapter(jobs_dir)
    base = f"/api/jobs/{job.state.id}/processed"
    for stem in ("001", "0", "0000", "abc", "000.txt", "..%2Fjob"):
        assert c.get(f"{base}/{stem}").status_code == 404, stem
        assert c.put(f"{base}/{stem}", content=b"text").status_code == 404, stem
    # A PUT must not mint a chapter the structure stage never produced.
    assert not (job.processed_dir / "001.txt").exists()


def test_processed_put_rejects_empty_and_non_utf8(client):
    c, jobs_dir = client
    job = _job_with_chapter(jobs_dir)
    url = f"/api/jobs/{job.state.id}/processed/000"
    assert c.put(url, content=b"").status_code == 400
    assert c.put(url, content=b"  \n ").status_code == 400
    assert c.put(url, content=b"\xff\xfe bad").status_code == 400
    assert c.get(url).text == "Original narration."


def test_processed_put_conflicts_while_active(client, monkeypatch):
    c, jobs_dir = client
    job = _job_with_chapter(jobs_dir)
    monkeypatch.setattr(c.app.state.runner, "is_active", lambda jid: True)
    url = f"/api/jobs/{job.state.id}/processed/000"
    assert c.put(url, content=b"racing edit").status_code == 409
    assert c.get(url).text == "Original narration."


@requires_ffmpeg
def test_edit_processed_and_resume(client, make_epub_bytes):
    c, jobs_dir = client
    job_id = _upload(c, make_epub_bytes()).json()["id"]
    stems = c.get(f"/api/jobs/{job_id}").json()["processed"]
    stem = stems[0].removesuffix(".txt")
    assert c.get(f"/api/jobs/{job_id}/processed/{stem}").status_code == 200
    r = c.put(f"/api/jobs/{job_id}/processed/{stem}", content=b"Edited narration text.")
    assert r.status_code == 200
    wav = jobs_dir / job_id / "audio" / f"{stem}.wav"
    before = wav.read_bytes()
    r = c.post(f"/api/jobs/{job_id}/resume", json={"from_stage": "synthesize"})
    assert r.status_code == 202 and r.json() == {"id": job_id}
    # InlineRunner re-ran synchronously: the edited text reached the audio (mtime rebuild).
    assert wav.read_bytes() != before
    assert c.get(f"/api/jobs/{job_id}").json()["stages"]["package"] == "done"


def test_resume_passes_from_stage_to_the_engine(client, monkeypatch):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    seen = []
    monkeypatch.setattr(
        web_app.engine, "run", lambda j, from_stage=None: seen.append((j.state.id, from_stage))
    )
    assert c.post(f"/api/jobs/{job.state.id}/resume").status_code == 202
    r = c.post(f"/api/jobs/{job.state.id}/resume", json={"from_stage": "process"})
    assert r.status_code == 202
    assert seen == [(job.state.id, None), (job.state.id, "process")]


def test_resume_rejects_unknown_stage(client, monkeypatch):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    monkeypatch.setattr(web_app.engine, "run", lambda *a, **k: pytest.fail("must not run"))
    r = c.post(f"/api/jobs/{job.state.id}/resume", json={"from_stage": "publish"})
    assert r.status_code == 400


def test_resume_conflicts_while_active(client, monkeypatch):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    monkeypatch.setattr(c.app.state.runner, "is_active", lambda jid: True)
    assert c.post(f"/api/jobs/{job.state.id}/resume").status_code == 409


def test_resume_unknown_job_is_404(client):
    c, _ = client
    assert c.post("/api/jobs/deadbeef/resume").status_code == 404


def test_output_download_media_types(client):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    expected = {"Book.m4b": "audio/mp4", "01 - One.mp3": "audio/mpeg", "preview.wav": "audio/wav"}
    for name in expected:
        (job.output_dir / name).write_bytes(b"audio:" + name.encode())
    for name, media_type in expected.items():
        r = c.get(f"/api/jobs/{job.state.id}/outputs/{name}")
        assert r.status_code == 200, name
        assert r.headers["content-type"] == media_type
        assert r.content == b"audio:" + name.encode()


def test_output_traversal_guard(client):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    (job.output_dir / "notes.txt").write_text("not audio", encoding="utf-8")
    (job.dir / "secret.mp3").write_bytes(b"outside output/")
    base = f"/api/jobs/{job.state.id}/outputs"
    for name in (
        "..%2Fjob.json",
        "..%2Fsecret.mp3",
        "..%5Csecret.mp3",
        "%2E%2E",
        "job.json",
        "notes.txt",
        "missing.m4b",
        "C:secret.mp3",
    ):
        assert c.get(f"{base}/{name}").status_code == 404, name


@requires_ffmpeg
def test_output_download_of_a_real_run(client, make_epub_bytes):
    c, _ = client
    job_id = _upload(c, make_epub_bytes()).json()["id"]
    outputs = c.get(f"/api/jobs/{job_id}").json()["outputs"]
    assert outputs
    r = c.get(f"/api/jobs/{job_id}/outputs/{outputs[0]}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/mp4"


# --- options, detail shape, index ---


def test_options_reflect_the_code(client):
    c, _ = client
    body = c.get("/api/options").json()
    assert body["modes"] == [m.value for m in Mode]
    assert body["providers"] == ["ollama", "openrouter", "anthropic", "kimi"]
    assert {"kokoro", "stub"} <= set(body["tts_backends"])
    assert body["formats"] == ["m4b", "mp3"]
    assert body["stages"] == STAGES


def test_job_detail_carries_errors_and_backends_used(client):
    c, jobs_dir = client
    job = Job.create(jobs_dir, JobConfig(source="x.epub"))
    job.state.errors["synthesize:001"] = "2 of 9 chunks failed"
    job.state.backends_used = ["stub"]
    job.save()
    body = c.get(f"/api/jobs/{job.state.id}").json()
    assert body["errors"] == {"synthesize:001": "2 of 9 chunks failed"}
    assert body["backends_used"] == ["stub"]
    assert body["config"]["mode"] == "verbatim"


def test_upload_response_carries_warnings(client, make_epub_bytes, monkeypatch):
    monkeypatch.setattr(web_app, "preflight", lambda config, check_source=True: ["slow on cpu"])
    monkeypatch.setattr(web_app.engine, "run", lambda job, from_stage=None: None)
    c, _ = client
    resp = _upload(c, make_epub_bytes())
    assert resp.status_code == 202
    assert resp.json()["warnings"] == ["slow on cpu"]


def test_index_served(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200
    assert "audiobook-creator" in r.text
    assert 'id="jobs"' in r.text


def test_index_missing_is_a_plain_message(client, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "_INDEX_HTML", tmp_path / "nope.html")
    c, _ = client
    r = c.get("/")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("text/plain")
    assert "index.html" in r.text


def _fake_voices(monkeypatch, names=("af_heart", "am_adam", "bf_emma", "jf_alpha")):
    from audiobook_creator.synthesize import kokoro

    monkeypatch.setattr(kokoro, "list_voices", lambda: list(names))


def test_voices_are_described_for_the_picker(client, monkeypatch):
    c, _ = client
    _fake_voices(monkeypatch)
    got = c.get("/api/voices").json()
    by_id = {v["id"]: v for v in got["voices"]}
    assert by_id["af_heart"] == {
        "id": "af_heart", "name": "Heart", "group": "American English · female",
        "language": "American English", "gender": "female", "english": True,
    }
    assert got["default"] == "af_heart"
    assert by_id["bf_emma"]["language"] == "British English"
    assert by_id["jf_alpha"]["english"] is False
    # A backend with no fixed voice list reports none, and the page falls back to free text.
    assert c.get("/api/voices", params={"backend": "stub"}).json()["voices"] == []


def _preview(c, voice, backend="stub"):
    return c.get("/api/voices/preview", params={"backend": backend, "voice": voice})


def test_voice_preview_is_synthesized_once_then_served_from_disk(client, monkeypatch):
    from audiobook_creator.synthesize import stub

    c, jobs_dir = client
    calls = []
    real = stub.StubBackend.synthesize

    def counting(self, text, voice):
        calls.append(voice)
        return real(self, text, voice)

    monkeypatch.setattr(stub.StubBackend, "synthesize", counting)
    # Hosted voice ids carry slashes, colons and dots; they must survive the round trip.
    voice = "vendor/model-2.1::en-GB-Emily:Model-2.1"
    first = _preview(c, voice)
    assert first.status_code == 200
    assert first.headers["content-type"] == "audio/wav"
    assert first.content[:4] == b"RIFF"
    assert _preview(c, voice).content == first.content
    assert calls == [voice]
    # The cache lives beside the jobs without ever being listed as one, under a name that
    # holds none of the voice id's characters.
    cached = list((jobs_dir / ".voice-previews").glob("*.wav"))
    assert len(cached) == 1 and cached[0].name.startswith("stub-")
    assert c.get("/api/jobs").json() == []


@pytest.mark.parametrize("voice", ["..\\job", "a" * 161, "a;b", "a\nb", ""])
def test_voice_preview_rejects_names_that_are_not_voice_ids(client, voice):
    c, jobs_dir = client
    assert _preview(c, voice).status_code in (404, 422)
    assert not (jobs_dir / ".voice-previews").exists()


def test_voice_preview_rejects_unknown_voice_and_backend(client, monkeypatch):
    c, _ = client
    _fake_voices(monkeypatch)
    assert _preview(c, "af_nobody", backend="kokoro").status_code == 404
    assert _preview(c, "af_heart", backend="nope").status_code == 404
    assert _preview(c, "not-enabled/model::x", backend="openrouter").status_code == 404


def test_voice_preview_reports_a_backend_that_cannot_load(client, monkeypatch, tmp_path):
    c, _ = client
    _fake_voices(monkeypatch)
    monkeypatch.setenv("ABC_MODELS_DIR", str(tmp_path / "no-models"))
    resp = _preview(c, "af_heart", backend="kokoro")
    assert resp.status_code == 503
    assert "kokoro-v1.0.onnx" in resp.json()["detail"]


def test_options_describe_each_tts_backend(client, monkeypatch):
    c, _ = client
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    rows = {row["id"]: row for row in c.get("/api/options").json()["tts"]}
    assert rows["stub"]["local"] is True and rows["stub"]["available"] is True
    assert rows["openrouter"]["local"] is False and rows["openrouter"]["paid"] is True
    # Unavailable backends say why, in the note the form shows.
    assert rows["openrouter"]["available"] is False
    assert "OPENROUTER_API_KEY" in rows["openrouter"]["note"]


def test_hosted_voices_are_refused_for_a_local_only_job(client, make_epub_bytes, monkeypatch):
    c, jobs_dir = client
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    resp = _upload(c, make_epub_bytes(), tts_backend="openrouter", local_only="true",
                   voice="microsoft/mai-voice-2.1-flash::en-GB-Emily:MAI-Voice-2.1-Flash")
    assert resp.status_code == 400
    assert "local_only" in resp.json()["detail"]
    assert not list(jobs_dir.glob("*/job.json"))


def test_unknown_kokoro_voice_is_refused_before_a_job_exists(client, make_epub_bytes, monkeypatch):
    from audiobook_creator.synthesize import kokoro

    c, jobs_dir = client
    _fake_voices(monkeypatch)
    monkeypatch.setattr(kokoro, "model_files_status", lambda: "OK")
    resp = _upload(c, make_epub_bytes(), tts_backend="kokoro", voice="af_typo")
    assert resp.status_code == 400
    assert "af_typo" in resp.json()["detail"]
    assert not list(jobs_dir.glob("*/job.json"))


@requires_ffmpeg
def test_podcast_voices_are_persisted(client, make_epub_bytes):
    c, jobs_dir = client
    resp = _upload(c, make_epub_bytes(), podcast_voices="bf_emma, bm_george")
    assert resp.status_code == 202
    job = Job.load(jobs_dir, resp.json()["id"])
    assert job.state.config.podcast_voices == ["bf_emma", "bm_george"]
