import hashlib
import io
import json
import re
import threading
import time
import wave
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse

from audiobook_creator.core import engine
from audiobook_creator.core.job import Job
from audiobook_creator.core.preflight import _FORMATS, _PROVIDERS, PreflightError, preflight
from audiobook_creator.models import STAGES, JobConfig, Mode, StageStatus
from audiobook_creator.package.ffmpeg import safe_filename
from audiobook_creator.web.runner import JobRunner

# Job ids are the 8 hex characters Job.create mints. Matching that shape here is what makes
# "../etc" a 404 rather than a path that reaches the filesystem.
_JOB_ID = re.compile(r"^[0-9a-f]{8}$")

# Processed chapters are NNN.txt. Anything else in that route segment is not a chapter, and
# refusing it by shape keeps the segment from ever being joined onto a path.
_STEM = re.compile(r"^\d{3}$")

# Also the download allowlist. audio/mp4 for .m4b on purpose: browsers will not play the
# "audio/mp4a-latm" that mimetypes guesses for it.
_MEDIA_TYPES = {".m4b": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav"}
_OUTPUT_SUFFIXES = tuple(_MEDIA_TYPES)

# Seconds between job.json reads on the events stream. A module constant so tests can zero it.
_POLL_SECONDS = 1.0
# Hard stop for a stream nobody closes: an hour at the default interval.
_MAX_POLLS = 3600

# Display order for the provider picker: the free local default first, then cheapest paid.
# Membership still comes from preflight, so a provider it would refuse is never offered.
_PROVIDER_ORDER = ("ollama", "openrouter", "anthropic", "kimi")

# Bounds what a voice id may be before it reaches a backend or a vendor's API.
_VOICE_ID = re.compile(r"^[A-Za-z0-9_.:/ -]{1,160}$")
_PREVIEW_DIR = ".voice-previews"  # no job.json inside, so job listings never see it
_PREVIEW_TEXT = (
    "Hello. This is how I sound when I read to you. "
    "The rain had stopped by morning, and the harbour was quiet."
)

_INDEX_HTML = Path(__file__).parent / "static" / "index.html"


def _load_or_404(jobs_dir: Path, job_id: str) -> Job:
    if not _JOB_ID.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="unknown job")
    try:
        return Job.load(jobs_dir, job_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="unknown job") from exc


def _load_tolerant(jobs_dir: Path, job_id: str) -> Job | None:
    """Read job.json for the events stream, riding out the writer's rename window.

    Job.save replaces the file atomically, but on Windows a read that lands on the replace
    can still fail. One retry covers that; a second failure means the job is really gone.
    """
    for attempt in range(2):
        try:
            return Job.load(jobs_dir, job_id)
        except (OSError, ValueError):
            if attempt == 0:
                time.sleep(0.05)
    return None


def _processed_path(job: Job, stem: str) -> Path:
    if not _STEM.fullmatch(stem):
        raise HTTPException(status_code=404, detail="unknown chapter")
    path = job.processed_dir / f"{stem}.txt"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="unknown chapter")
    return path


def create_app(jobs_dir: Path, runner: JobRunner | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        yield
        app.state.runner.shutdown()

    app = FastAPI(title="audiobook-creator", lifespan=lifespan)
    app.state.jobs_dir = jobs_dir
    app.state.runner = runner or JobRunner()
    app.state.preview_backends = {}
    app.state.preview_lock = threading.Lock()

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        if not _INDEX_HTML.is_file():
            # A broken install should say so in words, not surface as a stack trace.
            return PlainTextResponse(
                "audiobook-creator: the web UI page (static/index.html) is missing from this "
                "install. The API under /api is still available.",
                status_code=404,
            )
        return FileResponse(_INDEX_HTML, media_type="text/html; charset=utf-8")

    @app.get("/api/options")
    def options() -> dict:
        # Imported here for the same reason preflight does: registering the TTS backends
        # costs real time, and only this route and job creation need it. The registry has no
        # public listing, and the form must offer exactly what check_backend will accept.
        import audiobook_creator.synthesize  # noqa: F401  (registers backends)
        from audiobook_creator.synthesize import base as tts_base
        from audiobook_creator.synthesize import voices as tts_voices

        ordered = [p for p in _PROVIDER_ORDER if p in _PROVIDERS]
        return {
            "modes": [m.value for m in Mode],
            "providers": ordered + sorted(set(_PROVIDERS) - set(ordered)),
            "tts_backends": sorted(tts_base._REGISTRY),
            "tts": tts_voices.backends_info(),
            "formats": sorted(_FORMATS),
            "stages": list(STAGES),
        }

    @app.get("/api/voices")
    def voices(backend: str = "kokoro") -> dict:
        """The voices a backend offers; empty for one that takes any name (the stub)."""
        from audiobook_creator.synthesize import voices as tts_voices

        return {
            "backend": backend,
            "voices": tts_voices.list_voice_info(backend),
            "default": tts_voices.default_voice(backend),
        }

    @app.get("/api/voices/preview")
    def voice_preview(voice: str, backend: str = "kokoro") -> Response:
        """A short fixed sample in `voice`, synthesized once and then served from disk.

        Network backends are allowed here although a preview has no local_only switch:
        the only text that leaves the machine is the fixed sample sentence, never a document.
        """
        from audiobook_creator.synthesize import base as tts_base
        from audiobook_creator.synthesize import voices as tts_voices

        if backend not in tts_base._REGISTRY or not _VOICE_ID.fullmatch(voice):
            raise HTTPException(status_code=404, detail="unknown voice")
        problem = tts_voices.check_voice(backend, voice)
        if problem:
            raise HTTPException(status_code=404, detail=problem)
        # Hashed: a voice id can hold characters a filename cannot.
        digest = hashlib.sha1(voice.encode("utf-8")).hexdigest()[:16]
        cached = jobs_dir / _PREVIEW_DIR / f"{backend}-{digest}.wav"
        if not cached.is_file():
            # One lock for both the model load and the synthesis: clicking through voices
            # must not load the model twice or run two inferences against each other.
            with app.state.preview_lock:
                try:
                    tts = app.state.preview_backends.get(backend)
                    if tts is None:
                        tts = tts_base.get_backend(backend)
                        app.state.preview_backends[backend] = tts
                    pcm = tts.synthesize(_PREVIEW_TEXT, voice)
                except Exception as exc:  # noqa: BLE001 - missing model files, bad voice
                    raise HTTPException(status_code=503, detail=str(exc)) from None
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(tts.sample_rate)
                    w.writeframes(pcm)
                cached.parent.mkdir(parents=True, exist_ok=True)
                tmp = cached.with_name(f"{cached.name}.tmp")
                tmp.write_bytes(buffer.getvalue())
                tmp.replace(cached)
        return FileResponse(cached, media_type="audio/wav")

    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        rows: list[dict] = []
        for job_id in Job.list_ids(jobs_dir):
            try:
                job = Job.load(jobs_dir, job_id)
            except (OSError, ValueError):
                # One unreadable job.json must not cost the user the rest of the listing.
                rows.append({"id": job_id, "corrupt": True})
                continue
            rows.append(
                {
                    "id": job_id,
                    "source": job.state.config.source,
                    "mode": job.state.config.mode.value,
                    "stages": {name: status.value for name, status in job.state.stages.items()},
                    "errors": job.state.errors,
                    # any() over the matches, not over the generators: a bare generator is
                    # always truthy, which would report every job as finished.
                    "has_output": any(job.output_dir.glob("*.m4b"))
                    or any(job.output_dir.glob("*.mp3")),
                }
            )
        return rows

    @app.post("/api/jobs", status_code=202)
    def create_job(
        file: UploadFile,
        mode: str = Form("verbatim"),
        tts_backend: str = Form("kokoro"),
        voice: str = Form("af_heart"),
        formats: str = Form("m4b"),
        local_only: bool = Form(False),
        use_llm: bool = Form(True),
        llm_provider: str = Form(""),
        podcast_voices: str = Form(""),
    ) -> dict:
        try:
            job_mode = Mode(mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unknown mode {mode!r}") from exc
        # Preflighted with the uploaded filename standing in for the source: the bytes are
        # still in the request, so check_source is off and nothing has touched disk yet.
        config = JobConfig(
            source=file.filename or "upload",
            mode=job_mode,
            tts_backend=tts_backend,
            voice=voice,
            local_only=local_only,
            use_llm=use_llm,
            llm_provider=llm_provider.strip() or None,
            formats=[f.strip() for f in formats.split(",") if f.strip()],
        )
        hosts = [v.strip() for v in podcast_voices.split(",") if v.strip()]
        if hosts:
            config.podcast_voices = hosts
        try:
            warnings = preflight(config, check_source=False)
        except PreflightError as exc:
            # Before Job.create on purpose: a refused job leaves no directory behind.
            raise HTTPException(status_code=400, detail=str(exc)) from None

        job = Job.create(jobs_dir, config)
        source_dir = job.dir / "source"
        source_dir.mkdir(exist_ok=True)
        # The filename is attacker-controlled. safe_filename drops separators but keeps dots,
        # so "..", "." and "" would still resolve onto the directory itself.
        name = Path(safe_filename(file.filename or "upload")).name
        if not name or set(name) <= {"."}:
            name = "upload.bin"
        dest = source_dir / name
        dest.write_bytes(file.file.read())
        job.state.config.source = str(dest)
        job.save()
        app.state.runner.submit(job.state.id, lambda: engine.run(job))
        return {"id": job.state.id, "warnings": warnings}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = _load_or_404(jobs_dir, job_id)
        return {
            **job.state.model_dump(mode="json"),
            "processed": sorted(p.name for p in job.processed_dir.glob("*.txt")),
            # glob rather than iterdir: a job whose output directory was removed by hand
            # should read as "no outputs", not raise.
            "outputs": sorted(
                p.name for p in job.output_dir.glob("*") if p.suffix in _OUTPUT_SUFFIXES
            ),
            "active": app.state.runner.is_active(job_id),
        }

    @app.get("/api/jobs/{job_id}/events")
    def job_events(job_id: str) -> StreamingResponse:
        # Resolved before the stream starts so an unknown id is a 404, not an empty 200.
        _load_or_404(jobs_dir, job_id)

        def stream() -> Iterator[str]:
            for _ in range(_MAX_POLLS):
                # Read before the file: a run that finishes between the two reads then shows
                # up as active-with-final-stages and gets one more pass, never as
                # idle-with-stale-stages, which would end the stream a snapshot early.
                active = app.state.runner.is_active(job_id)
                job = _load_tolerant(jobs_dir, job_id)
                if job is None:
                    return
                stages = job.state.stages
                snapshot = {
                    "stages": {name: status.value for name, status in stages.items()},
                    "errors": job.state.errors,
                    "active": active,
                }
                yield f"data: {json.dumps(snapshot, sort_keys=True)}\n\n"
                finished = all(s is StageStatus.DONE for s in stages.values()) or any(
                    s is StageStatus.FAILED for s in stages.values()
                )
                if finished and not active:
                    return
                time.sleep(_POLL_SECONDS)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            # The stream is the live state; a cached or proxy-buffered copy is a wrong one.
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}/processed/{stem}")
    def get_processed(job_id: str, stem: str) -> PlainTextResponse:
        job = _load_or_404(jobs_dir, job_id)
        return PlainTextResponse(_processed_path(job, stem).read_text(encoding="utf-8"))

    @app.put("/api/jobs/{job_id}/processed/{stem}")
    async def put_processed(job_id: str, stem: str, request: Request) -> dict:
        job = _load_or_404(jobs_dir, job_id)
        # Only an existing chapter can be edited: a new NNN.txt would be a chapter the
        # structure stage never produced, with no title or audio slot to go with it.
        path = _processed_path(job, stem)
        if app.state.runner.is_active(job_id):
            # The synthesize stage may be reading this very file; an edit now could be half
            # picked up, or missed by the mtime check it is meant to trigger.
            raise HTTPException(status_code=409, detail="job is running; edit when it finishes")
        try:
            text = (await request.body()).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="body must be utf-8 text") from exc
        if not text.strip():
            raise HTTPException(status_code=400, detail="processed text cannot be empty")
        # Browsers may send CRLF; normalised so text mode does not write "\r\r\n" on Windows.
        # The write bumps mtime, which is what makes synthesize rebuild this chapter.
        path.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/resume", status_code=202)
    def resume_job(job_id: str, payload: Annotated[dict | None, Body()] = None) -> dict:
        job = _load_or_404(jobs_dir, job_id)
        from_stage = (payload or {}).get("from_stage")
        if from_stage is not None and from_stage not in STAGES:
            raise HTTPException(
                status_code=400, detail=f"unknown stage {from_stage!r}; expected one of {STAGES}"
            )
        if app.state.runner.is_active(job_id):
            # Two runs of one job would write the same files; the single worker only
            # serialises them, it does not make the second one meaningful.
            raise HTTPException(status_code=409, detail="job is already running")
        app.state.runner.submit(job_id, lambda: engine.run(job, from_stage=from_stage))
        return {"id": job_id}

    @app.get("/api/jobs/{job_id}/outputs/{filename}")
    def get_output(job_id: str, filename: str) -> FileResponse:
        job = _load_or_404(jobs_dir, job_id)
        missing = HTTPException(status_code=404, detail="unknown output")
        # Three independent guards, cheapest first: the name must survive safe_filename
        # unchanged (no separators or drive colons), be a known audio type, and still land
        # inside output/ once symlinks and dots are resolved.
        if filename != safe_filename(filename) or Path(filename).name != filename:
            raise missing
        media_type = _MEDIA_TYPES.get(Path(filename).suffix)
        if media_type is None:
            raise missing
        resolved = (job.output_dir / filename).resolve()
        if not resolved.is_relative_to(job.output_dir.resolve()) or not resolved.is_file():
            raise missing
        return FileResponse(resolved, media_type=media_type, filename=filename)

    return app
