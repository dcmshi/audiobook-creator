import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from audiobook_creator.models import STAGES, JobConfig, JobState, StageStatus

# Windows refuses to replace or open a file another handle is using. The web UI reads
# job.json every second while the pipeline rewrites it, so the two collide for a few
# milliseconds at a time; without a retry that collision kills the pipeline thread.
_SHARING_RETRIES = 20
_SHARING_DELAY = 0.05


def _retry_sharing[T](action: Callable[[], T]) -> T:
    for _ in range(_SHARING_RETRIES - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(_SHARING_DELAY)
    return action()


class Job:
    def __init__(self, jobs_dir: Path, state: JobState):
        self.jobs_dir = jobs_dir
        self.state = state

    # --- paths ---
    @property
    def dir(self) -> Path:
        return self.jobs_dir / self.state.id

    @property
    def document_path(self) -> Path:
        return self.dir / "document.json"

    @property
    def chapters_dir(self) -> Path:
        return self.dir / "chapters"

    @property
    def processed_dir(self) -> Path:
        return self.dir / "processed"

    @property
    def audio_dir(self) -> Path:
        return self.dir / "audio"

    @property
    def output_dir(self) -> Path:
        return self.dir / "output"

    @property
    def assets_dir(self) -> Path:
        return self.dir / "assets"

    # --- lifecycle ---
    @classmethod
    def create(cls, jobs_dir: Path, config: JobConfig) -> "Job":
        state = JobState(
            id=uuid.uuid4().hex[:8],
            config=config,
            stages={name: StageStatus.PENDING for name in STAGES},
        )
        job = cls(jobs_dir, state)
        for d in (job.chapters_dir, job.processed_dir, job.audio_dir, job.output_dir, job.assets_dir):
            d.mkdir(parents=True, exist_ok=True)
        job.save()
        return job

    @classmethod
    def load(cls, jobs_dir: Path, job_id: str) -> "Job":
        path = jobs_dir / job_id / "job.json"
        raw = _retry_sharing(lambda: path.read_text(encoding="utf-8"))
        return cls(jobs_dir, JobState.model_validate_json(raw))

    @classmethod
    def list_ids(cls, jobs_dir: Path) -> list[str]:
        if not jobs_dir.is_dir():
            return []
        return sorted(p.parent.name for p in jobs_dir.glob("*/job.json"))

    def save(self) -> None:
        # Write aside and rename: a crash mid-write must not leave job.json truncated,
        # which would strand the whole job as unreadable.
        path = self.dir / "job.json"
        tmp = path.with_suffix(".json.tmp")
        try:
            tmp.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")
            _retry_sharing(lambda: os.replace(tmp, path))
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
