from pathlib import Path

import pytest

from audiobook_creator.core.job import Job
from audiobook_creator.models import JobConfig, StageStatus


def test_create_makes_directories_and_state(tmp_path: Path):
    job = Job.create(tmp_path, JobConfig(source="book.epub"))
    assert job.dir == tmp_path / job.state.id
    for d in (job.chapters_dir, job.processed_dir, job.audio_dir, job.output_dir, job.assets_dir):
        assert d.is_dir()
    assert (job.dir / "job.json").is_file()
    assert all(s is StageStatus.PENDING for s in job.state.stages.values())


def test_load_roundtrip(tmp_path: Path):
    created = Job.create(tmp_path, JobConfig(source="book.epub", voice="am_adam"))
    created.state.stages["ingest"] = StageStatus.DONE
    created.save()

    loaded = Job.load(tmp_path, created.state.id)
    assert loaded.state.config.voice == "am_adam"
    assert loaded.state.stages["ingest"] is StageStatus.DONE


def test_save_leaves_no_temp_file_behind(tmp_path: Path):
    job = Job.create(tmp_path, JobConfig(source="book.epub"))
    job.save()
    assert list(job.dir.glob("*.tmp")) == []


def test_failed_save_preserves_the_previous_state(tmp_path: Path, monkeypatch):
    job = Job.create(tmp_path, JobConfig(source="book.epub"))
    original = (job.dir / "job.json").read_text(encoding="utf-8")
    real_write_text = Path.write_text

    def truncate_then_fail(self: Path, *args, **kwargs):
        # What an interrupted write really does: the file is opened and emptied first.
        real_write_text(self, "", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", truncate_then_fail)
    job.state.stages["ingest"] = StageStatus.DONE
    with pytest.raises(OSError):
        job.save()
    monkeypatch.undo()

    # Writing in place would have emptied job.json; writing aside cannot touch it.
    assert (job.dir / "job.json").read_text(encoding="utf-8") == original
    assert list(job.dir.glob("*.tmp")) == []


def test_list_ids(tmp_path: Path):
    a = Job.create(tmp_path, JobConfig(source="a.epub"))
    b = Job.create(tmp_path, JobConfig(source="b.epub"))
    assert set(Job.list_ids(tmp_path)) == {a.state.id, b.state.id}


def test_save_survives_a_reader_holding_job_json(tmp_path: Path, monkeypatch):
    """Windows refuses os.replace while another handle has the target open; the web UI's
    progress poll does exactly that, and one collision must not kill the pipeline."""
    from audiobook_creator.core import job as job_module

    job = Job.create(tmp_path, JobConfig(source="x.epub"))
    real_replace = job_module.os.replace
    calls = []

    def flaky_replace(src, dst):
        calls.append(src)
        if len(calls) < 3:
            raise PermissionError(5, "Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(job_module.os, "replace", flaky_replace)
    monkeypatch.setattr(job_module, "_SHARING_DELAY", 0)
    job.state.stages["ingest"] = StageStatus.DONE
    job.save()
    assert len(calls) == 3
    assert Job.load(tmp_path, job.state.id).state.stages["ingest"] is StageStatus.DONE


def test_save_still_fails_when_the_file_stays_locked(tmp_path: Path, monkeypatch):
    from audiobook_creator.core import job as job_module

    job = Job.create(tmp_path, JobConfig(source="x.epub"))

    def always_locked(src, dst):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(job_module.os, "replace", always_locked)
    monkeypatch.setattr(job_module, "_SHARING_DELAY", 0)
    with pytest.raises(PermissionError):
        job.save()
    assert not (job.dir / "job.json.tmp").exists()  # no half-written file left behind
