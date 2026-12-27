from pathlib import Path

from fastapi.testclient import TestClient
from helpers import requires_ffmpeg
from test_web_api import InlineRunner, _upload  # tests dir is on sys.path
from typer.testing import CliRunner

from audiobook_creator.cli import app as cli_app
from audiobook_creator.package.ffmpeg import probe_chapters
from audiobook_creator.web import app as web_app
from audiobook_creator.web.app import create_app


@requires_ffmpeg
def test_full_web_flow(tmp_path: Path, make_epub_bytes, monkeypatch):
    """Upload -> watch -> edit -> re-synthesize -> download, on the real engine and ffmpeg."""
    monkeypatch.setattr(web_app, "_POLL_SECONDS", 0)
    jobs_dir = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir, runner=InlineRunner())) as c:
        job_id = _upload(c, make_epub_bytes()).json()["id"]
        detail = c.get(f"/api/jobs/{job_id}").json()
        assert detail["stages"]["package"] == "done", detail["errors"]
        assert [row["id"] for row in c.get("/api/jobs").json()] == [job_id]

        with c.stream("GET", f"/api/jobs/{job_id}/events") as resp:
            assert '"package": "done"' in "".join(resp.iter_text())

        stem = detail["processed"][0].removesuffix(".txt")
        edited = "A much shorter chapter."
        assert c.put(f"/api/jobs/{job_id}/processed/{stem}", content=edited).status_code == 200
        r = c.post(f"/api/jobs/{job_id}/resume", json={"from_stage": "synthesize"})
        assert r.status_code == 202

        detail = c.get(f"/api/jobs/{job_id}").json()
        assert detail["stages"]["package"] == "done", detail["errors"]
        m4b = next(n for n in detail["outputs"] if n.endswith(".m4b"))
        resp = c.get(f"/api/jobs/{job_id}/outputs/{m4b}")
        assert resp.status_code == 200
        out = tmp_path / "dl.m4b"
        out.write_bytes(resp.content)
        # The fixture's References chapter is back matter and excluded -> 2 chapters.
        assert probe_chapters(out) == ["Chapter One", "Chapter Two"]


def test_serve_command_registered():
    result = CliRunner().invoke(cli_app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--port" in result.output and "--jobs-dir" in result.output


def test_serve_binds_localhost_only(tmp_path: Path, monkeypatch):
    """No auth means no off-box access: the bind address is the whole security model."""
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    jobs_dir = tmp_path / "jobs"
    result = CliRunner().invoke(
        cli_app, ["serve", "--port", "9123", "--jobs-dir", str(jobs_dir)]
    )
    assert result.exit_code == 0, result.output
    assert "http://127.0.0.1:9123" in result.output
    (served, kwargs), = calls
    assert kwargs["host"] == "127.0.0.1" and kwargs["port"] == 9123
    assert served.state.jobs_dir == jobs_dir
