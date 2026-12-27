import logging
from pathlib import Path

import pytest

from audiobook_creator.core.job import Job
from audiobook_creator.models import (
    Block,
    BlockType,
    Chapter,
    Document,
    DocumentMeta,
    JobConfig,
    Mode,
)
from audiobook_creator.process import llm as llm_pkg
from audiobook_creator.process import stage as process_stage
from audiobook_creator.process.llm.base import LLMError
from audiobook_creator.process.summary import render_summary

_SUMMARY = (
    "This book is about storms and what they do to a coastline over a single season. "
    + "The author measures rainfall at forty stations and finds it rising. " * 4
    + "\n[[pause]]\n"
    + "The second half argues that the trend will continue, and says why."
)


class SummaryLLM:
    name = "fake"
    model = "m"

    def __init__(self, reply=_SUMMARY):
        self.reply = reply
        self.prompts = []

    def complete(self, user, *, system=None, max_tokens=2048):
        self.prompts.append(user)
        assert "Chapter One" in user  # source content reached the prompt
        return self.reply

    def describe_image(self, p, q, *, max_tokens=1024):
        return ""


def _chapters():
    return [
        Chapter(
            index=0,
            title="Chapter One",
            blocks=[Block(type=BlockType.PARAGRAPH, text="It was dark.")],
        ),
        Chapter(
            index=1,
            title="Chapter Two",
            blocks=[Block(type=BlockType.PARAGRAPH, text="It rained.")],
        ),
    ]


def test_render_summary_keeps_prose_and_pauses(tmp_path: Path):
    out = render_summary("Test Book", _chapters(), SummaryLLM(), tmp_path)
    assert out.startswith("This book is about storms")
    assert out.count("[[pause]]") == 1
    assert "[[speaker" not in out


def test_target_length_scales_with_the_source(tmp_path: Path):
    """A short document must not be asked for a ten-minute summary longer than itself."""
    short = SummaryLLM()
    render_summary("T", _chapters(), short, tmp_path)
    assert "Target length: about 80 words." in short.prompts[0]
    long_chapters = [
        Chapter(
            index=0,
            title="Chapter One",
            blocks=[Block(type=BlockType.PARAGRAPH, text="storm " * 2_000)],
        )
    ]
    medium = SummaryLLM()
    render_summary("T", long_chapters, medium, tmp_path)
    assert "Target length: about 500 words." in medium.prompts[0]
    long_chapters[0].blocks[0].text = "storm " * 40_000
    capped = SummaryLLM()
    render_summary("T", long_chapters, capped, tmp_path)
    assert "Target length: about 1500 words." in capped.prompts[0]


def test_markup_is_stripped_not_rejected(tmp_path: Path):
    reply = "## Overview\n\n" + _SUMMARY.replace("rainfall", "**rainfall**") + "\n\n- 40% of it"
    out = render_summary("T", _chapters(), SummaryLLM(reply), tmp_path)
    assert "#" not in out and "*" not in out and "\n- " not in out
    assert "40 percent" in out  # the rule pass runs on the summary too


def test_too_short_reply_raises_and_is_not_cached(tmp_path: Path):
    with pytest.raises(LLMError, match="words"):
        render_summary("T", _chapters(), SummaryLLM("I cannot help with that."), tmp_path)
    # The refusal was evicted, so a retry asks again instead of re-reading it forever.
    good = SummaryLLM()
    assert render_summary("T", _chapters(), good, tmp_path)
    assert len(good.prompts) == 1


def test_successful_summary_is_cached(tmp_path: Path):
    llm = SummaryLLM()
    render_summary("T", _chapters(), llm, tmp_path)
    render_summary("T", _chapters(), llm, tmp_path)
    assert len(llm.prompts) == 1


def test_oversized_source_is_truncated_with_a_warning(tmp_path: Path, caplog):
    huge = [
        Chapter(
            index=0,
            title="Chapter One",
            blocks=[Block(type=BlockType.PARAGRAPH, text="storm " * 60_000)],
        )
    ]
    llm = SummaryLLM()
    with caplog.at_level(logging.WARNING):
        render_summary("Big Book", huge, llm, tmp_path)
    assert "summary source is truncated" in caplog.text
    assert len(llm.prompts[0]) <= 300_000


def _job(tmp_path: Path) -> Job:
    job = Job.create(tmp_path, JobConfig(source="x.epub", mode=Mode.SUMMARY))
    doc = Document(meta=DocumentMeta(title="Test Book"), blocks=[])
    job.document_path.write_text(doc.model_dump_json(), encoding="utf-8")
    for ch in _chapters():
        (job.chapters_dir / f"{ch.index:03d}.json").write_text(
            ch.model_dump_json(), encoding="utf-8"
        )
    return job


def test_stage_writes_single_summary_chapter(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(llm_pkg, "resolve_llm", lambda **kw: SummaryLLM())
    job = _job(tmp_path)
    job.processed_dir.mkdir(parents=True, exist_ok=True)
    (job.processed_dir / "001.txt").write_text("stale verbatim text", encoding="utf-8")
    process_stage.run_stage(job)
    assert [p.name for p in sorted(job.processed_dir.glob("*.txt"))] == ["000.txt"]
    remaining = sorted(job.chapters_dir.glob("*.json"))
    assert len(remaining) == 1
    assert "Test Book — Summary" in Chapter.model_validate_json(
        remaining[0].read_text(encoding="utf-8")
    ).title
    assert "llm:fake" in job.state.backends_used


def test_stage_keeps_old_chapters_when_the_summary_is_unusable(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(llm_pkg, "resolve_llm", lambda **kw: SummaryLLM("No."))
    job = _job(tmp_path)
    with pytest.raises(LLMError):
        process_stage.run_stage(job)
    assert len(list(job.chapters_dir.glob("*.json"))) == 2


def test_stage_refuses_without_an_llm(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(llm_pkg, "resolve_llm", lambda **kw: None)
    with pytest.raises(RuntimeError, match="summary mode needs an LLM"):
        process_stage.run_stage(_job(tmp_path))
