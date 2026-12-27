import logging
from pathlib import Path

from audiobook_creator.models import Chapter
from audiobook_creator.process.llm.base import LLMClient, LLMError
from audiobook_creator.process.llm.cache import cached_complete, evict
from audiobook_creator.process.output_contract import PAUSE, sanitize
from audiobook_creator.process.podcast import assemble_source, cap_source
from audiobook_creator.process.rules import normalize

logger = logging.getLogger(__name__)

# Byte-stable: this is the cache key prefix, so editing it invalidates every cached summary.
SUMMARY_SYSTEM = """You write a spoken summary of a document for one narrator to read aloud.
Cover every major section and finding, front to back, in the document's own order, at
the target length given with the document. Condense - do not restate the text sentence
by sentence or add your own reflections.
Keep the concrete numbers, names, and examples that carry the argument, and say plainly
what the author concludes. Open with one sentence naming the work and what it is about.
Plain spoken prose in full paragraphs - no markdown, no headings, no bullet lists, no
commentary about the summary itself. Put [[pause]] on its own line between sections."""

_SUMMARY_MAX_TOKENS = 8000
# About ten minutes of narration, and never more than a quarter of the source: asked only for
# "ten minutes", a model handed a two-page memo pads it out to longer than the original.
_MAX_TARGET_WORDS = 1500
_MIN_TARGET_WORDS = 80
_SOURCE_FRACTION = 4
# Below this the reply is a refusal or a truncation, not a summary of anything.
_MIN_WORDS = 40


def _clean_summary(reply: str) -> str:
    """Turn the model's reply into narratable text, or refuse it.

    Unlike a podcast script, stray markup is stripped rather than rejected: a summary is
    plain prose with no structure for the markup to carry, so removing it loses nothing,
    and failing a whole-document call over one asterisk would only cost a second one.
    """
    segments: list[str] = []
    for segment in sanitize(reply).split(PAUSE):
        paragraphs = [normalize(p) for p in segment.split("\n")]
        text = "\n".join(p for p in paragraphs if p)
        if text:
            segments.append(text)
    words = sum(len(segment.split()) for segment in segments)
    if words < _MIN_WORDS:
        raise LLMError(f"summary was {words} words, expected at least {_MIN_WORDS}")
    return f"\n{PAUSE}\n".join(segments)


def render_summary(
    doc_title: str, chapters: list[Chapter], client: LLMClient, cache_dir: Path
) -> str:
    source = assemble_source(chapters)
    target = min(
        _MAX_TARGET_WORDS, max(_MIN_TARGET_WORDS, len(source.split()) // _SOURCE_FRACTION)
    )
    user = cap_source(
        f"Target length: about {target} words.\nDocument title: {doc_title}\n\n{source}",
        mode="summary",
    )
    # No try/except around the call itself: an LLMError from the provider must reach the stage.
    reply = cached_complete(
        client, cache_dir, user, system=SUMMARY_SYSTEM, max_tokens=_SUMMARY_MAX_TOKENS
    )
    try:
        return _clean_summary(reply)
    except LLMError:
        # Same reasoning as podcast: a rejected reply left in the cache would be re-read and
        # re-rejected forever.
        evict(client, cache_dir, user, system=SUMMARY_SYSTEM, max_tokens=_SUMMARY_MAX_TOKENS)
        raise
