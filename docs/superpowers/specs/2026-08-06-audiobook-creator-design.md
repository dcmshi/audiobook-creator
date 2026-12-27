# Audiobook Creator — Design Spec

**Date:** 2026-08-06
**Status:** Approved (brainstorm complete). Plans 1–3 shipped (2026-08-07, 2026-08-11, 2026-12-27) — see Implementation Status at the end of this document.

## Purpose

Convert PDFs, EPUBs, and web articles into listenable audio (MP3s and M4B audiobooks) for on-the-go consumption. Existing tools (audiblez, abogen, ebook2audiobook) handle clean fiction EPUBs well but uniformly mishandle technical PDFs — headers, footers, citations, and table debris get read aloud. The differentiated core of this project is a document-understanding + LLM processing layer that makes technical material listenable, with prose EPUBs handled as the easy case.

## Requirements

- **Inputs:** EPUB, PDF (including technical papers/textbooks), DOCX, HTML/URLs.
- **Modes (per job):**
  - `verbatim` — faithful reading, light normalization only.
  - `rewrite` — same content re-expressed for the ear (tables/figures/citations verbalized).
  - `podcast` — condensed two-host conversational digest.
- **Outputs:** per-chapter MP3s and/or single M4B with chapter markers, metadata, cover art.
- **TTS:** local-first (Kokoro via ONNX), API backends (OpenAI, Gemini) as quality escape hatch.
- **LLM:** frontier API by default; per-job `local_only` privacy flag routes to Ollama or disables LLM steps. Work documents must never leave the machine.
- **Interfaces:** CLI and minimal web UI, both in v1, over one shared engine.
- **Environment:** Windows 11, AMD RX 7900 XT (20 GB, no CUDA) — base install must not require PyTorch/CUDA.

## Architecture

Single Python package with a five-stage pipeline. The contract between stages is files on disk in a per-job directory; each stage is idempotent and skipped if its output exists (this is the resume mechanism).

```
audiobook_creator/
├── core/           # pipeline engine: Job, stage runner, resume logic
├── ingest/         # Docling wrapper → normalized document.json
├── structure/      # chapter splitting, front/back-matter classification
├── process/        # LLM layer: verbatim | rewrite | podcast
├── synthesize/     # TTS backends: kokoro (default), openai, gemini, stub
├── package/        # ffmpeg → MP3s / M4B with chapters
├── cli.py          # Typer CLI ("abc")
└── web/            # FastAPI + single-page frontend (htmx/vanilla, SSE progress)
```

**Job working directory:**

```
jobs/<id>/
├── job.json          # source, config, per-stage status, errors, backend audit log
├── document.json     # ingest output
├── chapters/NN.json  # structure output
├── processed/NN.txt  # process output (human-editable plain text)
├── audio/            # per-chunk cache + per-chapter WAVs
└── output/           # final MP3s / M4B
```

### Stack

| Concern | Choice | Rationale |
|---|---|---|
| Language/env | Python 3.12+, `uv` | ML ecosystem; fast reproducible envs |
| Extraction | Docling (MIT) | One path for PDF+EPUB+DOCX+HTML; labels headers/footers/footnotes/tables/figures; avoids AGPL (`ebooklib`, `pymupdf4llm`) |
| Local TTS | `kokoro-onnx` | 82M params, CPU-viable, DirectML-capable on AMD; no PyTorch in base install |
| API TTS | OpenAI, Gemini TTS | ~$9–22/book; pluggable backend interface |
| LLM | Thin client interface: Anthropic/Gemini API impl + Ollama impl | Per-job privacy enforcement at the factory |
| Audio | ffmpeg (external binary) | MP3 encode, M4B mux with FFMETADATA chapters |
| CLI | Typer | |
| Web | FastAPI + htmx/vanilla JS, SSE | No frontend build chain; localhost, single-user, no auth in v1 |

Heavier local TTS (Chatterbox, Orpheus via WSL2+ROCm) is explicitly out of scope for v1; the backend interface leaves room for it.

## Stage specifications

### 1. Ingest — `source → document.json`

Docling converts the source into an ordered list of typed blocks: `heading[level]`, `paragraph`, `table`, `figure` (image extracted to file, caption attached), `footnote`, `caption`, `page_header`, `page_footer`. Page headers/footers and bare page numbers are dropped unconditionally — no mode wants them. URLs are fetched and ingested via the HTML path. Cover image extracted when present.

### 2. Structure — `document.json → chapters/NN.json`

Split into chapters via heading hierarchy (EPUB TOC when available). Each chapter is classified `front_matter` / `body` / `back_matter` — heuristics first (position, title keywords like "References", "Index", "Copyright"), cheap LLM call as tiebreaker when ambiguous. When no LLM is available (no keys, or `local_only` without Ollama), heuristics alone decide and ambiguous chapters default to `body` (safe: worst case is extra audio, never missing content). Non-body chapters are kept but flagged and default-excluded from audio; CLI/web expose include/exclude overrides.

### 3. Process — `chapters/*.json → processed/NN.txt`

Output is plain speakable text; the only markup is `[[pause]]` at section boundaries, plus `[[speaker:N]]` line prefixes in podcast mode only.

- **verbatim:** chunk-by-chunk LLM normalization with a strict change-nothing-else prompt: expand numbers/abbreviations/units, drop citation markers ("[37]", superscripts) and footnote references, "Fig. 3" → "Figure 3". A rule-based fallback (`--no-llm`, or per-chunk on validation failure) keeps the pipeline functional with no LLM configured.
- **rewrite:** content-preserving re-expression for listening. Tables → spoken summary; figures → VLM description of the extracted image, spliced at the reference point; equations → spoken or intuitive description; citation clusters → natural attribution ("Smith and colleagues found…").
- **podcast:** whole-document pass producing a condensed two-speaker dialogue script (speaker-tagged lines); rendered with two voices in synthesis.

Validation: verbatim chunks are length-ratio checked (catches the LLM summarizing when it must not); failures fall back to rule-based normalization for that chunk and are logged.

### 4. Synthesize — `processed/*.txt → audio/NN.wav`

Sentence-aware chunking (~400 chars, never splitting mid-sentence) → TTS backend → per-chapter concatenation. Backends implement one interface: `synthesize(text, voice) → wav bytes`; registered: `kokoro` (default), `openai`, `gemini`, `stub` (tone generator, for tests). Podcast speaker tags map to distinct voices. Per-chunk WAVs cached on disk keyed by (text-hash, backend, voice) — a crash at chapter 18/20 resumes at full speed.

### 5. Package — `audio/*.wav → output/`

ffmpeg produces per-chapter MP3s (ID3: title, author, track numbers) and/or one M4B (AAC) with FFMETADATA chapter markers, metadata, and cover art. Both formats can be requested in one job.

## Job model and frontends

A job = source + config (`mode`, `tts_backend`, `voice`, `privacy`, `output_formats`, chapter include/exclude) with per-stage status in `job.json`. The engine runs stages in order, skipping completed ones. `--from-stage` forces re-runs. Processed text is deliberately human-editable between stages.

**CLI (reference frontend):**

```
abc convert paper.pdf --mode rewrite
abc convert novel.epub --mode verbatim --format m4b
abc convert report.pdf --local-only
abc jobs | abc resume <id> | abc preview <id>   # preview: first ~30s of chapter 1
```

**Web UI:** upload → mode/voice/privacy pickers → live per-stage progress (SSE) → play/download; textarea editing of processed text with re-run-from-synthesize. Same engine and `jobs/` dir as the CLI. Localhost only in v1.

## Privacy

`privacy: local_only` is enforced at client construction: requesting any network backend (LLM or TTS) raises before a request is made. `job.json` records every backend that touched content, as an audit trail. Default for all jobs is API-allowed; the flag is per-job.

## Error handling

- A stage failure marks the job `failed` at that stage, error recorded in `job.json`; `resume` retries from the failed stage.
- TTS chunk failure: 2 retries, then insert silence, log warning with chunk list. Long jobs never die at 95%.
- LLM validation failure (verbatim): per-chunk fallback to rules, logged.
- Missing ffmpeg / missing model weights: detected at startup with actionable messages (`abc doctor` command).

## Testing

- Per-stage unit tests on small fixtures: a 3-page PDF (table + figure + footnotes + running headers), a 2-chapter EPUB; snapshot tests for normalization rules.
- LLM-dependent tests run against recorded responses; `--live` marker for real-API smoke tests.
- End-to-end: tiny EPUB → M4B via `stub` TTS backend; assert chapter markers via ffprobe. CI needs no weights, GPU, or API keys.

## Out of scope for v1

- RSS/podcast feed hosting, Audiobookshelf integration
- Voice cloning; PyTorch-based TTS backends (Chatterbox/Orpheus)
- Multi-user web deployment, auth
- Read-along/subtitle sync output
- Non-English content

## Open questions deferred to implementation planning

- Exact LLM prompt designs per mode (iterate against fixtures)
- Kokoro voice default and DirectML vs CPU execution-provider selection
- Whether Docling's HTML fetch suffices for paywalled/JS-heavy articles (fallback: accept saved HTML/PDF)

## Implementation Status (updated 2026-08-07)

**Plan 1 — core pipeline + CLI: SHIPPED** (main @ 690c27c; plan: `docs/superpowers/plans/2026-08-06-core-pipeline.md`). Working: EPUB/PDF → verbatim narration → per-chapter MP3s / M4B with chapters via `abc convert`, Kokoro-ONNX local TTS, resumable jobs, 99 hermetic tests + docling/kokoro-marked integration tests. Verified end-to-end on real hardware.

Deviations and additions relative to this spec, all review-adjudicated:

- **EPUB is parsed natively** (zipfile + BeautifulSoup), not via Docling — keeps the base install torch-free; Docling serves PDF/DOCX/HTML behind the `[pdf]` extra. Docling was verified against the live library (tables via `export_to_markdown`, heading rank from `item.level`).
- **Chapter include/exclude** shipped as a documented manual workaround (edit `"matter"` in `chapters/NNN.json`, `resume --from-stage process`) rather than CLI flags; flags deferred to Plan 2/3.
- **Structure-stage LLM tiebreaker** deferred to Plan 2; heuristics use exact-match for common-word keywords (prefix only for unambiguous jargon) and ambiguous → body.
- **Synthesize failure semantics exceed spec:** failure silence is never cached; degraded chapters are recorded and auto-rebuilt on the next run; a wholly-failed chapter fails the stage rather than shipping silence.
- **`--from-stage synthesize` honors edited processed text** via mtime-based rebuild (the spec's "human-editable between stages" promise).
- **Added beyond spec:** `abc preview` (~30s audition), `abc doctor`, atomic job.json writes, convert preflight (mode/backend validated before any work).
- **Mode status:** `verbatim` fully working (rule-based path; LLM path is Plan 2). `rewrite`/`podcast` rejected at preflight until Plan 2. Podcast speaker markup contract: `[[speaker:N]]` line prefixes.
- **Known-deferred minors** are ledgered in the Plan 1 final review (see git history); notable for Plan 2: figure image extraction (`assets_dir` unused on the docling path), EPUB2 cover detection, cache key omits sample_rate.

**Plan 2 — LLM layer: SHIPPED 2026-08-11** (plan: `docs/superpowers/plans/2026-08-07-llm-layer.md`; 11 tasks + final-review fix wave, 279 hermetic tests). Providers: Ollama (local, the only implicit default), Anthropic, and Kimi/Moonshot (explicit per-job opt-in paid providers via `--llm`) — superseding this spec's "frontier API by default" and "Anthropic/Gemini" wording. Rationale: chat subscriptions at both vendors exclude API billing, so paid API calls never happen implicitly.

Plan 2 controller rulings that superseded plan-literal values (each argued in the SDD ledger, now git history):
- Ollama under `local_only` is loopback-only (hostnames are treated as remote — DNS resolution is itself a network action); the registry's `is_local` accepts a predicate evaluated before construction, so a refused provider never emits a packet.
- Ollama calls send `think: false` (thinking models otherwise spend the `num_predict` budget and return empty content) and an explicit `options.num_ctx` (`ABC_OLLAMA_NUM_CTX`, default 8192) with a warning when the prompt alone cannot fit.
- Cache keys are length-prefix injective and include `max_tokens`; writes are atomic (tmp + replace); failures are never cached.
- The verbatim validator's length-ratio ceiling is 2.5 (was 1.5 — correct TTS normalization of dense numeric text measures at ~1.8; the forbidden-marker check owns the commentary failure mode).
- `<p><img/></p>`-wrapped figures are recovered (text-free wrapper bypasses the ancestor guard); corrupt EPUB assets degrade with a per-book warning instead of failing ingest.
- The output contract is one module (`process/output_contract.py`): reject where a fallback exists (verbatim/rewrite windows), sanitize where none does (fallback text), fail loud where the mode is fail-loud (podcast). Podcast requires both speakers.
- Mode switches are coherent across all three artifact directories (processed/, chapters/, audio/) via post-validation sweeps.
- The structure tiebreaker enforces "never flip every chapter out of body" as an outcome check, not window arithmetic.
- Windows PDF ingest sets `TORCHDYNAMO_DISABLE=1` (setdefault) before importing docling — its layout model's torch.compile requires MSVC and crashes otherwise.

Accepted asymmetries (reasoned in fix rounds; do not relitigate): Anthropic prompt-cache block is a no-op below the 512-token minimum (plan-mandated shape kept); `resume` has no preflight (in-stage failure, exit 1 vs preflight's 2); rewrite rejects markup on the success path but sanitizes on the fallback path; the LLM cache stores pre-validation responses.

**Open items for the user (parked plan-mandated findings):** (1) the Anthropic credential probe only detects env keys — an `ant auth login` OAuth profile silently downgrades verbatim to rules under `--llm anthropic`; (2) adaptive thinking shares the `max_tokens` budget on `claude-opus-5` — defaults of 2048/1024 can silently pay for thinking and return rule-based output; settle before real-money runs. Also unverified: any paid-provider end-to-end run (`-m llm_live`), and a listening pass on two-voice podcast audio.
**Plan 3 — web UI: SHIPPED 2026-12-27** (plan: `docs/superpowers/plans/2026-08-07-web-ui.md`; 380 hermetic tests). `abc serve` binds 127.0.0.1; routes cover job listing, upload, SSE progress, processed-text read/save, resume, and output download. Usage and screenshots are in the README.

Additions and deviations relative to the Plan 3 text:
- The frontend is one self-contained `index.html` as planned, but well past the plan's ~350-line sketch: a master–detail layout (library sidebar, composer or job view), mode and engine cards, a searchable voice picker with per-voice preview, a stage stepper, and an unsaved-changes prompt in the chapter editor.
- Extra routes: `GET /api/options` (modes, providers, TTS engines with availability, formats, stages), `GET /api/voices`, and `GET /api/voices/preview` (a fixed sample sentence, synthesized once and cached under `jobs/.voice-previews/`).
- Saving chapter text is refused while the job is running (409) and for a chapter that does not exist (404).
- `Job.save` / `Job.load` retry on Windows sharing violations: the UI's once-a-second read of `job.json` could collide with the pipeline's atomic replace and kill the run.
- The detail view offers Resume for a job that is neither running nor finished (server restarted, or a run that died before recording a failure).

**Also shipped 2026-12-26/27, outside the three plans:**
- OpenRouter LLM provider (`--llm openrouter`, opt-in, refused under `local_only`); Kimi and OpenRouter share one OpenAI-compatible client. This largely sidesteps the two parked Anthropic items above for anyone using OpenRouter, though they remain open for `--llm anthropic`. Verified live for `summary`, `rewrite`, and `podcast` on a short document.
- `summary` mode: a single-narrator whole-document summary with a word target of a quarter of the source, capped at about ten minutes. Stray markup is sanitized rather than rejected (unlike podcast), since plain prose loses nothing by it.
- Native `.txt` / `.md` ingest, so plain text needs no Docling.
- TTS: voice listing and validation at preflight; British Kokoro voices phonemized as `en-gb`; Kokoro's Hindi voices are not offered (owner preference). A second backend, `openrouter`, reaches hosted voices through OpenRouter's speech endpoint (non-local, opt-in, decoded through ffmpeg) — this stands in for the spec's planned OpenAI/Gemini TTS backends. Its picker is curated to English plus Chinese-, Japanese- and Korean-accented English.

**Still unverified:** a full-length book or a real PDF through the LLM modes; a full conversion with the hosted voices (previews only so far); a listening pass on two-voice podcast audio and on the accent voices.
