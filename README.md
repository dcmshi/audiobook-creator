# audiobook-creator

Turn EPUBs, PDFs, Word documents, and plain text into audiobooks — per-chapter
MP3s or an M4B with chapter markers — using local-first TTS. Runs entirely on
your machine unless you opt in to a hosted LLM.

## Prerequisites

- **Python 3.13** managed with [uv](https://docs.astral.sh/uv/)
- **ffmpeg + ffprobe on PATH** — e.g. `winget install Gyan.FFmpeg` (restart your
  shell afterwards so the PATH change is picked up by `uv run`)
- **Kokoro model files** (local TTS voice, ~340 MB total) in `models/`:

      mkdir models
      curl -L -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
      curl -L -o models/voices-v1.0.bin  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

  Set `ABC_MODELS_DIR` to keep them elsewhere.

> **PDF ingest on Windows.** docling's layout model compiles through PyTorch
> Inductor, which shells out to MSVC. Without `cl.exe` on `PATH` that aborts the
> run, so `TORCHDYNAMO_DISABLE=1` is set for you before docling loads. Set it
> yourself to override.

## Setup

    uv sync                 # base install (EPUB, .txt, .md)
    uv sync --extra pdf     # + PDF/DOCX/HTML via Docling (pulls the PyTorch stack)
    uv run abc doctor       # verify ffmpeg, docling, and model files

## Usage

    uv run abc convert book.epub                          # -> M4B with chapters
    uv run abc convert paper.pdf --format mp3             # per-chapter MP3s
    uv run abc convert book.epub --format m4b --format mp3
    uv run abc convert notes.txt                          # .txt / .md, no extra needed
    uv run abc convert report.docx                        # Word, via the pdf extra
    uv run abc convert report.pdf --local-only            # hard-block network backends
    uv run abc convert book.epub --voice am_adam          # pick a Kokoro voice

    uv run abc jobs                                       # list jobs + stage status
    uv run abc resume <job-id>                            # continue a failed/interrupted job
    uv run abc preview <job-id>                           # ~30s audition -> output/preview.wav
    uv run abc doctor                                     # environment checkup
    uv run abc serve                                      # web UI at http://127.0.0.1:8765

Outputs land in `jobs/<job-id>/output/`.

## Web UI

`uv run abc serve` starts a local page over the same engine and the same `jobs/`
directory as the CLI, so a job started in one shows up in the other. Drop a
file on the page, pick the mode, voice, output formats and privacy options, and
watch each stage's progress live. When it finishes, play or download the result
in the browser, or open a chapter's processed text, fix what the narration got
wrong, and re-synthesize — only the chapters you changed are rebuilt.

The voice picker lists the voices in the installed Kokoro voices file (50 of
v1.0's 54 — the Hindi ones are left out — grouped by language and gender) with a preview that plays a short sample;
podcast mode gets one picker per host. British voices are phonemized as British
English. The other languages' voices will read English text with an accent —
the pipeline itself is English-only.

### Hosted voices (optional, paid)

`--tts-backend openrouter` (or "OpenRouter voices" in the web UI) uses the same
`OPENROUTER_API_KEY` as the LLM provider to reach more natural hosted voices:
English voices from Microsoft, ElevenLabs and Google, plus native Chinese,
Korean and Japanese speakers who read English with that accent. A voice is
named `<model>::<voice>`:

    uv run --env-file .env abc convert book.epub --tts-backend openrouter \
        --voice "microsoft/mai-voice-2.1-flash::zh-CN-Mei:MAI-Voice-2.1-Flash"

This sends the book's text to OpenRouter and is billed per character — on
2026-12-27, $15 per million characters for the Microsoft and Inworld voices and
$40 for ElevenLabs, so a 500,000-character book is roughly $7.50 to $20. It is
refused under `--local-only`, and never used unless a job names it. Finished
chunks are cached, so resuming a job does not pay for them twice.
`ABC_OPENROUTER_TTS_MODELS` (comma-separated) replaces the model list.

    uv run abc serve --port 9000 --jobs-dir D:/audiobooks/jobs
    uv run --env-file .env abc serve                      # with API keys for paid LLM modes

The server binds `127.0.0.1` only and has no login: it is a single-user tool for
this machine, not something to expose on a network. Conversions run one at a
time; a second upload queues behind the first.

## LLM-powered modes

Four text modes. `verbatim` needs no LLM; the others do.

| Mode | What it produces | LLM |
|---|---|---|
| `verbatim` (default) | The book read as written, with abbreviations, numbers and citation markers cleaned up | Optional — improves the cleanup, falls back to rules |
| `rewrite` | The same content re-expressed for listening: tables summarised aloud, figures described, citations spoken naturally | Required |
| `podcast` | A two-host conversation covering the whole document, rendered in two voices | Required |
| `summary` | A single-narrator spoken summary of the whole document, about ten minutes | Required |

    uv run abc convert book.epub --mode rewrite
    uv run abc convert paper.pdf --mode podcast --llm anthropic
    uv run --env-file .env abc convert report.docx --mode summary --llm openrouter
    uv run abc convert book.epub --no-llm                  # rule-based text only

### Providers

| Provider | Cost | How it is chosen |
|---|---|---|
| `ollama` | Free, runs on your machine | **Default.** Used automatically when Ollama is running |
| `openrouter` | Paid API, one key for many models | Only with `--llm openrouter` or `ABC_LLM=openrouter` |
| `anthropic` | Paid API | Only with `--llm anthropic` or `ABC_LLM=anthropic` |
| `kimi` | Paid API | Only with `--llm kimi` or `ABC_LLM=kimi` |

A paid provider never runs unless you ask for it. With no flag and no Ollama
running, `verbatim` quietly uses its rule-based path and the other two modes
refuse to start rather than spending money you did not authorise.

> **Billing warning — a chat subscription is not API access.** Claude Pro/Max
> and Kimi memberships do **not** include API usage. Both vendors bill the API
> separately, per token, against an API key you create yourself. This is exactly
> why paid providers are opt-in per job.

`openrouter` is the cheap route: its default model, `deepseek/deepseek-v4.1-flash`,
was listed at $0.05 per million input tokens and $0.24 per million output on
2026-12-27, which puts a whole-book `summary` or `podcast` at about a cent and a
chunked `rewrite` at a few cents. Any model on OpenRouter works through
`ABC_OPENROUTER_MODEL`; check its current price there first. Direct `anthropic`
and `kimi` cost more — dollars per book on the frontier models. `ollama` is free
but slow on a CPU — fine for `verbatim` and `rewrite`, which are chunked, and
painful for `podcast` and `summary`, which send the whole document in one call.

Keys can live in a `.env` file (git-ignored; see `.env.example`), loaded with
`uv run --env-file .env abc ...`.

### Environment variables

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | OpenRouter credentials |
| `ABC_OPENROUTER_MODEL` | OpenRouter model (default `deepseek/deepseek-v4.1-flash`) |
| `ABC_OPENROUTER_REASONING` | Reasoning effort sent to OpenRouter (default `low`; `off` sends none) |
| `ABC_OPENROUTER_URL` | OpenRouter endpoint (default `https://openrouter.ai/api/v1`) |
| `ANTHROPIC_API_KEY` | Anthropic credentials |
| `ABC_LLM_MODEL` | Anthropic model (default `claude-opus-5`) |
| `MOONSHOT_API_KEY` | Kimi credentials |
| `ABC_KIMI_MODEL` | Kimi model (default `kimi-k2.6`) |
| `ABC_KIMI_URL` | Kimi endpoint (default `https://api.moonshot.ai/v1`) |
| `ABC_OLLAMA_MODEL` | Ollama model (default `qwen3:14b`) |
| `ABC_OLLAMA_URL` | Ollama endpoint (default `http://localhost:11434`) |
| `ABC_OLLAMA_NUM_CTX` | Ollama context window (default `8192`) |
| `ABC_LLM` | Force a provider without the flag: `openrouter`, `anthropic`, `kimi`, `ollama`, or `none` |

`uv run abc doctor` reports which of the four are usable.

### Privacy

`--local-only` hard-blocks every network backend for that job, so work
documents stay on the machine. Under `--local-only` the OpenRouter, Anthropic
and Kimi providers are refused outright, and Ollama is accepted only when its URL points
at this machine — a LAN or hosted Ollama is still off-box and is rejected
before a single request is sent.

`--no-llm` skips the LLM entirely and uses the rule-based text path. It applies
to `verbatim` only; the other modes have nothing to fall back to and will
tell you so.

## The job directory

Every conversion is a resumable job with inspectable intermediate files:

    jobs/<id>/
    ├── job.json          # config + per-stage status + warnings
    ├── document.json     # extracted document (ingest)
    ├── chapters/NNN.json # chapter split + front/body/back classification (structure)
    ├── processed/NNN.txt # speakable text, human-editable (process)
    ├── audio/NNN.wav     # per-chapter audio + chunk cache (synthesize)
    └── output/           # final MP3s / M4B (package)

Each stage skips work that already exists, so `abc resume` continues where a
crash or Ctrl-C left off — long TTS runs never start over.

## Fix the text, keep the audio

The processed text is meant to be edited. If the narration mangles something:

1. Edit `jobs/<id>/processed/NNN.txt` (plain text; `[[pause]]` marks pauses)
2. `uv run abc resume <id> --from-stage synthesize`

Only chapters whose text changed are re-synthesized; unchanged chunks come from
the cache.

**Include or exclude chapters:** the structure stage classifies chapters as
`front_matter` / `body` / `back_matter`, and only `body` is narrated. If a
chapter was misclassified, edit its `"matter"` field in
`jobs/<id>/chapters/NNN.json` and run
`uv run abc resume <id> --from-stage process`.

## Project status

v0.3 (Plans 1-3 of 3): verbatim narration with rule-based cleanup, Kokoro
local TTS, EPUB + PDF ingest, MP3/M4B packaging, plus the LLM layer —
spoken-friendly `rewrite`, two-voice `podcast`, single-narrator `summary`,
figure and table verbalization, and figure descriptions via vision — plus an
OpenRouter provider and native `.txt` / `.md` ingest, and a localhost web UI
(`abc serve`) for upload, live progress, text editing and playback. Design docs
live in `docs/superpowers/specs/`.
