# audiobook-creator

Turn EPUBs, PDFs, Word documents, and plain text into audiobooks — per-chapter
MP3s or an M4B with chapter markers. It runs on your machine with a local
voice by default; hosted LLMs and hosted voices are opt-in per job.

![The web UI: choose a file, how it should be read, a voice, and options](docs/images/web-composer.png)

## What it does

- **Reads four ways:** word for word (`verbatim`), re-expressed for listening
  (`rewrite`), as a two-host conversation (`podcast`), or as a ten-minute
  spoken `summary`.
- **Takes** `.epub`, `.txt`, and `.md` out of the box; `.pdf`, `.docx`, and
  HTML with the optional Docling extra.
- **Speaks** with Kokoro, a local voice model (50 voices, free), or with hosted
  voices through OpenRouter (paid), including Chinese-, Japanese- and
  Korean-accented English.
- **Two frontends, one engine:** a web UI (`abc serve`) and a CLI (`abc`),
  sharing the same resumable jobs.

## Install

You need **Python 3.13** with [uv](https://docs.astral.sh/uv/), and **ffmpeg +
ffprobe on PATH** (e.g. `winget install Gyan.FFmpeg`, then restart your shell
so `uv run` sees the new PATH).

    uv sync                 # base install: EPUB, .txt, .md
    uv sync --extra pdf     # optional: PDF / DOCX / HTML via Docling (pulls PyTorch)

Download the Kokoro model files (~340 MB) into `models/`:

    mkdir models
    curl -L -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
    curl -L -o models/voices-v1.0.bin  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

Set `ABC_MODELS_DIR` to keep them elsewhere. Then check the setup:

    uv run abc doctor       # ffmpeg, docling, model files, and which LLM providers are usable

For the paid features, copy `.env.example` to `.env` (git-ignored), add your
`OPENROUTER_API_KEY`, and start commands with `uv run --env-file .env`.

> **PDF ingest on Windows.** docling's layout model compiles through PyTorch
> Inductor, which shells out to MSVC. Without `cl.exe` on `PATH` that aborts the
> run, so `TORCHDYNAMO_DISABLE=1` is set for you before docling loads. Set it
> yourself to override.

## Using the web UI

    uv run abc serve                                      # http://127.0.0.1:8765
    uv run --env-file .env abc serve                      # with keys for the paid options
    uv run abc serve --port 9000 --jobs-dir D:/audiobooks/jobs

Open the address it prints. A conversion is four choices and a button:

1. **The file** — drop it on the page or choose it.
2. **How should it be read?** — one of the four modes; each card says whether
   it needs an LLM.
3. **Voice** — pick the speech engine, then a voice. Every voice has a play
   button for a short sample.
4. **Options** — LLM provider, output formats (M4B and/or MP3), *Local only*
   (block every network service for this job), and *No LLM* (verbatim only).

The line above **Convert** spells out what will happen, including anything
paid or sent over the network. If a job cannot run as configured, the reason
appears next to the button and nothing is created.

### Choosing a voice

![The voice picker, filtered to the accent voices of the hosted engine](docs/images/web-voices.png)

The picker is searchable and grouped, and every group is tagged with the
engine it belongs to: **Kokoro · free** or **OpenRouter · paid**. Switching the
speech engine swaps the list. Podcast mode shows two pickers, one per host.

### Following a job

![A finished job: players and downloads, the five stages, and the chapter text editor](docs/images/web-job.png)

The **Library** on the left lists every job, including ones started from the
CLI. Opening one shows:

- **Progress** through the five stages (ingest, structure, process,
  synthesize, package). Synthesize is the long one.
- **Listen** — a player and a download link for each output, once it is ready.
- **Chapter text** — the exact text that was spoken. Fix what the narration
  got wrong, **Save**, then **Re-synthesize**: only the chapters you changed
  are rebuilt.
- **Retry / Resume** — shown when a stage failed or a run was interrupted.

The server binds `127.0.0.1` only and has no login: it is a single-user tool
for this machine, not something to expose on a network. Conversions run one at
a time; a second upload queues behind the first.

## Using the CLI

    uv run abc convert book.epub                          # -> M4B with chapters
    uv run abc convert paper.pdf --format mp3             # per-chapter MP3s
    uv run abc convert book.epub --format m4b --format mp3
    uv run abc convert notes.txt                          # .txt / .md, no extra needed
    uv run abc convert report.docx                        # Word, via the pdf extra
    uv run abc convert book.epub --voice bf_emma          # pick a Kokoro voice
    uv run abc convert book.epub --no-llm                 # word for word, rule-based cleanup only
    uv run abc convert report.pdf --local-only            # hard-block network backends

    uv run abc jobs                                       # list jobs + stage status
    uv run abc resume <job-id>                            # continue a failed/interrupted job
    uv run abc preview <job-id>                           # ~30s audition -> output/preview.wav
    uv run abc doctor                                     # environment checkup

Outputs land in `jobs/<job-id>/output/`.

## Voices

| Engine | Cost | Voices |
|---|---|---|
| `kokoro` (default) | Free, runs on your machine | 50: American and British English, plus Spanish, French, Italian, Brazilian Portuguese, Japanese and Mandarin voices |
| `openrouter` | Paid per character; text is sent to OpenRouter | 78: English from Microsoft (US, UK, Australia), ElevenLabs and Google, plus Chinese-, Japanese- and Korean-accented English |

**Kokoro.** Voice ids are `<language><gender>_<name>`: `af_heart` is an
American English female voice, `bm_george` a British male one. British voices
are phonemized as British English. The other languages' voices read English
text with an accent — the pipeline itself is English-only. The Hindi
voices in the model file are not offered.

**OpenRouter voices (optional).** `--tts-backend openrouter`, or "OpenRouter
voices" in the web UI, uses the same `OPENROUTER_API_KEY` as the LLM provider;
no separate account with a voice vendor is needed. The accent voices are native
Chinese, Japanese and Korean speakers reading English. A voice is named
`<model>::<voice>`:

    uv run --env-file .env abc convert book.epub --tts-backend openrouter \
        --voice "microsoft/mai-voice-2.1-flash::zh-CN-Mei:MAI-Voice-2.1-Flash"

This is billed per character — on 2026-12-27, $15 per million characters for
the Microsoft and Inworld voices and $40 for ElevenLabs, so a
500,000-character book is roughly $7.50 to $20. It is refused under
`--local-only`, and never used unless a job names it. Finished chunks are
cached, so resuming a job does not pay for them twice; a preview in the web UI
costs a fraction of a cent once and is cached after that.
`ABC_OPENROUTER_TTS_MODELS` (comma-separated) replaces the model list.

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

`verbatim --no-llm` is the closest to a word-for-word reading. It still drops
bracketed citation markers like `[12]`, expands a few abbreviations ("e.g.",
"et al.", "Fig."), says "percent" for `%`, and skips front and back matter
such as the contents page and references.

### Providers

| Provider | Cost | How it is chosen |
|---|---|---|
| `ollama` | Free, runs on your machine | **Default.** Used automatically when Ollama is running |
| `openrouter` | Paid API, one key for many models | Only with `--llm openrouter` or `ABC_LLM=openrouter` |
| `anthropic` | Paid API | Only with `--llm anthropic` or `ABC_LLM=anthropic` |
| `kimi` | Paid API | Only with `--llm kimi` or `ABC_LLM=kimi` |

A paid provider never runs unless you ask for it. With no flag and no Ollama
running, `verbatim` quietly uses its rule-based path and the other modes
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
| `ABC_OPENROUTER_TTS_MODELS` | Hosted voice models offered, comma-separated (default: Microsoft MAI, ElevenLabs Flash, Gemini Flash TTS, Inworld) |
| `ABC_MODELS_DIR` | Where the Kokoro model files live (default `models/`) |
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
and Kimi providers and the OpenRouter voices are refused outright, and Ollama is accepted only when its URL points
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

The processed text is meant to be edited — in the web UI's chapter editor, or
by hand. If the narration mangles something:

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

v0.3 — all three planned stages are in: the core pipeline and CLI, the LLM
layer (`rewrite`, `podcast`, `summary`, figure and table verbalization), and
the web UI. Beyond the original plan: an OpenRouter LLM provider, native
`.txt` / `.md` ingest, voice previews, and hosted voices. Not yet done: a
length setting for summaries, and chapter include/exclude in the web UI.
Design docs live in `docs/superpowers/specs/`.
