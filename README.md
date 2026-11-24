# Clipper

[![tests](https://github.com/anik-c/clipper/actions/workflows/tests.yml/badge.svg)](https://github.com/anik-c/clipper/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**Turn a long gaming, podcast or livestream recording into ready-to-post vertical shorts.**

Clipper finds the strongest moments in a video, reframes them to 9:16 (1080x1920), burns in
word-by-word captions and a headline, and writes a title, description and hashtags for each
clip. Before you export, a built-in editor lets you place the streamer's facecam and the
gameplay, style the captions, and trim or cut each clip. Made for YouTube Shorts, Instagram
Reels, TikTok and Facebook Reels.

Everything runs on your own computer. Using an AI model (Claude, GPT, Gemini, a local Ollama
model, ...) to pick the moments is optional.

![The clip editor: live 9:16 preview, layout and caption controls, timeline with a cut, and a clickable transcript](docs/editor.png)

## Features

- **Finds the moments worth posting**: audio excitement (reactions, hype, sudden noise),
  hook phrases, laughter and speech density, or an AI model of your choice reading the
  timestamped transcript.
  Clips start and end on whole sentences.
- **Facecam-aware layouts**: detects a streamer's camera overlay and stacks it above or below
  the gameplay, or puts it in a corner. Also full-frame crop (centred on the speaker), square
  and fit-to-frame over a blurred background.
- **Live editor in the browser**: drag and resize the facecam and gameplay boxes, choose what
  part of the original each one shows, and see the result instantly. No re-rendering while
  you edit.
- **Caption styling**: any installed font, size, text / spoken-word / outline colours,
  outline, shadow, words per line, upper case, pop animations and position, plus
  ready-made looks.
- **Effects**: colour looks (vivid, warm, cool, black & white, vintage, moody), vignette,
  slow push-in or punch-in zooms at cuts, fade in / out and a progress bar. Captions stay
  sharp on top.
- **Trim and cut**: timeline with the audio waveform, trim handles, range cuts, and cutting
  by selecting words in the transcript. Undo and redo, autosave.
- **Reusable styles**: copy a clip's look to every clip of a video, or save it for future
  videos.
- **Fast, accurate exports**: uses a GPU H.264 encoder when one works (NVENC, VAAPI, Quick
  Sync) and falls back to libx264 or libopenh264. Audio normalised to -14 LUFS.
- **Web app and CLI**, and the CLI can render from hand-edited JSON.

## Requirements

- **Python 3.10+**
- **ffmpeg** with libass (most distribution and Homebrew builds have it)
- Recommended: the **Montserrat** font for the default caption look
  (`sudo dnf install julietaula-montserrat-fonts`, `sudo apt install fonts-montserrat`,
  or `brew install --cask font-montserrat`). Any installed font can be picked in the editor.
- Optional: an NVIDIA GPU with CUDA for faster transcription and encoding
- Optional: an API key for an AI model to pick and title the clips: Anthropic (Claude, the
  default), OpenAI, Google Gemini, OpenRouter, Groq, Mistral, DeepSeek or xAI. Or a local
  model through [Ollama](https://ollama.com/) or LM Studio, which needs no key and keeps
  everything offline. See [AI models](#ai-models).

Developed and tested on Linux. macOS should work; Windows is untested.

## Install

```bash
git clone https://github.com/anik-c/clipper.git
cd clipper
uv venv && uv pip install -e ".[dev]"
# or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

The first run downloads the Whisper speech model (about 75 MB for `tiny`, 480 MB for `small`).

## Quick start

```bash
.venv/bin/clipper serve        # then open http://127.0.0.1:8000
```

1. Drop a video in, or paste the full path of a file already on your computer (no copy is made).
2. Choose how many clips, their length range and the starting layout, then click **Find clips**.
3. When analysis finishes, click **Edit** on a clip, adjust it, and click **Export clip**.
   Or use **Export all** on the home screen.
4. Download the MP4s and use **Copy caption** for the title, description and hashtags.

Tick **Export right away** when adding a video to skip editing and get finished clips directly.

## Using the editor

| Area | What you can do |
|---|---|
| **Layout** | Face top, Face bottom, Face corner, Fill, Square, Fit. Drag a box on the preview to move it, drag its corners to resize (hold Shift to keep its shape). The small picture of the original frame sets *what* each box shows: drag the Facecam box over the streamer's camera. Borders, blurred or solid background. |
| **Captions** | Font, size, colours for text, spoken word and outline, outline width, shadow, words per line, upper case, animation, height. You can also drag the caption on the preview. |
| **Title** | Text, font, size, colours, height, and whether it shows for the first few seconds or the whole clip. |
| **Styles** | Copy the layout, captions and title look to every other clip, or save them as a named style. |
| **Timeline** | Drag the yellow handles to trim. Drag across the timeline, or select words in the transcript, then press `X` to cut. Click a cut and press `Delete` to bring it back. |

**Keyboard:** `Space` play/pause · `←` `→` seek 1 s (`Shift` 5 s, `Alt` one frame) ·
`I` / `O` set start / end at the playhead · `X` cut selection · `Delete` remove selected cut ·
`Ctrl+Z` / `Ctrl+Shift+Z` undo / redo · `Esc` back.

The preview is drawn from a small proxy copy, so it is close to the export but not
pixel-identical (fonts in particular). Export a clip to see the exact result.

## Command line

```bash
# Find, frame and export 8 clips of 20-45 s
.venv/bin/clipper make stream.mp4 -n 8 --min 20 --max 45
# -> output/stream/clip_01.mp4 ... and clips.json with titles, descriptions, hashtags

# Analyse only, edit the JSON by hand, then render
.venv/bin/clipper make stream.mp4 --edit-only --layout facecam_top
$EDITOR output/stream/edits/clip_01.json
.venv/bin/clipper render output/stream --clip 1      # omit --clip to render every clip
```

`clipper make --help` lists every option: content type, layout, Whisper model, language,
captions on or off, and AI selection.

## How moments are picked

1. **Audio excitement**: loudness of every half second compared with the video's own
   baseline, plus sudden rises. This catches reactions, hype and in-game action.
2. **Transcript**: faster-whisper with word timestamps, regrouped into sentences so clips
   start and end on whole thoughts.
3. **Selection**
   - With an AI model available (see below), it reads the timestamped transcript (loud
     stretches marked) and picks, titles and describes the clips.
   - Without one, a built-in scorer ranks every candidate window by excitement, hook words,
     speech density and how strong its opening seconds are. It also fills any slots the
     model leaves.

`--ai off` always uses the built-in scorer; `--ai on` fails instead of falling back.

## AI models

Name a model as `provider:model`, with `--llm` on the CLI, the **AI model** field in the web
app, or the `CLIPPER_LLM` environment variable (the default for both). Without any of these,
Clipper uses Claude (`anthropic:claude-opus-5-5`).

| Provider | Example | Credentials |
|---|---|---|
| `anthropic` | `anthropic:claude-opus-5-5` | `ANTHROPIC_API_KEY` (or an `ant auth login` profile) |
| `openai` | `openai:<model>` | `OPENAI_API_KEY` |
| `gemini` | `gemini:<model>` | `GEMINI_API_KEY` |
| `openrouter` | `openrouter:<vendor>/<model>` | `OPENROUTER_API_KEY` |
| `groq`, `mistral`, `deepseek`, `xai` | `groq:<model>` | `GROQ_API_KEY`, `MISTRAL_API_KEY`, `DEEPSEEK_API_KEY`, `XAI_API_KEY` |
| `ollama` | `ollama:llama3.2` | none (local server on port 11434) |
| `lmstudio` | `lmstudio:<model>` | none (local server on port 1234) |

```bash
CLIPPER_LLM=ollama:llama3.2 .venv/bin/clipper serve
.venv/bin/clipper make stream.mp4 --llm openai:<model>
# any other OpenAI-compatible server (vLLM, llama.cpp, a proxy, ...):
CLIPPER_LLM_BASE_URL=http://localhost:8080/v1 .venv/bin/clipper make stream.mp4 --llm openai:<model>
```

Everything except `anthropic` goes through the OpenAI Chat Completions API, asking for JSON
that matches a schema. Larger models pick noticeably better moments; small local models
work but may need `--ai auto` so a malformed answer falls back to the built-in scorer.

## Layouts

| Layout | Best for |
|---|---|
| `facecam_top` / `facecam_bottom` | Streams with a camera overlay: face in a strip above / below the gameplay |
| `facecam_pip` | Gameplay that needs the full height, with the face in a corner |
| `fill` | Talking heads and podcasts: crop to 9:16 centred on the speaker |
| `square` | Gameplay and screen shares: centre square over a blurred background |
| `fit` | Keep the whole frame over a blurred background |
| `auto` | Facecam on top when a camera overlay is found in gaming or stream content, `fill` for a talking head, otherwise `square` |

The facecam is found by sampling frames across the whole video and looking for a face that
stays in one place. If it picks the wrong spot, drag the Facecam box in the editor.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CLIPPER_LLM` | `anthropic:claude-opus-5-5` | AI model that picks and titles clips (see [AI models](#ai-models)) |
| `CLIPPER_LLM_BASE_URL` | provider default | Point the provider at another OpenAI-compatible (or Anthropic) endpoint |
| `CLIPPER_LLM_API_KEY` | unset | API key for the chosen provider, if not in its usual variable |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ... | unset | Provider credentials |
| `CLIPPER_DATA` | `./data` | Where the web app keeps uploads, jobs and exports |
| `CLIPPER_ENCODER` | auto | Force an encoder: `h264_nvenc`, `h264_vaapi`, `h264_qsv`, `libx264`, `libopenh264` |

**Speed vs accuracy.** Transcription is the slow step and is cached per video, so re-running
with other clip settings is quick. Models from fastest to most accurate: `tiny`, `base`,
`small` (web app default), `medium`, `large-v3-turbo`. A GPU makes the larger models practical.

**On Linux with Intel graphics**, hardware encoding needs the full VAAPI driver
(`intel-media-driver`; on Fedora it comes from RPM Fusion). Without it Clipper falls back to
software encoding automatically.

## Privacy and security

- Videos, transcripts and exports stay on your machine, under `data/` (web app) or `output/` (CLI).
- With a hosted AI model, the **transcript text** (not the video or audio) is sent to that
  provider's API to choose clips. A local model (Ollama, LM Studio) keeps it on your machine. Use `--ai off`, or "Built-in only" in the web app, to keep
  everything offline after the Whisper model has been downloaded.
- The web server has no login and can read video files by path. It listens on `127.0.0.1`
  only. Do not run it with `--host 0.0.0.0` on a network you do not trust.
- Uploaded videos are kept until you remove the job, because re-exporting needs the source.

Only clip videos you have the right to use and republish.

## Development

```bash
.venv/bin/python -m pytest
```

The tests need ffmpeg on the PATH. One of them renders a real clip.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the pipeline, the edit format,
the editor and the HTTP API fit together.

Issues and pull requests are welcome. Please include a test for behaviour changes and keep
the frontend dependency-free: plain JavaScript with no build step.

## License

[MIT](LICENSE)
