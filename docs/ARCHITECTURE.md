# Architecture

Clipper is a local Python app: a processing pipeline built on ffmpeg and faster-whisper, a
small FastAPI server, and a no-build vanilla-JS editor. This page is for people changing the
code; the [README](../README.md) covers using it.

## Three stages

```
                 ┌──────────────────── ANALYZE (once per video) ────────────────────┐
 video ────────► │ probe → 16 kHz PCM → loudness / excitement → whisper transcript  │
                 │ → pick moments (AI model or heuristic) → facecam detection        │
                 │ → default EditDecision + low-res proxy for every clip             │
                 └───────────────────────────────┬───────────────────────────────────┘
                                                 │  edits/clip_NN.json
                 ┌───────────────── EDIT (browser, no ffmpeg) ───────────────────────┐
                 │ canvas preview of the EditDecision drawn from the proxy           │
                 │ drag boxes, style text, trim, cut  →  PUT /edit (autosave)        │
                 └───────────────────────────────┬───────────────────────────────────┘
                                                 │
                 ┌───────────────── RENDER (one ffmpeg run per clip) ────────────────┐
                 │ EditDecision → filtergraph.build + captions.build_ass → H.264 MP4 │
                 └───────────────────────────────────────────────────────────────────┘
```

Analysis is slow (transcription dominates) and its results are cached. Editing never runs
ffmpeg. Rendering reads only the saved edit, the cached transcript and the source video, so
an edit can be re-exported any number of times without re-analysing.

## The edit document

`models.EditDecision` is the single description of a clip:

| field | meaning |
|---|---|
| `start`, `end` | source-time trim, seconds |
| `cuts` | source-time ranges removed inside the trim (merged, sorted) |
| `layout` | preset name, or `custom` once a box is dragged |
| `main`, `facecam` | `Region`s: `src` rect in the source frame → `dst` rect on the 9:16 canvas, optional border |
| `background` | `blur` (blurred video) or `color` |
| `captions` | `CaptionStyle`: font, size, colours, outline, shadow, height, words per line, case, animation |
| `title` | `TitleStyle`: text plus the same look options and how long it shows |
| `effects` | `Effects`: colour look, vignette, zoom (`slow` / `punch`), fade, progress bar; applied to the whole frame before captions |

All geometry is normalized to 0..1, so one edit works for the source, the proxy and the
1080x1920 output. A region's `src` is shrunk around its centre to the shape of its `dst`
before scaling (`filtergraph.crop_box`, mirrored by `cropBox` in `editor.js`), so nothing is
ever stretched and the preview matches the export.

`kept_ranges()` and `source_to_output()` map source time to clip time through the cuts. The
caption builder, the renderer and the editor all use the same mapping.

## Modules

| file | role |
|---|---|
| `pipeline.py` | `analyze()`, `render_clip()`, `process()`; job folder storage helpers |
| `media.py` | ffprobe / ffmpeg wrappers, encoder selection by real test encode, progress parsing |
| `signals.py` | loudness envelope and excitement score from memory-mapped PCM |
| `transcribe.py` | faster-whisper (CUDA when available, else int8 CPU), sentence regrouping |
| `highlights.py` | moment picking: AI model with structured output, heuristic scorer as fallback / filler |
| `llm.py` | model-agnostic structured-JSON call: Anthropic SDK, or any OpenAI-compatible API (OpenAI, Gemini, Ollama, ...) |
| `facecam.py` | samples frames across the video, finds a steady face, infers a stream overlay box |
| `layouts.py` | layout presets → `main` / `facecam` regions |
| `filtergraph.py` | pure `EditDecision` → ffmpeg `filter_complex` (trim + concat, background, overlays, effects, captions); `LOOKS` colour matrices shared with the editor |
| `captions.py` | word re-timing through cuts, word grouping, ASS subtitle file from the styles |
| `render.py` | runs the export; per-clip face position; default layout choice; thumbnails |
| `proxy.py` | 540p seek-friendly proxy around each clip for the editor |
| `server.py` | FastAPI app, single worker thread for analysis and export jobs |
| `cli.py` | `clipper make`, `clipper render`, `clipper serve` |
| `static/` | `index.html`, `style.css`, `app.js` (home), `editor.js` (editor), `util.js` |

## Job folder

```
data/jobs/<job id>/
  job.json                 server state (status, progress, export states)
  clips.json               analysis summary + per-clip metadata
  edits/clip_NN.json       current EditDecision
  edits/clip_NN.auto.json  what analysis suggested (used by Reset)
  proxy_NN.mp4             editor proxy
  clip_NN.mp4 / .jpg       exported clip and thumbnail
  .work/                   transcript.json, loudness.npy, faces.json caches
```

The CLI uses the same layout under `output/<video name>/`.

## HTTP API

| method | path | purpose |
|---|---|---|
| PUT | `/api/upload?name=` | stream a video upload to disk |
| POST | `/api/jobs` | start analysis (`upload_id` or `path`, plus `Options`) |
| GET | `/api/jobs`, `/api/jobs/{id}` | job state and results |
| DELETE | `/api/jobs/{id}` | remove a job and its files |
| GET | `/api/jobs/{id}/clips/{n}/editor` | everything the editor needs for one clip |
| PUT | `/api/jobs/{id}/clips/{n}/edit` | save an `EditDecision` (validated) |
| GET | `/api/jobs/{id}/clips/{n}/layout?layout=` | regions for a preset on this clip |
| POST | `/api/jobs/{id}/clips/{n}/reset` | restore the analysis default |
| POST | `/api/jobs/{id}/clips/{n}/render` | queue an export |
| POST | `/api/jobs/{id}/render` | queue exports of every clip |
| POST | `/api/jobs/{id}/apply-style` | copy one clip's layout / captions / title look to the others |
| GET/POST/DELETE | `/api/presets` | saved styles |
| POST | `/api/jobs/{id}/clips/{n}/apply-preset` | apply a saved style to a clip |
| GET | `/api/fonts` | installed font families (fontconfig) |
| GET | `/media/{id}/{file}` | clips, thumbnails, proxies (HTTP range requests) |

The server has no authentication and accepts local file paths, so it binds to 127.0.0.1 by
default. Do not expose it to a network you do not trust.

## Testing

`tests/test_core.py` covers the excitement signal, clip picking, sentence splitting, caption
styling and re-timing through cuts, edit validation, every layout preset at several source
sizes, the filtergraph builder, and a real render with cuts checked with ffprobe. CI runs
them on Ubuntu with the distro ffmpeg.
