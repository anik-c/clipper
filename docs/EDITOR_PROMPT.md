# Build prompt: clip editor for Clipper

Copy everything below the line into a new Claude Code session opened in this repo.

---

## Context

You are working on **Clipper** (this repo), a local Python app that turns a long gaming,
podcast or livestream recording into vertical 1080x1920 shorts. Read `README.md` and every
file in `clipper/` before changing anything. Ignore `engine.md` (an old session log).

Current pipeline (`clipper/pipeline.py::process`), one shot, no human in the loop:

```
probe (media.py) -> extract 16 kHz PCM -> loudness/excitement (signals.py)
-> faster-whisper transcript, cached in <job>/.work/transcript.json (transcribe.py)
-> pick clips: Claude or heuristic scorer (highlights.py)
-> per clip: Haar face detect (render.py::find_face_x) -> choose layout fill|square|fit
-> build ASS captions (captions.py, hard-coded style) -> ffmpeg encode -> thumbnail
-> clips.json
```

Web app: `clipper/server.py` (FastAPI, one background worker thread, jobs persisted as
`data/jobs/<id>/job.json`) and a single vanilla-JS page `clipper/static/index.html`.
CLI: `clipper/cli.py`. Tests: `tests/test_core.py`.

## Hardware

Build the best clipper, not a low-end one. Use the fastest path the machine offers and fall
back cleanly: GPU H.264 encoders (NVENC, VAAPI, Quick Sync) verified by a real test encode,
then libx264, then libopenh264; Whisper on CUDA when present, else int8 on the CPU.

## Goal

1. Use the best available hardware automatically.
2. Add a per-clip **editor** in the web app so the user can, before the final export:
   - trim the clip and **cut out parts** inside it,
   - choose **where the streamer's face (facecam) goes** and **how the main gameplay/content
     is aligned** in the 9:16 frame,
   - **style the captions** (font, size, colours, highlight colour, outline, position,
     words per line, case, animation) and the title,
   - preview all of that instantly, then render.

## Architecture to build

Split the single `process()` into three stages with a saved, editable document between
them. The analysis output becomes a *draft*; nothing is final until the user exports.

```
                ┌──────────── ANALYZE (slow, once per video) ────────────┐
upload/path ──> │ probe → PCM → excitement → transcript (cached)          │
                │ → pick clips → facecam/face detection → proxy video     │
                └──────────────┬──────────────────────────────────────────┘
                               │ writes clip_NN.edit.json  (EditDecision)
                               v
                ┌──────────── EDIT (browser, no ffmpeg) ──────────────────┐
                │ proxy <video> + CSS/canvas layout preview               │
                │ + DOM caption overlay driven by word timings            │
                │ user changes → PUT edit.json (debounced)                │
                └──────────────┬──────────────────────────────────────────┘
                               │ POST render
                               v
                ┌──────────── RENDER (one ffmpeg per clip, queued) ───────┐
                │ EditDecision → filtergraph + ASS → hw encoder → mp4     │
                └─────────────────────────────────────────────────────────┘
```

### 1. Data model (`clipper/models.py`)

One pydantic model is the single source of truth for a clip. Analysis produces a default
one; the editor edits it; the renderer only reads it. All geometry is **normalized 0..1**
so it works for any source resolution and for the proxy.

```python
class Rect(BaseModel):            # normalized x, y, w, h
    x: float; y: float; w: float; h: float

class Region(BaseModel):
    enabled: bool = True
    src: Rect                     # what to take from the source frame
    dst: Rect                     # where it goes on the 1080x1920 canvas
    border_px: int = 0
    border_color: str = "#FFFFFF"
    radius_px: int = 0

class CaptionStyle(BaseModel):
    enabled: bool = True
    font: str = "Montserrat Black"
    size: int = 88
    color: str = "#FFFFFF"
    highlight: str = "#FFE500"
    outline_color: str = "#000000"
    outline: int = 7
    shadow: int = 3
    y: float = 0.70               # vertical centre on canvas, 0 top .. 1 bottom
    max_words: int = 3
    uppercase: bool = True
    animation: Literal["pop", "none", "karaoke"] = "pop"

class TitleStyle(BaseModel):
    text: str = ""
    enabled: bool = True
    size: int = 62
    y: float = 0.10
    seconds: float | None = 4.0   # None = whole clip

class EditDecision(BaseModel):
    version: int = 1
    start: float                  # source seconds
    end: float
    cuts: list[tuple[float, float]] = []   # source-time ranges removed, inside start..end
    preset: Literal["fill", "fit", "square", "facecam_top", "facecam_bottom",
                    "facecam_pip", "custom"]
    background: Literal["blur", "black", "color"] = "blur"
    background_color: str = "#000000"
    main: Region                  # gameplay / main content
    facecam: Region | None = None
    captions: CaptionStyle = CaptionStyle()
    title: TitleStyle = TitleStyle()
```

- Presets are just functions that return `main`/`facecam` regions; picking a preset fills
  the regions, dragging anything switches to `custom`.
- Add a `kept_ranges()` helper: `[start,end]` minus `cuts`, merged and sorted, and
  `source_to_output(t)` to remap word timestamps through cuts. Captions, the preview
  timeline and the renderer must all use these same helpers.
- Saved style presets (caption + layout) live in `data/presets.json` so the user can
  reuse "my stream style" across videos.

### 2. Analyze stage (`clipper/pipeline.py`, new `clipper/facecam.py`, `clipper/proxy.py`)

- Keep transcription and clip picking as they are. Stop rendering at the end of analysis;
  instead write `clip_NN.edit.json` with a default `EditDecision` and set job status
  `ready_to_edit`. Keep an option (CLI flag and checkbox) **"Export immediately"** that
  renders with defaults, preserving today's one-shot behaviour.
- **Facecam detection** (`facecam.py`): sample ~12 low-res grayscale frames across the
  whole video (not per clip), run the existing Haar detector, cluster face boxes; if a
  face sits in a stable small box (typical streamer overlay, usually a corner), return that
  box expanded by ~25 % as `facecam.src`. Default preset then becomes `facecam_top`
  (face 1080x~600 on top, gameplay below). If none found, fall back to the current
  `fill`/`square` logic. Cache the result in `.work/facecam.json`.
- **Proxy** (`proxy.py`): one low-res editing copy per job,
  `scale=-2:360, fps=30`, fast preset, ~800 kbit/s, AAC 96k, `+faststart`. Generate it
  only for the time ranges of the picked clips (plus ~5 s padding each) to save time and
  disk. Map proxy time ↔ source time in a small index file. The editor never touches the
  original file.
- Add a frame endpoint helper: `ffmpeg -ss T -i proxy -frames:v 1` JPEG for the facecam
  picker and scrubbing thumbnails.

### 3. Edit stage (browser, `clipper/static/`)

Stay with **vanilla JS, no build step, no npm**. Split `index.html` into `index.html`,
`app.js` (jobs list, as today) and `editor.js` + `editor.css`.

Editor screen for one clip:

- **Canvas preview (9:16)**: a hidden `<video>` of the proxy drawn into a `<canvas>` with
  `drawImage` using each region's `src` → `dst` rects every animation frame; blurred
  background via `ctx.filter = "blur(...)"` on a tiny downscaled draw. Cap redraw at the
  video's frame rate and pause the loop when the video is paused.
- **Region handles**: drag/resize the facecam and main boxes on the canvas (`dst`), and a
  second small panel showing the full source frame where the user drags the `src` box
  (this is "where is the face in the original"). Snap to centre/edges, lock aspect toggle.
- **Layout preset buttons** with small icons: Fill, Fit, Square, Face top, Face bottom,
  Picture-in-picture, Custom.
- **Caption overlay**: DOM text positioned over the canvas, words grouped exactly like
  `captions.group_words` (port the grouping logic to JS or serve pre-grouped words from
  the API), current word highlighted via `video.currentTime` remapped through cuts. Style
  controls: font select (only fonts that are installed — list via `fc-list` on the server),
  size slider, three colour pickers, outline/shadow sliders, vertical position slider (or
  drag the caption), words-per-line 1-5, uppercase toggle, animation select.
- **Timeline**: a bar for the clip with draggable in/out handles, waveform from the existing
  loudness envelope (send it downsampled; never decode audio in the browser), and cut
  ranges shown as hatched blocks. Ways to cut: select a range + "Cut" (or `X`), and a
  **transcript panel** where selecting words and pressing Delete adds a cut for their time
  span (snap cut edges to word boundaries / quiet frames using `signals.quietest_time`).
  Playback skips cut ranges.
- Keyboard: Space play/pause, ←/→ step 1 s, `I`/`O` set in/out, `X` cut, Ctrl+Z undo
  (keep an in-memory undo stack of `EditDecision` snapshots).
- Autosave: debounce 800 ms → `PUT` the whole `EditDecision`. Server validates with
  pydantic and returns the normalized document.

### 4. Render stage (`clipper/render.py`, new `clipper/filtergraph.py`)

- `filtergraph.build(ed: EditDecision, info: MediaInfo) -> (filter_complex, maps)` is a
  **pure function** (no I/O) so it is unit-testable:
  - Cuts: input-seek to `start`, then one `trim`/`atrim` pair per kept range +
    `concat=n=K:v=1:a=1`. With no cuts, keep the current single `-ss/-t` path.
  - Layout: background (blur at quarter resolution as today, or `color` source) → for
    each enabled region `crop` (src rect in source pixels, even numbers) → `scale` (dst
    size) → optional border via `pad`/`drawbox` → `overlay` at dst position. Draw `main`
    first, `facecam` on top.
  - Captions/title: `captions.build_ass(words, duration, style, title)` generalized to
    take `CaptionStyle`/`TitleStyle` (convert `#RRGGBB` to ASS `&HBBGGRR&`, `y` to
    `MarginV`, `max_words` to grouping), words remapped through cuts.
  - Audio: keep `loudnorm`; add 30 ms `afade` at each cut join to avoid clicks.
- Render queue: reuse the existing worker; a render is a job sub-task with its own
  progress parsed from ffmpeg `-progress pipe:1` (`out_time_ms`).
- `POST /render` accepts `quality: "draft" | "final"`; draft = 540x960, low bitrate, for
  a quick real check of the burned-in result.

### 5. Performance

- **Hardware encoding**: extend `media.h264_encoder_args()` to probe, in order,
  `h264_vaapi` (Intel/AMD on Linux: `-vaapi_device /dev/dri/renderD128`, `format=nv12,hwupload`
  at the end of the graph, `-qp 22` or `-b:v 8M`), `h264_qsv`, `h264_nvenc`, `libx264`,
  `libopenh264`. Probe by actually encoding 1 s of `testsrc` once and caching the winner
  in `data/encoder.json` (listing an encoder does not mean the driver works). Allow
  override with `CLIPPER_ENCODER`.
- **Hardware decode** where it is safe (`-hwaccel vaapi` for decode only, frames copied
  back to system memory for the CPU filters) and fall back automatically on error.
- **Memory**: whisper `tiny`/`base` int8 only by default on machines with < 12 GB RAM;
  `cpu_threads = physical cores` (4 here), not `cpu_count - 1`; release the model
  (`del model; gc.collect()`) right after transcription; never load the whole PCM
  (already memory-mapped — keep it so); face detection on 320-px frames.
- **One heavy thing at a time**: a single worker for transcription and rendering
  (already true), run ffmpeg and whisper with `nice -n 10` so the desktop stays usable.
  Add `ionice -c3` for proxy generation on the slow external disk.
- **Skip work**: cache transcript, facecam, proxy, and loudness envelope in `.work/`
  keyed by source size+mtime; re-renders never re-analyze.
- **Detect machine class** at startup (RAM, cores, encoder) and expose it at
  `GET /api/system`; the UI picks defaults from it (model, proxy height 360 vs 480) and
  shows a small "Low-power mode" badge.
- Browser side: no video decoding beyond the 360p proxy, `requestAnimationFrame` loop
  only while playing, no frameworks.

### 6. API additions (`clipper/server.py`)

```
GET  /api/system                         machine class, encoder, fonts
GET  /api/jobs/{id}/clips                list with edit summaries
GET  /api/jobs/{id}/clips/{n}/edit       EditDecision
PUT  /api/jobs/{id}/clips/{n}/edit       save (validated)
POST /api/jobs/{id}/clips/{n}/render     {quality} -> queued
GET  /api/jobs/{id}/clips/{n}/words      grouped caption words (source time)
GET  /api/jobs/{id}/envelope             downsampled loudness for the waveform
GET  /api/jobs/{id}/frame?t=             JPEG from the proxy
GET  /media/{id}/proxy.mp4               supports HTTP Range (FileResponse does)
GET/PUT /api/presets                     saved caption + layout styles
```

Keep the existing path validation style (hex job ids, regex-checked filenames) for every
new route. The CLI gets `clipper edit-export <job_dir> [--clip N]` to render from saved
edits without the web app.

## Delivery plan (one commit per phase, tests passing at each)

1. **Performance**: encoder probing + VAAPI, thread/nice settings, caching, `/api/system`.
   Measure before/after on a 10-minute sample and report the numbers.
2. **Model + render refactor**: `EditDecision`, presets, `filtergraph.build`,
   generalized `build_ass`. Default edits must reproduce today's output for fill / square /
   fit. Add `facecam_*` presets and cuts.
3. **Analyze/edit split**: facecam detection, proxy, `ready_to_edit` status, edit/render
   endpoints, "Export immediately" option.
4. **Editor UI**: canvas preview, region dragging, preset buttons, caption styling.
5. **Timeline + cuts**: in/out, range cuts, transcript-word deletion, undo, autosave.
6. Saved presets, draft render, README update.

## Tests to add (`tests/`)

- `kept_ranges` / `source_to_output` with overlapping, touching and out-of-range cuts.
- `filtergraph.build` for every preset, with and without cuts and facecam, odd source sizes
  (all crop/scale values even and inside the frame).
- `build_ass` with custom style: colours converted to BGR, position, words-per-line, words
  inside cuts dropped and later words shifted.
- `EditDecision` validation rejects rects outside 0..1, `end <= start`, cuts outside range.
- An integration test rendering a 6 s `testsrc`+`sine` clip with two cuts and a facecam
  region, checking output duration (ffprobe) ≈ kept length and resolution 1080x1920.
- Encoder probe falls back cleanly when VAAPI fails (mock the probe).

## Rules

- Keep the stack: Python 3.10+, FastAPI, ffmpeg CLI, numpy, OpenCV headless,
  faster-whisper, vanilla JS. No new heavy dependencies, no Node build, no PyTorch.
- Everything stays local and works offline; Claude selection stays optional.
- Do not re-run analysis when only edits change.
- Preview must never call ffmpeg per frame or per edit.
- Keep functions small and pure where possible; match the existing code style.
- Run `pytest` after each phase and do a real end-to-end run on a short sample video
  before calling a phase done.
