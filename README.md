# Clipper

Turns a long gaming, podcast or livestream recording into vertical 1080x1920 shorts
(YouTube Shorts, Instagram Reels, Facebook Reels): it finds the strongest moments, reframes
them to 9:16, burns in word-by-word captions and a headline, and writes a title, caption and
hashtags for each clip. Every clip can be edited before export: facecam and gameplay
placement, caption and title style, trim and cuts.

## Setup

Needs Python 3.10+ and `ffmpeg` on the PATH.

```bash
uv venv && uv pip install -e ".[dev]"     # or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

## Use

Web app:

```bash
.venv/bin/clipper serve          # then open http://127.0.0.1:8000
```

Add a video, wait for the analysis, then press **Edit** on a clip:

- **Layout**: Face top / Face bottom / Face corner / Fill / Square / Fit. Drag the boxes on the
  preview to move them, corners to resize (Shift keeps the shape). The small picture of the
  original frame sets *what* each box shows: drag the Facecam box over the streamer's camera.
  Border, blurred or solid background.
- **Captions**: font, size, text / spoken-word / outline colours, outline, shadow, words per
  line, upper case, animation, height (or drag the caption on the preview). Ready-made looks.
- **Title**: text, font, size, colours, height, how long it stays.
- **Trim and cut**: drag the yellow handles on the timeline, or `I` / `O` at the playhead.
  Drag on the timeline or select words in the transcript, then `X` to cut it out. Click a
  cut and press Delete to bring it back.
- **Styles**: copy a clip's look to every clip of the video, or save it for future videos.
- Space plays, arrows seek, Ctrl+Z / Ctrl+Shift+Z undo / redo. Edits save automatically.
- **Export clip** encodes the final 1080x1920 MP4 (or **Export all** on the home screen).

The preview is drawn live in the browser from a small proxy copy, so editing never waits for
ffmpeg. Tick "Export right away" when adding a video to skip editing.

Command line:

```bash
.venv/bin/clipper make stream.mp4 -n 8 --min 20 --max 45
# -> output/stream/clip_01.mp4 ... plus clips.json with titles, captions, hashtags

.venv/bin/clipper make stream.mp4 --edit-only --layout facecam_top
# edit output/stream/edits/clip_NN.json by hand, then:
.venv/bin/clipper render output/stream            # or --clip 2
```

`clipper make --help` lists every option (content type, framing, whisper model, language).

## How moments are picked

1. **Audio excitement** - loudness of every half second against the video's own baseline, plus
   sudden rises (reactions, hype, in-game action).
2. **Transcript** - faster-whisper on CPU with word timestamps, regrouped into sentences so clips
   start and end on whole thoughts.
3. **Selection**
   - With Anthropic credentials (`ANTHROPIC_API_KEY`), Claude reads the timestamped transcript
     (loud stretches marked) and picks, titles and captions the clips.
   - Without them, a built-in scorer ranks every candidate window by excitement, hook words,
     speech density and how strong its opening seconds are. It also fills any slots Claude leaves.

`--ai off` forces the built-in scorer; `--ai on` fails instead of falling back.

## Framing

- `facecam_top` / `facecam_bottom` - the streamer's camera in a strip above / below the
  gameplay. `facecam_pip` - camera in a corner over full-height gameplay.
- `fill` - crop to 9:16, centred on the main face when one is found (talking heads).
- `square` - centre square over a blurred backdrop (gameplay, screen shares).
- `fit` - the whole frame over a blurred backdrop.
- `auto` - `facecam_top` when a small steady face (a stream overlay) is found in gaming or
  stream content, `fill` for a talking head, otherwise `square`.

The facecam is found by sampling frames across the whole video and looking for a face that
stays in one place. If it guesses wrong, drag the Facecam box in the editor.

## How it fits together

```
analyze (pipeline.analyze)    probe -> audio loudness -> whisper transcript -> pick moments
                              -> facecam detection -> default EditDecision + proxy per clip
edit    (static/editor.js)    canvas preview of the EditDecision; PUT /api/.../edit autosaves
render  (pipeline.render_clip) EditDecision -> filtergraph.build + captions.build_ass -> ffmpeg
```

`models.EditDecision` is the one description of a clip (trim, cuts, regions, caption and
title style) with all geometry normalized to 0..1. `filtergraph.py` and `editor.js` use the
same crop maths, so the preview matches the export.

## Notes

- Everything runs locally. Whisper uses an NVIDIA GPU when CUDA is available, otherwise the
  CPU. Exports use the fastest H.264 encoder that actually works on the machine (NVENC,
  VAAPI, Quick Sync, libx264, then libopenh264); set `CLIPPER_ENCODER` to force one.
- Transcription is the slow step; the transcript is cached in
  `<output>/.work/` so re-running with different clip settings is fast. Use `--model tiny` for
  speed or `--model small` / `large-v3-turbo` for accuracy (the web app defaults to `small`).
- The first run downloads the whisper model (about 150 MB for `base`).
- The web app stores uploads and results under `./data` (override with `CLIPPER_DATA`).
  Uploaded videos are kept until you remove the job, because every re-export needs them.

## Tests

```bash
.venv/bin/python -m pytest
```
