# Clipper

Turns a long gaming, podcast or livestream recording into vertical 1080x1920 shorts
(YouTube Shorts, Instagram Reels, Facebook Reels): it finds the strongest moments, reframes
them to 9:16, burns in word-by-word captions and a headline, and writes a title, caption and
hashtags for each clip.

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

Command line:

```bash
.venv/bin/clipper make stream.mp4 -n 8 --min 20 --max 45
# -> output/stream/clip_01.mp4 ... plus clips.json with titles, captions, hashtags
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

- `fill` - crop to 9:16, centred on the main face when one is found (talking heads).
- `square` - centre square over a blurred backdrop (gameplay, screen shares).
- `fit` - the whole frame over a blurred backdrop.
- `auto` - `fill` when a steady face is detected, otherwise `square`.

## Notes

- Everything runs locally on CPU. Transcription is the slow step; the transcript is cached in
  `<output>/.work/` so re-running with different clip settings is fast. Use `--model tiny` for
  speed or `--model small` for accuracy.
- The first run downloads the whisper model (about 150 MB for `base`).
- The web app stores uploads and results under `./data` (override with `CLIPPER_DATA`).

## Tests

```bash
.venv/bin/python -m pytest
```
