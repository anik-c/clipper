"""Command line: `clipper make video.mp4` or `clipper serve`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from .models import Options


def _make(args: argparse.Namespace) -> int:
    from .media import MediaError
    from .pipeline import process

    try:
        opt = Options(
            num_clips=args.clips, min_seconds=args.min, max_seconds=args.max,
            content_type=args.type, layout=args.layout, captions=not args.no_captions,
            whisper_model=args.model, language=args.language, ai=args.ai, llm=args.llm,
            auto_render=not args.edit_only,
        )
    except ValidationError as err:
        print("Invalid options: " + "; ".join(e["msg"] for e in err.errors()), file=sys.stderr)
        return 2

    video = Path(args.video)
    out_dir = Path(args.out) if args.out else Path("output") / video.stem

    def progress(message: str, fraction: float) -> None:
        print(f"\r[{fraction * 100:5.1f}%] {message:<40}", end="", flush=True, file=sys.stderr)

    try:
        summary = process(video, out_dir, opt, progress)
    except (MediaError, RuntimeError) as err:
        print(f"\nError: {err}", file=sys.stderr)
        return 1
    print(file=sys.stderr)
    if summary["note"]:
        print(f"Note: {summary['note']}", file=sys.stderr)
    print(f"{len(summary['clips'])} clips ({summary['content_type']}) in {out_dir}/")
    if args.edit_only:
        print(f"Edit the files in {out_dir}/edits/ (or use `clipper serve`), then run "
              f"`clipper render {out_dir}`.")
    for clip in summary["clips"]:
        m, s = divmod(int(clip["start"]), 60)
        print(f"  {clip['file']}  {m:>3}:{s:02d}  {clip['duration']:>5.1f}s  "
              f"score {clip['score']:>5.1f}  {clip['title']}")
    return 0


def _render(args: argparse.Namespace) -> int:
    from .media import MediaError
    from .pipeline import load_summary, render_clip

    out_dir = Path(args.job)
    try:
        summary = load_summary(out_dir)
    except FileNotFoundError:
        print(f"No clips.json in {out_dir}", file=sys.stderr)
        return 1
    video = Path(args.video or summary.get("source_path", ""))
    numbers = args.clip or [c["n"] for c in summary["clips"]]
    for n in numbers:
        try:
            entry = render_clip(video, out_dir, n,
                                lambda f: print(f"\r[{f * 100:5.1f}%] clip {n}", end="", flush=True, file=sys.stderr))
        except (MediaError, RuntimeError, StopIteration, FileNotFoundError, ValueError) as err:
            print(f"\nClip {n}: {err}", file=sys.stderr)
            return 1
        print(f"\r{entry['file']}  {entry['duration']:>5.1f}s  {entry['layout']}", file=sys.stderr)
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run("clipper.server:app", host=args.host, port=args.port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clipper", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    make = sub.add_parser("make", help="cut a video into vertical shorts")
    make.add_argument("video")
    make.add_argument("-n", "--clips", type=int, default=5, help="how many clips (default 5)")
    make.add_argument("--min", type=float, default=20, help="shortest clip in seconds (default 20)")
    make.add_argument("--max", type=float, default=60, help="longest clip in seconds (default 60)")
    make.add_argument("--type", choices=["auto", "gaming", "podcast", "stream"], default="auto")
    make.add_argument("--layout", default="auto",
                      choices=["auto", "fill", "square", "fit", "facecam_top", "facecam_bottom", "facecam_pip"],
                      help="fill: crop to 9:16; square: centre square on blur; fit: whole frame; "
                           "facecam_*: streamer's face above/below/over the gameplay")
    make.add_argument("--no-captions", action="store_true")
    make.add_argument("--model", default="base", help="whisper size: tiny, base, small, medium (default base)")
    make.add_argument("--language", default=None, help="spoken language code, e.g. en (default: detect)")
    make.add_argument("--ai", choices=["auto", "on", "off"], default="auto",
                      help="use an AI model to pick and title clips (auto: only if credentials exist)")
    make.add_argument("--llm", default=None, metavar="PROVIDER:MODEL",
                      help="AI model, e.g. anthropic:claude-opus-5-5, openai:<model>, gemini:<model>, "
                           "ollama:llama3.2 (default: $CLIPPER_LLM, else Claude). Providers: "
                           "anthropic, openai, gemini, openrouter, groq, mistral, deepseek, xai, "
                           "ollama, lmstudio; any other OpenAI-compatible server via openai: "
                           "plus CLIPPER_LLM_BASE_URL")
    make.add_argument("-o", "--out", default=None, help="output folder (default output/<video name>)")
    make.add_argument("--edit-only", action="store_true",
                      help="stop after analysis so the clips can be edited before rendering")
    make.set_defaults(func=_make)

    rend = sub.add_parser("render", help="render clips from their saved edits")
    rend.add_argument("job", help="output folder of `clipper make`")
    rend.add_argument("--clip", type=int, action="append", help="clip number (repeatable; default all)")
    rend.add_argument("--video", default=None, help="source video, if it moved")
    rend.set_defaults(func=_render)

    serve = sub.add_parser("serve", help="start the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
