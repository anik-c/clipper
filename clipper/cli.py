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
            whisper_model=args.model, language=args.language, ai=args.ai,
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
    for clip in summary["clips"]:
        m, s = divmod(int(clip["start"]), 60)
        print(f"  {clip['file']}  {m:>3}:{s:02d}  {clip['duration']:>5.1f}s  "
              f"score {clip['score']:>5.1f}  {clip['title']}")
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
    make.add_argument("--layout", choices=["auto", "fill", "square", "fit"], default="auto",
                      help="fill: crop to 9:16; square: centre square on blurred backdrop; fit: whole frame")
    make.add_argument("--no-captions", action="store_true")
    make.add_argument("--model", default="base", help="whisper size: tiny, base, small, medium (default base)")
    make.add_argument("--language", default=None, help="spoken language code, e.g. en (default: detect)")
    make.add_argument("--ai", choices=["auto", "on", "off"], default="auto",
                      help="use Claude to pick and title clips (auto: only if credentials exist)")
    make.add_argument("-o", "--out", default=None, help="output folder (default output/<video name>)")
    make.set_defaults(func=_make)

    serve = sub.add_parser("serve", help="start the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
