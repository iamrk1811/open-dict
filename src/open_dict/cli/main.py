"""Command-line interface.

    open-dict transcribe <file>
    open-dict live
    open-dict models list|download
    open-dict devices
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys

from ..core.events import EventKind, TranscriptionOptions
from ..core.live import DEFAULT_LIVE_PROVIDER, LiveTranscriber
from ..core.transcriber import DEFAULT_PROVIDER, Transcriber
from ..errors import OpenDictError
from ..providers.registry import available_providers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="open-dict", description="Local speech-to-text. Audio never leaves your machine."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable logging")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="transcribe an audio file")
    t.add_argument("file", help="path to an audio file")
    t.add_argument("-p", "--provider", default=DEFAULT_PROVIDER, choices=available_providers())
    t.add_argument("-m", "--model", help="provider-specific model name or path")
    t.add_argument("-l", "--language", help="language code, e.g. en (default: auto-detect)")
    t.add_argument("--json", action="store_true", help="output events as JSON")

    lv = sub.add_parser("live", help="live dictation from the microphone")
    lv.add_argument("-p", "--provider", default=DEFAULT_LIVE_PROVIDER, choices=available_providers())
    lv.add_argument("-m", "--model", help="model name or path (default: zipformer-en)")
    lv.add_argument("--device", help="input device index or name (see: open-dict devices)")
    lv.add_argument(
        "--from-file", metavar="WAV", help="simulate live input from a 16-bit WAV file (testing aid)"
    )
    lv.add_argument("--realtime", action="store_true", help="with --from-file, play at real speed")
    lv.add_argument(
        "--refine",
        nargs="?",
        const="small",
        metavar="MODEL",
        help="re-transcribe each finished sentence with local Whisper (default model: small) "
        "for better accuracy on accents and real punctuation",
    )
    lv.add_argument("-l", "--language", default="en", help="language for --refine (default: en)")
    lv.add_argument(
        "--pause",
        type=float,
        default=0.6,
        metavar="SECONDS",
        help="silence that ends a sentence (default: 0.6; lower = faster but may split sentences)",
    )
    lv.add_argument("--raw", action="store_true", help="disable casing/period clean-up")
    lv.add_argument("--json", action="store_true", help="output one JSON event per line")

    m = sub.add_parser("models", help="manage local models")
    msub = m.add_subparsers(dest="models_command", required=True)
    msub.add_parser("list", help="list known models and whether they are installed")
    d = msub.add_parser("download", help="download a model (one-time, then offline)")
    d.add_argument("name", nargs="?", help="model name (default: zipformer-en)")

    sub.add_parser("devices", help="list audio input devices")
    return parser


def _cmd_transcribe(args) -> int:
    options = TranscriptionOptions(language=args.language, model=args.model)
    result = Transcriber(args.provider, options).transcribe_file(args.file)
    if args.json:
        print(
            json.dumps(
                {
                    "text": result.text,
                    "events": [
                        {"kind": e.kind.value, "text": e.text, "start": e.start, "end": e.end}
                        for e in result.events
                    ],
                },
                indent=2,
            )
        )
    else:
        print(result.text)
    return 0


def _cmd_live(args) -> int:
    from ..audio.source import MicSource, WavSource

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)
    source = WavSource(args.from_file, realtime=args.realtime) if args.from_file else MicSource(device)

    # Ctrl-C stops the source gracefully so pending text is flushed.
    signal.signal(signal.SIGINT, lambda *_: source.close())

    tty = sys.stdout.isatty() and not args.json
    if not args.from_file:
        print("Listening... speak, pause to commit a sentence, Ctrl-C to stop.", file=sys.stderr)

    live = LiveTranscriber(
        args.provider,
        TranscriptionOptions(model=args.model, extra={"rule2_silence": args.pause}),
        format_output=not args.raw,
        refiner="whisper" if args.refine else None,
        refine_options=TranscriptionOptions(language=args.language, model=args.refine),
    )
    if args.refine:
        print(f"Loading Whisper '{args.refine}' for refinement...", file=sys.stderr)
    for event in live.stream(source):
        if args.json:
            print(
                json.dumps(
                    {"kind": event.kind.value, "text": event.text, "start": event.start, "end": event.end}
                ),
                flush=True,
            )
        elif event.kind is EventKind.PARTIAL:
            if tty:
                print(f"\r\033[K{event.text}", end="", flush=True)
        else:
            print(f"\r\033[K{event.text}" if tty else event.text, flush=True)
    return 0


def _cmd_models(args) -> int:
    from ..providers.models import DEFAULT_MODEL, MODELS, download_model, models_dir, resolve_model

    if args.models_command == "list":
        print(f"Models directory: {models_dir()}")
        for spec in MODELS.values():
            state = "installed" if resolve_model(spec.name) else "not installed"
            default = " (default)" if spec.name == DEFAULT_MODEL else ""
            print(f"  {spec.name}{default}  ~{spec.size_mb} MB  [{state}]\n      {spec.description}")
        return 0

    name = args.name or DEFAULT_MODEL

    def progress(done: int, total: int) -> None:
        if total:
            print(f"\rDownloading {name}: {done * 100 // total}%", end="", file=sys.stderr, flush=True)

    path = download_model(name, progress)
    print(f"\nModel ready: {path}", file=sys.stderr)
    return 0


def _cmd_devices(args) -> int:
    from ..audio.source import list_input_devices

    for index, name in list_input_devices():
        print(f"{index}: {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    handlers = {
        "transcribe": _cmd_transcribe,
        "live": _cmd_live,
        "models": _cmd_models,
        "devices": _cmd_devices,
    }
    try:
        return handlers[args.command](args)
    except OpenDictError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
