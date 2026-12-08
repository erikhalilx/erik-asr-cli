import argparse
import errno
import json
import math
from pathlib import Path
import platform
import sys
import time

from . import PROTOCOL, VERSION
from .environment import (BACKENDS, LANGUAGES, MODELS, candidate, device_info, home, installed, model_path,
                          select, supported)
from .errors import CliError
from .model_import import import_models
from .inference import transcribe, verify
from .installer import exclusive, install_runtime, model, plan
from .output import FORMATS, check_existing, destinations, write_outputs
from .process import register_signals


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CliError("INVALID_ARGUMENT", message)


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def parser():
    root = Parser(prog="qwen-asr-cli", description="Offline Qwen3-ASR for macOS and Windows")
    root.add_argument("--version", action="version", version=VERSION)
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in (
        ("doctor", "Inspect platform, readiness and installation plan"),
        ("setup", "Install and verify the selected runtime and weights"),
        ("transcribe", "Transcribe local audio or video"),
        ("benchmark", "Transcribe and measure time and peak memory"),
        ("models", "Inspect managed models"),
        ("version", "Print CLI and protocol versions"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--json", action="store_true", help="Explicitly request the default JSON Lines output")
        if name == "models":
            command.add_argument("action", choices=("list", "import"))
            command.add_argument("--config", type=Path, help="Source qwen.local.json for models import")
            command.add_argument("--plan", action="store_true", help="Verify import candidates without writing")
            command.add_argument("--timeout", type=finite, default=None, help="Import deadline in seconds")
        if name in ("doctor", "setup", "benchmark", "transcribe"):
            command.add_argument("--backend", default="auto", choices=BACKENDS)
            command.add_argument("--align", default="auto", choices=("auto", "off", "required"))
            command.add_argument("--lang", default="auto", choices=("auto", *LANGUAGES))
        if name in ("setup", "benchmark", "transcribe"):
            command.add_argument("--timeout", type=finite, default=None, help="Operation deadline in seconds")
        if name == "setup":
            command.add_argument("--plan", action="store_true", help="Show the plan without installing")
        if name in ("transcribe", "benchmark"):
            command.add_argument("--input", type=Path, required=True)
            command.add_argument("--start", type=finite, default=0)
            command.add_argument("--end", type=finite)
            command.add_argument("--audio-index", type=int, default=0)
            command.add_argument("--hotwords-file", type=Path)
            network = command.add_mutually_exclusive_group()
            network.add_argument("--offline", action="store_true", help="Require the default offline behavior")
            network.add_argument("--allow-setup", action="store_true", help="Allow installation if needed")
        if name == "transcribe":
            command.add_argument("--output-dir", type=Path)
            command.add_argument("--format", help="Comma-separated list of json,srt,words-srt")
    return root


def emit(kind, **values):
    print(json.dumps({"version": PROTOCOL, "type": kind, **values}, ensure_ascii=False, allow_nan=False),
          flush=True)


def ensure_setup(info, args, deadline):
    if info["ready"]:
        return info
    with exclusive("setup", deadline):
        backend = info["backend"]
        install_runtime(backend, deadline, emit)
        for name in info["models"]:
            model(name, deadline, emit)
        if not candidate(backend, args.align, args.lang)["ready"]:
            with exclusive("inference", deadline):
                verify(info, deadline, emit)
        refreshed = candidate(backend, args.align, args.lang)
        if not refreshed["ready"]:
            raise CliError("SETUP_FAILED", "Setup did not produce a usable backend", plan=plan(refreshed))
    return refreshed


def read_hotwords(path):
    if path is None:
        return []
    if not path.is_file() or path.stat().st_size > 4096:
        raise CliError("INVALID_ARGUMENT", "Hotwords must be a UTF-8 text file of at most 4096 bytes")
    words = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(words) > 32 or any("," in word for word in words):
        raise CliError("INVALID_ARGUMENT", "Use up to 32 hotwords, one per line without commas")
    return words


def options(args):
    args.input = args.input.resolve()
    if not args.input.is_file():
        raise CliError("INVALID_ARGUMENT", "Input must be an existing local file")
    if args.start < 0 or args.audio_index < 0 or (args.end is not None and args.end <= args.start):
        raise CliError("INVALID_ARGUMENT", "Invalid time range or audio stream index")
    paths = {}
    if args.command == "transcribe":
        if args.format and not args.output_dir:
            raise CliError("INVALID_ARGUMENT", "--format requires --output-dir")
        if args.output_dir:
            formats = (args.format or "json,srt").split(",")
            if len(set(formats)) != len(formats) or set(formats) - FORMATS.keys():
                raise CliError("INVALID_ARGUMENT", "Expected unique formats from json,srt,words-srt")
            if "words-srt" in formats:
                if args.align == "off":
                    raise CliError("INVALID_ARGUMENT", "words-srt requires forced alignment")
                args.align = "required"
            paths = destinations(args.output_dir.resolve(), formats)
            check_existing(paths)
    return paths, read_hotwords(args.hotwords_file)


def execute(args):
    if args.command == "version":
        emit("result", cliVersion=VERSION, protocolVersion=PROTOCOL)
        return
    if args.command == "models":
        if args.action == "import":
            timeout = 3600 if args.timeout is None else args.timeout
            if timeout <= 0:
                raise CliError("INVALID_ARGUMENT", "--timeout must be positive")
            return import_models(args.config, args.plan, time.monotonic() + timeout, emit)
        if args.config is not None or args.plan or args.timeout is not None:
            raise CliError("INVALID_ARGUMENT", "--config, --plan and --timeout require models import")
        emit("result", home=str(home()), models=[
            {"id": name, "revision": info["revision"], "license": info["license"],
             "downloadBytes": sum(asset["size"] for asset in info["files"]),
             "installed": installed(model_path(name)), "path": str(model_path(name))}
            for name, info in MODELS.items()
        ])
        return
    if args.command == "doctor":
        try:
            info = select(args.backend, args.align, args.lang)
            result = {**info, "plan": plan(info)}
            if not info["ready"]:
                result["code"] = "NEEDS_SETUP"
        except CliError as exc:
            result = {"ready": False, "code": exc.code, "message": str(exc)}
        emit("result", platform=platform.system(), architecture=platform.machine(),
             python=platform.python_version(), home=str(home()), device=device_info(),
             backends=[candidate(name, args.align, args.lang) for name in supported()], **result)
        return

    timeout = args.timeout if args.timeout is not None else (7200 if args.command == "setup" or
                                                              args.allow_setup else 3600)
    if timeout <= 0:
        raise CliError("INVALID_ARGUMENT", "--timeout must be positive")
    deadline = time.monotonic() + timeout
    if args.command == "setup":
        info = select(args.backend, args.align, args.lang)
        if args.plan:
            emit("result", ready=info["ready"], plan=plan(info))
        else:
            emit("result", **ensure_setup(info, args, deadline))
        return

    paths, hotwords = options(args)
    info = select(args.backend, args.align, args.lang)
    if not info["ready"]:
        if not args.allow_setup:
            raise CliError("NEEDS_SETUP", "Offline backend needs setup", plan=plan(info))
        info = ensure_setup(info, args, deadline)
    with exclusive("inference", deadline):
        try:
            result = transcribe(args, info, hotwords, deadline, emit)
        except CliError as exc:
            if args.backend != "auto" or exc.code != "INFERENCE_FAILED":
                raise
            alternatives = [
                candidate(name, args.align, args.lang) for name in supported()
                if name != info["backend"]
            ]
            fallback = next((item for item in alternatives if item["ready"]
                             and (args.align != "required" or item["alignmentCapable"])), None)
            if not fallback:
                raise
            emit("progress", stage="fallback", backend=fallback["backend"], failedBackend=info["backend"])
            result = transcribe(args, fallback, hotwords, deadline, emit)
            result["fallback"] = {"fromBackend": info["backend"], "reason": exc.code}
    if paths:
        result["outputs"] = {kind: str(path) for kind, path in paths.items()}
        write_outputs(paths, result)
    if args.command == "benchmark":
        emit("result", backend=result["backend"], alignment=result["alignment"],
             timestampGranularity=result["timestampGranularity"], timing=result["timing"],
             segmentCount=len(result["segments"]), wordCount=len(result["wordSegments"]))
    else:
        emit("result", result=result)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    register_signals()
    try:
        return execute(parser().parse_args(argv)) or 0
    except BrokenPipeError:
        return 1
    except KeyboardInterrupt:
        emit("error", code="CANCELLED", message="Operation cancelled")
        return 130
    except CliError as exc:
        emit("error", code=exc.code, message=str(exc), **exc.details)
        return 2 if exc.code == "INVALID_ARGUMENT" else 1
    except (OSError, ValueError) as exc:
        code = "DISK_FULL" if isinstance(exc, OSError) and exc.errno == errno.ENOSPC else "IO_ERROR"
        emit("error", code=code, message=str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
