"""Import known local model files into the managed cache."""
from contextlib import nullcontext
import errno
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

from .environment import MODELS, candidate, installed, model_path, probe_marker, supported
from .errors import CliError
from .installer import exclusive, plan, publish

SOURCES = {"mlx": "model", "aligner": "aligner"}


def checked_file(source, asset, deadline, destination=None):
    if not source.is_file():
        raise CliError("MISSING_FILE", "Required model file is missing", file=asset["name"])
    if source.stat().st_size != asset["size"]:
        raise CliError("MODEL_INVALID", "Model file size does not match", file=asset["name"])
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as reader, (destination.open("xb") if destination else nullcontext()) as writer:
        while data := reader.read(1 << 20):
            if time.monotonic() >= deadline:
                raise CliError("TIMEOUT", "Model verification timed out")
            size += len(data)
            if size > asset["size"]:
                break
            digest.update(data)
            if writer is not None:
                writer.write(data)
    if size != asset["size"] or digest.hexdigest() != asset["sha256"]:
        raise CliError("MODEL_INVALID", "Model file SHA-256 or size does not match", file=asset["name"])


def inspect_model(name, directory, dry_run, deadline):
    target = model_path(name)
    entry = MODELS[name]
    assets = entry["files"]
    size = sum(asset["size"] for asset in assets)
    if installed(target):
        return {"status": "already_installed", "reusedBytes": 0}
    if not directory:
        raise CliError("MISSING_FILE", f"Source config has no {SOURCES[name]} directory")
    if dry_run:
        for asset in assets:
            checked_file(directory / asset["name"], asset, deadline)
        return {"status": "importable", "reusedBytes": size}

    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < size:
        raise CliError("DISK_FULL", "Insufficient space for an independent model copy")
    with tempfile.TemporaryDirectory(prefix=f".import-{name}-", dir=target.parent) as temp:
        staged = Path(temp) / "payload"
        staged.mkdir()
        for asset in assets:
            checked_file(directory / asset["name"], asset, deadline, staged / asset["name"])
        probe_marker("mlx", ["vad", "mlx", "aligner"]).unlink(missing_ok=True)
        if name == "mlx":
            probe_marker("mlx", ["vad", "mlx"]).unlink(missing_ok=True)
        publish(staged, target)
    return {"status": "imported", "reusedBytes": size}


def import_models(config_path, dry_run, deadline, emit):
    if "mlx" not in supported():
        raise CliError("UNSUPPORTED_PLATFORM", "Local Qwen weight import requires Apple Silicon macOS")
    config_path = (config_path or Path.home() / "Library/Application Support/LocalTranscription/qwen.local.json")
    config_path = config_path.expanduser().resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("Expected a JSON object")
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_ARGUMENT", f"Unable to read source config: {exc}") from exc

    results = []
    with nullcontext() if dry_run else exclusive("setup", deadline):
        for name, key in SOURCES.items():
            value = config.get(key)
            directory = config_path.parent / Path(value).expanduser() if isinstance(value, str) and value else None
            try:
                result = inspect_model(name, directory, dry_run, deadline)
            except CliError as exc:
                if exc.code == "TIMEOUT":
                    raise
                status = {"MISSING_FILE": "missing", "MODEL_INVALID": "invalid"}.get(exc.code, "failed")
                result = {"status": status, "code": exc.code, "message": str(exc), **exc.details}
            except OSError as exc:
                code = "DISK_FULL" if exc.errno == errno.ENOSPC else "IO_ERROR"
                result = {"status": "failed", "code": code, "message": str(exc)}
            results.append({"id": name, "revision": MODELS[name]["revision"], "reusedBytes": 0, **result})

        info = candidate("mlx", "required", "auto")
        setup_plan = plan(info)
    successes = ("already_installed", "importable", "imported")
    succeeded = sum(item["status"] in successes for item in results)
    remaining = [name for name in info["missing"]
                 if not any(item["id"] == name and item["status"] == "importable" for item in results)]
    if any(item["status"] == "importable" for item in results) and "selfTest" not in remaining:
        remaining.append("selfTest")
    emit("result", action="plan" if dry_run else "import", models=results,
         outcome=("complete" if succeeded == len(results) else "partial" if succeeded else "unavailable"),
         reusedBytes=sum(item["reusedBytes"] for item in results),
         serviceReady=info["ready"], setupPlan=setup_plan, remainingAfterImport=remaining)
    return 0 if succeeded == len(results) else 1
