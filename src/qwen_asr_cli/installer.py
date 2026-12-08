from contextlib import contextmanager
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

from .environment import MODELS, ffmpeg, home, installed, lockfile, model_path, runtime_path
from .errors import CliError
from .process import run


def plan(info):
    models = [name for name in info["models"] if name in info["missing"]]
    return {
        "backend": info["backend"], "missing": info["missing"],
        "modelDownloadBytes": sum(asset["size"] for name in models for asset in MODELS[name]["files"]),
        "models": models,
        "runtimeLock": lockfile(info["backend"]).name if "runtime" in info["missing"] else None,
    }


@contextmanager
def exclusive(name, deadline):
    directory = home()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{name}.lock").open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\0")
            handle.flush()
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise CliError("TIMEOUT", f"Timed out waiting for {name} lock") from exc
                time.sleep(0.1)
        yield


def download(asset, destination, deadline, emit):
    for attempt in range(1, 4):
        digest = hashlib.sha256()
        size = 0
        last_message = 0
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CliError("TIMEOUT", "Download timed out")
            with urlopen(asset["url"], timeout=min(30, remaining)) as response, destination.open("wb") as file:
                while data := response.read1(1 << 20):
                    now = time.monotonic()
                    if now >= deadline:
                        raise CliError("TIMEOUT", "Download timed out")
                    size += len(data)
                    if size > asset["size"]:
                        raise CliError("MODEL_INVALID", f"Unexpected size for {asset['name']}")
                    digest.update(data)
                    file.write(data)
                    if now - last_message >= 1:
                        emit("progress", stage="download", file=asset["name"], downloadedBytes=size,
                             totalBytes=asset["size"])
                        last_message = now
            if size < asset["size"] and attempt < 3:
                time.sleep(0.5 * attempt)
                continue
            if size != asset["size"] or digest.hexdigest() != asset["sha256"]:
                raise CliError("MODEL_INVALID", f"Size or SHA-256 mismatch for {asset['name']}")
            return
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if attempt == 3:
                raise CliError("DOWNLOAD_FAILED", f"Download failed for {asset['name']}: {exc}") from exc
            time.sleep(0.5 * attempt)


def publish(staged, target):
    inventory = {path.relative_to(staged).as_posix(): path.stat().st_size
                 for path in staged.rglob("*") if path.is_file()}
    if not inventory:
        raise CliError("SETUP_FAILED", f"Empty installation for {target.name}")
    (staged / ".complete.json").write_text(json.dumps(inventory), encoding="utf-8")
    if target.exists():
        shutil.rmtree(target)
    staged.rename(target)


def model(name, deadline, emit):
    target = model_path(name)
    if installed(target):
        return
    entry = MODELS[name]
    assets = entry["files"]
    target.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(target.parent).free
    multiplier = 3 if "archiveRoot" in entry else 1
    if free < multiplier * sum(asset["size"] for asset in assets) + (128 << 20):
        raise CliError("DISK_FULL", f"Insufficient free space to install {name}", freeBytes=free)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=target.parent) as temp:
        directory = Path(temp)
        for asset in assets:
            download(asset, directory / asset["name"], deadline, emit)
        if "archiveRoot" in entry:
            unpacked = directory / entry["archiveRoot"]
            with tarfile.open(directory / assets[0]["name"], "r:bz2") as archive:
                for member in archive:
                    if time.monotonic() >= deadline:
                        raise CliError("TIMEOUT", "Model extraction timed out")
                    if not (member.isdir() or member.isfile()):
                        raise CliError("MODEL_INVALID", "Unexpected archive entry")
                    if Path(member.name).parts[:1] != (entry["archiveRoot"],):
                        raise CliError("MODEL_INVALID", "Unexpected archive root")
                    archive.extract(member, directory, filter="data")
            directory = unpacked
        else:
            # Keep the TemporaryDirectory itself in place for cleanup on Windows.
            staged = directory / "payload"
            staged.mkdir()
            for asset in assets:
                (directory / asset["name"]).rename(staged / asset["name"])
            directory = staged
        publish(directory, target)


def install_runtime(backend, deadline, emit):
    target = runtime_path(backend)
    if installed(target):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < (512 << 20):
        raise CliError("DISK_FULL", "Insufficient free space for the Python runtime")
    emit("progress", stage="installRuntime", backend=backend)
    with tempfile.TemporaryDirectory(prefix=".install-", dir=target.parent) as temp:
        root = Path(temp)
        venv = root / "venv"
        executable = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run([sys.executable, "-I", "-m", "venv", venv], deadline=deadline, code="SETUP_FAILED")
        stage = root / "packages"
        run([executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
             "--cache-dir", home() / "wheel-cache", "install", "--index-url", "https://pypi.org/simple", "--no-input", "--require-hashes",
             "--only-binary=:all:", "--target", stage, "-r", lockfile(backend)],
            deadline=deadline, code="SETUP_FAILED")
        if not ffmpeg(backend, stage):
            raise CliError("SETUP_FAILED", "FFmpeg executable unavailable")
        publish(stage, target)
