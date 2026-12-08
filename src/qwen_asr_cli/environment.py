import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import sysconfig

from . import VERSION
from .errors import CliError

RESOURCES = Path(__file__).with_name("resources")
MODELS = json.loads((RESOURCES / "models.json").read_text(encoding="utf-8"))
BACKENDS = ("auto", "mlx", "sherpa")
LANGUAGES = dict(zip(
    "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs fil fa el hu mk ro".split(),
    "Chinese English Cantonese Arabic German French Spanish Portuguese Indonesian Italian Korean "
    "Russian Thai Vietnamese Japanese Turkish Hindi Malay Dutch Swedish Danish Finnish Polish "
    "Czech Filipino Persian Greek Hungarian Macedonian Romanian".split(),
))
ALIGN_LANGUAGES = frozenset("zh en yue fr de it ja ko pt ru es".split())


def system():
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "mac"
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "win"
    return None


def home():
    override = os.environ.get("QWEN_ASR_HOME")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path.home() / "Library" / "Application Support"
    return base / "qwen-asr-cli"


def device_info():
    directory = home()
    existing = next((path for path in (directory, *directory.parents) if path.exists()), Path.cwd())
    try:
        free = shutil.disk_usage(existing).free
    except OSError:
        free = None
    return {"logicalCpus": os.cpu_count(), "freeDiskBytes": free,
            "inferenceDevice": "metal" if system() == "mac" else "cpu" if system() == "win" else None}


def model_path(name):
    return home() / "models" / f"{name}-{MODELS[name]['revision']}"


def installed(directory):
    try:
        inventory = json.loads((directory / ".complete.json").read_text(encoding="utf-8"))
        return bool(inventory) and all((directory / name).stat().st_size == size
                                       for name, size in inventory.items())
    except (OSError, TypeError, ValueError, AttributeError):
        return False


def lockfile(backend):
    target = "mac" if backend == "mlx" else "sherpa"
    return RESOURCES / f"{target}.txt"


def runtime_path(backend):
    digest = hashlib.sha256(lockfile(backend).read_bytes()).hexdigest()[:12]
    return home() / "runtime" / f"{backend}-{sysconfig.get_platform()}-{digest}"


def probe_marker(backend, models):
    key = ":".join(MODELS[name]["revision"] for name in models)
    digest = hashlib.sha256((VERSION + ":" + runtime_path(backend).name + ":" + key).encode()).hexdigest()[:16]
    return home() / "verified" / digest


def ffmpeg(backend, runtime=None):
    configured = os.environ.get("QWEN_ASR_FFMPEG")
    if configured:
        return shutil.which(configured)
    runtime = runtime or runtime_path(backend)
    binaries = runtime / "imageio_ffmpeg" / "binaries"
    bundled = sorted(path for path in binaries.glob("ffmpeg*") if path.is_file())
    if bundled:
        return str(bundled[0])
    return shutil.which("ffmpeg")


def supported():
    if system() == "mac":
        version = platform.mac_ver()[0].split(".")[0]
        return ("mlx", "sherpa") if version and int(version) >= 14 else ()
    return ("sherpa",) if system() == "win" else ()


def candidate(backend, align, lang):
    force = align == "required"
    mfa = backend == "sherpa" and system() == "win"
    aligner = "sherpa-align-zh" if mfa else "aligner"
    can_align = lang in ("auto", "zh") if mfa else (
        backend == "mlx" and (lang == "auto" or lang in ALIGN_LANGUAGES))
    models = ["vad", backend]
    if can_align and align != "off":
        aligned_models = [*models, aligner]
        optional_ready = (align == "auto" and installed(model_path(aligner))
                          and (not mfa or probe_marker(backend, aligned_models).is_file()))
        if force or optional_ready:
            models = aligned_models
    missing = [] if installed(runtime_path(backend)) else ["runtime"]
    missing += [name for name in models if not installed(model_path(name))]
    if "runtime" not in missing and not ffmpeg(backend):
        missing.append("ffmpeg")
    if not missing and not probe_marker(backend, models).is_file():
        missing.append("selfTest")
    aligned = aligner in models
    align_installed = can_align and installed(model_path(aligner))
    alignment_availability = (
        "UNSUPPORTED_LANGUAGE" if not can_align else "ALIGNER_MISSING" if not align_installed else
        "READY" if probe_marker(backend, ["vad", backend, aligner]).is_file() else "ALIGNER_UNVERIFIED"
    )
    transcript_ready = (installed(runtime_path(backend)) and bool(ffmpeg(backend))
                        and all(installed(model_path(name)) for name in ("vad", backend))
                        and probe_marker(backend, ["vad", backend]).is_file())
    return {
        "backend": backend, "alignmentCapable": can_align, "alignment": "forced" if aligned else "none",
        "transcriptionReady": transcript_ready,
        "alignmentAvailability": alignment_availability,
        "mandarinCharacterAlignmentCapable": backend == "mlx" or mfa,
        "mandarinEnglishMixedAlignmentCapable": False,
        "models": models, "missing": missing, "ready": not missing,
        "threads": min(4, os.cpu_count() or 1), "chunkSeconds": 12,
    }


def select(backend, align, lang):
    available = supported()
    if not available or (backend != "auto" and backend not in available):
        raise CliError("UNSUPPORTED_PLATFORM", "Backend unavailable for this OS or architecture",
                       availableBackends=available)
    candidates = []
    for name in available if backend == "auto" else [backend]:
        info = candidate(name, align, lang)
        if align == "required" and not info["alignmentCapable"]:
            continue
        candidates.append(info)
    if not candidates:
        raise CliError("ALIGNMENT_UNAVAILABLE", "Requested backend or language cannot satisfy the alignment mode",
                       availableBackends=available)
    if align == "auto":
        candidates.sort(key=lambda item: item["ready"] and item["alignment"] == "forced", reverse=True)
    for info in candidates:
        if info["ready"]:
            return info
    return candidates[0]
