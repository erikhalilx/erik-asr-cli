import json
import math
import os
from pathlib import Path
import tempfile

from .errors import CliError

FORMATS = {"json": "transcript.json", "srt": "transcript.srt", "words-srt": "words.srt"}


def validate_timeline(items, field, duration):
    previous_start = previous_end = 0
    if not isinstance(items, list):
        raise CliError("INFERENCE_FAILED", f"Malformed {field} timeline")
    for item in items:
        try:
            text = item[field]
            start, end = item["startSec"], item["endSec"]
            valid = (isinstance(text, str) and text.strip() and math.isfinite(start) and math.isfinite(end)
                     and previous_start <= start <= end <= duration + .001 and previous_end <= end)
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise CliError("INFERENCE_FAILED", f"Invalid {field} timeline")
        item["endSec"] = min(end, duration)
        previous_start, previous_end = start, end


def timestamp(seconds):
    whole, milliseconds = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def srt(items, field):
    return "\n".join(f"{index}\n{timestamp(item['startSec'])} --> {timestamp(item['endSec'])}\n"
                     f"{item[field]}\n" for index, item in enumerate(items, 1))


def destinations(directory, formats):
    return {kind: directory / FORMATS[kind] for kind in formats}


def check_existing(paths):
    occupied = [str(path) for path in paths.values() if os.path.lexists(path)]
    if occupied:
        raise CliError("OUTPUT_EXISTS", "Output file already exists", paths=occupied)


def write_outputs(paths, result):
    directory = next(iter(paths.values())).parent
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".asr-", dir=directory) as temp:
        staged = {}
        for kind, path in paths.items():
            if kind == "json":
                contents = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            elif kind == "srt":
                contents = srt(result["segments"], "text")
            else:
                contents = srt(result["wordSegments"], "word")
            source = Path(temp) / path.name
            source.write_text(contents, encoding="utf-8")
            staged[path] = source
        published = []
        try:
            for path, source in staged.items():
                # The staging directory is on the same volume. link fails if path already exists.
                # Windows rename has the same no-overwrite guarantee, including on FAT volumes.
                if os.name == "nt":
                    source.rename(path)
                else:
                    os.link(source, path)
                published.append(path)
        except BaseException as exc:
            for path in published:
                path.unlink(missing_ok=True)
            if isinstance(exc, FileExistsError):
                raise CliError("OUTPUT_EXISTS", f"Output file already exists: {exc.filename}") from exc
            raise
