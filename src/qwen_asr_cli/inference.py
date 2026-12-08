from pathlib import Path
import re
import sys
import tempfile
import time
import wave

from .environment import ffmpeg, model_path, probe_marker, runtime_path
from .errors import CliError
from .output import validate_timeline
from .process import run


def invoke(command, request, deadline, emit):
    result = error = None

    def receive(event):
        nonlocal result, error
        kind = event.get("type")
        if kind == "progress":
            progress = {k: v for k, v in event.items() if k not in ("type", "version", "phase")}
            emit("progress", stage=progress.pop("stage", event.get("phase", "transcribe")), **progress)
        elif kind == "result":
            result = event.get("result")
        elif kind == "error":
            details = {key: value for key, value in event.items()
                       if key not in ("type", "version", "code", "message")}
            error = CliError(event.get("code", "INFERENCE_FAILED"),
                             str(event.get("message", "Worker failed")), **details)

    try:
        run(command, request=request, on_event=receive, deadline=deadline, code="INFERENCE_FAILED")
    except CliError as exc:
        if error and exc.code == "INFERENCE_FAILED":
            raise error from exc
        raise
    if error:
        raise error
    if not isinstance(result, dict):
        raise CliError("INFERENCE_FAILED", "Worker exited without a result")
    return result


def managed(info, lang, align, hotwords, deadline, emit, **extras):
    backend = info["backend"]
    models = {name: str(model_path(name)) for name in info["models"]}
    models["vad"] = str(model_path("vad") / "silero_vad.onnx")
    command = [sys.executable, "-I", "-S", "-B", "-X", "utf8", Path(__file__).with_name("worker.py")]
    return invoke(command, {
        "backend": backend, "models": models, "runtime": str(runtime_path(backend)),
        "language": lang, "alignment": align, "threads": info["threads"],
        "chunkSeconds": info["chunkSeconds"], "hotwords": hotwords, **extras,
    }, deadline, emit)


def verify(info, deadline, emit):
    backend = info["backend"]
    emit("progress", stage="selfTest", backend=backend)
    run([ffmpeg(backend), "-nostdin", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
         "-t", "0.1", "-f", "null", "-"], deadline=deadline, code="SETUP_FAILED")
    checked = managed(info, "en", "required" if "aligner" in info["models"] else "off",
                      [], deadline, emit, probe=True)
    if checked.get("verified") is not True:
        raise CliError("SETUP_FAILED", "Inference self-test did not verify the backend")
    marker = probe_marker(backend, info["models"])
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    if len(info["models"]) == 3:
        probe_marker(backend, info["models"][:2]).touch()



def report_audio_index(diagnostic, requested):
    input_report = diagnostic.split("Stream mapping:", 1)[0]
    tracks = re.findall(r"^\s*Stream #0:(\d+).*?: Audio:", input_report, re.MULTILINE)
    if "matches no streams" in diagnostic and "Input #0," in input_report and requested >= len(tracks):
        available = list(range(len(tracks)))
        raise CliError("AUDIO_INDEX_UNAVAILABLE",
                       f"Audio index {requested} is unavailable. Available audio indices: {available}",
                       audioIndex=requested, availableAudioIndices=available)


def transcribe(args, info, hotwords, deadline, emit):
    backend = info["backend"]
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="asr-media-") as temp:
        wav = Path(temp) / "audio.wav"
        emit("progress", stage="decode", backend=backend)
        command = [ffmpeg(backend), "-nostdin", "-hide_banner", "-loglevel", "info", "-nostats",
                   "-protocol_whitelist", "file", "-i", args.input, "-ss", str(args.start)]
        if args.end is not None:
            command += ["-t", str(args.end - args.start)]
        command += ["-map", f"0:a:{args.audio_index}", "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", "-f", "wav", wav]
        with tempfile.TemporaryFile() as diagnostic:
            try:
                run(command, deadline=deadline, code="DECODE_FAILED", stderr=diagnostic)
            except CliError as exc:
                if exc.code != "DECODE_FAILED":
                    raise
                diagnostic.seek(0)
                message = diagnostic.read().decode("utf-8", errors="replace")
                report_audio_index(message, args.audio_index)
                print(message.rstrip(), file=sys.stderr)
                raise
        try:
            with wave.open(str(wav), "rb") as reader:
                duration = reader.getnframes() / reader.getframerate()
        except (wave.Error, EOFError) as exc:
            raise CliError("DECODE_FAILED", "FFmpeg did not produce a readable WAV") from exc
        if duration <= 0:
            raise CliError("NO_SPEECH", "Requested range contains no audio")
        result = managed(info, args.lang, args.align, hotwords, deadline, emit, wavPath=str(wav))
    segments = result.get("segments")
    words = result.get("wordSegments")
    if not isinstance(segments, list) or not isinstance(words, list) or result.get("alignment") not in ("none", "forced"):
        raise CliError("INFERENCE_FAILED", "Worker returned an invalid transcript")
    if not segments:
        raise CliError("NO_SPEECH", "No speech recognized in the requested audio")
    if args.align == "required" and (result["alignment"] != "forced" or not words):
        raise CliError("ALIGNMENT_UNAVAILABLE", "No forced word timings were returned")
    for items, field in ((segments, "text"), (words, "word"),
                         (result.get("partialWordSegments", []), "word"),
                         (result.get("alignmentIssues", []), "message")):
        validate_timeline(items, field, duration)
        for item in items:
            for key in ("startSec", "endSec"):
                item[key] = round(item[key] + args.start, 6)
    elapsed = time.monotonic() - started
    timing = result.get("timing")
    if not isinstance(timing, dict):
        timing = {}
    timing.update(audioSec=duration, elapsedSec=elapsed, rtf=elapsed / duration)
    if args.align == "auto" and result["alignment"] == "none" and not result.get("alignmentReason"):
        code = info["alignmentAvailability"]
        message = {"UNSUPPORTED_LANGUAGE": "Forced alignment is unavailable for this backend or language",
                   "ALIGNER_MISSING": "Forced aligner is not installed",
                   "ALIGNER_UNVERIFIED": "Forced aligner has not passed setup self-test"}.get(
                       code, "Forced alignment produced no word timings")
        result["alignmentReason"] = message
        result["alignmentIssues"] = [{"code": code if code != "READY" else "ALIGNMENT_FAILED", "message": message}]
    return {**result, "schemaVersion": 1, "backend": backend, "requestedLanguage": args.lang, "timeOrigin": "source",
            "timestampGranularity": "word" if result["alignment"] == "forced" else "vad-span",
            "audioIndex": args.audio_index,
            "range": {"startSec": args.start, "endSec": round(args.start + duration, 6)}, "timing": timing}
