"""Isolated entry point for native inference wheels."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen_asr_cli.alignment import align_text
from qwen_asr_cli.environment import ALIGN_LANGUAGES, LANGUAGES
from qwen_asr_cli.errors import CliError

RATE = 16000
WINDOW = 512
MAX_TOKENS = 384
PROTOCOL_OUT = sys.stdout


def emit(kind, **values):
    print(json.dumps({"version": 1, "type": kind, **values}, ensure_ascii=False, allow_nan=False),
          file=PROTOCOL_OUT, flush=True)


def peak_memory():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak", "working", "peakPaged", "paged", "peakNonPaged", "nonPaged", "page", "peakPage"
                )
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        process = ctypes.WinDLL("kernel32").GetCurrentProcess
        process.restype = wintypes.HANDLE
        query = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        return counters.peak if query(process(), ctypes.byref(counters), counters.size) else None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def speech(reader, detector, np, max_samples):
    def drain():
        while not detector.empty():
            segment = detector.front
            offset = segment.start
            samples = np.array(segment.samples, dtype=np.float32, copy=True)
            detector.pop()
            for start in range(0, len(samples), max_samples):
                yield offset + start, samples[start:start + max_samples]

    while data := reader.readframes(WINDOW):
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        if len(samples) != WINDOW:
            samples = np.pad(samples, (0, WINDOW - len(samples)))
        detector.accept_waveform(samples)
        yield from drain()
    detector.flush()
    yield from drain()


def models(request, sherpa):
    config = request["models"]
    model = config[request["backend"]]
    language = LANGUAGES.get(request["language"], "")
    hotwords = request["hotwords"]
    if request["backend"] == "sherpa":
        root = Path(model)
        recognizer = sherpa.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(root / "conv_frontend.onnx"),
            encoder=str(root / "encoder.int8.onnx"), decoder=str(root / "decoder.int8.onnx"),
            tokenizer=str(root / "tokenizer"), num_threads=request["threads"],
            sample_rate=RATE, feature_dim=128, max_total_len=768, max_new_tokens=MAX_TOKENS,
            hotwords=",".join(hotwords),
        )

        def recognize(samples):
            stream = recognizer.create_stream()
            if language:
                stream.set_option("language", language)
            stream.accept_waveform(RATE, samples)
            recognizer.decode_stream(stream)
            result = stream.result
            if len(result.tokens) >= MAX_TOKENS - 5:
                raise CliError("INFERENCE_FAILED", "Qwen3 reached its decoding limit")
            return result.text.strip(), "auto"

        return recognize, None

    import mlx.core as mx
    from mlx_qwen3_asr import Session
    from mlx_qwen3_asr.forced_aligner import ForcedAligner

    mx.set_memory_limit(6 * 1024**3)
    mx.set_cache_limit(256 * 1024**2)
    session = Session(model)
    aligner = ForcedAligner(config["aligner"]) if "aligner" in config else None

    def recognize(samples):
        result = session.transcribe((samples, RATE), language=language or None,
                                    context=", ".join(hotwords), max_new_tokens=MAX_TOKENS)
        if result.truncated or result.finish_reason == "length":
            raise CliError("INFERENCE_FAILED", "Qwen3 reached its decoding limit")
        return result.text.strip(), result.language or language

    return recognize, aligner


def execute(request):
    sys.path.insert(0, request["runtime"])
    import numpy as np
    import sherpa_onnx as sherpa

    started = time.monotonic()
    config = sherpa.VadModelConfig()
    config.silero_vad.model = request["models"]["vad"]
    config.silero_vad.min_silence_duration = .25
    config.silero_vad.max_speech_duration = request["chunkSeconds"]
    config.sample_rate = RATE
    config.num_threads = 1
    detector = sherpa.VoiceActivityDetector(config, buffer_size_in_seconds=60)
    if request.get("probe"):
        recognize, aligner = models(request, sherpa)
        probe = np.zeros(RATE, dtype=np.float32)
        for start in range(0, RATE - WINDOW + 1, WINDOW):
            detector.accept_waveform(probe[start:start + WINDOW])
        recognize(probe)
        if aligner:
            aligner.align(probe, "test", "English")
        emit("result", result={"verified": True})
        return

    segments, words, coarse, languages = [], [], [], []
    recognize = aligner = None
    alignment_issue = None
    with wave.open(request["wavPath"], "rb") as reader:
        frames = reader.getnframes()
        for start, data in speech(reader, detector, np, request["chunkSeconds"] * RATE):
            data = np.asarray(data[:max(0, frames - start)], dtype=np.float32)
            if not data.size:
                continue
            if recognize is None:
                emit("progress", stage="loadModels", completedSec=0, totalSec=frames / RATE)
                recognize, aligner = models(request, sherpa)
            left, right = start / RATE, (start + data.size) / RATE
            text, language = recognize(data)
            if text:
                code = next((code for code, name in LANGUAGES.items()
                             if name.casefold() == language.casefold()), "auto")
                if code != "auto":
                    languages.append(code)
                coarse.append({"text": text, "startSec": left, "endSec": right})
                if aligner and not alignment_issue:
                    try:
                        if code not in ALIGN_LANGUAGES:
                            raise CliError("ALIGNMENT_UNAVAILABLE", f"Alignment unavailable for {language!r}")
                        phrases, units = align_text(text, aligner.align(data, text, language), left, right - left)
                        segments.extend(phrases)
                        words.extend(units)
                    except (CliError, ValueError) as exc:
                        if request["alignment"] == "required":
                            raise CliError("ALIGNMENT_UNAVAILABLE", str(exc)) from exc
                        alignment_issue = str(exc)
            emit("progress", stage="transcribe", completedSec=right, totalSec=frames / RATE)
    if not coarse:
        raise CliError("NO_SPEECH", "No speech recognized in the requested audio")
    forced = bool(words) and not alignment_issue
    elapsed = time.monotonic() - started
    emit("result", result={
        "alignment": "forced" if forced else "none",
        "alignmentReason": alignment_issue,
        "detectedLanguage": languages[0] if languages and len(set(languages)) == 1 else "auto",
        "segments": segments if forced else coarse, "wordSegments": words if forced else [],
        "timing": {"audioSec": frames / RATE, "inferenceSec": elapsed, "peakRssBytes": peak_memory()},
    })


if __name__ == "__main__":
    # Keep native library messages out of the UTF-8 protocol as well.
    PROTOCOL_OUT = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with contextlib.redirect_stdout(sys.stderr):
        try:
            execute(json.loads(sys.stdin.readline()))
        except CliError as exc:
            emit("error", code=exc.code, message=str(exc))
            sys.exit(1)
        except Exception as exc:
            traceback.print_exc()
            emit("error", code="INFERENCE_FAILED", message=str(exc))
            sys.exit(1)
