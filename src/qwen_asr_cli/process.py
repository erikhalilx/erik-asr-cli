import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from .errors import CliError


def cancel(signum, _frame):
    raise KeyboardInterrupt


def register_signals():
    signal.signal(signal.SIGTERM, cancel)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, cancel)


def run(command, *, deadline, code, request=None, on_event=None, stderr=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CliError("TIMEOUT", "Operation timed out")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1")
    if on_event is None:
        _run(command, deadline, code, request, on_event, env, None, None, stderr)
        return
    with tempfile.TemporaryDirectory(prefix="asr-process-") as directory:
        log = Path(directory) / "stdout"
        with log.open("wb") as output, log.open("rb") as reader:
            _run(command, deadline, code, request, on_event, env, output, reader, stderr)


def _run(command, deadline, code, request, on_event, env, output, reader, stderr):
    with subprocess.Popen(
        [os.fspath(arg) for arg in command],
        stdin=subprocess.PIPE if request is not None else subprocess.DEVNULL,
        stdout=output if on_event else sys.stderr,
        stderr=stderr,
        start_new_session=os.name != "nt",
        env=env,
    ) as child:
        position = 0
        pending = b""
        try:
            if request is not None:
                try:
                    with child.stdin:
                        child.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
                except BrokenPipeError:
                    pass
            while True:
                status = child.poll()
                if on_event:
                    size = os.fstat(reader.fileno()).st_size
                    if size > position:
                        data = reader.read(min(size - position, 1 << 20))
                        position += len(data)
                        lines = (pending + data).split(b"\n")
                        pending = lines.pop()
                        for line in lines:
                            if line.strip():
                                try:
                                    event = json.loads(line)
                                except (UnicodeError, ValueError) as exc:
                                    raise CliError(code, "Invalid JSON from inference process") from exc
                                if not isinstance(event, dict) or event.get("version") != 1:
                                    raise CliError(code, "Invalid event from inference process")
                                on_event(event)
                    if status is not None and position < size:
                        continue
                if status is not None:
                    if pending.strip():
                        raise CliError(code, "Incomplete inference event")
                    if status:
                        raise CliError(code, f"{Path(command[0]).name} exited with status {status}")
                    return
                if time.monotonic() >= deadline:
                    raise CliError("TIMEOUT", "Operation timed out")
                time.sleep(0.05)
        finally:
            if child.poll() is None:
                if os.name == "nt":
                    child.kill()
                else:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                child.wait()
