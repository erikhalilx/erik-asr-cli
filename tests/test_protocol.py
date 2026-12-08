import hashlib
import io
import json
import tarfile
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qwen_asr_cli.alignment import align_text
from qwen_asr_cli.environment import installed, select
from qwen_asr_cli.installer import model
from qwen_asr_cli.errors import CliError
from qwen_asr_cli.output import destinations, write_outputs
from qwen_asr_cli.process import run
from qwen_asr_cli.worker import speech


class ProtocolTests(unittest.TestCase):
    def test_windows_does_not_offer_word_alignment(self):
        with patch("qwen_asr_cli.environment.system", return_value="win"), tempfile.TemporaryDirectory() as temp:
            with patch("qwen_asr_cli.environment.home", return_value=Path(temp)):
                info = select("auto", "auto", "zh")
                self.assertEqual(info["backend"], "sherpa")
                self.assertIn("sherpa", info["missing"])
                with self.assertRaises(CliError) as error:
                    select("auto", "required", "zh")
                self.assertEqual(error.exception.code, "ALIGNMENT_UNAVAILABLE")
                self.assertEqual(list(Path(temp).iterdir()), [])

    def test_alignment_keeps_text_and_audio_offsets(self):
        units = [SimpleNamespace(text="你", start_time=.25, end_time=.5),
                 SimpleNamespace(text="好", start_time=.5, end_time=.75),
                 SimpleNamespace(text="today", start_time=1.25, end_time=1.5)]
        segments, words = align_text("你好。 Today!", units, 12, 2)
        self.assertEqual([item["text"] for item in segments], ["你好。", "Today!"])
        self.assertEqual(words[0], {"word": "你", "startSec": 12.25, "endSec": 12.5})
        with self.assertRaises(CliError) as error:
            align_text("你好。 Today!", units[:2], 12, 2)
        self.assertEqual(error.exception.code, "ALIGNMENT_UNAVAILABLE")

    def test_export_rolls_back_when_another_file_exists(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = destinations(Path(temp), ["json", "srt"])
            paths["srt"].write_bytes(b"existing")
            with self.assertRaises(CliError) as error:
                write_outputs(paths, {"segments": []})
            self.assertEqual(error.exception.code, "OUTPUT_EXISTS")
            self.assertEqual(paths["srt"].read_bytes(), b"existing")
            self.assertFalse(paths["json"].exists())

    def test_child_protocol_reads_utf8_and_multiple_events(self):
        events = []
        lines = [{"version": 1, "type": "progress"}, {"version": 1, "type": "result", "text": "你好"}]
        script = "print(" + repr("\n".join(json.dumps(item, ensure_ascii=False) for item in lines)) + ")"
        run([sys.executable, "-X", "utf8", "-c", script], deadline=time.monotonic() + 5,
            code="INFERENCE_FAILED", request={}, on_event=events.append)
        self.assertEqual(events, lines)

    def test_vad_segment_is_copied_before_detector_pop(self):
        samples = [1, 2, 3]
        detector = SimpleNamespace(front=SimpleNamespace(start=10, samples=samples),
                                   empty=lambda: not samples, flush=lambda: None, pop=samples.clear)
        reader = SimpleNamespace(readframes=lambda size: b"")
        numpy = SimpleNamespace(array=lambda items, **kwargs: list(items), float32=None)
        self.assertEqual(list(speech(reader, detector, numpy, 2)), [(10, [1, 2]), (12, [3])])

    def test_installer_never_publishes_archive_with_bad_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "source.tar.bz2"
            data = b"test model"
            with tarfile.open(archive, "w:bz2") as packed:
                member = tarfile.TarInfo("payload/model.onnx")
                member.size = len(data)
                packed.addfile(member, io.BytesIO(data))
            asset = {"name": "download.tar.bz2", "size": archive.stat().st_size,
                     "sha256": "0" * 64, "url": archive.as_uri()}
            target = root / "models" / "test"
            with patch("qwen_asr_cli.installer.model_path", return_value=target), patch.dict(
                "qwen_asr_cli.installer.MODELS", {"test": {"files": [asset], "archiveRoot": "payload"}}
            ):
                with self.assertRaises(CliError) as error:
                    model("test", time.monotonic() + 5, lambda *args, **kwargs: None)
                self.assertEqual(error.exception.code, "MODEL_INVALID")
                self.assertFalse(target.exists())
                asset["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
                model("test", time.monotonic() + 5, lambda *args, **kwargs: None)
                self.assertTrue(installed(target))
                self.assertEqual((target / "model.onnx").read_bytes(), data)

    def test_timeout_stops_inference_process(self):
        with self.assertRaises(CliError) as error:
            run([sys.executable, "-c", "import time; time.sleep(20)"], deadline=time.monotonic() + .1,
                code="INFERENCE_FAILED")
        self.assertEqual(error.exception.code, "TIMEOUT")


if __name__ == "__main__":
    unittest.main()
