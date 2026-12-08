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
from qwen_asr_cli.environment import installed, probe_marker, select
from qwen_asr_cli.installer import model
from qwen_asr_cli.inference import report_audio_index
from qwen_asr_cli.errors import CliError
from qwen_asr_cli.output import destinations, write_outputs
from qwen_asr_cli.process import run
from qwen_asr_cli.worker import speech
from qwen_asr_cli.sherpa_alignment import MandarinAligner, hanzi


class ProtocolTests(unittest.TestCase):
    def test_windows_mandarin_alignment_is_optional_and_requires_a_probe(self):
        with patch("qwen_asr_cli.environment.system", return_value="win"), tempfile.TemporaryDirectory() as temp:
            with patch("qwen_asr_cli.environment.home", return_value=Path(temp)):
                self.assertEqual(select("auto", "auto", "zh")["models"], ["vad", "sherpa"])
                self.assertIn("sherpa-align-zh", select("auto", "required", "auto")["missing"])
                with patch("qwen_asr_cli.environment.installed", return_value=True):
                    self.assertNotIn("sherpa-align-zh", select("auto", "auto", "zh")["models"])
                    marker = probe_marker("sherpa", ["vad", "sherpa", "sherpa-align-zh"])
                    marker.parent.mkdir()
                    marker.touch()
                    self.assertIn("sherpa-align-zh", select("auto", "auto", "zh")["models"])
                    self.assertNotIn("sherpa-align-zh", select("auto", "off", "zh")["models"])
                    self.assertNotIn("sherpa-align-zh", select("auto", "auto", "en")["models"])
                with self.assertRaises(CliError) as error:
                    select("auto", "required", "en")
                self.assertEqual(error.exception.code, "ALIGNMENT_UNAVAILABLE")

    def test_mfa_requires_complete_hanzi_words_tier(self):
        for unsupported in ("你好2026", "你好 AI", "你好🙂"):
            with self.assertRaises(CliError):
                hanzi(unsupported)
        aligner = MandarinAligner.__new__(MandarinAligner)
        aligner.characters = set("你好")
        word = lambda text, start, end: SimpleNamespace(text=text, start=start, end=end)
        tier = SimpleNamespace(name="words", intervals=[word("", 0, .25), word("你", .25, .5), word("好", .5, .75)])
        aligner.engine = SimpleNamespace(
            create_stream=lambda: SimpleNamespace(accept_waveform=lambda *args: None),
            compute=lambda stream, text: SimpleNamespace(tiers=[tier]),
        )
        phrases, words = aligner.align([0] * 16, 16, "你好！", 12)
        self.assertEqual(phrases[0]["text"], "你好！")
        self.assertEqual(words[-1]["endSec"], 12.75)
        tier.intervals.pop()
        with self.assertRaises(CliError):
            aligner.align([0] * 16, 16, "你好！", 12)

    def test_missing_audio_index_counts_only_audio_and_keeps_other_errors_separate(self):
        report = ("Input #0, matroska, from 'video':\n"
                  "  Stream #0:0: Video: h264\n"
                  "  Stream #0:3(eng): Audio: aac\n"
                  "  Stream #0:4: Subtitle: subrip\n"
                  "  Stream #0:5: Audio: aac\n"
                  "Stream map '0:a:3' matches no streams.\n")
        with self.assertRaises(CliError) as error:
            report_audio_index(report, 3)
        self.assertEqual(error.exception.code, "AUDIO_INDEX_UNAVAILABLE")
        self.assertEqual(error.exception.details, {"audioIndex": 3, "availableAudioIndices": [0, 1]})
        report_audio_index("Invalid data found when processing input", 3)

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
