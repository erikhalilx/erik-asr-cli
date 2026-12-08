import hashlib
import io
import contextlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_asr_cli.cli import main
from qwen_asr_cli.environment import MODELS


class LocalImportTests(unittest.TestCase):
    def test_read_only_plan_partial_import_and_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            source = root / "旧 模型"
            source.mkdir()
            (source / "asr").mkdir()
            (source / "aligner").mkdir()
            (source / "asr" / "weight").write_bytes(b"asr")
            (source / "aligner" / "weight").write_bytes(b"bad")
            config = root / "qwen.local.json"
            config.write_text(json.dumps({"model": str(source / "asr"),
                                          "aligner": "旧 模型/aligner"}), encoding="utf-8")

            def entry(data):
                return {"revision": "test", "files": [{"name": "weight", "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()}]}

            def invoke(*options):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    status = main(["models", "import", "--config", str(config), *options])
                return status, json.loads(output.getvalue())

            with patch.dict(os.environ, {"QWEN_ASR_HOME": str(cache)}), patch.dict(
                MODELS, {"mlx": entry(b"asr"), "aligner": entry(b"yes")}
            ), patch("qwen_asr_cli.model_import.supported", return_value=("mlx",)):
                code, result = invoke("--plan")
                self.assertEqual((code, result["outcome"], result["reusedBytes"]), (1, "partial", 3))
                self.assertFalse(cache.exists())
                self.assertEqual([group["status"] for group in result["models"]], ["importable", "invalid"])

                code, result = invoke()
                self.assertEqual((code, result["outcome"]), (1, "partial"))
                self.assertEqual([group["status"] for group in result["models"]], ["imported", "invalid"])
                self.assertEqual(result["setupPlan"]["models"], ["vad", "aligner"])
                self.assertFalse(result["serviceReady"])

                (source / "aligner" / "weight").write_bytes(b"yes")
                (source / "asr" / "weight").unlink()
                code, result = invoke()
                self.assertEqual((code, result["outcome"]), (0, "complete"))
                self.assertEqual([group["status"] for group in result["models"]], ["already_installed", "imported"])
                self.assertEqual((cache / "models/mlx-test/weight").read_bytes(), b"asr")
                self.assertEqual(result["setupPlan"]["models"], ["vad"])
