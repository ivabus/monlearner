from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inference import Inference


class RatingActivationTest(unittest.TestCase):
    def test_xy_candidate_is_published_only_after_successful_initialization(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "head.pt"
            candidate = Path(directory) / ".xy-candidate-test"
            worker = Inference(SimpleNamespace(
                checkpoint=target, import_checkpoint=target.with_name("import.pt"),
                cache=Path(directory), device="cpu", weights=None,
            ))
            self.addCleanup(worker.close)
            target.write_bytes(b"active")
            candidate.write_bytes(b"candidate")
            old = SimpleNamespace(revision="old", id="old", encoder=object(), info=lambda: "old")
            new = SimpleNamespace(revision="new", id="new", encoder=object(), info=lambda: "new")
            worker.models["xy"] = old
            worker.device = SimpleNamespace(type="mps")
            worker.initialize = Mock(side_effect=[RuntimeError("initialization failed"), {"ok": True}])
            request = {"op": "reload", "kinds": ["xy"], "candidate": candidate.name}
            with (patch("inference.LoadedModel", return_value=new),
                  patch("inference.checkpoint_file_revision", return_value="new"),
                  patch("inference.torch.mps.empty_cache", side_effect=RuntimeError("cleanup failed")) as cleanup,
                  redirect_stderr(StringIO())):
                self.assertEqual(worker.execute(request)["outcomes"], {"xy": "failed"})
                self.assertEqual(target.read_bytes(), b"active")
                self.assertIs(worker.models["xy"], old)
                self.assertEqual(worker.validated_revisions, {})
                cleanup.assert_not_called()
                self.assertEqual(worker.execute(request)["outcomes"], {"xy": "loaded"})
                cleanup.assert_called_once()
                self.assertEqual(worker.validated_revisions, {"xy": "new"})
                self.assertEqual(worker.reload(["xy"])["outcomes"], {"xy": "current"})
            self.assertEqual(target.read_bytes(), b"candidate")
            self.assertIs(worker.models["xy"], new)
            self.assertFalse(candidate.exists())
