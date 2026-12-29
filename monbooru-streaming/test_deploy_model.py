"""Standalone import deployment and streaming contracts."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import plistlib
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import deploy_model as release
import import_danbooru as stream
import monctl


class StandaloneDeploymentTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.xy = self.root / "head.pt"
        self.imp = self.root / "import-model.pt"
        self.saved = dict(kind="streaming-import-v1", import_architecture="two-head-import-regressor-v1",
                          score_model=None, xy_dim=0, xy_checkpoint_sha256="stale", validation_report_sha256="a" * 64)
        torch.save(self.saved, self.imp)

    def test_launcher_selects_v07_before_device(self):
        active = self.root / "releases" / "standalone"
        active.mkdir(parents=True)
        (self.root / "current").symlink_to(active)
        launcher = self.root / "launch-scorer.sh"
        launcher.write_bytes(Path(__file__).with_name(launcher.name).read_bytes())
        head = active / "head.safetensors"
        header = json.dumps({"__metadata__": {"architecture": "0.7"}}).encode()
        head.write_bytes(len(header).to_bytes(8, "little") + header)
        binary = active / "scorer"
        binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        binary.chmod(0o700)
        output = subprocess.check_output(["/bin/sh", launcher, "--device", "metal", "--stream"], text=True, timeout=5)
        self.assertEqual(output.splitlines(), ["--architecture", "0.7", "--device", "metal", "--head", str(head), "--stream"])

    def test_check_probes_active_binary_for_v07_while_serving_v06(self):
        active = self.root / "releases" / "current-v06"
        active.mkdir(parents=True)
        (self.root / "current").symlink_to(active)
        launcher = self.root / "launch-scorer.sh"
        launcher.touch()
        config = plistlib.dumps({"ProgramArguments": [str(launcher)]})
        remote = dict(release=active.name, architecture="0.6", head_architecture="0.6", import_score_mode="regression",
                      pending=None, embedding_store_configured=True, embedding_store_reachable=True,
                      monstream_restart_allowed=True, model_fingerprint="old", binary_sha256="active")
        local = dict(architecture="0.7", model_fingerprint="new", binary_sha256=None, binary_architecture=None)

        def deploy(script, params, source, *, capture):
            if script == release.INSTALL:
                self.assertEqual(params, ("status",))
                return json.dumps(remote)
            with patch.object(Path, "read_bytes", return_value=config), patch.object(sys, "argv", ["-c", *params]), \
                    redirect_stdout(io.StringIO()) as output:
                exec(script, {})
            return output.getvalue()

        for version, code in (("0.7", 0), ("0.6", 1), (None, 1)):
            with self.subTest(version=version), patch.object(monctl, "inspect_local", return_value=local), \
                    patch.object(release, "deploy", side_effect=deploy), redirect_stdout(io.StringIO()) as out, \
                    patch.object(subprocess, "check_output", return_value=json.dumps({"architecture": version})) as probe:
                if version is None:
                    probe.side_effect = subprocess.CalledProcessError(1, "scorer")
                result = monctl.main(["check", "--json", "--import-checkpoint", str(self.imp)])
                self.assertEqual(result, code, out.getvalue())
                probe.assert_called_once_with([active / "scorer", "--architecture", "0.7", "--model-info"], timeout=30)
                report = json.loads(out.getvalue())
                self.assertEqual(report["remote"]["architecture"], "0.6")
                self.assertEqual(bool(report["issues"]), bool(code))
                if code:
                    self.assertIn("--scorer-binary", report["issues"][0])

    def test_each_standalone_marker_bypasses_xy_validation(self):
        self.xy.write_bytes(b"invalid X/Y")
        for marker in (dict(xy_dim=0), dict(score_model=None), dict(has_xy=False), dict(architecture_version="0.7")):
            with self.subTest(marker=marker):
                saved = dict(self.saved, xy_dim=2, score_model={"encoder": "legacy"})
                torch.save(saved | marker, self.imp)
                for xy in (None, self.xy):
                    self.assertEqual(release.checkpoints_compatible(xy, self.imp), (True, "0.7", "a" * 64))
        torch.save(saved, self.imp)
        with self.assertRaisesRegex(SystemExit, "X/Y"):
            release.verify_rating_head(self.imp, None)

    def test_doctor_and_promotion_ignore_unrelated_trained_xy(self):
        trained = self.root / ".trained"
        trained.mkdir()
        (trained / self.xy.name).write_bytes(b"unrelated X/Y")
        with patch.multiple(release, ROOT=self.root, DEFAULT_IMPORT_CHECKPOINT=self.imp):
            report = monctl.doctor(False)
            self.assertTrue(report["ok"], report)
            self.assertIsNone(report["local"]["checkpoint"])
            args = SimpleNamespace(checkpoint=self.xy, import_checkpoint=self.imp)
            self.assertEqual(monctl.unpromoted_trained_warnings(args), [])
            for promote in ([], ["import"]):
                with redirect_stdout(io.StringIO()) as out:
                    release.main(["--resolve-pair"])
                plan = json.loads(out.getvalue())
                self.assertEqual(plan["promote"], promote)
                self.assertEqual(plan["architecture"], "0.7")
                self.assertEqual(plan["import_report_sha256"], "a" * 64 if promote else None)
                if not promote:
                    self.imp.rename(trained / self.imp.name)

    def test_check_and_deploy_hash_the_same_standalone_export(self):
        from import_regressor import TwoHeadRegressorEnsemble

        spec = json.loads((release.ROOT / "rust-infer/model/architecture-v0.7.json").read_text())
        model = TwoHeadRegressorEnsemble(spec["head_inputs"], widths=[4], meta_widths=[3], member_count=1, xy_dim=0)
        torch.save(dict(self.saved, encoder_signature=spec["encoder_signature"], model=model.state_dict(),
                        hidden_widths=[4], meta_widths=[3], ensemble_size=1, threshold=-2), self.imp)
        binary = self.root / "scorer"
        binary.write_bytes(b"binary")
        info = dict(architecture="0.7", has_xy=False, metal_enabled=True)
        args = ["--import-checkpoint", str(self.imp)]
        run = subprocess.run
        payloads = []

        def execute(command, **kwargs):
            if command[0] == binary:
                return
            self.assertEqual(command[:3], [sys.executable, str(release.ROOT / "rust-infer/export_head.py"),
                                           "--import-checkpoint"])
            self.assertEqual(Path(command[3]).read_bytes(), self.imp.read_bytes())
            self.assertEqual(len(command), 6)
            self.assertEqual(command[4], "--output")
            run(command, **kwargs)
            staged = Path(command[5])
            self.assertEqual(release.head_metadata(staged)["python_checkpoint_sha256"], release.sha256(self.imp))

        def deploy(script, params, file):
            payload = file.read()
            payloads.append(payload)
            self.assertEqual(params[:3], (hashlib.sha256(payload).hexdigest(), str(len(payload)), ""))

        with patch.object(subprocess, "run", side_effect=execute), patch.object(release, "binary_info", return_value=info), \
                patch.object(release, "deploy", side_effect=deploy) as send, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(monctl.main(["check", "--local", "--json", "--scorer-binary", str(binary), *args]), 0)
            local = json.loads(out.getvalue())["local"]
            self.assertIsNone(local["checkpoint"])
            self.assertFalse(local["has_xy"])
            self.assertEqual(local["import_score_mode"], "regression")
            self.xy.write_bytes(b"unrelated X/Y")
            self.assertEqual(monctl.main(["deploy-head", "--checkpoint", str(self.xy), *args]), 0)
            send.assert_called_once()
        self.assertEqual(local["head_sha256"], hashlib.sha256(payloads[0]).hexdigest())
        self.assertTrue(torch.equal(load(payloads[0])["import.m0.rank_head.weight"], model.members[0].rank_head.weight))

    def test_remote_health_distinguishes_regressor_versions(self):
        remote = {}
        exec(release.INSTALL.rsplit("install(*sys.argv[1:])", 1)[0], remote)
        for version in ("0.6", "0.7"):
            live = dict(architecture=version, import_score_mode="regression", has_xy=version == "0.6")
            for head in ("0.5", "0.6", "0.7"):
                self.assertEqual(remote["score_mode_matches"](head, live), head == version)
            self.assertFalse(remote["score_mode_matches"](version, dict(live, import_score_mode="classification")))


class StandaloneStreamingTest(unittest.IsolatedAsyncioTestCase):
    async def test_no_rating_revision_or_xy_tag_rescore(self):
        args = SimpleNamespace(scorer_url="test", device="metal", ffmpeg=None)
        health = dict(architecture="0.7", revision="rev", device="metal", has_xy=False, has_rank=True,
                      import_score_mode="regression", batch_limit=4, cache_batch_limit=512)
        state = Mock()
        with patch.object(stream, "scorer_request", return_value=health):
            revision = stream.model_revision(args, state)
        self.assertFalse(await stream.prepare_rescore(Mock(), state, revision, 0, force=True))
        self.assertFalse(state.mock_calls)
        predictor = stream.Predictor(args, revision)
        self.assertEqual(predictor.cache_batch_limit, 512)
        path = Path("image.jpg").absolute()
        answer = dict(file=str(path), revision="rev", x=None, y=None, import_score=-3.5,
                      import_threshold=-3, import_band=[-4, -2], rank=0)
        with patch.object(stream, "scorer_request", return_value=answer):
            self.assertEqual(stream.model_tags(await predictor.score_file(path)), [])

    def test_batch_and_merge_omit_xy_without_removing_existing_tags(self):
        api = stream.Monbooru.__new__(stream.Monbooru)
        api.write_json = Mock()
        tags = [dict(category="meta", name="streaming"), dict(category="style", name="1")]
        api.request = Mock(return_value=(200, dict(id=1, tags=tags)))
        for xy in ({}, dict(x=None, y=None)):
            result = stream.Predictor.batch_scores(dict(xy, import_score=2, rank=-1), None, "regression")
            job = stream.Job(dict(id=1), 0, Path("image.jpg"), scores=result)
            with patch.object(stream, "multipart", return_value=(b"", {})) as multipart:
                self.assertEqual(api.upload(job), (1, "merged"))
                self.assertEqual(json.loads(multipart.call_args.args[0]["client_tags"]), ["meta:streaming"])
            api.write_json.assert_not_called()

    def test_missing_xy_still_requires_valid_import_scores(self):
        for result in ({}, dict(import_score=True), dict(import_score=11), dict(import_score=1, x=3),
                       dict(import_score=1, rank=float("nan")), dict(import_score=1, import_threshold=0, import_band=[1, 2])):
            with self.subTest(result=result), self.assertRaises(stream.RetryPost):
                stream.Predictor.read_scores(result, None, "regression")
