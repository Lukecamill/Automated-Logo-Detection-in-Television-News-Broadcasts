"""Exercise notebook run selection without starting a detector or needing a GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipeline.checkpoints import register
from pipeline.training import resolve_run, signature, training_config, yolo_trial


class AutomaticRuns(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        local = patch("pipeline.paths.ROOT", self.root)
        local.start()
        self.addCleanup(local.stop)
        self.weights = self.root / "weights" / "ssd"
        self.weights.mkdir(parents=True)
        self.manifest = self.weights / "manifest.json"
        self.manifest.write_text('{"files": {}, "selected": null}')
        self.identity = training_config("ssd")

    def plan(self, **kw):
        return resolve_run("ssd", self.identity, **kw)

    def test_interruption_completion_and_forced_repeat(self):
        first = self.plan()
        self.assertIsNone(first.weights)
        self.assertFalse(first.resume)
        self.assertFalse(first.folder.exists())
        first.start(self.identity)
        (first.folder / "last.pt").write_bytes(b"state")
        best = first.folder / "best.pt"
        best.write_bytes(b"winner")
        self.assertTrue(self.plan().resume)
        first.finish(best)
        self.assertEqual(self.plan().weights, best)
        repeat = self.plan(force=True)
        self.assertNotEqual(first.folder, repeat.folder)
        self.assertIsNone(repeat.weights)
        self.assertFalse(repeat.resume)
        self.assertEqual(best.read_bytes(), b"winner")
        best.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.plan()

    def test_clean_clone_and_changed_experiment(self):
        first = self.plan()
        first.start(self.identity)
        best = first.folder / "best.pt"
        best.write_bytes(b"winner")
        first.finish(best)
        released = register("ssd", best, filename="baseline.pt")
        first.folder.rename(self.root / "outside")
        self.assertEqual(self.plan().weights, released)
        self.assertIsNone(self.plan(force=True).weights)
        changed = dict(self.identity, seed=self.identity["seed"] + 1)
        self.assertIsNone(resolve_run("ssd", changed).weights)
        with self.assertRaises(ValueError):
            resolve_run("ssd", changed, named="baseline.pt")
        released.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "contents"):
            self.plan()
        released.unlink()
        self.assertIsNone(self.plan().weights)

    def test_rfdetr_resume_requires_native_last_checkpoint(self):
        weights = self.root / "weights" / "rfdetr"
        weights.mkdir()
        (weights / "manifest.json").write_text('{"files": {}, "selected": null}')
        identity = training_config("rfdetr")
        first = resolve_run("rfdetr", identity)
        first.start(identity)

        # Training may be interrupted before its first validation or save.
        (first.folder / "training_config.json").write_text("{}")
        self.assertNotEqual(resolve_run("rfdetr", identity).folder, first.folder)
        for name in ("metrics.csv", "checkpoint_4.ckpt", "checkpoint_best_ema.pth"):
            artifact = first.folder / name
            artifact.touch()
            with self.assertRaisesRegex(FileNotFoundError, "last.ckpt"):
                resolve_run("rfdetr", identity)
            artifact.unlink()

        last = first.folder / "last.ckpt"
        last.write_bytes(b"state")
        resumed = resolve_run("rfdetr", identity)
        self.assertTrue(resumed.resume)
        self.assertEqual(resumed.folder, first.folder)
        self.assertNotEqual(resolve_run("rfdetr", identity, force=True).folder, first.folder)

        best = first.folder / "checkpoint_best_total.pth"
        best.write_bytes(b"winner")
        first.finish(best)
        last.unlink()
        self.assertEqual(resolve_run("rfdetr", identity).weights, best)

    def test_matching_experiment_when_another_is_selected(self):
        for experiment in ("baseline", "augmented"):
            identity = dict(self.identity, experiment=experiment)
            run = resolve_run("ssd", identity)
            run.start(identity)
            best = run.folder / "best.pt"
            best.write_bytes(experiment.encode())
            run.finish(best)
            register("ssd", best, filename=f"{experiment}.pt")
            run.folder.rename(self.root / experiment)
        self.assertEqual(self.plan().weights.name, "baseline.pt")

    def test_registered_name_cannot_escape_weights_folder(self):
        f = self.root / "fixture.pt"
        f.write_bytes(b"winner")
        with self.assertRaises(ValueError):
            register("ssd", f, filename="../wrong.pt")

    def test_signatures_match_registered_experiments(self):
        root = Path(__file__).resolve().parents[1]
        for detector in ("ssd", "yolo26"):
            record = json.loads((root / "weights" / detector / "manifest.json").read_bytes())
            self.assertIn(record["selected"], record["files"])
            for name in record["files"]:
                experiment = Path(name).stem if detector == "ssd" else "search"
                key = signature(training_config(detector, experiment))
                self.assertEqual(record["training"][name]["signature"], key)

    def test_yolo_trial_resume_then_skip_finished(self):
        args = dict(name="baseline", epochs=4, device="cpu", data="data.yaml")
        trial = self.root / "baseline"
        weights = trial / "weights"
        weights.mkdir(parents=True)
        (weights / "best.pt").write_bytes(b"winner")
        (weights / "last.pt").write_bytes(b"state")
        (trial / "results.csv").write_text("epoch,time\n1,2\n")
        factory = Mock()
        model = factory.return_value
        model.trainer.save_dir = trial
        model.ckpt = dict(epoch=0, optimizer={})
        self.assertEqual(yolo_trial(self.root, factory, "base.pt", args), trial)
        model.train.assert_called_once_with(resume=True, data="data.yaml", device="cpu")
        model.train.reset_mock()
        model.ckpt = dict(epoch=-1, optimizer=None)
        self.assertEqual(yolo_trial(self.root, factory, "base.pt", args), trial)
        model.train.assert_not_called()
        model.ckpt = dict(epoch=1, optimizer=None)
        with self.assertRaisesRegex(ValueError, "optimiser"):
            yolo_trial(self.root, factory, "base.pt", args)
