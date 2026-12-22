"""Verify Faster R-CNN inputs and the shared export without training."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from pipeline.checkpoints import register
from pipeline.evaluation import test_rows
from pipeline.faster_rcnn import (
    DATA_IDENTITY, DETECTOR, build_model, evaluate_saved, make_loader, sync_run_files,
)
from pipeline.paths import detector_paths


class CheckpointHandlingTests(unittest.TestCase):
    def test_missing_or_damaged_checkpoint_exits_before_building_model(self):
        for error in (FileNotFoundError("no selected checkpoint"), ValueError("wrong checkpoint contents")):
            with (
                self.subTest(error=error),
                patch("pipeline.faster_rcnn.checkpoint", side_effect=error),
                patch("pipeline.faster_rcnn.build_model") as build,
                patch("pipeline.faster_rcnn.write_predictions") as write,
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                self.assertIsNone(evaluate_saved())
                build.assert_not_called()
                write.assert_not_called()
                self.assertIn("python -m pipeline register faster_rcnn", output.getvalue())

    def test_history_and_best_recover_from_latest_completed_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            staging = run / "staging"
            staging.mkdir()
            (run / "last.pt").write_bytes(b"epoch one")
            first = {"epoch": 1, "val_ap50_95": 0.4}
            sync_run_files(run, {"epoch": 1, "history": [first]}, staging)
            self.assertEqual((run / "best.pt").read_bytes(), b"epoch one")

            (run / "last.pt").write_bytes(b"epoch two")
            second = {"epoch": 2, "val_ap50_95": 0.4}
            sync_run_files(run, {"epoch": 2, "history": [first, second]}, staging)
            self.assertEqual((run / "best.pt").read_bytes(), b"epoch one")
            self.assertEqual((run / "last.pt").read_bytes(), b"epoch two")
            self.assertEqual((run / "history.csv").read_text(), "epoch,val_ap50_95\n1,0.4\n2,0.4\n")


@unittest.skipUnless(all(find_spec(lib) for lib in ("torch", "torchvision", "PIL")),
                     "Install configs/requirements-faster-rcnn.txt for tensor fixtures")
class DetectorFixtureTests(unittest.TestCase):
    def test_auto_device_prefers_cuda_then_mps(self):
        import torch
        from pipeline.faster_rcnn import SETTINGS, training_device

        with (
            patch.dict(SETTINGS, training_device="auto"),
            patch.object(torch.cuda, "is_available", return_value=True) as cuda,
            patch.object(torch.backends.mps, "is_available", return_value=True) as mps,
        ):
            self.assertEqual(training_device().type, "cuda")
            cuda.return_value = False
            self.assertEqual(training_device().type, "mps")
            mps.return_value = False
            with self.assertRaisesRegex(RuntimeError, "accelerator"):
                training_device()

    def test_auto_training_resumes_then_reuses_winner_without_an_accelerator(self):
        import torch
        from pipeline.faster_rcnn import train

        def simulate(run, staged, epochs, resume, allow_download, device):
            row = {"epoch": 1, "val_ap50_95": 0.4}
            saved = dict(data=DATA_IDENTITY, epoch=1, history=[row],
                         model_state_dict={}, optimizer_state_dict={})
            torch.save(saved, run / "last.pt")
            if not resume:
                raise InterruptedError
            sync_run_files(run, saved, staged)

        with tempfile.TemporaryDirectory() as temp, patch("pipeline.paths.ROOT", Path(temp)):
            paths = detector_paths(DETECTOR)
            paths.weights.mkdir(parents=True)
            (paths.weights / "manifest.json").write_text('{"selected":null,"files":{}}')
            with (
                patch("pipeline.faster_rcnn.PATHS", paths),
                patch("pipeline.faster_rcnn.audit"),
                patch("pipeline.faster_rcnn.training_device", return_value="cuda") as device,
                patch("pipeline.faster_rcnn._train_run", side_effect=simulate) as fit,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(InterruptedError):
                    train()
                self.assertEqual(list(paths.weights.glob("*.pt")), [])
                completed = train()
                self.assertEqual(completed.weights, paths.weights / f"{completed.folder.name}.pt")
                record = json.loads((paths.weights / "manifest.json").read_bytes())
                self.assertEqual(record["selected"], completed.weights.name)
                self.assertEqual(record["training"][completed.weights.name]["run"], completed.folder.name)
                self.assertEqual(fit.call_args_list[0].args[0], completed.folder)
                self.assertTrue(fit.call_args_list[1].args[3])
                self.assertNotIn("optimizer_state_dict", torch.load(completed.weights, weights_only=True))
                device.side_effect = AssertionError("Saved weights should skip training")
                self.assertEqual(train().weights, completed.weights)
                self.assertEqual(fit.call_count, 2)

    def test_registers_completed_local_winner_once_and_keeps_earlier_runs(self):
        import torch
        from pipeline import faster_rcnn as detector
        from pipeline.checkpoints import checkpoint
        from pipeline.training import resolve_run, training_config

        with tempfile.TemporaryDirectory() as temp, patch("pipeline.paths.ROOT", Path(temp)):
            paths = detector_paths(DETECTOR)
            paths.weights.mkdir(parents=True)
            (paths.weights / "manifest.json").write_text('{"selected":null,"files":{}}')
            config = training_config(DETECTOR)
            with (
                patch.object(detector, "PATHS", paths),
                patch.object(detector, "training_device", side_effect=AssertionError("Unexpected training")),
                patch.object(detector, "evaluate_saved", side_effect=AssertionError("Unexpected testing")),
                patch.object(detector, "register", wraps=register) as register_best,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                for i in range(2):
                    plan = resolve_run(DETECTOR, config, force=True)
                    plan.start(config)
                    best = plan.folder / "best.pt"
                    row = {"epoch": 1, "val_ap50_95": 0.4}
                    torch.save(dict(data=DATA_IDENTITY, epoch=1, history=[row],
                                    model_state_dict={"trial": i}), best)
                    (plan.folder / "history.csv").write_text("epoch,val_ap50_95\n1,0.4\n2,0.3\n")
                    plan.finish(best)
                    expected = paths.weights / f"{plan.folder.name}.pt"
                    self.assertEqual(detector.train().weights, expected)
                    self.assertEqual(checkpoint(DETECTOR), expected)
                    self.assertEqual(detector.train().weights, expected)
                    self.assertEqual(register_best.call_count, i + 1)
                self.assertEqual(len(list(paths.weights.glob("*.pt"))), 2)
                self.assertFalse(paths.evaluation.exists())

    def test_patience_and_sampling_survive_an_interruption(self):
        import random
        import numpy as np
        import torch
        from pipeline import faster_rcnn as detector

        # No model training or dataset access. AP50 improves while AP50-95 stalls.
        scores = [0.11, 0.20, 0.20, 0.17, 0.18, 0.30]
        draws = []

        def loader(rows, *, shuffle):
            return torch.utils.data.DataLoader(
                list(range(6)), batch_size=6, shuffle=shuffle,
                generator=torch.Generator().manual_seed(42),
            )

        def batches(model, data, optimizer, device):
            draws.append((next(iter(data)).tolist(), random.random(), np.random.rand(),
                          torch.rand(1).item()))
            return [0.1]

        def validate(model, data, device):
            step = len(draws)
            next(iter(data))
            return step / 10, scores[step - 1]

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(detector.SETTINGS, patience=3),
            patch.object(detector, "read_rows", return_value=[]),
            patch.object(detector, "make_loader", side_effect=loader),
            patch.object(detector, "build_model", side_effect=lambda **kw: torch.nn.Linear(1, 1)) as build,
            patch.object(detector, "train_batches", side_effect=batches),
            patch.object(detector, "evaluate_validation", side_effect=validate),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            def simulate(name, limit, resume=False):
                folder = Path(temp) / name
                staged = folder / "stage"
                staged.mkdir(parents=True, exist_ok=True)
                detector._train_run(folder, staged, limit, resume, False, torch.device("cpu"))
                return detector.read_checkpoint(folder / "last.pt")

            complete = simulate("uninterrupted", 6)
            self.assertEqual(complete["epoch"], 5)
            self.assertEqual(detector.read_checkpoint(Path(temp) / "uninterrupted/best.pt")["epoch"], 2)
            uninterrupted = draws.copy()
            draws.clear()
            self.assertEqual(simulate("resumed", 3)["epoch"], 3)
            resumed = simulate("resumed", 6, resume=True)
            self.assertEqual(resumed["epoch"], 5)
            self.assertEqual(draws, uninterrupted)
            self.assertEqual(detector.read_checkpoint(Path(temp) / "resumed/best.pt")["epoch"], 2)
            # If interrupted while finalising the run, do not train an extra epoch.
            build.reset_mock()
            simulate("resumed", 6, resume=True)
            build.assert_not_called()

    def test_image_targets_and_partial_batches(self):
        import torch
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images, labels = root / "train" / "images", root / "train" / "labels"
            images.mkdir(parents=True)
            labels.mkdir()
            rows = []
            for index in range(3):
                rows.append(dict(split="train", filename=f"{index}.png"))
                Image.new("L", (512, 512), 128).save(images / f"{index}.png")
                (labels / f"{index}.txt").write_text("0 0.5 0.5 0.25 0.125\n" if index == 0 else "")

            with patch("pipeline.faster_rcnn.DATASET_ROOT", root), patch("pipeline.data.DATASET_ROOT", root):
                loader = make_loader(rows, shuffle=False)
                (first_images, first_targets), (last_images, last_targets) = list(loader)
                shuffled = list(make_loader(rows, shuffle=True))

            self.assertEqual([len(images) for images, _ in shuffled], [2, 1])
            self.assertEqual(len(first_images), 2)
            self.assertEqual(len(last_images), 1)
            self.assertEqual(tuple(first_images[0].shape), (3, 512, 512))
            self.assertEqual(first_images[0].dtype, torch.float32)
            self.assertAlmostEqual(first_images[0][0, 0, 0].item(), 128 / 255)
            self.assertEqual(first_targets[0]["boxes"].tolist(), [[192., 224., 320., 288.]])
            self.assertEqual(first_targets[0]["labels"].tolist(), [1])
            self.assertEqual(first_targets[0]["labels"].dtype, torch.int64)
            self.assertEqual(tuple(first_targets[1]["boxes"].shape), (0, 4))
            self.assertEqual(tuple(last_targets[0]["labels"].shape), (0,))
            self.assertEqual(last_targets[0]["image_id"].item(), 2)

    def test_saved_architecture_uses_frozen_coco_batchnorm_without_download(self):
        import torch
        from torchvision.ops.misc import FrozenBatchNorm2d

        with patch.object(torch.hub, "load_state_dict_from_url", side_effect=AssertionError):
            model = build_model()
        norms = [layer for layer in model.modules() if isinstance(layer, FrozenBatchNorm2d)]
        self.assertTrue(norms)
        self.assertEqual({layer.eps for layer in norms}, {0.0})
        self.assertEqual(model.roi_heads.box_predictor.cls_score.out_features, 2)
        self.assertFalse(model.backbone.body.layer1[0].conv1.weight.requires_grad)
        self.assertTrue(model.backbone.body.layer2[0].conv1.weight.requires_grad)

    def test_rejects_legacy_v5_and_nonwinning_v3_checkpoints(self):
        import torch

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.pt"
            for saved in (
                {"model_state_dict": {}},
                {"data": DATA_IDENTITY, "model_state_dict": {}, "epoch": 2,
                 "history": [{"epoch": 1, "val_ap50_95": 0.6}, {"epoch": 2, "val_ap50_95": 0.5}]},
            ):
                torch.save(saved, path)
                with (
                    self.subTest(saved=saved),
                    patch("pipeline.faster_rcnn.checkpoint", return_value=path),
                    patch("pipeline.faster_rcnn.build_model") as build,
                    contextlib.redirect_stdout(io.StringIO()) as output,
                ):
                    self.assertIsNone(evaluate_saved())
                    build.assert_not_called()
                    self.assertIn("evaluation pending", output.getvalue())

    @unittest.skipUnless(find_spec("pycocotools"), "Install pycocotools for the full scoring fixture")
    def test_verified_cpu_checkpoint_exports_and_scores_all_test_filenames(self):
        import torch

        rows = test_rows()
        filenames = [row["filename"] for row in rows]
        truth_box = [10., 20., 30., 40.]
        model = Mock()
        positive = dict(boxes=torch.tensor([truth_box, [0., 0., 2., 2.]]),
                        scores=torch.tensor([0.9, 0.99]), labels=torch.tensor([1, 0]))
        false_alarm = dict(boxes=torch.tensor([[8., 10., 12., 14.]]),
                           scores=torch.tensor([0.8]), labels=torch.tensor([1]))
        empty = dict(boxes=torch.empty((0, 4)), scores=torch.empty(0), labels=torch.empty(0))
        model.side_effect = [[positive], [false_alarm], *([[empty]] * (len(rows) - 2))]
        fixture_image = torch.zeros((3, 8, 8))
        history = [{"epoch": 1, "val_ap50_95": 0.5}]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (
                patch("pipeline.paths.ROOT", root),
                patch("pipeline.evaluation.ROOT", root),
                patch("pipeline.faster_rcnn.audit"),
                patch("pipeline.faster_rcnn.build_model", return_value=model),
                patch("pipeline.faster_rcnn.read_image", return_value=fixture_image),
                patch("pipeline.evaluation.ground_truth",
                      side_effect=lambda row: [truth_box] if row == rows[0] else []),
                patch.object(torch.backends.mps, "is_available", side_effect=AssertionError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                paths = detector_paths(DETECTOR)
                paths.weights.mkdir(parents=True)
                (paths.weights / "manifest.json").write_text('{"selected": null, "files": {}}')
                path = root / "fixture.pt"
                torch.save(dict(data=DATA_IDENTITY, model_state_dict={}, epoch=1, history=history), path)
                register(DETECTOR, path)

                summary = evaluate_saved()
                exported = json.loads((paths.evaluation / "predictions.json").read_bytes())
                with (paths.evaluation / "frame_analytics.csv").open(newline="") as stream:
                    analytics = list(csv.DictReader(stream))
                with (paths.evaluation / "detections.csv").open(newline="") as stream:
                    detections = list(csv.DictReader(stream))
                self.assertTrue((paths.evaluation / "comparison_metrics.csv").is_file())

        model.load_state_dict.assert_called_once_with({})
        model.eval.assert_called_once_with()
        model.to.assert_called_once_with(torch.device("cpu"))
        self.assertEqual(model.call_count, 150)
        self.assertEqual(list(exported["frames"]), filenames)
        self.assertEqual(exported["device"], "cpu")
        self.assertEqual(len(exported["frames"][filenames[0]]), 1)
        self.assertEqual(exported["frames"][filenames[0]][0][:4], truth_box)
        self.assertAlmostEqual(exported["frames"][filenames[0]][0][4], 0.9)
        self.assertEqual(exported["frames"][filenames[-1]], [])
        self.assertEqual([row["filename"] for row in analytics], filenames)
        self.assertEqual(analytics[1]["FP"], "1")
        self.assertEqual(analytics[-1]["detected_logos"], "0")
        self.assertEqual([row["class_id"] for row in detections], ["0", "0"])
        self.assertEqual((summary["TP"], summary["FP"], summary["FN"]), (1, 1, 0))
        self.assertAlmostEqual(summary["AP50"], 1.)
        self.assertAlmostEqual(summary["AP50_95"], 1.)
        self.assertAlmostEqual(summary["precision"], 0.5)
        self.assertAlmostEqual(summary["recall"], 1.)
        self.assertAlmostEqual(summary["F1"], 2 / 3)
