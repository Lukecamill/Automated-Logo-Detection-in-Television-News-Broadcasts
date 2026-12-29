"""Small CPU fixtures for the RetinaNet adapter and the shared scoring protocol."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from pipeline import EVAL
from pipeline import retinanet as rn
from pipeline.evaluation import coco_ap, match, unmatched_targets
from pipeline.paths import DetectorPaths
from pipeline.retinanet_analysis import analyse_frames, size_group, training_coverage
from pipeline.training import training_config


class ProtocolTests(unittest.TestCase):
    def test_scale_selection_is_validation_only_and_ties_prefer_smaller(self):
        winner = dict(epoch=4, sha256="abc")
        rows = [dict(size=size, frames=300, device="cpu", val_ap50_95=ap, **winner)
                for size, ap in zip(rn.SCALES, (.1, .2, .2))]
        self.assertEqual(rn.inference_size(rows, winner), 640)
        rows[0]["device"] = "mps"
        with self.assertRaises(ValueError):
            rn.inference_size(rows, winner)
        rows[0]["device"] = "cpu"
        rows[0]["frames"] = 150
        with self.assertRaises(ValueError):
            rn.inference_size(rows, winner)
        rows[0]["frames"] = 300
        rows[0]["sha256"] = "stale"
        with self.assertRaises(ValueError):
            rn.inference_size(rows, winner)

    def test_full_training_is_independent(self):
        full = training_config("retinanet", "full30")
        self.assertEqual(rn.schedule(full["config"]), (50, 7))
        self.assertNotEqual(rn.signature(full), rn.signature(training_config("retinanet")))

    def test_duplicates_and_empty_frames(self):
        target = [0, 0, 10, 10]
        boxes = [[0, 0, 10, 10, 0.8], [0, 0, 9, 10, 0.9]]
        truth = {"a": [target], "b": [], "c": [target], "d": []}
        frames = {"a": boxes, "b": [boxes[0]], "c": [[*target, .24]], "d": []}
        groups, records, causes = analyse_frames(truth, frames)
        self.assertEqual([(r["TP"], r["FP"], r["FN"]) for r in records],
                         [(1, 1, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)])
        self.assertEqual(groups[0]["recall"], .5)
        self.assertIsNone(groups[1]["recall"])
        self.assertEqual(causes["below_confidence"], 1)

    def test_confidence_order_and_unmatched_targets_across_sizes(self):
        a, b = [0, 0, 50, 50], [10, 0, 65, 50]
        # The higher-scoring box takes a. The second can no longer match a,
        # and overlaps too little of b. Independent size-bin matching would double count.
        proposals = [[0, 0, 35, 50, 0.6], [0, 0, 52, 50, 0.9]]
        self.assertEqual(unmatched_targets(proposals, [a, b]), [b])
        groups, _, causes = analyse_frames({"x": [a,b]}, {"x": proposals})
        self.assertEqual([r["matched"] for r in groups], [1, 0, 0])
        self.assertEqual(causes["competing_match"], 1)
        self.assertEqual(size_group([0, 0, 256, 256]), "Large")

    def test_inclusive_thresholds(self):
        box = [0, 0, 5, 10, EVAL["confidence"]]
        groups, records, _ = analyse_frames({"x": [[0,0,10,10]]}, {"x": [box]})
        self.assertEqual(records[0]["TP"], 1)
        self.assertEqual(groups[0]["recall"], 1)

    def test_no_incomplete_selection_or_test_tuning(self):
        with patch.object(rn, "resolve_run") as resolve:
            resolve.return_value.weights = None
            with self.assertRaisesRegex(ValueError, "not complete"):
                rn.select_winner(["baseline"])
        with self.assertRaisesRegex(ValueError, "validation rows"):
            rn.validate(None, [{"split":"test"}], "cpu")
        with self.assertRaisesRegex(ValueError, "restricted"):
            rn.RetinaDataset([{"split": "val"}], .2)

    @unittest.skipUnless(find_spec("pycocotools"), "Requires the notebook environment")
    def test_ap_preserves_low_score_candidates(self):
        truth = {"x": [[1, 1, 12, 12]]}
        frames = {"x": [[1, 1, 12, 12, .10]]}
        with redirect_stdout(io.StringIO()):
            ap50, ap = coco_ap(truth, frames)
        self.assertAlmostEqual(ap50, 1)
        self.assertAlmostEqual(ap, 1)
        self.assertEqual(match([p for p in frames["x"] if p[4] >= EVAL["confidence"]], truth["x"]), (0, 0, 1))


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "torchvision", "PIL", "filelock")),
                     "Requires configs/requirements-retinanet.txt")
class TensorTests(unittest.TestCase):
    def test_published_baseline_and_gpu_recipe_are_distinct(self):
        from pipeline import read_json
        baseline = training_config("retinanet", "baseline")
        manifest = read_json(rn.PATHS.weights / "manifest.json")
        published = [v for v in manifest["training"].values() if v["run"].startswith("baseline_")]
        self.assertIn(rn.signature(baseline), [v["signature"] for v in published])
        full = training_config("retinanet", "full30")
        self.assertEqual(full["model"], baseline["model"])
        self.assertEqual(full["config"], {**baseline["config"], "epochs": 50, "patience": 7})
        self.assertEqual(full["model"]["batch_size"], 2)
        self.assertEqual(len(rn.loader([{}] * 1049)), 525)

    def test_optimizer_reads_experiment_settings(self):
        import torch
        model = torch.nn.Linear(2, 1)
        options = dict(optimizer="SGD", lr=.003, momentum=.8, weight_decay=.002)
        opt = rn.optimizer_for(model, options)
        self.assertIsInstance(opt, torch.optim.SGD)
        for key in ("lr", "momentum", "weight_decay"):
            self.assertEqual(opt.param_groups[0][key], options[key])
        self.assertIsInstance(rn.optimizer_for(model, {"optimizer": "AdamW"}), torch.optim.AdamW)
        with self.assertRaisesRegex(ValueError, "optimizer"):
            rn.optimizer_for(model, {"optimizer": "unknown"})

    def test_label_zero_and_background(self):
        import torch
        with (patch("pipeline.faster_rcnn.read_image", return_value=torch.zeros(3, 10, 10)),
              patch("pipeline.faster_rcnn.ground_truth", side_effect=[[[2, 1, 4, 8]], []])):
            _, targets = next(iter(rn.loader([{}, {}])))
        self.assertEqual(targets[0]["labels"].tolist(), [0])
        self.assertEqual(targets[0]["boxes"].tolist(), [[2, 1, 4, 8]])
        self.assertEqual(tuple(targets[1]["boxes"].shape), (0, 4))
        self.assertEqual(tuple(targets[1]["labels"].shape), (0,))

    def test_no_network_and_output_shape(self):
        import torch
        with patch("torch.hub.download_url_to_file", side_effect=AssertionError):
            model = rn.build_model(training_config("retinanet", "small_anchors")["config"])
        self.assertEqual(model.anchor_generator.sizes[0], (16,20,25))
        self.assertEqual(model.head.classification_head.cls_logits.out_channels, 9)
        self.assertEqual(model.score_thresh, EVAL["candidate_confidence"])
        self.assertEqual(model.nms_thresh, EVAL["nms_iou"])
        self.assertEqual(model.detections_per_img, EVAL["max_detections"])
        output = {"labels":torch.tensor([0,0]), "boxes":torch.tensor([[2,1,7,8], [4,2,4,9]]),
                  "scores":torch.tensor([.75,.6])}
        self.assertEqual(rn.prediction_boxes(output), [[2,1,7,8,.75]])
        output["labels"][0] = 1
        with self.assertRaises(ValueError):
            rn.prediction_boxes(output)

    def test_anchor_diagnostic_matches_exhaustive_search(self):
        import torch
        from torchvision.ops import box_iou

        targets = [[0, 0, 7, 11], [492, 499, 512, 512], [51.5, 37, 101, 57], [40, 100, 440, 510]]
        for name in ("baseline", "small_anchors"):
            config = training_config("retinanet", name)["config"]
            generator = rn.anchor_generator(config)
            strides = (8, 16, 32, 64, 128)
            grid = generator.grid_anchors([[512 // n] * 2 for n in strides],
                                          [[torch.tensor(n)] * 2 for n in strides])
            expected = box_iou(torch.tensor(targets), torch.cat(grid)).amax(1)
            with patch("pipeline.retinanet_analysis.ground_truth", return_value=targets):
                results = training_coverage([{"split": "train"}], config)
            torch.testing.assert_close(torch.tensor([r["best_iou"] for r in results]), expected)

    @unittest.skipUnless(find_spec("pycocotools"), "Requires the notebook environment")
    def test_cpu_export_with_synthetic_frames(self):
        import torch
        from pipeline import retinanet_analysis as analysis
        from pipeline.checkpoints import register

        rows = [{"filename": name} for name in ("logo.jpg", "background.jpg")]
        frames = {"logo.jpg": [[0, 0, 12, 12, .95]], "background.jpg": []}
        def truth(row):
            return [[0, 0, 12, 12]] if row["filename"] == "logo.jpg" else []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DetectorPaths(root / "runs", root / "weights", root / "results")
            paths.weights.mkdir()
            (paths.weights / "manifest.json").write_text(json.dumps({"selected":None, "files":{}}))
            identity = training_config("retinanet")
            with (patch.object(rn, "PATHS", paths), patch.object(analysis, "PATHS", paths),
                  patch("pipeline.training.detector_paths", return_value=paths),
                  patch("pipeline.checkpoints.detector_paths", return_value=paths),
                  patch("pipeline.evaluation.detector_paths", return_value=paths),
                  patch("pipeline.evaluation.ROOT", root),
                  patch("pipeline.evaluation.test_rows", return_value=rows),
                  patch("pipeline.evaluation.ground_truth", side_effect=truth),
                  patch.object(analysis, "test_rows", return_value=rows),
                  patch.object(analysis, "ground_truth", side_effect=truth),
                  patch.object(rn, "audit"), patch.object(rn, "test_rows", return_value=rows),
                  patch.object(rn, "build_model", return_value=torch.nn.Linear(1,1)),
                  patch.object(rn, "_set_size") as set_size,
                  patch.object(rn, "predict", return_value=frames) as infer,
                  redirect_stdout(io.StringIO())):
                plan = rn.resolve_run("retinanet", identity)
                plan.start(identity)
                history = [dict(epoch=1, val_ap50=.55, val_ap50_95=.3)]
                rn._save_epoch(plan.folder, dict(epoch=1, history=history, identity=identity,
                                                  model=torch.nn.Linear(1, 1).state_dict()))
                paths.export_training_tables(plan.folder, "history.csv")
                plan.finish(plan.folder / "best.pt")
                winner = rn.select_winner(["baseline"])
                table = [dict(size=s, epoch=1, frames=300, device="mps", val_ap50_95=.3,
                              sha256=winner["sha256"]) for s in rn.SCALES]
                with patch.object(rn, "compare_sizes", return_value=table):
                    self.assertEqual(rn.select_size("mps"), 512)
                parts = rn.package_winner(chunk_bytes=1024)
                self.assertGreater(len(parts), 1)
                # Reproduce a fresh checkout with just the tracked manifest and ZIP parts.
                selected = rn.checkpoint("retinanet")
                selected.rename(root / "retained.pt")
                self.assertEqual(rn.checkpoint("retinanet").read_bytes(), (root / "retained.pt").read_bytes())
                self.assertEqual(parts, rn.package_winner(chunk_bytes=1024))
                metrics = rn.evaluate_saved()
                self.assertEqual(infer.call_args.args[2].type, "cpu")
                set_size.assert_called_once_with(infer.call_args.args[0], 512)
                self.assertEqual((metrics["TP"], metrics["FP"], metrics["FN"]), (1, 0, 0))
                self.assertEqual(analysis.test_analysis()[3][0]["recall"], 1.)
                self.assertEqual(len(rn.read_rows(paths.evaluation / "frame_analytics.csv")), 2)
                csv_path = paths.evaluation / "comparison_metrics.csv"
                row, = rn.read_rows(csv_path)
                row["precision"] = "0.5"
                rn.write_csv(csv_path, [row], row.keys())
                with self.assertRaisesRegex(ValueError, "precision"):
                    analysis.test_analysis()
                other = root / "other.pt"
                other.write_bytes(b"other")
                register("retinanet", other)
                with self.assertRaisesRegex(ValueError, "differ"):
                    rn.evaluate_saved()
                infer.assert_called_once()

    def test_select_between_published_checkpoints(self):
        import torch
        from pipeline import read_json

        for score, expected in ((.41, "full30"), (.40, "baseline"), (.39, "baseline")):
            with self.subTest(score=score), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = DetectorPaths(root / "runs", root / "weights", root / "results")
                paths.weights.mkdir()
                manifest = paths.weights / "manifest.json"
                manifest.write_text(json.dumps({"selected": None, "files": {}}))
                with (patch.object(rn, "PATHS", paths),
                      patch("pipeline.training.detector_paths", return_value=paths),
                      patch("pipeline.checkpoints.detector_paths", return_value=paths)):
                    # Register the baseline last so it starts active in every case.
                    for name, ap in (("full30", score), ("baseline", .40)):
                        identity = training_config("retinanet", name)
                        run = rn.resolve_run("retinanet", identity)
                        run.start(identity)
                        row = dict(epoch=1, val_ap50=.6, val_ap50_95=ap)
                        best = run.folder / "best.pt"
                        torch.save(dict(identity=identity, epoch=1, history=[row]), best)
                        rn.write_csv(run.folder / "history.csv", [row], row.keys())
                        paths.export_training_tables(run.folder, "history.csv")
                        run.finish(best)
                        rn.register("retinanet", best, filename=name + ".pt")

                    before = read_json(manifest)
                    self.assertEqual(before["selected"], "baseline.pt")
                    winner = rn.select_winner(["baseline", "full30"])
                    self.assertEqual(winner["experiment"], expected)
                    self.assertEqual(read_json(manifest), {**before, "selected": expected + ".pt"})
                    self.assertEqual(rn.sha256(rn.checkpoint("retinanet")), winner["sha256"])

    def test_manual_stop_requires_matching_last_epoch(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DetectorPaths(root / "runs", root / "weights", root / "results")
            paths.weights.mkdir()
            (paths.weights / "manifest.json").write_text(json.dumps({"selected":None, "files":{}}))
            identity = training_config("retinanet")
            with (patch.object(rn, "PATHS", paths),
                  patch("pipeline.training.detector_paths", return_value=paths),
                  patch("pipeline.checkpoints.detector_paths", return_value=paths)):
                plan = rn.resolve_run("retinanet", identity)
                plan.start(identity)
                history = []
                for epoch, ap in enumerate([.35, .29], 1):
                    history.append(dict(epoch=epoch, val_ap50=.6, val_ap50_95=ap))
                    rn._save_epoch(plan.folder, dict(epoch=epoch, history=history, identity=identity,
                                                     model=torch.nn.Linear(1,1).state_dict()))
                with self.assertRaisesRegex(ValueError, "last validated epoch"):
                    rn.finish_at_epoch("baseline", 3)
                self.assertFalse((plan.folder / "completed.json").exists())
                self.assertEqual(rn.finish_at_epoch("baseline", 2)["epoch"], 1)
                row, = rn.read_rows(paths.results / "training" / plan.folder.name / "stop.csv")
                self.assertEqual(row["epoch"], "2")
                self.assertEqual(rn.select_winner(["baseline"])["epoch"], 1)
                full = rn.resolve_run("retinanet", training_config("retinanet", "full30"))
                self.assertFalse(full.resume or full.weights)

    def test_resume_select_and_reuse(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = DetectorPaths(root / "runs", root / "weights", root / "results")
            paths.weights.mkdir()
            (paths.weights / "manifest.json").write_text(json.dumps({"selected":None, "files":{}}))
            batch_rows = [{"split":"train"}, {"split":"val"}]
            scores = [(0.5, 0.4), InterruptedError, (0.6, 0.4), (0.5, 0.3)]
            with (patch.object(rn, "PATHS", paths),
                  patch("pipeline.training.detector_paths", return_value=paths),
                  patch("pipeline.checkpoints.detector_paths", return_value=paths),
                  patch.object(rn, "audit"), patch.object(rn, "read_rows", side_effect=lambda p:
                      batch_rows if p == rn.MANIFEST_PATH else list(csv.DictReader(p.read_text().splitlines()))),
                  patch.object(rn, "training_device", return_value=torch.device("cpu")),
                  patch.object(rn, "train_mode"), patch.object(rn, "train_step", return_value=(.2,.3)),
                  patch.object(rn, "build_model", side_effect=lambda *a, **k: torch.nn.Linear(1,1)) as build,
                  patch.object(rn, "validate", side_effect=scores),
                  patch.object(rn.RetinaDataset, "__getitem__", return_value=(None,{})),
                  patch.object(rn, "SETTINGS", dict(rn.SETTINGS, epochs=5, patience=2)), redirect_stdout(io.StringIO())):
                with self.assertRaises(InterruptedError):
                    rn.train()
                # Simulate a stop after saving the final epoch but before exporting its CSV.
                with patch.object(DetectorPaths, "export_training_tables", side_effect=[None, None, InterruptedError]):
                    with self.assertRaises(InterruptedError):
                        rn.train()
                plan = rn.train()
                history = rn.read_rows(paths.results / "training" / plan.folder.name / "history.csv")
                self.assertEqual([row["epoch"] for row in history], ["1", "2", "3"])
                self.assertEqual(rn.train().weights, plan.weights)
                self.assertEqual(build.call_count, 3)
                self.assertFalse(build.call_args.kwargs["pretrained"])
                last = torch.load(plan.folder / "last.pt", weights_only=True)
                self.assertEqual(last["epoch"], 3)
                stop, = rn.read_rows(paths.results / "training" / plan.folder.name / "stop.csv")
                self.assertEqual(stop, {"reason": "early_stopping", "epoch": "3", "max_epochs": "5"})
                winner = rn.select_winner(["baseline"])
                self.assertEqual(winner["epoch"], 1)
                self.assertEqual(rn.sha256(rn.checkpoint("retinanet")), winner["sha256"])
                self.assertNotIn("optimizer", torch.load(plan.weights, weights_only=True))


if __name__ == "__main__":
    unittest.main()
