"""Check notebook configuration and export routing without running a detector."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline import DATASET_ROOT, MANIFEST_PATH, METADATA_PATH, MODELS, ROOT
from pipeline.__main__ import main
from pipeline.evaluation import write_predictions
from pipeline.paths import COMPARISON_CSV, EDA_RESULTS, detector_paths


class NotebookPathTests(unittest.TestCase):
    def config(self, filename):
        cells = json.loads((ROOT / "notebooks" / filename).read_bytes())["cells"]
        source = next("".join(c["source"]) for c in cells
                      if c["cell_type"] == "code" and "repo_root = " in "".join(c["source"]))
        scope = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, filename, "exec"), scope)
        self.assertEqual(scope["repo_root"], ROOT)
        for key, path in (("DATASET_ROOT", DATASET_ROOT), ("MANIFEST_PATH", MANIFEST_PATH),
                          ("METADATA_PATH", METADATA_PATH)):
            self.assertEqual(scope[key], path)
            self.assertTrue(path.exists())
        return scope

    def test_notebooks_from_both_launch_directories(self):
        for cwd in (ROOT, ROOT / "notebooks"):
            with self.subTest(cwd=cwd), contextlib.chdir(cwd):
                eda = self.config("1_EDA.ipynb")
                self.assertEqual(eda["RESULTS_DIR"], EDA_RESULTS)
                compare = self.config("3_results_comparison.ipynb")
                self.assertEqual(compare["RESULTS_DIR"], COMPARISON_CSV.parent)
                for key, model in MODELS.items():
                    config = self.config(model["notebook"])
                    self.assertEqual(config["DETECTOR"], key)
                    self.assertEqual(config["RUNS_DIR"], ROOT / "runs" / key)
                    self.assertEqual(config["WEIGHTS_DIR"], ROOT / "weights" / key)
                    self.assertEqual(config["RESULTS_DIR"], ROOT / "results" / key)
                    self.assertTrue(config["RESULTS_DIR"].is_dir())
                    folder = config["RESULTS_DIR"] / "evaluation"
                    self.assertEqual(config["EVALUATION_DIR"], folder)
                    self.assertEqual(compare["PREDICTIONS"][key], folder / "predictions.json")
                    self.assertEqual(compare["METRICS"][key], folder / "comparison_metrics.csv")

    def test_unknown_detector_cannot_redirect_output(self):
        with self.assertRaises(ValueError):
            detector_paths("../other")

    def test_local_checkpoint_root_keeps_results_in_the_repository(self):
        with tempfile.TemporaryDirectory() as temp, patch("pipeline.paths.ROOT", Path(temp)):
            paths = detector_paths("ssd")
            self.assertEqual(paths.training, paths.runs / "train")
            paths.runs.mkdir(parents=True)
            override = paths.runs / "training-root.local.txt"
            alternate = Path(temp) / "local-storage"
            override.write_text(str(alternate), encoding="utf-8")
            self.assertEqual(paths.training, alternate)
            self.assertEqual(paths.results, Path(temp) / "results" / "ssd")
            self.assertEqual(paths.weights, Path(temp) / "weights" / "ssd")
            override.write_text("relative-path", encoding="utf-8")
            with self.assertRaises(ValueError):
                _ = paths.training

    def test_training_summaries_exclude_machine_paths_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp, patch("pipeline.paths.ROOT", Path(temp)):
            paths = detector_paths("yolo26")
            run = paths.training / "example"
            run.mkdir(parents=True)
            checkpoint = run / "trial" / "weights" / "best.pt"
            raw = f"experiment,weights\ntrial,{checkpoint}\n"
            (run / "history.csv").write_text(raw, encoding="utf-8")
            (run / "last.pt").write_bytes(b"resume")
            out = paths.export_training_tables(run, "history.csv")
            self.assertEqual(out, paths.results / "training" / run.name)
            self.assertEqual((out / "history.csv").read_text(encoding="utf-8"),
                             "experiment,weights\ntrial,trial/weights/best.pt\n")
            self.assertEqual((run / "history.csv").read_text(encoding="utf-8"), raw)
            self.assertFalse((out / "last.pt").exists())
            with self.assertRaises(ValueError):
                paths.export_training_tables(run, "../history.csv")
            outside = Path(temp) / "outside.pt"
            (run / "history.csv").write_text(f"experiment,weights\ntrial,{outside}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                paths.export_training_tables(run, "history.csv")

    def test_compare_requires_every_current_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "results" / "comparison" / "comparison.csv"
            with (
                patch("pipeline.paths.ROOT", root),
                patch("pipeline.evaluation.ROOT", root),
                patch("pipeline.__main__.COMPARISON_CSV", output),
                patch("pipeline.__main__.audit", return_value={}),
                patch("pipeline.evaluation.test_rows", return_value=[{"filename": "empty.jpg"}]),
                patch("pipeline.evaluation.ground_truth", return_value=[]),
                patch("pipeline.evaluation.provenance", side_effect=lambda key: dict(
                    detector=key, manifest_sha256="split", weights_sha256="weights",
                    dataset_fingerprint="data")),
                patch("pipeline.evaluation.coco_ap_metrics", return_value=dict(AP50=0.0, AP75=0.0, AP50_95=0.0)),
                patch("pipeline.evaluation.version", return_value="test"),
                patch.object(sys, "argv", ["pipeline", "compare"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaisesRegex(ValueError, "Missing exports"):
                    main()
                self.assertFalse(output.exists())
                for key in MODELS:
                    path = write_predictions(key, {"empty.jpg": []}, device="cpu", framework="test")
                    self.assertEqual(path, root / "results" / key / "evaluation" / "predictions.json")
                main()
                with output.open(encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([r["detector"] for r in rows], list(MODELS))
                self.assertTrue(all(float(r["AP75"]) == 0.0 for r in rows))
                for key in MODELS:
                    folder = detector_paths(key).evaluation
                    self.assertEqual({p.name for p in folder.iterdir()}, {
                        "predictions.json", "comparison_metrics.csv", "frame_analytics.csv", "detections.csv",
                    })
