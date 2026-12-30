"""Fast checks use no training data or model libraries. The CLI audits the full data."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from pipeline import DATA, MODELS, ROOT
from pipeline.checkpoints import checkpoint, fetch, register
from pipeline.data import boxes_from_label, validate_rows
from pipeline.evaluation import coco_ap, coco_ap_metrics, match, validate_predictions


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(filename="1.jpg", original_filename="a.jpg", split="train", video_source="a"),
                     dict(filename="2.jpg", original_filename="b.jpg", split="val", video_source="b")]
        self.metadata = {"a.jpg": {"video_source": "a"}, "b.jpg": {"video_source": "b"},
                         "copy.jpg": {"video_source": "c"}}

    def validate(self):
        return validate_rows(self.rows, self.metadata, {"train": 1, "val": 1}, {"copy.jpg": "b.jpg"})

    def test_only_declared_duplicate_may_be_absent(self):
        self.assertEqual(self.validate(), {"a": "train", "b": "val"})
        self.metadata["lost.jpg"] = {"video_source": "d"}
        with self.assertRaisesRegex(ValueError, "omissions"):
            self.validate()

    def test_video_leakage(self):
        self.rows[1]["video_source"] = self.metadata["b.jpg"]["video_source"] = "a"
        with self.assertRaisesRegex(ValueError, "crosses"):
            self.validate()

    def test_duplicate_filenames(self):
        self.rows[1]["filename"] = "1.jpg"
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.validate()

    def test_geometry_and_empty_labels(self):
        self.assertEqual(boxes_from_label("\n"), [])
        self.assertEqual(boxes_from_label("0 0.5 0.5 1 1"), [(0.5, 0.5, 1, 1)])
        for label in ["1 0.5 0.5 1 1", "0 nan 0.5 1 1", "0 0.1 0.2 0.4 0.2", "0 0 0 0 0"]:
            with self.subTest(label=label), self.assertRaises(ValueError):
                boxes_from_label(label)


class CheckpointTests(unittest.TestCase):
    def test_registration_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp, patch("pipeline.paths.ROOT", Path(temp)):
            folder = Path(temp, "weights", "ssd")
            folder.mkdir(parents=True)
            index = folder / "manifest.json"
            index.write_text('{"files": {}, "selected": null}')
            with self.assertRaises(FileNotFoundError):
                checkpoint("ssd")
            source = Path(temp, "test.pt")
            source.write_bytes(b"fixture")
            register("ssd", source)
            self.assertEqual(checkpoint("ssd").read_bytes(), source.read_bytes())
            source.write_bytes(b"different")
            with self.assertRaises(ValueError):
                register("ssd", source)
            checkpoint("ssd").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "contents"):
                checkpoint("ssd")


    def test_split_archive_restores_verified_weights_and_reuses_them(self):
        with tempfile.TemporaryDirectory() as temp, patch("pipeline.paths.ROOT", Path(temp)):
            folder = Path(temp, "weights", "faster_rcnn")
            folder.mkdir(parents=True)
            data = b"checkpoint fixture"
            packed = io.BytesIO()
            with ZipFile(packed, "w") as archive:
                archive.writestr("baseline.pt", data)
            content = packed.getvalue()
            record = {
                "selected": "baseline.pt", "files": {"baseline.pt": sha256(data).hexdigest()},
                "archives": {"baseline.pt": {"parts": 2, "sha256": sha256(content).hexdigest(),
                                              "uncompressed_bytes": len(data)}},
            }
            index = folder / "manifest.json"
            index.write_text(json.dumps(record))
            first = folder / "baseline.zip.001"
            last = folder / "baseline.zip.002"
            target = folder / "baseline.pt"
            first.write_bytes(content[:24])
            with self.assertRaisesRegex(ValueError, "Missing checkpoint archive part"):
                checkpoint("faster_rcnn")
            last.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Archive checksum"):
                checkpoint("faster_rcnn")
            self.assertFalse(target.exists())

            last.write_bytes(content[24:])
            index.write_text(json.dumps({**record, "files": {"baseline.pt": "bad digest"}}))
            with self.assertRaisesRegex(ValueError, "Restored checkpoint checksum"):
                checkpoint("faster_rcnn")
            self.assertFalse(target.exists())
            index.write_text(json.dumps(record))
            self.assertEqual(fetch("faster_rcnn").read_bytes(), data)
            with patch("pipeline.checkpoints._restore_archive") as restore:
                self.assertEqual(checkpoint("faster_rcnn"), target)
                restore.assert_not_called()

    def test_release_download_and_checksum(self):
        with tempfile.TemporaryDirectory() as temp, patch("pipeline.paths.ROOT", Path(temp)):
            folder = Path(temp, "weights", "ssd")
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_text('{"files": {}, "selected": null}')
            source = Path(temp, "sample.pt")
            source.write_bytes(b"fixture")
            with self.assertRaises(ValueError):
                register("ssd", source, "https://example.org/a?token=private")
            stored = register("ssd", source, "https://example.org/sample.pt")
            stored.unlink()
            with patch("pipeline.checkpoints.urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    fetch("ssd")
            self.assertFalse(stored.exists())
            with patch("pipeline.checkpoints.urlopen", return_value=io.BytesIO(b"fixture")):
                self.assertEqual(fetch("ssd").read_bytes(), b"fixture")


class ScoringTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("pycocotools"), "Requires the shared scoring environment")
    def test_stricter_overlap_and_legacy_validation_scores(self):
        truth = {"frame": [[0, 0, 10, 10]]}
        frames = {"frame": [[0, 0, 7, 10, 0.9]]}  # IoU 0.70
        with redirect_stdout(io.StringIO()):
            scores = coco_ap_metrics(truth, frames)
            legacy = coco_ap(truth, frames)
            empty = coco_ap_metrics(truth, {"frame": []})
        self.assertAlmostEqual(scores["AP50"], 1.0)
        self.assertEqual(scores["AP75"], 0.0)
        self.assertAlmostEqual(scores["AP50_95"], 0.5)
        self.assertEqual(legacy, (scores["AP50"], scores["AP50_95"]))
        self.assertEqual(empty, dict(AP50=0.0, AP75=0.0, AP50_95=0.0))


    def test_one_match_per_target(self):
        truth = [[0, 0, 10, 10]]
        boxes = [[0, 0, 10, 10, .8], [0, 0, 9, 10, .9]]
        self.assertEqual(match(boxes, truth), (1, 1, 0))
        self.assertEqual(match([], truth), (0, 0, 1))
        self.assertEqual(match(boxes, []), (0, 2, 0))
        self.assertEqual(match([[0, 0, 5, 10, .7]], truth), (1, 0, 0))

    def test_empty_frames_must_be_explicit(self):
        valid = {"a": [[0, 0, 2, 2, .5]], "b": []}
        validate_predictions(valid, ["a", "b"])
        with self.assertRaisesRegex(ValueError, "filenames"):
            validate_predictions(valid, ["a", "b", "c"])
        for bad in ([2, 1, 1, 2, .5], [0, 0, 1, 1, float("nan")], [0, 0, 1, 1, .0001]):
            with self.subTest(box=bad), self.assertRaises(ValueError):
                validate_predictions({"a": [bad]}, ["a"])


class RepositoryTests(unittest.TestCase):
    def test_notebooks_and_manifests(self):
        self.assertEqual(len(MODELS), 5)
        for key, model in MODELS.items():
            notebook = ROOT / "notebooks" / model["notebook"]
            self.assertIn(model["owner"].replace(" ", ""), notebook.name)
            self.assertTrue((ROOT / "weights" / key / "manifest.json").is_file())
            self.assertTrue(json.loads(notebook.read_bytes())["cells"])
        for notebook in (ROOT / "notebooks").glob("*.ipynb"):
            for cell in json.loads(notebook.read_bytes())["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), notebook.name, "exec")

    def test_inventory(self):
        self.assertEqual(DATA["source_frames"] - len(DATA["excluded_duplicates"]),
                         sum(DATA["split_counts"].values()))
