"""Test report assembly with no TeX or Pandoc dependency."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from documentation.latex import build
from pipeline import MODELS


class ReportTests(unittest.TestCase):
    def test_watch_ignores_outputs_and_tracks_nested_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "configs").mkdir()
            (root / "configs/detectors.json").touch()
            (root / "sections").mkdir()
            with (patch.object(build, "ROOT", root), patch.object(build, "HERE", root),
                  patch.object(build, "REPORTS", root)):
                before = build.snapshot()
                (root / "technical-report.pdf").touch()
                self.assertEqual(before, build.snapshot())
                source = root / "sections/data.tex"
                source.touch()
                self.assertIn(source, build.snapshot())
                source.unlink()
                self.assertEqual(before, build.snapshot())

    def test_watch_recovers_and_catches_edits_during_build(self):
        with (patch.object(build, "snapshot", side_effect=[1, 1, 2, 2, KeyboardInterrupt]),
              patch.object(build.time, "sleep"), patch("builtins.print"),
              patch.object(build, "build", side_effect=[SystemExit("over limit"), None]) as run):
            with self.assertRaises(KeyboardInterrupt):
                build.watch()
            self.assertEqual(run.call_count, 2)

    def test_contributions_and_inputs(self):
        self.assertEqual(set(build.SHARED), set(MODELS))
        for model in MODELS.values():
            path = build.REPORTS / (model["owner"].replace(" ", "_") + ".md")
            self.assertEqual(len(build.sections(path)), 4)
        self.assertTrue((build.HERE / "main.tex").is_file())

    def test_one_report_in_documentation(self):
        self.assertEqual(build.OUTPUT, build.ROOT / "documentation" / "technical-report.pdf")
        self.assertEqual(list(build.OUTPUT.parent.rglob("technical-report.pdf")), [build.OUTPUT])
        with build.OUTPUT.open("rb") as stream:
            self.assertEqual(stream.read(5), b"%PDF-")
        self.assertFalse(build.BUILD.is_relative_to(build.HERE))

    def test_prompts_skipped_and_named_text_routed(self):
        with tempfile.TemporaryDirectory() as temp:
            drafts = Path(temp)
            output = drafts / "build"
            for key, model in MODELS.items():
                path = drafts / (model["owner"].replace(" ", "_") + ".md")
                path.write_text("\n".join(
                    f"## {title}\n<!-- instructions -->\n{key}-{i}\n"
                    for i, title in enumerate(build.HEADINGS)), encoding="utf-8")
            with (patch.object(build, "REPORTS", drafts), patch.object(build, "BUILD", output),
                  patch.object(build, "convert", side_effect=lambda text: text)):
                build.prepare()
            for key, model in MODELS.items():
                targets = [build.SHARED[key], "implementations", "analytics", "resources"]
                for i, target in enumerate(targets):
                    text = (output / (target + ".tex")).read_text(encoding="utf-8")
                    self.assertIn(model["owner"], text)
                    self.assertIn(f"{key}-{i}", text)
                    self.assertNotIn("instructions", text)

    def test_changed_heading_fails_instead_of_losing_text(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "draft.md"
            path.write_text("## A new heading\nFindings\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "headings"):
                build.sections(path)
