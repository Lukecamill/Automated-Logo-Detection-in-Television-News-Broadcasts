"""Repository paths shared by the notebooks and the command-line pipeline."""

import csv
from dataclasses import dataclass
from pathlib import Path

from . import MODELS, ROOT

EDA_RESULTS = ROOT / "results" / "eda"
COMPARISON_CSV = ROOT / "results" / "comparison" / "comparison.csv"


@dataclass(frozen=True)
class DetectorPaths:
    runs: Path
    weights: Path
    results: Path

    @property
    def evaluation(self):
        return self.results / "evaluation"

    @property
    def training(self):
        # A local override keeps large training states off a space-limited synced volume.
        override = self.runs / "training-root.local.txt"
        if override.is_file():
            folder = Path(override.read_text(encoding="utf-8").strip()).expanduser()
            if not folder.is_absolute():
                raise ValueError(f"Expected an absolute or home-relative directory in {override}")
            return folder
        return self.runs / "train"

    def export_training_tables(self, run, *tables):
        """Keep resumable runs intact and export only the named CSV summaries."""
        run = Path(run).resolve()
        target = self.results / "training" / run.name
        target.mkdir(parents=True, exist_ok=True)
        for name in tables:
            if Path(name).name != name or not name.endswith(".csv"):
                raise ValueError(f"Expected a CSV filename, got {name!r}")
            with (run / name).open(encoding="utf-8", newline="") as src:
                rows = csv.DictReader(src)
                with (target / name).open("w", encoding="utf-8", newline="") as dest:
                    out = csv.DictWriter(dest, rows.fieldnames, lineterminator="\n")
                    out.writeheader()
                    for row in rows:
                        if row.get("weights"):
                            # YOLO records the absolute path to each trial's best.pt.
                            row["weights"] = Path(row["weights"]).resolve().relative_to(run).as_posix()
                        out.writerow(row)
        return target


def detector_paths(key):
    if key not in MODELS:
        raise ValueError(f"Unknown detector {key!r}")
    return DetectorPaths(ROOT / "runs" / key, ROOT / "weights" / key, ROOT / "results" / key)
