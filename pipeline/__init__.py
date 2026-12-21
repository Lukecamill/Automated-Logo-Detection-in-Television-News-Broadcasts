"""Shared configuration for LogoSpotter-G9. Importing never installs or trains."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_bytes())


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


PROJECT = read_json(ROOT / "configs/project.json")
MODELS = read_json(ROOT / "configs/detectors.json")
DATA = PROJECT["dataset"]
EVAL = PROJECT["evaluation"]
DATASET_ROOT = ROOT / DATA["root"]
MANIFEST_PATH = ROOT / DATA["manifest"]
METADATA_PATH = ROOT / DATA["metadata"]
DATASET_VERSION = DATA["version"]
EXPECTED_SPLIT_COUNTS = DATA["split_counts"]
ROBOFLOW_URL = (
    f"https://universe.roboflow.com/{DATA['workspace']}/{DATA['project']}"
    f"/dataset/{DATASET_VERSION}"
)
