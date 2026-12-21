"""Validate the frozen data and reproduce the fingerprint of the original split."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from . import DATA, DATASET_ROOT, EXPECTED_SPLIT_COUNTS, MANIFEST_PATH, METADATA_PATH, ROOT, sha256


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_rows(rows, metadata, counts, duplicates):
    sources = {}
    seen = set()
    exported = set()
    for row in rows:
        name, original = row["filename"], row["original_filename"]
        video, split = row["video_source"], row["split"]
        if not name or Path(name).name != name or name in exported or original in seen:
            raise ValueError(f"Missing, invalid or repeated filename: {name}")
        if not video or original not in metadata or metadata[original]["video_source"] != video:
            raise ValueError(f"Source mismatch for {original}")
        if sources.setdefault(video, split) != split:
            raise ValueError(f"Source video crosses partitions: {video}")
        seen.add(original)
        exported.add(name)
    if Counter(r["split"] for r in rows) != counts:
        raise ValueError("Split counts do not match the configuration")
    if seen != set(metadata) - set(duplicates) or not set(duplicates.values()) <= seen:
        raise ValueError("Unexpected source omissions or duplicate mapping")
    return sources


def boxes_from_label(text):
    """Read class 0 YOLO rows as normalised (cx, cy, width, height)."""
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        category, *coords = line.split()
        if category != "0" or len(coords) != 4:
            raise ValueError(f"Invalid YOLO label {line!r}")
        x, y, w, h = map(float, coords)
        if not (0 <= x - w / 2 < x + w / 2 <= 1 and 0 <= y - h / 2 < y + h / 2 <= 1):
            raise ValueError(f"Invalid box geometry {line!r}")
        boxes.append((x, y, w, h))
    return boxes


def label_path(row):
    return DATASET_ROOT / row["split"] / "labels" / Path(row["filename"]).with_suffix(".txt")


def _check_names(folder, names, extensions):
    found = {p.name for p in folder.iterdir() if p.suffix.lower() in extensions}
    if found != names:
        raise ValueError(f"File mismatch in {folder}: {len(names-found)} missing, "
                         f"{len(found-names)} unexpected")


def audit():
    for path, key in [(METADATA_PATH, "metadata_sha256"), (MANIFEST_PATH, "manifest_sha256")]:
        if sha256(path) != DATA[key]:
            raise ValueError(f"Checksum mismatch: {path}")
    records = read_rows(METADATA_PATH)
    metadata = {r["frame"]: r for r in records}
    if len(records) != len(metadata) or len(records) != DATA["source_frames"]:
        raise ValueError("Incorrect source inventory")
    originals = ROOT / DATA["source_images"]
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    _check_names(originals, set(metadata), extensions)
    duplicates = DATA["excluded_duplicates"]
    for duplicate, kept in duplicates.items():
        if sha256(originals / duplicate) != sha256(originals / kept):
            raise ValueError(f"Duplicate no longer matches: {duplicate}")
    rows = read_rows(MANIFEST_PATH)
    sources = validate_rows(rows, metadata, EXPECTED_SPLIT_COUNTS, duplicates)
    if len(sources) != DATA["source_videos"]:
        raise ValueError("Source video count changed")

    summary = {}
    for split, count in EXPECTED_SPLIT_COUNTS.items():
        names = {r["filename"] for r in rows if r["split"] == split}
        _check_names(DATASET_ROOT / split / "images", names, extensions)
        labels = {Path(n).with_suffix(".txt").name for n in names}
        _check_names(DATASET_ROOT / split / "labels", labels, {".txt"})
        summary[split] = Counter(frames=count, videos=list(sources.values()).count(split),
                                 backgrounds=0, logos=0, small=0, medium=0, large=0)
    content = []
    for row in rows:
        image = DATASET_ROOT / row["split"] / "images" / row["filename"]
        path = label_path(row)
        labels = path.read_bytes()
        try:
            boxes = boxes_from_label(labels.decode("utf-8"))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        counts = summary[row["split"]]
        counts["backgrounds"] += not boxes
        counts["logos"] += len(boxes)
        counts[metadata[row["original_filename"]]["region"]] += 1
        for _, _, w, h in boxes:
            counts["small" if w*h < 0.01 else "medium" if w*h < 0.05 else "large"] += 1
        content.append({"original_filename": row["original_filename"],
                        "image_sha256": sha256(image),
                        "label_sha256": hashlib.sha256(labels).hexdigest()})

    # Keep Luke's canonical serialisation so old and new run fingerprints agree.
    content.sort(key=lambda r: r["original_filename"])
    encoded = json.dumps({"manifest": rows, "content": content}, sort_keys=True).encode()
    if hashlib.sha256(encoded).hexdigest()[:12] != DATA["grouped_fingerprint"]:
        raise ValueError("Grouped image or annotation changed")
    return summary
