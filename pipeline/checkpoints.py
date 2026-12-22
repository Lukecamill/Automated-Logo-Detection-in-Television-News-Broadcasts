"""Find and verify validation-selected files without falling back to training."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

from . import MODELS, ROOT, read_json, sha256
from .paths import detector_paths


def manifest_path(detector):
    return detector_paths(detector).weights / "manifest.json"


def _restore_archive(path, archive, digest):
    """Join the numbered ZIP volumes and install only the verified checkpoint."""
    with TemporaryFile() as joined:
        for index in range(1, archive["parts"] + 1):
            part = path.with_suffix(f".zip.{index:03}")
            # A missing volume must stop resolution before it can default to training.
            if not part.is_file():
                raise ValueError(f"Missing checkpoint archive part {part.name}. Restore it from Git.")
            with part.open("rb") as source:
                shutil.copyfileobj(source, joined)
        joined.seek(0)
        if hashlib.file_digest(joined, "sha256").hexdigest() != archive["sha256"]:
            raise ValueError(f"Archive checksum mismatch for {path.name}. Restore all parts from Git.")
        joined.seek(0)
        with ZipFile(joined) as bundle:
            if (bundle.namelist() != [path.name]
                    or bundle.getinfo(path.name).file_size != archive["uncompressed_bytes"]):
                raise ValueError(f"Unexpected checkpoint archive contents for {path.name}")
            with TemporaryDirectory(dir=path.parent) as folder:
                staged = Path(folder) / "weights.tmp"
                with bundle.open(path.name) as source, staged.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if sha256(staged) != digest:
                    raise ValueError(f"Restored checkpoint checksum mismatch for {path.name}")
                staged.replace(path)


def checkpoint(detector, filename=None):
    """Return a verified path. An unpublished detector is never a random model."""
    manifest = manifest_path(detector)
    record = read_json(manifest)
    name = filename or record["selected"]
    if not name:
        raise FileNotFoundError(f"{detector}: no selected checkpoint registered yet")
    if name not in record["files"] or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError(f"{detector}: unknown checkpoint {name!r}")
    path = manifest.parent / name
    archive = record.get("archives", {}).get(name)
    if not path.exists() and archive:
        _restore_archive(path, archive, record["files"][name])
        return path
    if not path.is_file():
        raise FileNotFoundError(f"Place the published {name} in {manifest.parent}")
    if sha256(path) != record["files"][name]:
        raise ValueError(f"Wrong checkpoint contents: {path}")
    return path


def release_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment):
        raise ValueError("Use a public HTTPS release URL without credentials or URL parameters")
    return url


def register(detector, source, url=None, *, filename=None):
    """Copy a trusted local file and record its digest. Never replace different bytes."""
    if url:
        release_url(url)
    source = Path(source)
    if source.suffix.lower() not in {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".h5"}:
        raise ValueError("Provide a model checkpoint file")
    if not source.stat().st_size:
        raise ValueError("Empty checkpoint")
    manifest = manifest_path(detector)
    record = read_json(manifest)
    name = filename or source.name
    if Path(name).name != name or "/" in name or "\\" in name or Path(name).suffix != source.suffix:
        raise ValueError("Invalid checkpoint filename")
    target = manifest.parent / name
    digest = sha256(source)
    if (name in record["files"] and record["files"][name] != digest
            or target.exists() and sha256(target) != digest):
        raise ValueError("Name already used. Give this checkpoint a unique filename.")
    if not target.exists():
        shutil.copyfile(source, target)
    if sha256(target) != digest:
        raise OSError("Checkpoint copy failed verification")
    record["files"][name] = digest
    record["selected"] = name
    # New notebook runs carry a portable training identity alongside the weights.
    for folder in (source.parent, source.parent.parent.parent):
        if folder.parent.resolve() == detector_paths(detector).training.resolve() and (folder / "config.json").is_file():
            from .training import signature
            record.setdefault("training", {})[name] = {
                "run": folder.name, "signature": signature(read_json(folder / "config.json"))
            }
            break
    if url:
        record.setdefault("downloads", {})[name] = url
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temp.replace(manifest)
    return target


def fetch(detector):
    """Fetch only intentionally published files. Check each digest before promotion."""
    manifest = manifest_path(detector)
    record = read_json(manifest)
    if not record["files"]:
        raise FileNotFoundError(f"{detector}: no published checkpoint")
    for name, digest in record["files"].items():
        try:
            checkpoint(detector, name)
            continue
        except FileNotFoundError:
            url = record.get("downloads", {}).get(name)
            if not url:
                raise FileNotFoundError(f"No download specified for {name}. Restore from Git.")
        target = manifest.parent / name
        with NamedTemporaryFile(dir=manifest.parent, suffix=".tmp", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            with urlopen(release_url(url), timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if sha256(temporary) != digest:
                raise ValueError(f"Download failed checksum verification: {name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return checkpoint(detector)


def status():
    for key, model in MODELS.items():
        path = ROOT / "notebooks" / model["notebook"]
        if not path.is_file():
            raise FileNotFoundError(path)
        record = read_json(manifest_path(key))
        if not record["files"] and record["selected"] is None:
            print(f"{key}: pending ({model['owner']})")
            continue
        if record["selected"] not in record["files"]:
            raise ValueError(f"No valid selection for {key}")
        missing = []
        for name in record["files"]:
            try:
                checkpoint(key, name)
            except FileNotFoundError:
                if name not in record.get("downloads", {}):
                    raise
                release_url(record["downloads"][name])
                missing.append(name)
        if missing:
            print(f"{key}: {len(missing)} remote files available via python -m pipeline fetch {key}")
        else:
            print(f"{key}: {len(record['files'])} verified, selected {record['selected']}")
