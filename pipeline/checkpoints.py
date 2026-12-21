"""Find and verify validation-selected files without falling back to training."""

import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen

from . import MODELS, ROOT, read_json, sha256


def manifest_path(detector):
    if detector not in MODELS:
        raise ValueError(f"Unknown detector {detector!r}")
    return ROOT / "weights" / detector / "manifest.json"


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


def register(detector, source, url=None):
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
    target = manifest.parent / source.name
    digest = sha256(source)
    if (source.name in record["files"] and record["files"][source.name] != digest
            or target.exists() and sha256(target) != digest):
        raise ValueError("Name already used. Give this checkpoint a unique filename.")
    if not target.exists():
        shutil.copyfile(source, target)
    if sha256(target) != digest:
        raise OSError("Checkpoint copy failed verification")
    record["files"][source.name] = digest
    record["selected"] = source.name
    if url:
        record.setdefault("downloads", {})[source.name] = url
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
