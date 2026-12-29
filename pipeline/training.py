"""Automatic notebook runs. Only the notebooks decide when to execute training."""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import DATA, EVAL, MANIFEST_PATH, MODELS, PROJECT, ROOT, read_json, sha256
from .checkpoints import checkpoint, manifest_path
from .paths import detector_paths


def training_config(detector, experiment="baseline"):
    if sha256(MANIFEST_PATH) != DATA["manifest_sha256"]:
        raise ValueError("The split manifest differs from the frozen dataset")
    settings = MODELS[detector]
    config = {}
    if "experiments" in settings:
        search = read_json(ROOT / settings["experiments"])
        config = search[experiment] if isinstance(search, dict) else search
    if detector == "retinanet" and experiment in ("baseline", "full30"):
        # Preserve the original checkpoint identities when defaults are explicit.
        # The original full30 recipe included its own epoch limit and patience.
        defaults = dict(settings, precision="fp32", eval_batch_size=config.get("batch_size", settings["batch_size"]))
        if experiment == "full30":
            defaults.pop("epochs")
            defaults.pop("patience")
        config = {k: v for k, v in config.items() if k not in defaults or v != defaults[k]}
    return dict(experiment=experiment, config=config, model=settings, seed=PROJECT["seed"],
                data=DATA["manifest_sha256"], fingerprint=DATA["grouped_fingerprint"],
                evaluation=EVAL)


def signature(identity):
    # A CUDA build and CPU build can load the same inference weights.
    values = {k: v for k, v in identity.items() if k not in ("torch", "torchvision")}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Run:
    folder: Path
    weights: Path | None = None
    resume: bool = False

    def start(self, identity):
        if self.weights or self.resume:
            raise ValueError("This run already exists")
        self.folder.mkdir(parents=True, exist_ok=False)
        (self.folder / "config.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")

    def finish(self, best):
        """Mark completion only after validation selection, even with early stopping."""
        record = {"path": best.relative_to(self.folder).as_posix(), "sha256": sha256(best)}
        temp = self.folder / "completed.tmp"
        temp.write_text(json.dumps(record), encoding="utf-8")
        temp.replace(self.folder / "completed.json")


def resolve_run(detector, identity, *, force=False, named=None):
    """Reuse the newest matching local run or verified release. Do not mix experiments."""
    paths = detector_paths(detector)
    experiment = identity["experiment"]
    if not experiment.isidentifier():
        raise ValueError("Invalid experiment name")
    if named and force:
        raise ValueError("Clear the named checkpoint before forcing a fresh run")
    key = signature(identity)
    if not force:
        record = read_json(manifest_path(detector))
        name = named or record["selected"]
        entries = record.get("training", {})
        if not named and entries.get(name, {}).get("signature") != key:
            # The selected model may belong to a different experiment.
            name = next((n for n in record["files"] if entries.get(n, {}).get("signature") == key), name)
        published = entries.get(name, {})
        run_id = published.get("run", "published")
        if not run_id.isidentifier():
            raise ValueError("Invalid run directory in the checkpoint manifest")
        if named:
            if published.get("signature") != key:
                raise ValueError("Named weights do not match this training configuration")
            return Run(paths.training / run_id, checkpoint(detector, named))

        # A forced local rerun takes precedence over an older published baseline.
        for config in sorted(paths.training.glob(f"{experiment}_*/config.json"), reverse=True):
            if signature(read_json(config)) != key:
                continue
            folder = config.parent
            if published.get("signature") == key and run_id != "published" and folder.name < run_id:
                break
            done = folder / "completed.json"
            if done.exists():
                result = read_json(done)
                if name and run_id == folder.name and published.get("signature") == key:
                    if record["files"][name] != result["sha256"]:
                        raise ValueError("Local and registered results disagree")
                    if (paths.weights / name).is_file():
                        return Run(folder, checkpoint(detector, name))
                best = (folder / result["path"]).resolve()
                if not best.is_relative_to(folder.resolve()) or sha256(best) != result["sha256"]:
                    raise ValueError(f"Invalid completed checkpoint in {folder}")
                return Run(folder, best)
            latest = folder / ("last.ckpt" if detector == "rfdetr" else "last.pt")
            if detector == "yolo26" or latest.is_file():
                return Run(folder, resume=True)
            if detector == "rfdetr":
                native_outputs = ("metrics.csv", "checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                                  "checkpoint_best_regular.pth", "last_ema.pth")
                if any((folder / name).exists() for name in native_outputs) or any(folder.glob("checkpoint_*.ckpt")):
                    raise FileNotFoundError(f"Missing resumable state {latest}")
            if (folder / "best.pt").exists() or (folder / "history.csv").exists():
                raise FileNotFoundError(f"Missing resumable state in {folder}")
        if name and not published:
            raise ValueError("Register the selected checkpoint from a run with config.json")
        if name and published.get("signature") == key:
            try:
                return Run(paths.training / run_id, checkpoint(detector, name))
            except FileNotFoundError:
                if record.get("downloads", {}).get(name):
                    raise FileNotFoundError(f"Run python -m pipeline fetch {detector} first") from None
                print(f"{name} is absent. Starting a new {detector} run.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return Run(paths.training / f"{experiment}_{stamp}")


def yolo_trial(folder, factory, pretrained, args):
    """Reuse completed trials and resume only Ultralytics checkpoints with optimiser state."""
    if not args["name"].isidentifier():
        raise ValueError("Invalid trial name")
    trial = folder / args["name"]
    last = trial / "weights" / "last.pt"
    best = last.with_name("best.pt")
    if last.exists():
        candidate = factory(str(last))
        state = candidate.ckpt
        epoch = state.get("epoch", -1)
        if "epoch" not in state:
            raise ValueError(f"Missing training epoch in {last}")
        if epoch < 0 or epoch + 1 >= args["epochs"]:
            # Ultralytics strips the optimiser and sets epoch=-1 on completion.
            if not best.is_file() or not (trial / "results.csv").is_file():
                raise FileNotFoundError(f"Incomplete finished trial: {trial}")
            return trial
        if state.get("optimizer") is None:
            raise ValueError(f"Cannot resume without optimiser state: {last}")
        candidate.train(resume=True, data=args["data"], device=args["device"])
    else:
        if best.exists() or (trial / "results.csv").exists():
            raise FileNotFoundError(f"Missing {last}")
        candidate = factory(pretrained)
        candidate.train(**{**args, "exist_ok": True})
    if Path(candidate.trainer.save_dir).resolve() != trial.resolve() or not best.is_file():
        raise RuntimeError(f"Expected validation weights at {best}")
    return trial
