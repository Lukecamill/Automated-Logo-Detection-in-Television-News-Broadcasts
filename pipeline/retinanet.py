"""Nathan Vella's RetinaNet training and v3 evaluation. Importing never runs a model."""

import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import EVAL, MANIFEST_PATH, MODELS, PROJECT, sha256
from .checkpoints import checkpoint, register
from .data import audit, read_rows
from .evaluation import coco_ap, ground_truth, score, test_rows, write_csv, write_predictions
from .faster_rcnn import (
    LogoDataset, best_row, collate_detection_batch, epochs_without_improvement,
    read_image, restore_sampling, sampling_state,
)
from .paths import detector_paths
from .training import resolve_run, signature, training_config

DETECTOR = "retinanet"
SETTINGS = MODELS[DETECTOR]
PATHS = detector_paths(DETECTOR)
COCO_SHA = "5905b1c544219215e544dbe319720397bc4e68de61a733a59350d7976645b769"


class RetinaDataset(LogoDataset):
    """Reuse the grouped image loader and xyxy conversion, with one sigmoid channel."""

    def __init__(self, rows, jitter=0.0):
        super().__init__(rows)
        self.augment = None
        if jitter:
            if any(row["split"] != "train" for row in self.rows):
                raise ValueError("Colour augmentation is restricted to training")
            from torchvision.transforms import ColorJitter
            self.augment = ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter)

    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        # One sigmoid logit per anchor. A background anchor has a zero *target vector*.
        target["labels"].zero_()
        if self.augment:
            image = self.augment(image)
        return image, target


def loader(rows, *, train=False, jitter=0.0, batch_size=None):
    import torch

    return torch.utils.data.DataLoader(
        RetinaDataset(rows, jitter), batch_size=SETTINGS["batch_size"] if batch_size is None else batch_size, shuffle=train,
        generator=torch.Generator().manual_seed(PROJECT["seed"]),
        collate_fn=collate_detection_batch, num_workers=0,
    )


def training_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError("Training requires MPS or CUDA. Review and final testing use CPU.")


def anchor_generator(config):
    from torchvision.models.detection.anchor_utils import AnchorGenerator

    bases = config["base_sizes"]
    sizes = tuple(tuple(int(b * 2 ** (i / 3)) for i in range(3)) for b in bases)
    if len(sizes) != 5:
        raise ValueError("RetinaNet expects five anchor levels")
    return AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))


def build_model(config, *, pretrained=False, allow_download=False):
    import torch
    from torchvision.models.detection import RetinaNet_ResNet50_FPN_V2_Weights, retinanet_resnet50_fpn_v2

    # Load all v2 weights except the COCO-specific output projection. Keep GroupNorm
    # towers, GIoU regression, and TorchVision's initial 0.01 foreground prior.
    size = SETTINGS["image_size"]
    model = retinanet_resnet50_fpn_v2(
        weights=None, weights_backbone=None, num_classes=1, min_size=size, max_size=size,
        score_thresh=EVAL["candidate_confidence"], nms_thresh=EVAL["nms_iou"],
        detections_per_img=EVAL["max_detections"],
    )
    if pretrained:
        weights = RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1
        path = PATHS.runs / "pretrained" / Path(weights.url).name
        if not path.exists():
            if not allow_download:
                raise FileNotFoundError("Use allow_download=True to fetch COCO weights once.")
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(weights.url, path, hash_prefix=COCO_SHA)
        if sha256(path) != COCO_SHA:
            raise ValueError("COCO weights failed the SHA-256 check")
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("head.classification_head.cls_logits.weight", "head.classification_head.cls_logits.bias"):
            state[key] = model.state_dict()[key]
        model.load_state_dict(state)

    model.anchor_generator = anchor_generator(config)
    for name, parameter in model.backbone.body.named_parameters():
        parameter.requires_grad_(name.startswith(("layer2.", "layer3.", "layer4.")))
    return model


def optimizer_for(model, config=None):
    import torch

    options = {**SETTINGS, **(config or {})}
    params = [p for p in model.parameters() if p.requires_grad]
    kwargs = dict(lr=options["lr"], weight_decay=options["weight_decay"])
    if options["optimizer"] == "SGD":
        return torch.optim.SGD(params, momentum=options["momentum"], **kwargs)
    if options["optimizer"] == "AdamW":
        return torch.optim.AdamW(params, **kwargs)
    raise ValueError(f"Unknown RetinaNet optimizer: {options['optimizer']}")


def train_step(model, batch, optimizer, device, *, bf16=False, clip_grad_norm=None):
    import torch

    images, targets = batch
    images = [image.to(device) for image in images]
    targets = [{k: t[k].to(device) for k in ("boxes", "labels")} for t in targets]
    optimizer.zero_grad(set_to_none=True)
    # Only the forward pass uses BF16. Gradients, optimiser state and validation stay FP32.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        losses = model(images, targets)
        cls, box = losses["classification"], losses["bbox_regression"]
        total = cls + box
    if not torch.isfinite(total).item():
        raise FloatingPointError("Non-finite training loss")
    total.backward()
    limit = SETTINGS["clip_grad_norm"] if clip_grad_norm is None else clip_grad_norm
    torch.nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
    optimizer.step()
    return cls.item(), box.item()


def train_mode(model):
    import torch

    model.train()
    # Keep COCO running statistics fixed across batch sizes.
    for layer in model.backbone.body.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()


def smoke_test(*, allow_download=False):
    """One real update on one labelled and one empty training image, then discard it."""
    import torch

    device = training_device()
    torch.manual_seed(PROJECT["seed"])
    rows = [r for r in read_rows(MANIFEST_PATH) if r["split"] == "train"]
    pair = [next(r for r in rows if bool(ground_truth(r)) == present) for present in (True, False)]
    batch = next(iter(loader(pair)))
    model = build_model(training_config(DETECTOR)["config"], pretrained=True,
                        allow_download=allow_download).to(device)
    train_mode(model)
    weights = model.head.classification_head.cls_logits.weight
    before = weights.detach().clone()
    cls, box = train_step(model, batch, optimizer_for(model), device)
    change = (weights - before).abs().max().item()
    if not (math.isfinite(change) and change > 0):
        raise RuntimeError("The classifier did not update")
    return dict(device=str(device), boxes=[len(t["boxes"]) for t in batch[1]],
                classification=cls, bbox_regression=box, loss=cls + box, max_weight_change=change)


def prediction_boxes(output):
    """Export valid logo detections in original pixel coordinates."""
    boxes = output["boxes"].cpu().tolist()
    scores = output["scores"].cpu().tolist()
    labels = output["labels"].cpu().tolist()
    items = []
    for (x1, y1, x2, y2), confidence, label in zip(boxes, scores, labels, strict=True):
        if label != 0:
            raise ValueError(f"Unexpected RetinaNet class {label}")
        if x1 < x2 and y1 < y2 and confidence >= EVAL["candidate_confidence"]:
            items.append([x1, y1, x2, y2, confidence])
    return items


def predict(model, rows, device, *, batch_size=1):
    import torch

    model.eval()
    frames = {}
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            outputs = model([read_image(row).to(device) for row in batch])
            for row, output in zip(batch, outputs, strict=True):
                frames[row["filename"]] = prediction_boxes(output)
    if len(frames) != len(rows):
        raise ValueError("Incomplete prediction coverage")
    return frames


def validate(model, rows, device, *, batch_size=None):
    from contextlib import redirect_stdout
    from io import StringIO

    if not rows or any(row["split"] != "val" for row in rows):
        raise ValueError("Selection requires validation rows only")
    truth = {row["filename"]: ground_truth(row) for row in rows}
    frames = predict(model, rows, device, batch_size=SETTINGS["batch_size"] if batch_size is None else batch_size)
    with redirect_stdout(StringIO()):
        ap50, ap = coco_ap(truth, frames)
    if not (0 <= ap50 <= 1 and 0 <= ap <= 1):
        raise ValueError("Invalid validation scores")
    return ap50, ap


def _save_epoch(folder, state):
    """Commit resumable state first. Rebuild derived files on resume if interrupted."""
    import torch

    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        torch.save(state, stage / "last.pt")
        (stage / "last.pt").replace(folder / "last.pt")
    _sync_epoch(folder, state)


def _sync_epoch(folder, state):
    import torch

    history = state["history"]
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        if best_row(history)["epoch"] == state["epoch"]:
            inference = {k: v for k, v in state.items() if k not in ("optimizer", "sampling")}
            torch.save(inference, stage / "best.pt")
            (stage / "best.pt").replace(folder / "best.pt")
        elif not (folder / "best.pt").is_file():
            raise FileNotFoundError("Cannot recover an earlier validation winner")
        write_csv(stage / "history.csv", history, history[0].keys())
        (stage / "history.csv").replace(folder / "history.csv")


def _load(path, identity):
    import torch

    saved = torch.load(path, weights_only=True, map_location="cpu")
    if signature(saved["identity"]) != signature(identity):
        raise ValueError("Checkpoint does not match the v3 RetinaNet experiment")
    if [r["epoch"] for r in saved["history"]] != list(range(1, saved["epoch"] + 1)):
        raise ValueError("Incomplete training history")
    return saved


def schedule(config):
    return config.get("epochs", SETTINGS["epochs"]), config.get("patience", SETTINGS["patience"])


def _record_stop(folder, epoch, config, reason):
    write_csv(folder / "stop.csv", [dict(reason=reason, epoch=epoch, max_epochs=schedule(config)[0])],
              ("reason", "epoch", "max_epochs"))
    PATHS.export_training_tables(folder, "history.csv", "stop.csv")


def finish_at_epoch(experiment, epoch):
    """Record an intentional manual stop after a fully validated epoch, preserving the original run."""
    from filelock import FileLock

    identity = training_config(DETECTOR, experiment)
    with FileLock(str(PATHS.training / ".training.lock"), timeout=0):
        plan = resolve_run(DETECTOR, identity)
        if not plan.resume or plan.weights:
            raise ValueError("Expected an interrupted, resumable run")
        folder = plan.folder
        saved = _load(folder / "last.pt", identity)
        if saved["epoch"] != epoch or not 1 <= epoch <= schedule(identity["config"])[0]:
            raise ValueError("Requested stop differs from the last validated epoch")
        history = saved["history"]
        for row in history:
            if not all(0 <= row[key] <= 1 for key in ("val_ap50", "val_ap50_95")):
                raise ValueError("Invalid validation record")
        best = folder / "best.pt"
        chosen = _load(best, identity)
        if chosen["history"] != history[:best_row(history)["epoch"]]:
            raise ValueError("Best checkpoint differs from validation history")
        _sync_epoch(folder, saved)
        _record_stop(folder, epoch, identity["config"], "manual")
        plan.finish(best)
        return best_row(history)


def train(experiment="baseline", *, allow_download=False, force=False, stop_after=None):
    """Train a complete experiment, or resume from the last fully validated epoch."""
    import numpy as np
    import torch
    import torchvision
    from filelock import FileLock

    identity = training_config(DETECTOR, experiment)
    identity.update(torch=str(torch.__version__), torchvision=str(torchvision.__version__))
    PATHS.training.mkdir(parents=True, exist_ok=True)
    with FileLock(str(PATHS.training / ".training.lock"), timeout=0):
        plan = resolve_run(DETECTOR, identity, force=force)
        if plan.weights:
            print("Reusing verified checkpoint", plan.weights.name)
            return plan
        device = training_device()
        audit()
        config = identity["config"]
        seed = identity["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        rows = read_rows(MANIFEST_PATH)
        options = {**SETTINGS, **config}
        precision = options.get("precision", "fp32")
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported precision: {precision}")
        bf16 = precision == "bf16"
        if bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("This recipe needs CUDA BF16. Choose fp32 in retinanet-search.json to train elsewhere.")
        eval_batch = options.get("eval_batch_size", options["batch_size"])
        train_data = loader([r for r in rows if r["split"] == "train"], train=True,
                            jitter=config["colour_jitter"], batch_size=options["batch_size"])
        val_rows = [r for r in rows if r["split"] == "val"]
        val_data = loader(val_rows, batch_size=eval_batch)
        model = build_model(config, pretrained=not plan.resume, allow_download=allow_download).to(device)
        optimizer = optimizer_for(model, config)
        folder = plan.folder
        history = []
        if plan.resume:
            saved = _load(folder / "last.pt", identity)
            if saved["device"] != str(device):
                raise ValueError("Resume on the same training device")
            _sync_epoch(folder, saved)
            # A stop between saving last.pt and exporting the table can leave the last row missing.
            PATHS.export_training_tables(folder, "history.csv")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            history = saved["history"]
            restore_sampling(saved["sampling"], device, train_data, val_data)
            del saved
        else:
            plan.start(identity)
        print(f"{folder.name} on {device} | {len(train_data.dataset)} train, {len(val_rows)} val", flush=True)
        max_epochs, patience = schedule(config)
        limit = max_epochs
        if stop_after is not None:
            if not len(history) <= stop_after <= limit or stop_after < 1:
                raise ValueError("Invalid manual epoch limit")
            limit = stop_after
        print(f"Up to {limit} epochs | stop after {patience} epochs without higher validation AP50–95", flush=True)
        for epoch in range(len(history) + 1, limit + 1):
            if epochs_without_improvement(history) >= patience:
                break
            train_mode(model)
            start = perf_counter()
            sum_cls = sum_box = 0.0
            seen = 0
            for i, batch in enumerate(train_data, 1):
                cls, box = train_step(model, batch, optimizer, device, bf16=bf16,
                                      clip_grad_norm=options["clip_grad_norm"])
                count = len(batch[0])
                seen += count
                sum_cls += cls * count
                sum_box += box * count
                if i == 1 or i % min(50, max(1, len(train_data) // 10)) == 0 or i == len(train_data):
                    print(f"Epoch {epoch} | batch {i}/{len(train_data)} | "
                          f"mean loss {(sum_cls + sum_box)/seen:.4f} | {perf_counter()-start:.1f}s", flush=True)
            if seen != len(train_data.dataset):
                raise RuntimeError("Training coverage mismatch")
            ap50, ap = validate(model, val_rows, device, batch_size=eval_batch)
            history.append(dict(epoch=epoch, train_loss=(sum_cls+sum_box)/seen,
                                classification_loss=sum_cls/seen, regression_loss=sum_box/seen,
                                val_ap50=ap50, val_ap50_95=ap, elapsed_minutes=(perf_counter()-start)/60))
            _save_epoch(folder, dict(identity=identity, epoch=epoch, history=history, device=str(device),
                                     model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     sampling=sampling_state(device, train_data, val_data)))
            PATHS.export_training_tables(folder, "history.csv")
            print(f"Epoch {epoch} | validation AP50 {ap50:.2%}, AP50–95 {ap:.2%} | "
                  f"best epoch {best_row(history)['epoch']} | "
                  f"epochs without improvement {epochs_without_improvement(history)}/{patience}", flush=True)

        best = folder / "best.pt"
        if _load(best, identity)["epoch"] != best_row(history)["epoch"]:
            raise ValueError("Saved weights differ from the validation winner")
        if epochs_without_improvement(history) >= patience:
            reason = "early_stopping"
        elif limit < max_epochs:
            reason = "manual"
        else:
            reason = "max_epochs"
        _record_stop(folder, history[-1]["epoch"], config, reason)
        plan.finish(best)
        print(f"Completed {folder.name} at epoch {len(history)} ({reason}) | "
              f"best epoch {best_row(history)['epoch']}", flush=True)
        return resolve_run(DETECTOR, identity)


def select_winner(experiments):
    """Compare only complete runs. Tied scores keep the first listed experiment."""
    if not experiments:
        raise ValueError("Choose at least one experiment")
    entries = []
    for experiment in experiments:
        identity = training_config(DETECTOR, experiment)
        plan = resolve_run(DETECTOR, identity)
        if not plan.weights:
            raise ValueError(f"{experiment} is not complete. Finish validation before selection.")
        saved = _load(plan.weights, identity)
        history_path = PATHS.results / "training" / plan.folder.name / "history.csv"
        history = read_rows(history_path)
        winner = max(history, key=lambda row: float(row["val_ap50_95"]))
        if (int(winner["epoch"]) != saved["epoch"]
                or saved["epoch"] != best_row(saved["history"])["epoch"]
                or any(float(winner[key]) != saved["history"][-1][key] for key in ("val_ap50", "val_ap50_95"))):
            raise ValueError("Checkpoint does not match the validation table")
        entries.append((plan, dict(experiment=experiment, run=plan.folder.name,
                                   epoch=saved["epoch"], val_ap50=float(winner["val_ap50"]),
                                   val_ap50_95=float(winner["val_ap50_95"]), sha256=sha256(plan.weights))))
        del saved
    plan, winner = max(entries, key=lambda item: item[1]["val_ap50_95"])
    # A published candidate can win while an earlier model is still active.
    # Reuse its registered filename so the archive and training identity stay intact.
    filename = plan.weights.name if plan.weights.parent == PATHS.weights else plan.folder.name + ".pt"
    register(DETECTOR, plan.weights, filename=filename)
    write_csv(PATHS.results / "validation_selection.csv", [row for _, row in entries], winner.keys())
    return winner


SCALES = (512, 640, 768)


def _set_size(model, size):
    # The TorchVision transform projects detections back to 512 px frame coordinates.
    model.transform.min_size = (size,)
    model.transform.max_size = size


def compare_sizes(path, device):
    """Fixed-device comparison on validation only. Break exact ties in favour of less resizing."""
    import torch

    saved = torch.load(path, weights_only=True, map_location="cpu")
    identity = training_config(DETECTOR, saved["identity"]["experiment"])
    if signature(saved["identity"]) != signature(identity):
        raise ValueError("Unexpected validation checkpoint")
    digest = sha256(path)
    device = torch.device(device)
    model = build_model(identity["config"])
    model.load_state_dict(saved["model"])
    model.to(device)
    del saved["model"]
    rows = [r for r in read_rows(MANIFEST_PATH) if r["split"] == "val"]
    if len(rows) != PROJECT["dataset"]["split_counts"]["val"]:
        raise ValueError("Missing validation frames")
    results = []
    for size in SCALES:
        _set_size(model, size)
        start = perf_counter()
        ap50, ap = validate(model, rows, device)
        results.append(dict(size=size, epoch=saved["epoch"], frames=len(rows), device=device.type,
                            val_ap50=ap50, val_ap50_95=ap, seconds=perf_counter()-start, sha256=digest))
        print(f"{size} px | validation AP50 {ap50:.2%}, AP50–95 {ap:.2%}", flush=True)
    if sha256(path) != digest:
        raise ValueError("Checkpoint changed during comparison")
    return results


def inference_size(table, winner):
    """Choose the best input size after checking that the trials are comparable."""
    if tuple(int(row["size"]) for row in table) != SCALES:
        raise ValueError("Expected validation scores for 512, 640 and 768 pixels")
    device = table[0]["device"]
    expected_frames = PROJECT["dataset"]["split_counts"]["val"]
    for row in table:
        if row["sha256"] != winner["sha256"] or int(row["epoch"]) != int(winner["epoch"]):
            raise ValueError("Size comparison belongs to a different checkpoint")
        if row["device"] != device or device not in ("mps", "cuda", "cpu"):
            raise ValueError("Use the same device for every input size")
        if int(row["frames"]) != expected_frames or not 0 <= float(row["val_ap50_95"]) <= 1:
            raise ValueError("Invalid validation record for input size")
    best = max(table, key=lambda row: float(row["val_ap50_95"]))
    return int(best["size"])


def select_size(device="cpu"):
    path = checkpoint(DETECTOR)
    results = compare_sizes(path, device)
    winner = max(read_rows(PATHS.results / "validation_selection.csv"),
                 key=lambda row: float(row["val_ap50_95"]))
    selected = inference_size(results, winner)
    write_csv(PATHS.results / "validation_sizes.csv", results, results[0].keys())
    return selected


def evaluate_saved():
    """Only score the registered validation winner on the common CPU holdout."""
    import torch
    import torchvision

    audit()
    path = checkpoint(DETECTOR)
    selection = read_rows(PATHS.results / "validation_selection.csv")
    winner = max(selection, key=lambda row: float(row["val_ap50_95"]))
    if sha256(path) != winner["sha256"]:
        raise ValueError("Selected weights differ from validation_selection.csv")
    identity = training_config(DETECTOR, winner["experiment"])
    saved = _load(path, identity)
    if (saved["epoch"] != int(winner["epoch"]) or saved["epoch"] != best_row(saved["history"])["epoch"]
            or float(winner["val_ap50_95"]) != best_row(saved["history"])["val_ap50_95"]):
        raise ValueError("Registered weights are not the validation winner")
    device = torch.device(PROJECT["test_device"])
    if device.type != "cpu":
        raise ValueError("Only CPU exports are comparable for v3")
    model = build_model(identity["config"])
    model.load_state_dict(saved["model"])
    del saved
    model.to(device)
    scales = PATHS.results / "validation_sizes.csv"
    size = inference_size(read_rows(scales), winner)
    _set_size(model, size)
    frames = predict(model, test_rows(), device)
    if sha256(checkpoint(DETECTOR)) != winner["sha256"]:
        raise ValueError("Selected weights changed during inference")
    write_predictions(DETECTOR, frames, device=next(model.parameters()).device,
                      framework=f"torchvision {torchvision.__version__}, torch {torch.__version__}, input {size}px")
    return score(DETECTOR)


def package_winner(chunk_bytes=48 * 1024**2):
    """Split the selected inference checkpoint for Git and test the group's ZIP restore."""
    import json
    from zipfile import ZipFile, ZipInfo

    from . import read_json
    from .checkpoints import _restore_archive, manifest_path

    if chunk_bytes < 1:
        raise ValueError("Part size must be positive")
    path = checkpoint(DETECTOR)
    manifest = manifest_path(DETECTOR)
    record = read_json(manifest)
    digest = record["files"][path.name]
    winner = max(read_rows(PATHS.results / "validation_selection.csv"),
                 key=lambda row: float(row["val_ap50_95"]))
    if digest != winner["sha256"]:
        raise ValueError("Only package the validation winner")
    with TemporaryDirectory(dir=path.parent) as temp:
        staging = Path(temp)
        archive = staging / "inference.zip"
        # Fixed ZIP metadata keeps repeated exports byte-identical.
        with ZipFile(archive, "w") as z, z.open(ZipInfo(path.name), "w") as out, path.open("rb") as src:
            while block := src.read(1024**2):
                out.write(block)
        parts = []
        with archive.open("rb") as source:
            while block := source.read(chunk_bytes):
                part = staging / path.with_suffix(f".zip.{len(parts)+1:03d}").name
                part.write_bytes(block)
                parts.append(part)
        info = dict(parts=len(parts), sha256=sha256(archive), uncompressed_bytes=path.stat().st_size)
        _restore_archive(staging / path.name, info, digest)
        if read_json(manifest) != record:
            raise ValueError("Checkpoint selection changed during packaging")
        for part in parts:
            dest = path.parent / part.name
            if dest.exists() and sha256(dest) != sha256(part):
                raise ValueError(f"Different archive part already exists: {dest.name}")
        for part in parts:
            part.replace(path.parent / part.name)
        record.setdefault("archives", {})[path.name] = info
        pending = staging / "manifest.json"
        pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        pending.replace(manifest)
    return [part.name for part in parts]
