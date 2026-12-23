"""Kurt Abela's Faster R-CNN recipe and adapter for the shared v3 evaluator."""

from functools import partial
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from time import perf_counter

from . import DATA, DATASET_ROOT, EVAL, MANIFEST_PATH, MODELS, PROJECT
from .checkpoints import checkpoint, register
from .data import audit, read_rows
from .evaluation import ground_truth, score, test_rows, write_csv, write_predictions
from .paths import detector_paths
from .training import Run, resolve_run, training_config

DETECTOR = "faster_rcnn"
SETTINGS = MODELS[DETECTOR]
PATHS = detector_paths(DETECTOR)
DATA_IDENTITY = {
    "dataset_fingerprint": DATA["grouped_fingerprint"],
    "manifest_sha256": DATA["manifest_sha256"],
}


def read_image(row):
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor

    path = DATASET_ROOT / row["split"] / "images" / row["filename"]
    with Image.open(path) as source:
        if source.size != tuple(DATA["export_size"]):
            raise ValueError(f"Unexpected image size: {path}")
        return pil_to_tensor(source.convert("RGB")).float() / 255.0


class LogoDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch

        row = self.rows[index]
        image = read_image(row)
        boxes = torch.tensor(ground_truth(row), dtype=torch.float32).reshape(-1, 4)
        return image, {
            "boxes": boxes,
            "labels": torch.ones(len(boxes), dtype=torch.int64),
            "image_id": torch.tensor(index, dtype=torch.int64),
        }


def collate_detection_batch(batch):
    images, targets = zip(*batch, strict=True)
    return list(images), list(targets)


def make_loader(rows, *, shuffle):
    import torch
    from torch.utils.data import DataLoader

    return DataLoader(
        LogoDataset(rows), batch_size=SETTINGS["batch_size"], shuffle=shuffle,
        generator=torch.Generator().manual_seed(PROJECT["seed"]),
        num_workers=0, drop_last=False, collate_fn=collate_detection_batch,
    )


def build_model(*, pretrained=False, allow_download=False):
    import torch
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.models.detection.faster_rcnn import FasterRCNN, FastRCNNPredictor
    from torchvision.ops.misc import FrozenBatchNorm2d

    size = SETTINGS["image_size"]
    options = dict(
        min_size=size, max_size=size, box_score_thresh=EVAL["candidate_confidence"],
        box_nms_thresh=EVAL["nms_iou"], box_detections_per_img=EVAL["max_detections"],
    )
    if pretrained:
        weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        cached = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
        if not allow_download and not cached.is_file():
            raise FileNotFoundError("Set ALLOW_PRETRAINED_DOWNLOAD = True to fetch the COCO weights.")
        model = fasterrcnn_resnet50_fpn(weights=weights, trainable_backbone_layers=3, **options)
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features, num_classes=2)
        return model

    # Match the COCO_V1 factory's FrozenBatchNorm and epsilon without loading base weights.
    backbone = resnet_fpn_backbone(
        backbone_name="resnet50", weights=None, trainable_layers=3,
        norm_layer=partial(FrozenBatchNorm2d, eps=0.0),
    )
    return FasterRCNN(backbone, num_classes=2, **options)


def read_checkpoint(path):
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("data") != DATA_IDENTITY:
        raise ValueError("Checkpoint does not identify the frozen v3 data. Use a v3 run's best.pt.")
    if "model_state_dict" not in saved:
        raise ValueError("Checkpoint is missing model_state_dict.")
    return saved


def prediction_boxes(output):
    """TorchVision label 1 is the implicit single Logo class in the common export."""
    return [
        [*box, confidence]
        for box, confidence, label in zip(
            output["boxes"].cpu().tolist(), output["scores"].cpu().tolist(),
            output["labels"].cpu().tolist(), strict=True,
        )
        if label == 1
    ]


def infer_frames(model, rows, device):
    import torch

    model.eval()
    frames = {}
    with torch.inference_mode():
        for row in rows:
            output, = model([read_image(row).to(device)])
            frames[row["filename"]] = prediction_boxes(output)
    return frames


def evaluate_saved(device=PROJECT["test_device"]):
    try:
        path = checkpoint(DETECTOR)
        saved = read_checkpoint(path)
        # A registered last.pt is eligible only when its epoch is also the validation winner.
        winner = best_row(saved["history"])
        if saved["epoch"] != winner["epoch"]:
            raise ValueError("Use the checkpoint selected by validation AP50–95 (best.pt).")
        model = build_model()
        model.load_state_dict(saved["model_state_dict"])
    except (OSError, EOFError, UnpicklingError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"Faster R-CNN v3 evaluation pending. {error}")
        print(
            "Register a validation-selected v3 best.pt with a unique filename using "
            "python -m pipeline register faster_rcnn PATH_TO_V3_BEST.pt, then rerun this cell."
        )
        return None

    import torch
    import torchvision

    audit()
    device = torch.device(device)
    model.to(device)
    frames = infer_frames(model, test_rows(), device)
    framework = f"torchvision {torchvision.__version__}, torch {torch.__version__}"
    write_predictions(DETECTOR, frames, device=device, framework=framework)
    return score(DETECTOR)


def train_batches(model, loader, optimizer, device):
    import torch

    model.train()
    losses = []
    for batch_number, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
        optimizer.zero_grad(set_to_none=True)
        loss = sum(model(images, targets).values())
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite training loss at batch {batch_number}")
        loss.backward()
        optimizer.step()
        losses.append(loss.detach().item())
    return losses


def evaluate_validation(model, loader, device):
    import torch
    from torchmetrics.detection import MeanAveragePrecision

    model.eval()
    cap = EVAL["coco_max_detections"]
    metric = MeanAveragePrecision(
        box_format="xyxy", iou_type="bbox", backend="pycocotools",
        max_detection_thresholds=[1, 10, cap],
    )
    frames_seen = 0
    with torch.inference_mode():
        for images, targets in loader:
            predictions = []
            for output in model([image.to(device) for image in images]):
                top = output["scores"].argsort(descending=True)[:cap]
                predictions.append({
                    key: output[key][top].cpu() for key in ("boxes", "scores", "labels")
                })
            metric.update(predictions, [
                {key: target[key] for key in ("boxes", "labels")} for target in targets
            ])
            frames_seen += len(predictions)
    if frames_seen != len(loader.dataset):
        raise RuntimeError("Expected predictions for all validation frames.")
    scores = metric.compute()
    return scores["map_50"].item(), scores["map"].item()


def best_row(history):
    return max(history, key=lambda row: row["val_ap50_95"])


def epochs_without_improvement(history):
    """Ties retain the earlier winner and count towards patience."""
    return history[-1]["epoch"] - best_row(history)["epoch"] if history else 0


def sampling_state(device, train_loader, val_loader):
    import random
    import numpy as np
    import torch

    # Store NumPy's keys as plain integers for torch.load(weights_only=True).
    name, keys, *rest = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), *rest),
        "torch": torch.get_rng_state(),
        "train_loader": train_loader.generator.get_state(),
        "val_loader": val_loader.generator.get_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_sampling(state, device, train_loader, val_loader):
    import random
    import numpy as np
    import torch

    random.setstate(state["python"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["torch"])
    train_loader.generator.set_state(state["train_loader"])
    val_loader.generator.set_state(state["val_loader"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["mps"])


def sync_run_files(run, saved, staged):
    """Materialize history and the current winner from the committed epoch state."""
    import shutil

    history = saved["history"]
    winner = best_row(history)
    if saved["epoch"] == winner["epoch"]:
        shutil.copyfile(run / "last.pt", staged / "best.pt")
        (staged / "best.pt").replace(run / "best.pt")
    elif not (run / "best.pt").is_file():
        raise FileNotFoundError(f"Missing validation winner: {run / 'best.pt'}")

    write_csv(staged / "history.csv", history, history[0].keys())
    (staged / "history.csv").replace(run / "history.csv")


def training_device():
    import torch

    requested = SETTINGS["training_device"]
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if requested in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError(f"No training accelerator for {requested!r}. Use CUDA or Apple MPS.")


def _register_winner(folder, best):
    """Register only a completed run's best checkpoint, including pre-registration runs."""
    saved = read_checkpoint(best)
    history = read_rows(folder / "history.csv")
    winner = max(history, key=lambda row: float(row["val_ap50_95"]))
    if saved["epoch"] != int(winner["epoch"]) or saved["epoch"] != best_row(saved["history"])["epoch"]:
        raise ValueError("The checkpoint does not match the full validation history.")
    target = register(DETECTOR, best, filename=f"{folder.name}.pt")
    print(f"Registered Faster R-CNN checkpoint: {target.name}")
    return Run(folder, weights=target)


def train(*, force=False, allow_download=False):
    """Reuse, resume or train the configured Faster R-CNN baseline."""
    import torch
    import torchvision
    from filelock import FileLock

    identity = training_config(DETECTOR)
    identity.update(torch=str(torch.__version__), torchvision=str(torchvision.__version__))
    PATHS.training.mkdir(parents=True, exist_ok=True)
    # Lock before choosing a run so two kernels cannot start the same baseline.
    with FileLock(str(PATHS.training / ".training.lock"), timeout=0):
        plan = resolve_run(DETECTOR, identity, force=force)
        if plan.weights:
            # resolve_run verifies the completion record or the registry checksum.
            if plan.weights.parent != PATHS.weights:
                return _register_winner(plan.folder, plan.weights)
            print(f"Verified Faster R-CNN checkpoint: {plan.weights.name}")
            return plan

        device = training_device()
        audit()
        if not plan.resume:
            plan.start(identity)
        run = plan.folder
        print("Resuming" if plan.resume else "Starting", run.name, "on", device, flush=True)
        with TemporaryDirectory(dir=run) as staging:
            staged = Path(staging)
            with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
                _train_run(run, staged, SETTINGS["epochs"], plan.resume, allow_download, device)
            best = run / "best.pt"
            winner = read_checkpoint(best)
            if winner["epoch"] != best_row(winner["history"])["epoch"]:
                raise ValueError("The saved checkpoint is not the validation winner.")
            # Keep optimiser state only in last.pt. The winner is portable for inference.
            winner.pop("optimizer_state_dict", None)
            winner.pop("sampling", None)
            torch.save(winner, staged / "best.pt")
            (staged / "best.pt").replace(best)
            PATHS.export_training_tables(run, "history.csv")
            plan.finish(best)
        print(f"Completed {run.name} | Best epoch {winner['epoch']}")
        return _register_winner(run, best)


def _train_run(run, staged, through_epoch, resume, allow_download, device):
    import random
    import numpy as np
    import torch

    patience = SETTINGS["patience"]
    if any(type(n) is not int or n < 1 for n in (through_epoch, patience)):
        raise ValueError("Both epochs and patience must be positive integers.")
    history = []
    if resume:
        saved = read_checkpoint(run / "last.pt")
        history = saved["history"]
        if [row["epoch"] for row in history] != list(range(1, saved["epoch"] + 1)):
            raise ValueError("Checkpoint history does not match the saved epoch.")
        sync_run_files(run, saved, staged)
        # A crash can happen after last.pt is committed but before the run is marked complete.
        if saved["epoch"] >= through_epoch or epochs_without_improvement(history) >= patience:
            print("Stopping condition already met. Recovering the validation winner.")
            return
        if saved["training_device"] != str(device) or "sampling" not in saved:
            raise ValueError("Resume on the original device with a checkpoint containing sampling state.")

    seed = PROJECT["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = read_rows(MANIFEST_PATH)
    train_loader = make_loader((row for row in rows if row["split"] == "train"), shuffle=True)
    val_loader = make_loader((row for row in rows if row["split"] == "val"), shuffle=False)
    model = build_model(pretrained=not resume, allow_download=allow_download)
    if resume:
        model.load_state_dict(saved["model_state_dict"])
    model.to(device)
    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=SETTINGS["lr"], momentum=SETTINGS["momentum"], weight_decay=SETTINGS["weight_decay"],
    )
    if resume:
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        # Model construction consumes random numbers. Restore the streams afterwards.
        restore_sampling(saved["sampling"], device, train_loader, val_loader)
        del saved

    for epoch in range(len(history) + 1, through_epoch + 1):
        print(f"Starting epoch {epoch}/{through_epoch}", flush=True)
        start = perf_counter()
        losses = train_batches(model, train_loader, optimizer, device)
        if len(losses) != len(train_loader):
            raise RuntimeError("Incomplete training epoch.")
        ap50, ap50_95 = evaluate_validation(model, val_loader, device)
        if not (0 <= ap50 <= 1 and 0 <= ap50_95 <= 1):
            raise ValueError("Invalid validation AP.")
        row = dict(epoch=epoch, train_loss=sum(losses) / len(losses), val_ap50=ap50,
                   val_ap50_95=ap50_95, elapsed_minutes=(perf_counter() - start) / 60)
        history.append(row)
        winner = best_row(history)
        stale = epochs_without_improvement(history)
        saved = {
            "data": DATA_IDENTITY, "epoch": epoch, "history": history,
            "training_device": str(device), "best_val_ap50_95": winner["val_ap50_95"],
            "sampling": sampling_state(device, train_loader, val_loader),
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        }
        torch.save(saved, staged / "last.pt")
        (staged / "last.pt").replace(run / "last.pt")
        sync_run_files(run, saved, staged)
        print(f"Epoch {epoch}: loss={row['train_loss']:.4f}, validation AP50={ap50:.2%}, "
              f"AP50–95={ap50_95:.2%} | Best epoch {winner['epoch']} | "
              f"Without improvement {stale}/{patience}", flush=True)
        if stale >= patience:
            print(f"Early stopping at epoch {epoch}. Restoring epoch {winner['epoch']} for inference.")
            break
