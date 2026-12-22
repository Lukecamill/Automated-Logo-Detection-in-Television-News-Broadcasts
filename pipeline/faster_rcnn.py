"""Kurt Abela's Faster R-CNN recipe and adapter for the shared v3 evaluator."""

from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from time import perf_counter

from . import DATA, DATASET_ROOT, EVAL, MANIFEST_PATH, MODELS, PROJECT, ROOT
from .checkpoints import checkpoint
from .data import audit, read_rows
from .evaluation import ground_truth, score, test_rows, write_csv, write_predictions
from .paths import detector_paths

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


def evaluate_saved(device="cpu"):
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


def train(*, resume_run_dir=None, through_epoch=SETTINGS["epochs"], allow_download=False):
    import fcntl

    import torch

    if type(through_epoch) is not int or through_epoch < 1:
        raise ValueError("Choose a positive integer target epoch.")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Training and resume require an MPS-enabled PyTorch environment.")

    audit()
    if resume_run_dir is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run = PATHS.training / run_id
        run.mkdir(parents=True, exist_ok=False)
    else:
        run = (ROOT / resume_run_dir).resolve()
        if run.parent != PATHS.training.resolve() or not (run / "last.pt").is_file():
            raise ValueError("Resume from a run containing last.pt directly under PATHS.training.")

    with (run / ".lock").open("a") as lock, TemporaryDirectory(dir=run) as staging:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train_run(run, Path(staging), through_epoch, resume_run_dir is not None, allow_download)
        summary = PATHS.export_training_tables(run, "history.csv")
    print(f"Run files: {run}\nTraining history: {summary}")
    return run


def _train_run(run, staged, through_epoch, resume, allow_download):
    import torch

    history = []
    if resume:
        saved = read_checkpoint(run / "last.pt")
        history = saved["history"]
        if [row["epoch"] for row in history] != list(range(1, saved["epoch"] + 1)):
            raise ValueError("Checkpoint history does not match the saved epoch.")
        sync_run_files(run, saved, staged)
        if saved["epoch"] >= through_epoch:
            print(f"Epoch {through_epoch} is already complete.")
            return
        print("Resuming with reset RNG state. The original shuffle and sampling state was not saved.")

    device = torch.device(SETTINGS["training_device"])
    torch.manual_seed(PROJECT["seed"])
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
        del saved

    for epoch in range(len(history) + 1, through_epoch + 1):
        print(f"Starting epoch {epoch}/{through_epoch}", flush=True)
        start = perf_counter()
        losses = train_batches(model, train_loader, optimizer, device)
        if len(losses) != len(train_loader):
            raise RuntimeError("Incomplete training epoch.")
        ap50, ap50_95 = evaluate_validation(model, val_loader, device)
        row = dict(epoch=epoch, train_loss=sum(losses) / len(losses), val_ap50=ap50,
                   val_ap50_95=ap50_95, elapsed_minutes=(perf_counter() - start) / 60)
        history.append(row)
        saved = {
            "data": DATA_IDENTITY, "epoch": epoch, "history": history,
            "best_val_ap50_95": best_row(history)["val_ap50_95"],
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        }
        torch.save(saved, staged / "last.pt")
        (staged / "last.pt").replace(run / "last.pt")
        sync_run_files(run, saved, staged)
        print(f"Epoch {epoch}: loss={row['train_loss']:.4f}, validation AP50={ap50:.2%}, "
              f"AP50–95={ap50_95:.2%}", flush=True)
