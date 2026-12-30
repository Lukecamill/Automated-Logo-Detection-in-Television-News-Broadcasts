"""Score one prediction list per held-out frame with the same rules for all models."""

import csv
import json
from importlib.metadata import version
from pathlib import Path

from . import DATA, DATASET_ROOT, EVAL, MANIFEST_PATH, MODELS, ROOT, sha256
from .checkpoints import checkpoint
from .paths import detector_paths
from .data import boxes_from_label, label_path, read_rows


def test_rows():
    return [r for r in read_rows(MANIFEST_PATH) if r["split"] == "test"]


def provenance(detector):
    return {"detector": detector, "manifest_sha256": sha256(MANIFEST_PATH),
            "dataset_fingerprint": DATA["grouped_fingerprint"],
            "weights_sha256": sha256(checkpoint(detector)), "settings": EVAL}


def validate_predictions(frames, expected):
    if not isinstance(frames, dict) or set(frames) != set(expected):
        raise ValueError("Provide all and only the test filenames, including empty lists")
    width, height = DATA["export_size"]
    for name, candidates in frames.items():
        if not isinstance(candidates, list) or len(candidates) > EVAL["max_detections"]:
            raise ValueError(f"Invalid candidate list for {name}")
        for box in candidates:
            if not isinstance(box, list) or len(box) != 5 or any(
                type(x) not in (int, float) for x in box
            ):
                raise ValueError(f"Expected [x1, y1, x2, y2, confidence] for {name}")
            x1, y1, x2, y2, score = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                    and EVAL["candidate_confidence"] <= score <= 1):
                raise ValueError(f"Invalid box or confidence for {name}: {box}")


def write_predictions(detector, frames, *, device, framework):
    """Call after inference on the registered checkpoint. Empty frames require []."""
    validate_predictions(frames, [r["filename"] for r in test_rows()])
    payload = {**provenance(detector), "device": str(device), "framework": framework, "frames": frames}
    folder = detector_paths(detector).evaluation
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "predictions.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    temp.replace(path)
    return path


def infer_yolo(device):
    from PIL import Image
    import torch
    from ultralytics import YOLO

    model = YOLO(str(checkpoint("yolo26")))
    frames = {}
    for row in test_rows():
        name = row["filename"]
        with Image.open(DATASET_ROOT / row["split"] / "images" / name) as image:
            result = model.predict(image.convert("RGB"), device=device, verbose=False,
                                   imgsz=MODELS["yolo26"]["image_size"],
                                   conf=EVAL["candidate_confidence"], iou=EVAL["nms_iou"],
                                   max_det=EVAL["max_detections"])[0]
        if any(c != 0 for c in result.boxes.cls.tolist()):
            raise ValueError("Expected a single class 0 detector")
        frames[name] = [box[:5] for box in result.boxes.data.tolist()]
    framework = f"ultralytics {version('ultralytics')}, torch {torch.__version__}"
    return write_predictions("yolo26", frames, device=model.predictor.device, framework=framework)


def ground_truth(row):
    width, height = DATA["export_size"]
    boxes = boxes_from_label(label_path(row).read_text(encoding="utf-8"))
    return [[(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]
            for x, y, w, h in boxes]


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return overlap / (area_a + area_b - overlap)


def unmatched_targets(predictions, truth):
    """Greedy, descending confidence. Each target can be matched once."""
    unused = list(truth)
    for box in sorted(predictions, key=lambda p: p[4], reverse=True):
        if not unused:
            break
        best = max(range(len(unused)), key=lambda i: iou(box, unused[i]))
        if iou(box, unused[best]) >= EVAL["matching_iou"]:
            unused.pop(best)
    return unused


def match(predictions, truth):
    missed = unmatched_targets(predictions, truth)
    tp = len(truth) - len(missed)
    return tp, len(predictions)-tp, len(missed)


def coco_ap(truth, frames):
    """Keep the two-value interface used during detector training and validation."""
    scores = coco_ap_metrics(truth, frames)
    return scores["AP50"], scores["AP50_95"]


def coco_ap_metrics(truth, frames):
    """Calculate all three AP measures from a single COCO evaluation."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    width, height = DATA["export_size"]
    images, annotations, predictions = [], [], []
    for index, (name, boxes) in enumerate(truth.items(), 1):
        images.append(dict(id=index, file_name=name, width=width, height=height))
        for x1, y1, x2, y2 in boxes:
            annotations.append(dict(id=len(annotations)+1, image_id=index, category_id=1,
                                    bbox=[x1, y1, x2-x1, y2-y1], iscrowd=0, area=(x2-x1)*(y2-y1)))
        for x1, y1, x2, y2, score in frames[name]:
            predictions.append(dict(image_id=index, category_id=1, score=score,
                                    bbox=[x1, y1, x2-x1, y2-y1]))
    if not annotations:
        raise ValueError("AP is undefined on a split without ground truth")
    if not predictions:
        return dict(AP50=0.0, AP75=0.0, AP50_95=0.0)
    gt.dataset = dict(info={}, images=images, annotations=annotations,
                      categories=[dict(id=1, name=DATA["class_name"])])
    gt.createIndex()
    evaluator = COCOeval(gt, gt.loadRes(predictions), "bbox")
    if EVAL["coco_max_detections"] != evaluator.params.maxDets[-1]:
        raise ValueError("Use the standard COCO detection cap for comparable AP")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    ap, ap50, ap75 = map(float, evaluator.stats[:3])
    return dict(AP50=ap50, AP75=ap75, AP50_95=ap)


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(detector):
    folder = detector_paths(detector).evaluation
    source = folder / "predictions.json"
    payload = json.loads(source.read_bytes())
    frames = payload.pop("frames")
    device, framework = payload.pop("device"), payload.pop("framework")
    if payload != provenance(detector):
        raise ValueError("Predictions are stale. Check the dataset, weights and settings.")
    truth = {r["filename"]: ground_truth(r) for r in test_rows()}
    validate_predictions(frames, truth)
    ap = coco_ap_metrics(truth, frames)
    detections, analytics = [], []
    for name, boxes in truth.items():
        selected = [p for p in frames[name] if p[4] >= EVAL["confidence"]]
        tp, fp, fn = match(selected, boxes)
        analytics.append(dict(filename=name, detected_logos=len(selected), true_logos=len(boxes),
                              TP=tp, FP=fp, FN=fn))
        for x1, y1, x2, y2, confidence in selected:
            detections.append(dict(filename=name, class_id=0, confidence=confidence,
                                   x1=x1, y1=y1, x2=x2, y2=y2, width=x2-x1, height=y2-y1,
                                   center_x=(x1+x2)/2, center_y=(y1+y2)/2))

    tp, fp, fn = (sum(r[key] for r in analytics) for key in ("TP", "FP", "FN"))
    metrics = dict(detector=detector, device=device, framework=framework,
                   frames=len(analytics), **ap,
                   TP=tp, FP=fp, FN=fn, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                   F1=2*tp/max(2*tp+fp+fn, 1), evaluator="pycocotools " + version("pycocotools"),
                   manifest_sha256=payload["manifest_sha256"], weights_sha256=payload["weights_sha256"],
                   dataset_fingerprint=payload["dataset_fingerprint"], **EVAL)
    write_csv(folder / "detections.csv", detections,
              "filename class_id confidence x1 y1 x2 y2 width height center_x center_y".split())
    write_csv(folder / "frame_analytics.csv", analytics, analytics[0].keys())
    write_csv(folder / "comparison_metrics.csv", [metrics], metrics.keys())
    print(f"{detector} {len(analytics)} frames, AP50 {ap['AP50']:.4f}, "
          f"AP75 {ap['AP75']:.4f}, AP50-95 {ap['AP50_95']:.4f}, "
          f"F1 {metrics['F1']:.4f}. Results in {folder.relative_to(ROOT)}")
    return metrics
