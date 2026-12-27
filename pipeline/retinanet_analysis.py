"""Frame-level checks and plots for Nathan's notebook. No training or inference."""

from collections import Counter

from . import DATA, EVAL, PROJECT, read_json
from .data import read_rows
from .evaluation import (
    ground_truth, iou, provenance, test_rows, unmatched_targets, validate_predictions, write_csv,
)
from .retinanet import DETECTOR, PATHS, read_image

SIZE_NAMES = ("Small", "Medium", "Large")


def size_group(box):
    image_w, image_h = DATA["export_size"]
    share = (box[2] - box[0]) * (box[3] - box[1]) / (image_w * image_h)
    return "Small" if share < 0.01 else "Medium" if share < 0.05 else "Large"


def analyse_frames(truth, frames):
    """Use exactly the group's global assignment before stratifying unmatched targets."""
    total, missed, causes = Counter(), Counter(), Counter()
    details = []
    for name, targets in truth.items():
        candidates = frames[name]
        boxes = [p for p in candidates if p[4] >= EVAL["confidence"]]
        misses = unmatched_targets(boxes, targets)
        total.update(map(size_group, targets))
        missed.update(map(size_group, misses))
        for target in misses:
            overlaps = [(iou(p, target), p[4]) for p in candidates]
            if any(overlap >= EVAL["matching_iou"] and conf >= EVAL["confidence"]
                   for overlap, conf in overlaps):
                causes["competing_match"] += 1
            elif any(overlap >= EVAL["matching_iou"] for overlap, _ in overlaps):
                causes["below_confidence"] += 1
            elif any(overlap >= 0.1 for overlap, _ in overlaps):
                causes["partial_overlap"] += 1
            else:
                causes["little_overlap"] += 1
        tp = len(targets) - len(misses)
        details.append(dict(filename=name, true_logos=len(targets), detected_logos=len(boxes),
                            TP=tp, FP=len(boxes) - tp, FN=len(misses)))
    groups = []
    for name in SIZE_NAMES:
        hits = total[name] - missed[name]
        groups.append(dict(size=name, annotated=total[name], matched=hits, missed=missed[name],
                           recall=hits / total[name] if total[name] else None))
    return groups, details, causes


def verify_counts(folder, detector, expected_names):
    """Independently reconcile a published CPU export using only its CSV records."""
    import math

    frames = read_rows(folder / "frame_analytics.csv")
    metrics, = read_rows(folder / "comparison_metrics.csv")
    names = {row["filename"] for row in frames}
    if names != set(expected_names) or len(frames) != len(names) or len(frames) != int(metrics["frames"]):
        raise ValueError(f"{detector}: incomplete or duplicate frame coverage")
    if (metrics["detector"] != detector or metrics["device"] != PROJECT["test_device"]
            or metrics["dataset_fingerprint"] != DATA["grouped_fingerprint"]
            or metrics["manifest_sha256"] != DATA["manifest_sha256"]
            or any(float(metrics[key]) != value for key, value in EVAL.items())):
        raise ValueError(f"{detector}: mismatched protocol")
    counts = Counter()
    for box in read_rows(folder / "detections.csv"):
        if (box["filename"] not in names or int(box["class_id"]) != 0
                or not EVAL["confidence"] <= float(box["confidence"]) <= 1):
            raise ValueError(f"{detector}: invalid detection")
        counts[box["filename"]] += 1
    totals = Counter()
    for row in frames:
        tp, fp, fn = (int(row[key]) for key in ("TP", "FP", "FN"))
        if (min(tp, fp, fn) < 0 or tp + fn != int(row["true_logos"])
                or tp + fp != int(row["detected_logos"]) or tp + fp != counts[row["filename"]]):
            raise ValueError(f"{detector}: inconsistent frame {row['filename']}")
        totals.update(TP=tp, FP=fp, FN=fn)
    tp, fp, fn = totals["TP"], totals["FP"], totals["FN"]
    recomputed = dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                      F1=2 * tp / max(2 * tp + fp + fn, 1))
    for key, value in {**totals, **recomputed}.items():
        if not math.isclose(value, float(metrics[key]), abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"{detector}: mismatch for {key}")
    return dict(detector=detector, frames=len(names), targets=tp+fn, boxes=tp+fp,
                **totals, **recomputed)


def test_analysis(*, save=True):
    """Reject stale or partial exports and cross-check TP, FP and FN per frame."""
    folder = PATHS.evaluation
    payload = read_json(folder / "predictions.json")
    rows = test_rows()
    if (payload["device"] != PROJECT["test_device"]
            or any(payload[key] != value for key, value in provenance(DETECTOR).items())):
        raise ValueError("Rerun CPU inference on the registered winner")
    frames = payload["frames"]
    truth = {r["filename"]: ground_truth(r) for r in rows}
    validate_predictions(frames, truth)
    verify_counts(folder, DETECTOR, truth)
    groups, details, causes = analyse_frames(truth, frames)
    stored = {r["filename"]: r for r in read_rows(folder / "frame_analytics.csv")}
    metrics, = read_rows(folder / "comparison_metrics.csv")
    if metrics["weights_sha256"] != payload["weights_sha256"]:
        raise ValueError("Metrics refer to a different checkpoint")
    for row in details:
        if any(str(value) != stored[row["filename"]][key] for key, value in row.items()):
            raise ValueError("Frame counts disagree with the shared evaluator")
    for key in ("TP", "FP", "FN"):
        if sum(r[key] for r in details) != int(metrics[key]):
            raise ValueError("Totals disagree with the shared evaluator")
    if save:
        write_csv(folder / "recall_by_size.csv", groups, groups[0].keys())
    return rows, truth, frames, groups, details, causes


def examples(rows, truth, frames, details, *, save=True):
    """Illustrate an isolated match, a missed frame and a background false alarm if present."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    index = {r["filename"]: r for r in rows}
    choices = [
        ("Match", lambda r: r["TP"] == r["true_logos"] == r["detected_logos"] == 1),
        ("Miss", lambda r: r["FN"] == r["true_logos"] == 1 and not r["detected_logos"]),
        ("Background error", lambda r: not r["true_logos"] and r["FP"]),
    ]
    selected = []
    for title, condition in choices:
        example = next((r for r in details if condition(r)), None)
        if example:
            selected.append((title, example))
    if not selected:
        print("No frames meet these example criteria.")
        return []
    fig, axes = plt.subplots(1, len(selected), figsize=(4.5*len(selected), 4.7), squeeze=False)
    records = []
    for ax, (title, row) in zip(axes[0], selected):
        name = row["filename"]
        ax.imshow(read_image(index[name]).permute(1, 2, 0).numpy())
        ax.set_title(f"{title} · {index[name]['original_filename']}", fontsize=10)
        ax.axis("off")
        detections = [p for p in frames[name] if p[4] >= EVAL["confidence"]]
        for kind, boxes, colour in (("Target", truth[name], "#26e9bd"), ("Prediction", detections, "#ffae25")):
            for box in boxes:
                x, y, x2, y2 = box[:4]
                ax.add_patch(Rectangle((x, y), x2-x, y2-y, edgecolor=colour, lw=2,
                                       ls="--" if kind == "Prediction" else "-", fill=False))
                records.append(dict(example=title, frame=index[name]["original_filename"], kind=kind,
                                    targets=row["true_logos"], detections=row["detected_logos"],
                                    x=x, y=y, width=x2-x, height=y2-y,
                                    confidence=box[4] if len(box) == 5 else None,
                                    iou=iou(truth[name][0], box) if kind == "Prediction" and truth[name] else None))
        if title == "Miss" and frames[name]:
            target = truth[name][0]
            box = max(frames[name], key=lambda b: iou(b, target))
            if iou(box, target) > 0:
                x, y, x2, y2, conf = box
                records.append(dict(example=title, frame=index[name]["original_filename"],
                                    kind="Best overlapping candidate", targets=1, detections=0,
                                    x=x, y=y, width=x2-x, height=y2-y, confidence=conf, iou=iou(box, target)))
    fig.suptitle("Solid green = annotation     ·     Dashed orange = prediction", fontsize=11)
    fig.tight_layout()
    if save:
        fig.savefig(PATHS.evaluation / "test_examples.png", dpi=150, bbox_inches="tight")
        write_csv(PATHS.evaluation / "example_boxes.csv", records, records[0].keys())
    plt.show()
    return records


def training_coverage(rows, config):
    """Best overlap with an unregressed RetinaNet anchor on the 512 px feature grids."""
    import torch

    from .retinanet import SETTINGS, anchor_generator

    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("Anchor diagnostics use training frames only")
    targets = [box for row in rows for box in ground_truth(row)]
    boxes = torch.tensor(targets)
    centres = (boxes[:, 2:] + boxes[:, :2]) / 2
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    best = torch.zeros(len(targets))
    for stride, templates in zip((8, 16, 32, 64, 128), anchor_generator(config).cell_anchors, strict=True):
        # For a fixed template the closest grid centre maximises intersection on both axes.
        limit = SETTINGS["image_size"] // stride - 1
        nearest = (centres / stride).round().clamp(0, limit) * stride
        anchors = nearest.repeat(1, 2)[:, None, :] + templates
        lo = torch.maximum(anchors[:, :, :2], boxes[:, None, :2])
        hi = torch.minimum(anchors[:, :, 2:], boxes[:, None, 2:])
        intersection = (hi - lo).clamp(min=0).prod(2)
        template_area = (templates[:, 2:] - templates[:, :2]).prod(1)
        overlaps = intersection / (areas[:, None] + template_area - intersection)
        best = torch.maximum(best, overlaps.max(1).values)
    return [{"size": size_group(box), "best_iou": val} for box, val in zip(targets, best.tolist(), strict=True)]
