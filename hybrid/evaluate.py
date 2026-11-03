"""COCO API evaluation in original-image coordinates, with class-aware NMS."""

import contextlib
import io

import numpy as np
import torch
from torchvision.ops import batched_nms


def preprocess(images, device):
    images = images.to(device, non_blocking=True)
    mean = images.new_tensor((.485, .456, .406))[None, :, None, None]
    std = images.new_tensor((.229, .224, .225))[None, :, None, None]
    return (images - mean) / std


def postprocess(model, outputs, image_size, hyp):
    # Decoding and NMS use FP32, including when the network ran under AMP.
    outputs = {key: ([t.float() for t in value] if key != "strides" else value)
               for key, value in outputs.items()}
    boxes, scores = model.decode(outputs, image_size)
    results = []
    for image_boxes, image_scores in zip(boxes, scores):
        values, indices = image_scores.flatten().topk(min(hyp["pre_nms_topk"], image_scores.numel()))
        valid = values >= hyp["score_threshold"]
        values, indices = values[valid], indices[valid]
        labels = indices % image_scores.shape[-1]
        selected = image_boxes[indices // image_scores.shape[-1]]
        valid = (selected[:, 2:] > selected[:, :2]).all(-1) & torch.isfinite(selected).all(-1)
        selected, values, labels = selected[valid], values[valid], labels[valid]
        keep = batched_nms(selected, values, labels, hyp["nms_iou"])[:hyp["max_detections"]]
        results.append({"boxes": selected[keep], "scores": values[keep], "labels": labels[keep]})
    return results


def invert_letterbox(boxes, target):
    boxes = boxes.clone()
    rx, ry = target["ratio"]
    left, top = target["pad"]
    h, w = target["original_shape"]
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / rx).clamp(0, w)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / ry).clamp(0, h)
    return boxes


def coco_metrics(images, annotations, predictions, names, max_detections, pr_score):
    """Official 101-point COCO AP, IoU=.50:.05:.95, area=all.

    Precision/recall use the COCO score-ordered greedy matches at IoU=.50,
    micro-averaged over classes, retaining detections with score >= pr_score.
    Classes without GT are excluded from AP averages and have per-class AP=None.
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise ImportError("COCO validation requires: pip install pycocotools") from error
    dataset = {"info": {}, "images": images, "annotations": annotations,
               "categories": [{"id": i, "name": name} for i, name in enumerate(names)]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dataset
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {**dataset, "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.maxDets = [1, 10, max_detections]
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    def mean_valid(value):
        valid = value[value >= 0]
        return float(valid.mean()) if len(valid) else 0.0
    per_class = {}
    for index, name in enumerate(names):
        values = precision[:, :, index]
        per_class[name] = mean_valid(values) if (values >= 0).any() else None
    tp, fp, n_gt = 0, 0, 0
    for record in evaluator.evalImgs:
        if record is None or record["aRng"] != evaluator.params.areaRng[0]:
            continue
        keep = np.asarray(record["dtScores"]) >= pr_score
        ignored = record["dtIgnore"][0]
        matched = record["dtMatches"][0] > 0
        tp += int((keep & ~ignored & matched).sum())
        fp += int((keep & ~ignored & ~matched).sum())
        n_gt += int((~record["gtIgnore"].astype(bool)).sum())
    return {"map50": mean_valid(precision[0]), "map": mean_valid(precision),
            "precision": tp / max(tp+fp, 1), "recall": tp / max(n_gt, 1),
            "per_class_ap": per_class, "max_detections": max_detections,
            "pr_score": pr_score, "pr_iou": .5}


@torch.no_grad()
def validate(model, loader, criterion, device, hyp, names, amp=False):
    model.eval()
    images_info, annotations, predictions = [], [], []
    loss_sums = {}
    image_count = 0
    for images, targets in loader:
        with torch.autocast(device.type, enabled=amp):
            outputs = model(preprocess(images, device))
        _, losses = criterion(outputs, targets)
        for key, value in losses.items():
            loss_sums[key] = loss_sums.get(key, 0.) + value * len(images)
        image_count += len(images)
        detections = postprocess(model, outputs, images.shape[-2:], hyp)
        for target, detection in zip(targets, detections):
            image_id = target["image_id"]
            h, w = target["original_shape"]
            images_info.append({"id": image_id, "height": h, "width": w})
            for box, label in zip(target["original_boxes"].tolist(), target["original_labels"].tolist()):
                x1, y1, x2, y2 = box
                annotations.append({"id": len(annotations)+1, "image_id": image_id,
                                    "category_id": label, "bbox": [x1, y1, x2-x1, y2-y1],
                                    "area": (x2-x1)*(y2-y1), "iscrowd": 0})
            boxes = invert_letterbox(detection["boxes"], target).cpu().tolist()
            for box, score, label in zip(boxes, detection["scores"].cpu().tolist(), detection["labels"].cpu().tolist()):
                x1, y1, x2, y2 = box
                if x2 > x1 and y2 > y1:
                    predictions.append({"image_id": image_id, "category_id": label,
                                        "bbox": [x1, y1, x2-x1, y2-y1], "score": score})
    metrics = coco_metrics(images_info, annotations, predictions, names,
                           hyp["max_detections"], hyp["precision_recall_score"])
    metrics.update({f"val_{key}": value / max(image_count, 1) for key, value in loss_sums.items()})
    return metrics
