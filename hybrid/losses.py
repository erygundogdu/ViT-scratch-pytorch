"""Chunked FCOS center/range assignment and focal + GIoU + centerness losses."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss


def reference_points(outputs):
    points, strides, levels = [], [], []
    for level, (raw, stride) in enumerate(zip(outputs["box_raw"], outputs["strides"])):
        h, w = raw.shape[-2:]
        rows, cols = torch.meshgrid(torch.arange(h, device=raw.device, dtype=torch.float32),
                                   torch.arange(w, device=raw.device, dtype=torch.float32), indexing="ij")
        points.append(torch.stack(((cols.flatten()+.5)*stride, (rows.flatten()+.5)*stride), dim=-1))
        strides.append(torch.full((h*w,), float(stride), device=raw.device))
        levels.append(torch.full((h*w,), level, device=raw.device, dtype=torch.long))
    return torch.cat(points), torch.cat(strides), torch.cat(levels)


def distances_to_boxes(points, distances):
    return torch.cat((points - distances[..., :2], points + distances[..., 2:]), dim=-1)


@torch.no_grad()
def assign_targets(points, strides, levels, boxes, labels, ranges, radius=1.5, chunk_size=2048):
    """Return labels (-1=background), LTRB, selected GT indices, unmatched count.

    Ranges are half open and apply to max LTRB in input pixels. No forced matches.
    Memory is bounded by splitting points; adapt chunk size to dense GT counts.
    """
    count = len(points)
    assigned = torch.full((count,), -1, dtype=torch.long, device=points.device)
    distances = torch.zeros(count, 4, device=points.device)
    selected_gt = torch.full_like(assigned, -1)
    if not len(boxes):
        return assigned, distances, selected_gt, 0
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(-1)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    chunk_size = max(1, min(chunk_size, 1_000_000 // len(boxes)))
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        p = points[start:end, None, :]
        ltrb = torch.cat((p - boxes[None, :, :2], boxes[None, :, 2:] - p), dim=-1)
        maximum = ltrb.amax(-1)
        point_ranges = ranges[levels[start:end]]
        eligible = (ltrb.amin(-1) > 0) & (maximum >= point_ranges[:, :1]) & (maximum < point_ranges[:, 1:])
        center_radius = strides[start:end, None, None] * radius
        lower = torch.maximum(centers[None] - center_radius, boxes[None, :, :2])
        upper = torch.minimum(centers[None] + center_radius, boxes[None, :, 2:])
        eligible &= ((p > lower) & (p < upper)).all(-1)
        candidate_areas = areas[None, :].expand(end-start, -1).masked_fill(~eligible, torch.inf)
        smallest, indices = candidate_areas.min(dim=1)
        positive = torch.isfinite(smallest)
        rows = torch.arange(end-start, device=points.device)
        assigned[start:end] = torch.where(positive, labels[indices], -1)
        selected_gt[start:end] = torch.where(positive, indices, -1)
        distances[start:end] = ltrb[rows, indices] * positive[:, None]
    matched = selected_gt[selected_gt >= 0].unique().numel()
    return assigned, distances, selected_gt, len(boxes) - matched


def centerness_target(ltrb):
    horizontal = ltrb[:, [0, 2]]
    vertical = ltrb[:, [1, 3]]
    return ((horizontal.amin(-1) / horizontal.amax(-1).clamp_min(1e-8)) *
            (vertical.amin(-1) / vertical.amax(-1).clamp_min(1e-8))).clamp_min(0).sqrt()


class FCOSLoss(nn.Module):
    def __init__(self, hyp):
        super().__init__()
        self.hyp = hyp
        ranges = [[float(low), float(high) if high is not None else float("inf")]
                  for low, high in hyp["regression_ranges"]]
        if len(ranges) != 4 or any(low < 0 or high <= low for low, high in ranges):
            raise ValueError("Require four valid half-open regression ranges.")
        self.register_buffer("ranges", torch.tensor(ranges), persistent=False)

    def forward(self, outputs, targets):
        # Explicitly disable autocast for assignment, focal, GIoU and BCE.
        device_type = outputs["box_raw"][0].device.type
        with torch.autocast(device_type=device_type, enabled=False):
            return self._forward_float(outputs, targets)

    def _forward_float(self, outputs, targets):
        flatten = lambda key: torch.cat([tensor.float().flatten(2).transpose(1, 2)
                                        for tensor in outputs[key]], dim=1)
        cls, raw, ctr = flatten("cls_logits"), flatten("box_raw"), flatten("centerness_logits").squeeze(-1)
        points, strides, levels = reference_points(outputs)
        all_labels, all_distances, unmatched = [], [], 0
        for target in targets:
            labels, distances, _, missed = assign_targets(
                points, strides, levels, target["boxes"].to(points.device).float(),
                target["labels"].to(points.device), self.ranges,
                self.hyp["center_sampling_radius"], self.hyp["assignment_chunk_size"])
            all_labels.append(labels)
            all_distances.append(distances)
            unmatched += missed
        labels = torch.stack(all_labels)
        distances = torch.stack(all_distances)
        positive = labels >= 0
        positive_count = positive.sum()
        normalizer = positive_count.clamp_min(1).float()
        one_hot = torch.zeros_like(cls)
        batch_index, point_index = positive.nonzero(as_tuple=True)
        one_hot[batch_index, point_index, labels[positive]] = 1
        classification = sigmoid_focal_loss(cls, one_hot, alpha=self.hyp["focal_alpha"],
                                             gamma=self.hyp["focal_gamma"], reduction="sum") / normalizer
        positive_distances = distances[positive]
        center_targets = centerness_target(positive_distances)
        selected_points = points[point_index]
        predicted_distances = F.softplus(raw[positive]) * strides[point_index, None]
        predicted_boxes = distances_to_boxes(selected_points, predicted_distances)
        target_boxes = distances_to_boxes(selected_points, positive_distances)
        box = (generalized_box_iou_loss(predicted_boxes, target_boxes, reduction="none") * center_targets).sum()
        box = box / center_targets.sum().clamp_min(1e-8)
        centerness = F.binary_cross_entropy_with_logits(ctr[positive], center_targets, reduction="sum") / normalizer
        total = (classification * self.hyp["cls_weight"] + box * self.hyp["box_weight"] +
                 centerness * self.hyp["centerness_weight"])
        metrics = {"cls_loss": classification.detach().item(), "box_loss": box.detach().item(),
                   "centerness_loss": centerness.detach().item(), "total_loss": total.detach().item(),
                   "positives": positive_count.item(), "unmatched_gt": unmatched}
        return total, metrics
