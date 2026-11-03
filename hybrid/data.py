"""YOLO axis-aligned datasets; geometric operations adapted from YOLOv7.

No dependency on the separate YOLOv7 checkout and no writes to the dataset.
See README.md for path resolution and augmentation parameter definitions.
"""

import random
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_data_yaml(path):
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = config.get("names")
    if isinstance(names, dict):
        names = {int(key): value for key, value in names.items()}
        if set(names) != set(range(len(names))):
            raise ValueError("YAML names dictionary must have consecutive IDs from zero.")
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list) or not names or int(config.get("nc", len(names))) != len(names):
        raise ValueError("YAML must provide names matching nc.")
    config["nc"], config["names"] = len(names), [str(name) for name in names]
    root = Path(config["path"]).expanduser() if config.get("path") else None
    if root is not None and not root.is_absolute():
        root = path.parent / root

    def resolve(value):
        p = Path(value).expanduser()
        if p.is_absolute():
            candidates = [p]
        elif root is not None:
            candidates = [root / p]
        else:
            # YAML-local first, then nearest existing ancestor-relative path.
            # This supports legacy ./data/DATASET/... YOLOv7 YAML files.
            candidates = [base / p for base in (path.parent, *path.parent.parents)]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate.resolve())
        raise FileNotFoundError(f"Cannot resolve dataset entry {value!r} from {path}; tried {candidates}")

    for split in ("train", "val"):
        entries = config[split] if isinstance(config[split], list) else [config[split]]
        config[split] = [resolve(entry) for entry in entries]
        print(f"{split}: {config[split]}")
    config["yaml_file"] = str(path)
    return config


def collect_images(entries):
    files = []
    for entry in entries:
        entry = Path(entry)
        if entry.is_dir():
            files.extend(sorted(p.resolve() for p in entry.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES))
        elif entry.suffix.lower() == ".txt":
            for line in entry.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                p = Path(line.strip())
                files.append((p if p.is_absolute() else entry.parent / p).resolve())
        elif entry.suffix.lower() in IMAGE_SUFFIXES:
            files.append(entry.resolve())
        else:
            raise ValueError(f"Unsupported dataset entry: {entry}")
    files = list(dict.fromkeys(files))
    if not files:
        raise ValueError(f"No images found in {entries}")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")
    return files


def label_path(image):
    parts = list(image.parts)
    indices = [i for i, part in enumerate(parts) if part == "images"]
    if not indices:
        raise ValueError(f"Image path must contain an 'images' directory to locate labels: {image}")
    parts[indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_labels(path, num_classes, stats=None):
    """Read YOLO rows, clipping visible boxes and dropping degenerate boxes.

    Missing/empty files mean background. Boundary-overflow coordinates are
    repaired in memory, not rejected; invalid class IDs/nonfinite rows still fail.
    """
    path = Path(path)
    if not path.exists():
        return np.empty((0, 5), dtype=np.float32)
    rows = []
    counts = {"clipped": 0, "dropped": 0}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = np.asarray([float(v) for v in line.split()], dtype=np.float32)
            if row.shape != (5,) or not np.isfinite(row).all():
                raise ValueError("expected five finite numbers (axis-aligned YOLO labels only)")
            cls, x, y, w, h = row
            if cls != int(cls) or not 0 <= cls < num_classes:
                raise ValueError(f"class ID must be an integer in [0,{num_classes - 1}]")
            if w <= 0 or h <= 0:
                counts["dropped"] += 1
                continue
            # Clip corners, not center/width independently: retain the visible box.
            corners = np.array([x-w/2, y-h/2, x+w/2, y+h/2], dtype=np.float64)
            clipped = corners.clip(0, 1)
            x1, y1, x2, y2 = clipped
            if x2 <= x1 or y2 <= y1:
                counts["dropped"] += 1
                continue
            if not np.array_equal(corners, clipped):
                counts["clipped"] += 1
                row[1:] = [(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1]
        except ValueError as error:
            raise ValueError(f"Malformed label {path}:{number}: {error}") from error
        rows.append(row)
    if stats is not None:
        for key, value in counts.items():
            stats[key] = stats.get(key, 0) + value
    elif any(counts.values()):
        warnings.warn(f"{path}: clipped {counts['clipped']} boxes to image bounds; "
                      f"dropped {counts['dropped']} degenerate/outside boxes (in memory only).", stacklevel=2)
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def absolute_labels(labels, width, height):
    out = labels.copy()
    out[:, 1] = (labels[:, 1] - labels[:, 3] / 2) * width
    out[:, 2] = (labels[:, 2] - labels[:, 4] / 2) * height
    out[:, 3] = (labels[:, 1] + labels[:, 3] / 2) * width
    out[:, 4] = (labels[:, 2] + labels[:, 4] / 2) * height
    # Partially visible boxes are valid; clip their corners, never edit labels on disk.
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, width)
    out[:, [2, 4]] = out[:, [2, 4]].clip(0, height)
    return out


def filter_boxes(labels, width, height, minimum=1.0, retained=0.05, reference_area=None):
    labels = labels.copy()
    original_wh = (labels[:, 3:5] - labels[:, 1:3]).clip(0)
    area = original_wh.prod(1) if reference_area is None else reference_area
    labels[:, [1, 3]] = labels[:, [1, 3]].clip(0, width)
    labels[:, [2, 4]] = labels[:, [2, 4]].clip(0, height)
    wh = labels[:, 3:5] - labels[:, 1:3]
    keep = (wh >= minimum).all(1) & (wh.prod(1) / (area + 1e-9) >= retained)
    keep &= np.isfinite(labels).all(1)
    return labels[keep]


def letterbox(image, labels, size):
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    left, top = (size - nw) // 2, (size - nh) // 2
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(image, top, size-nh-top, left, size-nw-left,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    labels = labels.copy()
    labels[:, [1, 3]] = labels[:, [1, 3]] * (nw / w) + left
    labels[:, [2, 4]] = labels[:, [2, 4]] * (nh / h) + top
    return image, labels, {"ratio": (nw / w, nh / h), "pad": (left, top)}


def random_geometry(image, labels, hyp, size):
    """One T @ S @ R @ P @ C transform, also cropping a 2x mosaic canvas."""
    center = np.eye(3)
    center[:2, 2] = [-image.shape[1] / 2, -image.shape[0] / 2]
    perspective = np.eye(3)
    perspective[2, :2] = [random.uniform(-hyp["perspective"], hyp["perspective"]) for _ in range(2)]
    zoom = random.uniform(1 - hyp["scale"], 1 + hyp["scale"])
    rotation = np.eye(3)
    rotation[:2] = cv2.getRotationMatrix2D((0, 0), random.uniform(-hyp["degrees"], hyp["degrees"]), zoom)
    shear = np.eye(3)
    shear[0, 1], shear[1, 0] = [math_tan_degrees(random.uniform(-hyp["shear"], hyp["shear"])) for _ in range(2)]
    translation = np.eye(3)
    translation[:2, 2] = [random.uniform(.5-hyp["translate"], .5+hyp["translate"]) * size for _ in range(2)]
    matrix = translation @ shear @ rotation @ perspective @ center
    if hyp["perspective"]:
        image = cv2.warpPerspective(image, matrix, (size, size), borderValue=(114, 114, 114))
    else:
        image = cv2.warpAffine(image, matrix[:2], (size, size), borderValue=(114, 114, 114))
    if len(labels):
        corners = labels[:, [1, 2, 3, 4, 1, 4, 3, 2]].reshape(-1, 2)
        points = np.column_stack((corners, np.ones(len(corners)))) @ matrix.T
        denom = points[:, 2:3]
        # Points crossing the projective horizon are discarded as nonfinite.
        points = np.divide(points[:, :2], denom, out=np.full_like(points[:, :2], np.nan), where=abs(denom) > 1e-6)
        points = points.reshape(-1, 4, 2)
        area = np.prod(labels[:, 3:5] - labels[:, 1:3], axis=1) * zoom**2
        labels = labels.copy()
        labels[:, 1:3], labels[:, 3:5] = points.min(1), points.max(1)
        labels = filter_boxes(labels, size, size, hyp["min_box_size"], hyp["min_retained_area"], area)
    return image, labels


def math_tan_degrees(value):
    return np.tan(value * np.pi / 180)


def augment_hsv(image, hyp):
    gains = np.random.uniform(-1, 1, 3) * [hyp["hsv_h"], hyp["hsv_s"], hyp["hsv_v"]] + 1
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    values = np.arange(256, dtype=np.float32)
    lut_h = ((values * gains[0]) % 180).astype(np.uint8)
    lut_s = np.clip(values * gains[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(values * gains[2], 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((cv2.LUT(h, lut_h), cv2.LUT(s, lut_s), cv2.LUT(v, lut_v))), cv2.COLOR_HSV2BGR)


class YoloDataset(Dataset):
    def __init__(self, entries, num_classes, size, hyp, augment=False, cache=False, limit=None):
        self.files = collect_images(entries)
        if limit:
            self.files = self.files[:limit]
        missing_labels = sum(not label_path(path).exists() for path in self.files)
        self.label_stats = {}
        self.labels = [read_labels(label_path(path), num_classes, stats=self.label_stats) for path in self.files]
        if missing_labels:
            print(f"Treating {missing_labels} images with missing label files as background.")
        if any(self.label_stats.values()):
            print(f"Label cleanup (in memory only): clipped {self.label_stats.get('clipped', 0)} "
                  f"boxes to image bounds; dropped {self.label_stats.get('dropped', 0)} degenerate/outside boxes.")
        self.size, self.hyp, self.augment = size, hyp, augment
        self.mosaic_enabled = True
        self.cache = {}
        if cache:
            print("RAM image cache enabled; Windows workers may duplicate RAM use.")
            self.cache = {i: self._read_image(i) for i in range(len(self.files))}
        print(f"Loaded {len(self.files)} images; {sum(map(len, self.labels))} boxes; "
              f"{sum(len(labels) == 0 for labels in self.labels)} background images.")

    def _read_image(self, index):
        image = cv2.imread(str(self.files[index]))
        if image is None:
            raise ValueError(f"Unreadable image: {self.files[index]}")
        return image

    def load_image(self, index):
        image = self.cache[index].copy() if index in self.cache else self._read_image(index)
        h, w = image.shape[:2]
        return image, absolute_labels(self.labels[index], w, h)

    def __len__(self):
        return len(self.files)

    def mosaic(self, index):
        size = self.size
        canvas = np.full((2 * size, 2 * size, 3), 114, dtype=np.uint8)
        xc, yc = [int(random.uniform(.5, 1.5) * size) for _ in range(2)]
        all_labels = []
        for quadrant, idx in enumerate([index] + random.choices(range(len(self)), k=3)):
            image, labels = self.load_image(idx)
            h0, w0 = image.shape[:2]
            ratio = size / max(h0, w0)
            w, h = round(w0 * ratio), round(h0 * ratio)
            image = cv2.resize(image, (w, h))
            labels[:, [1, 3]] *= w / w0
            labels[:, [2, 4]] *= h / h0
            x0 = xc - w if quadrant in (0, 2) else xc
            y0 = yc - h if quadrant in (0, 1) else yc
            x1, y1, x2, y2 = max(0, x0), max(0, y0), min(2*size, x0+w), min(2*size, y0+h)
            canvas[y1:y2, x1:x2] = image[y1-y0:y2-y0, x1-x0:x2-x0]
            labels[:, [1, 3]] += x0
            labels[:, [2, 4]] += y0
            all_labels.append(labels)
        labels = filter_boxes(np.concatenate(all_labels), 2*size, 2*size,
                              self.hyp["min_box_size"], self.hyp["min_retained_area"])
        return canvas, labels

    def geometry(self, index):
        if self.mosaic_enabled and random.random() < self.hyp["mosaic"]:
            image, labels = self.mosaic(index)
        else:
            image, labels = self.load_image(index)
            image, labels, _ = letterbox(image, labels, self.size)
        return random_geometry(image, labels, self.hyp, self.size)

    def __getitem__(self, index):
        original, labels = self.load_image(index)
        original_shape, original_labels = original.shape[:2], labels.copy()
        meta = {"ratio": (1., 1.), "pad": (0, 0)}
        if self.augment:
            image, labels = self.geometry(index)
            if self.mosaic_enabled and random.random() < self.hyp["mixup"]:
                second, second_labels = self.geometry(random.randrange(len(self)))
                ratio = np.random.beta(32, 32)
                image = (image * ratio + second * (1-ratio)).astype(np.uint8)
                labels = np.concatenate((labels, second_labels))
            image = augment_hsv(image, self.hyp)
            if random.random() < self.hyp["fliplr"]:
                image = np.fliplr(image)
                labels[:, [1, 3]] = self.size - labels[:, [3, 1]]
            if random.random() < self.hyp["flipud"]:
                image = np.flipud(image)
                labels[:, [2, 4]] = self.size - labels[:, [4, 2]]
        else:
            image, labels, meta = letterbox(original, labels, self.size)
        target = {"boxes": torch.from_numpy(labels[:, 1:].copy()),
                  "labels": torch.from_numpy(labels[:, 0].astype(np.int64)),
                  "original_boxes": torch.from_numpy(original_labels[:, 1:].copy()),
                  "original_labels": torch.from_numpy(original_labels[:, 0].astype(np.int64)),
                  "original_shape": original_shape, "image_id": index,
                  "path": str(self.files[index]), **meta}
        tensor = torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)))
        return tensor.float() / 255, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    cv2.setNumThreads(0)


def save_batch_preview(images, targets, names, path):
    tiles = []
    for image, target in list(zip(images, targets))[:4]:
        image = (image.permute(1, 2, 0).numpy()[:, :, ::-1] * 255).astype(np.uint8).copy()
        for box, label in zip(target["boxes"], target["labels"]):
            x1, y1, x2, y2 = box.round().int().tolist()
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(image, names[int(label)], (x1, max(12, y1)), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 0), 1)
        tiles.append(image)
    if not cv2.imwrite(str(path), np.concatenate(tiles, axis=1)):
        raise OSError(f"Could not save augmented batch preview: {path}")
