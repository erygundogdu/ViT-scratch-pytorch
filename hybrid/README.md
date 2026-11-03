# Hybrid detector training

All detector code lives here. `from hybrid import Hybrid` still works from the
repository root. The existing ViT classification scripts are separate.

Install into the Python environment containing your CUDA PyTorch build:

```powershell
python -m pip install -r hybrid/requirements.txt
```

Train from the repository root (starting values, not an optimized DIOR recipe):

```powershell
python hybrid/train_hybrid.py --data "C:\Users\statb\Desktop\yolov7\data\YOLODIOR-R\data.yaml" --hyp hybrid/hyp.hybrid.yaml --img 800 --batch-size 4 --epochs 200 --device 0 --pretrained-backbone --freeze-stages 2 3 --workers 4 --project hybrid/runs/train --name hybrid_dior
```

Defaults already select that YAML, 800px, batch 4, 200 epochs, and C2/C3 freezing.
Pretrained ImageNet weights are opt-in and may download once through torchvision.
Use `--backbone-checkpoint PATH` for a local backbone state dict. Set
`--device cpu --no-amp --workers 0` for CPU diagnostics. See `--help` for every
architecture/augmentation/evaluation option. No DDP is implemented.

## Dataset paths and annotations

`data.dior.example.yaml` shows an explicit dataset root. Names and their order
come only from the data YAML; the supplied file resolves to airplane/ship/vehicle.

- Absolute paths are used directly.
- An explicit YAML `path` is relative to the YAML's parent, if not absolute.
  Relative train/val entries are relative to this root.
- Without `path`, try the YAML parent first, then each ancestor, stopping at
  the nearest existing candidate. This supports the supplied legacy YOLOv7
  `./data/YOLODIOR-R/...` entries without depending on the shell working directory.
- Each split may be a directory (recursive), image-list TXT, image, or list of
  these. Relative lines in a TXT are relative to that TXT's parent.
- Replace the last `images` path component with `labels` and use `.txt` for the
  paired annotation. Missing, empty and whitespace-only TXT files mean background.
  Missing-label counts are reported; missing image files remain errors.
- Accept only five columns: class, normalized center x/y, width/height. Class
  IDs must be integral and within `nc`; coordinates must be finite.
  Rotated/polygon annotations are rejected.
- Boundary-overflow boxes (including width/height >1) are clipped by their
  corners to [0,1] and converted back to YOLO center/size in memory. Nonpositive
  sizes and boxes wholly outside the image are dropped. Cleanup counts are
  reported. Source labels and images are never modified.
- Other malformed labels fail with their full filename and line number. Run the
  read-only audit for a complete error list:

```powershell
python -m hybrid.audit_data --data "C:\Users\statb\Desktop\yolov7\data\YOLODIOR-R\data.yaml"
```

`--cache ram` caches original decoded images, not augmented images; it does not
write into the dataset. Windows worker processes can duplicate this RAM cache.
`--limit-train` and `--limit-val` explicitly restrict diagnostic runs; they do
not silently skip invalid examples.

## Geometry and augmentation

The local YOLOv7 loader couples anchor-specific batch conventions, disk caches,
extra dependencies and locally modified augmentation settings. This package
adapts its letterbox/mosaic/homography/HSV operations into a standalone loader
instead of importing that checkout. There is exactly one random geometric
transform per image (or per mosaic), followed by color and flip operations.

Training uses four-image mosaic with its center uniform in [0.5S,1.5S], on a
2S canvas, then one homography crops to S. Non-mosaic images are letterboxed
before the same homography. Optional mixup blends two independently transformed
images with Beta(32,32), concatenating their targets; default probability is 0.

Homography order: center -> perspective -> rotation/zoom -> shear -> translation.
Rotation is uniform in +/-`degrees`. Zoom is uniform in `[1-scale,1+scale]`
(default [.5,1.5], deliberately not the local checkout's [1-scale,1.1+scale]).
Shear angles are uniform in +/-`shear` degrees. Each perspective coefficient is
uniform in +/-`perspective`. Output center translation is uniform in
`[.5-translate,.5+translate] * S` per axis. HSV uses multiplicative random gains
`1 + uniform(-1,1)*gain`, hue wrapped at 180 in OpenCV HSV. Flips are independent
Bernoulli events. Boxes transform by their four corners, become enclosing AABBs,
and are clipped. Retain sides >=1 pixel and area >=5% of the original area times
zoom squared; these conservative small-object thresholds are configurable.

For the last `close_mosaic` epochs (default 20), both mosaic and mixup are disabled;
other augmentations remain active. Workers are not persistent and are recreated
after setting the epoch's flag, so Windows workers see the change. A run shorter
than `close_mosaic` starts with mosaic/mixup disabled; use `--close-mosaic 0` to
disable this closing schedule.

`--multi-scale` optionally chooses a stride-32 square between .5x and 1.5x the
base size and scales boxes once more with the batch. Disabled by default.
Validation has deterministic letterboxing only; rounded per-axis resize ratios,
integer padding, original shapes, boxes and paths are retained for inversion.
Inputs are RGB [0,1], then ImageNet-normalized consistently for train and eval.

## Assignment, losses and freezing

P2/P3/P4/P5 have strides 4/8/16/32. At 800px, their sizes are 200/100/50/25.
Points are `((col+.5)*stride, (row+.5)*stride)`. FCOS assigns only points strictly
inside a box and its clipped radius-1.5-stride center region. Half-open ranges
`[0,32), [32,64), [64,128), [128,inf)` apply to maximum LTRB distance in input
pixels. The smallest-area eligible box wins. Assignment is chunked per image;
unmatched GT counts are logged, without forcing positives.

- Sigmoid focal classification: alpha .25, gamma 2, no background channel;
  sum over all points/classes divided by max(positive count,1).
- GIoU: only positive boxes, weighted by target centerness and divided by its
  positive sum (epsilon-safe). Distances are **softplus(raw) * stride**, exactly
  as in model decoding. Training boxes are not clipped before GIoU.
- Centerness BCE: positives only, target is the square root of the product of
  min/max horizontal and vertical LTRB ratios; normalize by positive count.

Weights are 1/2/1. All sensitive loss calculations run in FP32 under AMP. Empty
targets still give finite focal loss. CSV records individual/total losses,
average positives and unmatched GT per batch, and group learning rates.

`--freeze-stages 2 3` freezes stem conv1/bn1 and layer1/layer2 (C2/C3), including
their BN statistics after every `model.train()`. Layer3/layer4 (C4/C5), all neck
adapters, Swin stages and heads remain trainable. `--freeze-stages` without
numbers leaves all feature stages trainable. This is unrelated to T2/T3.

AdamW has separate backbone (0.1x LR) and neck/head groups. Biases, normalization
parameters and Swin relative-position bias tables have zero decay. Parameters
are not duplicated, and frozen parameters are excluded. LR is never implicitly
scaled by batch size. Warmup and cosine are per successful optimizer update;
gradient accumulation divides by the actual microbatch count, including the
final partial group. Clipping follows unscaling. EMA updates parameters and
floating buffers, and copies integer buffers.

## Outputs, evaluation and resume

Each run gets a new directory unless `--exist-ok` is explicitly requested:
`config.yaml`, `hyp.yaml`, resolved `data.yaml`, `metrics.csv`, augmented
`train_batch0.jpg`, per-validation JSON, and `weights/{last,best}.pt`.
The training progress bar updates every batch: cls/box/ctr/loss are running
epoch means, batch_loss is the current batch's weighted total, and pos is the
current positive count. Epoch completion prints train and validation mean
losses, followed by the validation detection metrics.
`--save-period N` adds periodic epoch checkpoints. Best means EMA validation
mAP@.5:.95, not training loss. `--patience` counts **validation events** without
improvement; 0 disables early stopping. Validation also runs on the final epoch.

Decode in FP32, threshold class/centerness combined scores, keep the top 10,000
point/class candidates, then class-aware NMS (IoU .6) and at most 1,000 detections
per image. All thresholds/limits are configurable and recorded. Predictions and
targets are both evaluated in original image coordinates. Official pycocotools
COCOeval computes 101-point AP over IoU .50:.05:.95, all areas, with maxDets=1000
(the aerial-scene setting differs from COCO's default 100). Absent classes have
null per-class AP and are excluded from the mean. Precision/recall are micro
counts from COCO greedy matches at IoU .5 and score >=.25, after filtering/NMS.

```powershell
# Continue the same run with its saved configuration, optimizer, scheduler,
# scaler, EMA, epoch, best metric, early-stop count and random states:
python hybrid/train_hybrid.py --resume hybrid/runs/train/hybrid_dior/weights/last.pt

# Or discover the most recent last.pt under the default project:
python hybrid/train_hybrid.py --resume

# Initialize a NEW run from detector weights (EMA if a training checkpoint):
python hybrid/train_hybrid.py --weights hybrid/runs/train/hybrid_dior/weights/best.pt --name finetune
```

Resume restores the original epoch budget and settings; it does not add epochs.
An explicitly supplied device or `--amp`/`--no-amp` overrides saved runtime
settings. To diagnose FP16 forward overflow while continuing the same run:
`python hybrid/train_hybrid.py --resume PATH/last.pt --no-amp`.
Attention QK scores, masks and softmax are calculated in FP32 even with AMP.
Checkpoints
contain state dictionaries and primitive configuration, and load with
`weights_only=True`; --weights is strict about architecture compatibility.
Seeds, loader RNG and Python/NumPy/torch/CUDA RNG states are saved. Reproducibility
is targeted at epoch boundaries with the same dataset, workers, software and
hardware; exact reproducibility across platforms/versions is not guaranteed.

## Checks

```powershell
python -m unittest hybrid.test_pipeline -v
python hybrid/model.py
```

Tests cover known-box decode/assignment, range boundaries and smallest-box wins,
empty-target backward, partial freeze/BN/gradients, optimizer grouping, geometry,
letterbox inversion, Windows worker mosaic closing, perfect/empty COCO metrics,
correct final partial accumulation, and checkpoint next-step equivalence. Model smoke checks additionally cover
rectangular attention, decoding and optional ONNX Runtime parity. TensorRT and
Jetson execution are still unverified. No full training run starts on import.

See [VALIDATION.md](VALIDATION.md) for actual checks, the short real-image overfit
result, and existing dataset annotation issues that block a full-dataset run.

Sources: [YOLOv7 augmentation](https://github.com/WongKinYiu/yolov7/blob/main/utils/datasets.py),
[official COCO evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py).
