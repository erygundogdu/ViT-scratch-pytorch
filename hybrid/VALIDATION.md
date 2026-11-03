# Validation performed

Numerical-stability update: all 11 focused tests pass, including a CUDA FP16
attention-score overflow regression and explicit precision overrides on resume.
Attention QK products/masking/softmax now run in FP32. The saved hybrid_dior2
checkpoint has finite parameters, and all four source images from the reported
epoch-11 failure pass FP32 loss/backward individually without augmentation.
The exact failing augmented batch was not replayed. Updated model smoke tests
and ONNX Runtime parity also pass. No checkpoint files were modified by these checks.

Latest label-loader check: boundary-overflow YOLO boxes are clipped and
renormalized in memory; degenerate/outside boxes are dropped with cleanup counts.
The actual `train/labels/02150.txt` now loads and its source bytes are unchanged.
All nine tests pass. A fresh read-only audit of the current dataset found 18,769
training and 2,346 validation images, with zero malformed label files. Background
counts were 11,142 and 1,420 respectively. The historical audit below describes
the earlier dataset state, before this loader update and subsequent dataset edits.

Local environment: PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128,
NVIDIA GeForce RTX 5070 Ti Laptop GPU, Windows, TRAIN Python 3.10.
Installed pycocotools 2.0.11 into TRAIN for the actual COCO evaluation checks.

- `python -m unittest hybrid.test_pipeline -v`: nine tests passed, including
  empty targets, assignment/decode, geometry, frozen BN/gradients, optimizer
  groups, spawned worker mosaic closure, official COCO metrics, correct final
  partial accumulation, and exact next-step checkpoint equivalence on CPU.
- `python hybrid/model.py`: square/rectangular model forward, backward, frozen
  backbone buffers and fixed batch-1 640 ONNX/ONNX Runtime parity passed.
- One epoch on four valid real training images and two real validation images,
  using the default 128-channel detector at 800px on CUDA with AMP, one spawned
  Windows worker, mosaic, and accumulation=3 (including a final partial group).
  Forward/backward, EMA evaluation, NMS, COCO AP, CSV/JSON, preview, last/best
  checkpoints all completed. This diagnostic used explicit image lists under
  ignored `runs/checks/real_subset/`; it did not alter the source data YAML.
  A randomly initialized detector's zero AP on this tiny run is not an accuracy
  claim. Outputs at 800 use the required 200/100/50/25 feature sizes.
- Two fixed real 800px training images, no augmentation or pretrained weights,
  default detector, 12 AMP training iterations: total loss fell from 3.65485
  to 1.03789. These are iterations, not a guarantee that AMP performed an
  optimizer update on every iteration. Saved `runs/checks/overfit.json`.
- A separate small 128px CUDA run was interrupted after epoch 1 of 2 and resumed
  into epoch 2 with optimizer/scheduler/scaler/EMA/configuration restored in the
  same directory. Mosaic switched off in the closing epoch as configured.

The original dataset was audited without writes:

| Split | Images | Missing label files | Malformed label files |
|---|---:|---:|---:|
| train | 20,669 | 1,899 | 9 |
| val | 2,721 | 375 | 0 |

The first malformed file is `train/labels/00004.txt:1` (nonnumeric content).
Eight others contain out-of-range/nonpositive normalized coordinates. Partially
visible boxes with valid normalized center/size are clipped in memory with an
explicit count; those are not classified as malformed. The full report is
`runs/checks/dataset_audit.json`. Following the user's background-label convention,
missing, empty and whitespace-only labels are now treated as background, with
missing-label counts reported. These counts were recorded by the earlier audit;
missing labels no longer block training. Malformed nonempty rows still require
review. The ninth test verifies augmented/unaugmented missing and empty-label
batches produce correctly shaped empty targets and finite loss/backward without
creating label files or accepting malformed rows as background.

No 200-epoch run, full-dataset validation accuracy study, Jetson execution,
TensorRT validation, or latency measurement was performed. Optional RAM caching,
mixup and multiscale are implemented but were not used in the real-data smoke run.
