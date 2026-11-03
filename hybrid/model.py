"""ResNet + top-down windowed Swin neck + FCOS-style raw detection heads.

Dependencies: torch, torchvision. No timm or YOLOv7 runtime dependency.
The attention/MLP/window structure adapts the supplied YOLOv7 Swin code.

Inputs: floating RGB BCHW tensors, preprocessed by the caller. With ImageNet
weights, normalize by mean=(.485,.456,.406), std=(.229,.224,.225); preserve
box geometry when resizing/padding (do not use classification center crops).
Outputs are raw predictions in BOTH train and eval modes. A separate FCOS-style
target assignment and classification/box/centerness loss are required. Training
MUST use the same softplus(raw_distance) * stride transformation as decode().

forward_export returns 12 raw tensors in level order. Export in eval mode with
fixed batch=1 and fixed image resolution; shape-dependent padding/masks are
specialized to that resolution. Decode, filtering and NMS are external. The
smoke test optionally checks ONNX Runtime CPU parity; TensorRT/Jetson execution,
dynamic shapes and deployment performance have NOT been verified.

Run `python hybrid/model.py` for offline checks (no pretrained downloads). Optional
onnx and onnxruntime packages enable a temporary fixed-640 ONNX export check.
"""

from collections import OrderedDict
from collections.abc import Mapping
import importlib.util
import math
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


class DropPath(nn.Module):
    """Per-sample stochastic depth, without a timm dependency."""

    def __init__(self, probability=0.0):
        super().__init__()
        if not 0 <= probability < 1:
            raise ValueError("DropPath probability must be in [0, 1).")
        self.probability = probability

    def forward(self, x):
        if not self.training or self.probability == 0:
            return x
        keep = 1 - self.probability
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


def window_partition(x, window_size):
    """BHWC -> (B*num_windows, window_area, C), for padded spatial sizes."""
    batch, height, width, channels = x.shape
    return (x.reshape(batch, height // window_size, window_size,
                      width // window_size, window_size, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, window_size * window_size, channels))


def window_reverse(windows, window_size, height, width, batch_size):
    """Reverse partition using an explicitly supplied integer batch size."""
    return (windows.reshape(batch_size, height // window_size, width // window_size,
                            window_size, window_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch_size, height, width, -1))


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True,
                 qk_scale=None, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if dim <= 0 or num_heads <= 0 or dim % num_heads:
            raise ValueError("Attention dim must be positive and divisible by num_heads.")
        self.num_heads = num_heads
        self.scale = qk_scale if qk_scale is not None else (dim // num_heads) ** -0.5
        self.window_size = window_size
        wh, ww = window_size
        self.relative_position_bias_table = nn.Parameter(torch.zeros(
            (2 * wh - 1) * (2 * ww - 1), num_heads))
        coords = torch.stack(torch.meshgrid(torch.arange(wh), torch.arange(ww), indexing="ij"))
        flat = coords.flatten(1)
        relative = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
        relative[:, :, 0] += wh - 1
        relative[:, :, 1] += ww - 1
        relative[:, :, 0] *= 2 * ww - 1
        self.register_buffer("relative_position_index", relative.sum(-1), persistent=False)
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        nn.init.normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask):
        batch_windows, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_windows, tokens, 3, self.num_heads,
                                  channels // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        bias = bias.reshape(tokens, tokens, self.num_heads).permute(2, 0, 1)
        # The QK product itself must be FP32: casting only at softmax cannot
        # recover scores that have already overflowed in an FP16 matmul.
        with torch.autocast(device_type=x.device.type, enabled=False):
            attention = (q.float() * self.scale) @ k.float().transpose(-2, -1)
            attention = attention + bias.float().unsqueeze(0)
            windows = mask.shape[0]
            attention = attention.reshape(-1, windows, self.num_heads, tokens, tokens)
            attention = attention + mask.float()[None, :, None, :, :]
            attention = attention.reshape(batch_windows, self.num_heads, tokens, tokens)
            probabilities = F.softmax(attention, dim=-1).to(v.dtype)
        result = (self.attn_drop(probabilities) @ v).transpose(1, 2).reshape(
            batch_windows, tokens, channels)
        return self.proj_drop(self.proj(result))


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class SwinTransformerLayer(nn.Module):
    """Resolution-preserving attention, excluding padded keys for real queries.

    Fully masked padded-query rows may attend only to themselves to avoid NaNs;
    their outputs are cropped. Real queries never attend to padded keys. Masks
    are made on the input device. An LRU cache holds at most four masks and is
    absent from state_dict; .to(), .cuda(), .half(), etc. clear it. Original sizes
    are in the key too: different padding within the same padded size matters.
    """

    def __init__(self, dim, num_heads, window_size=8, shift_size=0,
                 mlp_ratio=2.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        if window_size < 1 or not 0 <= shift_size < window_size:
            raise ValueError("Require window_size >= 1 and 0 <= shift_size < window_size.")
        if mlp_ratio <= 0 or int(dim * mlp_ratio) < 1:
            raise ValueError("mlp_ratio must produce a positive hidden dimension.")
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, (window_size, window_size), num_heads,
                                    attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop)
        self.drop_path = DropPath(drop_path)
        self._mask_cache = OrderedDict()

    def _apply(self, fn, recurse=True):
        self._mask_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _build_mask(self, height, width, padded_h, padded_w, device, dtype):
        ws, shift = self.window_size, self.shift_size
        rows = torch.arange(padded_h, device=device)
        cols = torch.arange(padded_w, device=device)
        valid = ((rows[:, None] < height) & (cols[None, :] < width))[None, :, :, None]
        if shift:
            valid = torch.roll(valid, shifts=(-shift, -shift), dims=(1, 2))
            # Standard shifted-window regions: prevent cyclic wrap-around mixing.
            row_regions = (rows >= padded_h - ws).long() + (rows >= padded_h - shift).long()
            col_regions = (cols >= padded_w - ws).long() + (cols >= padded_w - shift).long()
            regions = (row_regions[:, None] * 3 + col_regions[None, :])[None, :, :, None]
            regions = window_partition(regions, ws).squeeze(-1)
            allowed = regions[:, :, None] == regions[:, None, :]
        else:
            tokens = ws * ws
            allowed = torch.ones((padded_h // ws * (padded_w // ws), tokens, tokens),
                                 device=device, dtype=torch.bool)
        valid_keys = window_partition(valid, ws).squeeze(-1)
        allowed = allowed & valid_keys[:, None, :]
        # No data-dependent Python branch; fully padded rows have a finite self logit.
        identity = torch.eye(ws * ws, device=device, dtype=torch.bool)[None]
        allowed = allowed | ((~allowed.any(dim=-1, keepdim=True)) & identity)
        return torch.zeros(allowed.shape, device=device, dtype=dtype).masked_fill(~allowed, -torch.inf)

    def _get_mask(self, height, width, padded_h, padded_w, x):
        # Fixed-shape export constructs masks in the graph without mutating a cache.
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            return self._build_mask(height, width, padded_h, padded_w, x.device, x.dtype)
        key = (padded_h, padded_w, height, width, x.device, x.dtype)
        if key not in self._mask_cache:
            self._mask_cache[key] = self._build_mask(
                height, width, padded_h, padded_w, x.device, x.dtype)
            if len(self._mask_cache) > 4:
                self._mask_cache.popitem(last=False)
        self._mask_cache.move_to_end(key)
        return self._mask_cache[key]

    def forward(self, x):
        batch, channels, height, width = x.shape
        ws, shift = self.window_size, self.shift_size
        padded_h = ((height + ws - 1) // ws) * ws
        padded_w = ((width + ws - 1) // ws) * ws
        x = F.pad(x, (0, padded_w - width, 0, padded_h - height)).permute(0, 2, 3, 1)
        shortcut = x
        normalized = self.norm1(x)
        if shift:
            normalized = torch.roll(normalized, shifts=(-shift, -shift), dims=(1, 2))
        mask = self._get_mask(height, width, padded_h, padded_w, x)
        windows = self.attn(window_partition(normalized, ws), mask)
        attended = window_reverse(windows, ws, padded_h, padded_w, batch)
        if shift:
            attended = torch.roll(attended, shifts=(shift, shift), dims=(1, 2))
        x = shortcut + self.drop_path(attended)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x[:, :height, :width, :].permute(0, 3, 1, 2).contiguous()


class SwinTransformerBlock(nn.Sequential):
    def __init__(self, dim, num_heads, num_layers=2, window_size=8, mlp_ratio=2.0):
        super().__init__(*(SwinTransformerLayer(
            dim, num_heads, window_size, 0 if i % 2 == 0 else window_size // 2,
            mlp_ratio=mlp_ratio) for i in range(num_layers)))


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU())


class DetectionHead(nn.Module):
    def __init__(self, channels, num_classes):
        super().__init__()
        self.classification = nn.Sequential(ConvBNAct(channels, channels, 3),
                                             ConvBNAct(channels, channels, 3))
        self.regression = nn.Sequential(ConvBNAct(channels, channels, 3),
                                        ConvBNAct(channels, channels, 3))
        self.cls = nn.Conv2d(channels, num_classes, 1)
        self.box = nn.Conv2d(channels, 4, 1)
        self.centerness = nn.Conv2d(channels, 1, 1)
        nn.init.constant_(self.cls.bias, math.log(0.01 / 0.99))

    def forward(self, x):
        regression = self.regression(x)
        return self.cls(self.classification(x)), self.box(regression), self.centerness(regression)


class Hybrid(nn.Module):
    """Four-level anchor-free detector. See module docstring for training/export.

    backbone_weights accepts None, 'DEFAULT', a torchvision weight name, or its
    ResNet weight enum. A local checkpoint overlays these weights. To avoid all
    downloads when using a local checkpoint, specify backbone_weights=None.
    Local checkpoints must contain a full compatible ResNet feature state_dict
    (raw or under state_dict/model_state_dict); optional uniform module. and
    backbone. prefixes are accepted. Only classifier fc.* keys are discarded,
    with an explicit report. Other missing/unexpected/shape-mismatched keys fail.
    """

    strides = (4, 8, 16, 32)

    def __init__(self, num_classes=3, backbone_name="resnet18", backbone_weights="DEFAULT",
                 backbone_checkpoint=None, neck_channels=128, num_heads=4,
                 window_size=8, swin_layers=2, mlp_ratio=2.0, freeze_backbone=False,
                 freeze_stages=()):
        super().__init__()
        if num_classes < 1 or neck_channels < 1 or num_heads < 1 or neck_channels % num_heads:
            raise ValueError("num_classes/channels/heads must be positive; neck_channels % num_heads must be 0.")
        if swin_layers < 1:
            raise ValueError("swin_layers must be >= 1.")
        builders = {"resnet18": (models.resnet18, models.ResNet18_Weights),
                    "resnet34": (models.resnet34, models.ResNet34_Weights)}
        if backbone_name not in builders:
            raise ValueError("backbone_name must be 'resnet18' or 'resnet34'.")
        builder, weight_type = builders[backbone_name]
        weights = weight_type.verify(backbone_weights)
        self.backbone = builder(weights=weights)
        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        if backbone_checkpoint is not None:
            self._load_backbone_checkpoint(backbone_checkpoint)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        self.adapters = nn.ModuleList(ConvBNAct(c, neck_channels) for c in (64, 128, 256, 512))
        self.fusions = nn.ModuleList(ConvBNAct(2 * neck_channels, neck_channels) for _ in range(3))
        self.swin_stages = nn.ModuleList(SwinTransformerBlock(
            neck_channels, num_heads, swin_layers, window_size, mlp_ratio) for _ in range(4))
        self.heads = nn.ModuleList(DetectionHead(neck_channels, num_classes) for _ in range(4))
        self.set_frozen_stages(freeze_stages)

    def set_frozen_stages(self, stages):
        """Feature stages: C2 freezes stem+layer1; C3/4/5 freeze layer2/3/4.

        Neck adapters and transformer stages always remain outside this scope.
        Call before constructing an optimizer if changing the frozen stages.
        """
        stages = tuple(sorted(set(stages)))
        if any(stage not in (2, 3, 4, 5) for stage in stages):
            raise ValueError("freeze_stages must contain feature stages 2, 3, 4, 5.")
        self.freeze_stages = stages
        mapping = {2: ("conv1", "bn1", "layer1"), 3: ("layer2",),
                   4: ("layer3",), 5: ("layer4",)}
        self._frozen_module_names = tuple(name for stage in stages for name in mapping[stage])
        self.backbone.requires_grad_(not self.freeze_backbone)
        for name in self._frozen_module_names:
            getattr(self.backbone, name).requires_grad_(False)
        self.train(self.training)

    def _load_backbone_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, Mapping):
            for wrapper in ("state_dict", "model_state_dict"):
                if wrapper in state:
                    state = state[wrapper]
                    break
        if not isinstance(state, Mapping) or not state:
            raise ValueError("Backbone checkpoint must contain a nonempty state_dict.")
        state = dict(state)
        # Support common uniformly prefixed backbone-only checkpoints.
        for prefix in ("module.", "backbone."):
            if all(isinstance(key, str) and key.startswith(prefix) for key in state):
                state = {key[len(prefix):]: value for key, value in state.items()}
        ignored = [key for key in ("fc.weight", "fc.bias") if key in state]
        for key in ignored:
            del state[key]
        expected = self.backbone.state_dict()
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        mismatched = [key for key in expected.keys() & state.keys()
                      if not isinstance(state[key], torch.Tensor) or state[key].shape != expected[key].shape]
        print(f"Backbone checkpoint {path}: missing={missing}, unexpected={unexpected}, "
              f"shape_mismatches={mismatched}, ignored_classifier={ignored}")
        if missing or unexpected or mismatched:
            raise RuntimeError("Incompatible backbone checkpoint; see reported keys above.")
        self.backbone.load_state_dict(state, strict=True)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        else:
            for name in self._frozen_module_names:
                getattr(self.backbone, name).eval()
        return self

    def _backbone_features(self, images):
        backbone = self.backbone
        x = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
        c2 = backbone.layer1(x)
        c3 = backbone.layer2(c2)
        c4 = backbone.layer3(c3)
        c5 = backbone.layer4(c4)
        return c2, c3, c4, c5

    def forward(self, images):
        lateral = [adapter(feature) for adapter, feature in
                   zip(self.adapters, self._backbone_features(images))]
        features = [None] * 4
        features[3] = self.swin_stages[3](lateral[3])
        for level in (2, 1, 0):
            upsampled = F.interpolate(features[level + 1], size=lateral[level].shape[-2:], mode="nearest")
            fused = self.fusions[level](torch.cat((lateral[level], upsampled), dim=1))
            features[level] = self.swin_stages[level](fused)
        predictions = [head(feature) for head, feature in zip(self.heads, features)]
        return {"cls_logits": [p[0] for p in predictions],
                "box_raw": [p[1] for p in predictions],
                "centerness_logits": [p[2] for p in predictions], "strides": self.strides}

    def forward_export(self, images):
        """Fixed-resolution export: cls2, box2, ctr2, ..., cls5, box5, ctr5."""
        outputs = self(images)
        return tuple(tensor for level in zip(outputs["cls_logits"], outputs["box_raw"],
                                              outputs["centerness_logits"]) for tensor in level)

    @staticmethod
    def decode(outputs, image_size):
        """Return boxes [B,N,4], scores [B,N,K]; image_size is (height,width).

        Training regression losses must use softplus(box_raw) * stride too.
        No thresholding/NMS, no detach; outputs remain differentiable. Clipping
        uses continuous image bounds [0,width] and [0,height].
        """
        image_h, image_w = image_size
        boxes, scores = [], []
        for cls, raw, ctr, stride in zip(outputs["cls_logits"], outputs["box_raw"],
                                         outputs["centerness_logits"], outputs["strides"]):
            height, width = raw.shape[-2:]
            rows, cols = torch.meshgrid(torch.arange(height, device=raw.device, dtype=raw.dtype),
                                        torch.arange(width, device=raw.device, dtype=raw.dtype), indexing="ij")
            x = (cols.reshape(-1) + 0.5) * stride
            y = (rows.reshape(-1) + 0.5) * stride
            distance = F.softplus(raw.flatten(2).transpose(1, 2)) * stride
            left, top, right, bottom = distance.unbind(-1)
            boxes.append(torch.stack(((x - left).clamp(0, image_w), (y - top).clamp(0, image_h),
                                      (x + right).clamp(0, image_w), (y + bottom).clamp(0, image_h)), dim=-1))
            cls_score = cls.flatten(2).transpose(1, 2).sigmoid()
            ctr_score = ctr.flatten(2).transpose(1, 2).sigmoid()
            scores.append((cls_score * ctr_score).sqrt())
        return torch.cat(boxes, dim=1), torch.cat(scores, dim=1)


class _ExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model.forward_export(images)


def _check_onnx(model):
    if any(importlib.util.find_spec(name) is None for name in ("onnx", "onnxruntime")):
        print("ONNX export/parity NOT TESTED: install optional onnx and onnxruntime.")
        return
    import numpy as np
    import onnx
    import onnxruntime as ort

    model = model.cpu().eval()
    wrapper = _ExportWrapper(model)
    images = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        expected = wrapper(images)
    names = [f"{kind}{level}" for level in (2, 3, 4, 5) for kind in ("cls", "box", "ctr")]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "hybrid.onnx"
        # Legacy tracer deliberately specializes shape-dependent Python to fixed
        # batch-1 640x640. No dynamic_axes or deployment compatibility promise.
        torch.onnx.export(wrapper, (images,), str(path), opset_version=17,
                          input_names=["images"], output_names=names, dynamo=False)
        onnx.checker.check_model(onnx.load(str(path)))
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, torch.get_num_threads())
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        actual = session.run(None, {"images": images.numpy()})
        assert len(actual) == 12
        for name, reference, result in zip(names, expected, actual):
            np.testing.assert_allclose(result, reference.numpy(), rtol=1e-3, atol=1e-4, err_msg=name)
    print("Fixed batch-1 640x640 ONNX export: all 12 raw tensors match ONNX Runtime CPU.")
    print("TensorRT/Jetson execution, dynamic shapes and latency are NOT verified.")


def _smoke_test():
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Hybrid(num_classes=3, backbone_weights=None).to(device).eval()
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}")
    for height, width in ((640, 640), (384, 640)):
        with torch.no_grad():
            outputs = model(torch.randn(1, 3, height, width, device=device))
            for level, stride in enumerate(model.strides):
                shape = (height // stride, width // stride)
                for key, channels in (("cls_logits", 3), ("box_raw", 4), ("centerness_logits", 1)):
                    value = outputs[key][level]
                    assert value.shape == (1, channels, *shape)
                    assert torch.isfinite(value).all()
                    print(f"{height}x{width} P{level + 2} {key}: {tuple(value.shape)}")
            boxes, scores = model.decode(outputs, (height, width))
            locations = sum((height // s) * (width // s) for s in model.strides)
            assert boxes.shape == (1, locations, 4) and scores.shape == (1, locations, 3)
            assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
            assert (boxes[..., 0::2] >= 0).all() and (boxes[..., 0::2] <= width).all()
            assert (boxes[..., 1::2] >= 0).all() and (boxes[..., 1::2] <= height).all()
            print(f"Decoded: boxes={tuple(boxes.shape)}, scores={tuple(scores.shape)}")
    # Smaller input keeps the gradient/freeze check light; neck/heads stay in train.
    model.freeze_backbone = True
    model.backbone.requires_grad_(False)
    model.train()
    assert not model.backbone.training and model.adapters.training
    before = {name: value.clone() for name, value in model.backbone.named_buffers()}
    outputs = model(torch.randn(1, 3, 96, 128, device=device))
    loss = sum(t.float().square().mean() for key in ("cls_logits", "box_raw", "centerness_logits")
               for t in outputs[key])
    loss.backward()
    for group in (model.adapters, model.fusions, model.swin_stages, model.heads):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in group.parameters())
        assert any(p.grad.abs().sum() > 0 for p in group.parameters())
    assert all(torch.equal(before[name], value) for name, value in model.backbone.named_buffers())
    assert all(p.grad is None for p in model.backbone.parameters())
    print("Backward: neck/head gradients finite; frozen backbone parameters and BN buffers unchanged.")
    model.zero_grad(set_to_none=True)
    _check_onnx(model)


if __name__ == "__main__":
    _smoke_test()
