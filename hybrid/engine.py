"""Optimizer grouping, EMA, seeds, scheduling and resumable state."""

from copy import deepcopy
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Exact cross-version/device reproducibility is not guaranteed.
    torch.use_deterministic_algorithms(True, warn_only=True)


def select_device(value):
    value = str(value).lower()
    if value == "cpu":
        return torch.device("cpu")
    if "," in value:
        raise ValueError("Only CPU or a single CUDA device is supported.")
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if value.isdigit():
        value = f"cuda:{value}"
    device = torch.device(value)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError(f"Requested CUDA device unavailable: {value}")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"No CUDA device {device.index}")
    return device


def build_optimizer(model, hyp):
    if hyp["optimizer"] != "AdamW" or hyp["scheduler"] != "cosine":
        raise ValueError("This pipeline implements AdamW with cosine scheduling.")
    grouped = {}
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            raise RuntimeError(f"Duplicate optimizer parameter: {name}")
        seen.add(id(parameter))
        backbone = name.startswith("backbone.")
        no_decay = parameter.ndim <= 1 or "relative_position_bias_table" in name
        key = (backbone, no_decay)
        grouped.setdefault(key, []).append(parameter)
    groups = [{"params": params, "lr": hyp["lr0"] * (hyp["backbone_lr_mult"] if backbone else 1),
               "weight_decay": 0. if no_decay else hyp["weight_decay"],
               "name": ("backbone" if backbone else "neck_heads") + ("_no_decay" if no_decay else "_decay")}
              for (backbone, no_decay), params in grouped.items()]
    return torch.optim.AdamW(groups)


def build_scheduler(optimizer, hyp, epochs, updates_per_epoch):
    total = max(epochs * updates_per_epoch, 1)
    warmup = min(round(hyp["warmup_epochs"] * updates_per_epoch), max(total-1, 0))
    def factor(step):
        if step < warmup:
            return hyp["warmup_start_factor"] + (1-hyp["warmup_start_factor"]) * step / max(warmup, 1)
        progress = min(max((step-warmup) / max(total-warmup-1, 1), 0), 1)
        return hyp["lrf"] + (1-hyp["lrf"]) * .5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class ModelEMA:
    def __init__(self, model, decay=.9999):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = self.decay * (1 - math.exp(-self.updates / 2000))
        source = model.state_dict()
        for name, value in self.model.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(source[name].detach(), alpha=1-decay)
            else:
                value.copy_(source[name])


def random_state(generator):
    numpy_state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": generator.get_state()}


def restore_random_state(state, generator):
    random.setstate(state["python"])
    name, values, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    generator.set_state(state["loader"].cpu())


def save_checkpoint(path, model, optimizer, scheduler, scaler, ema, epoch,
                    best_metric, bad_events, config, generator):
    checkpoint = {"format_version": 1, "model": model.state_dict(), "ema": ema.model.state_dict(),
                  "ema_updates": ema.updates, "optimizer": optimizer.state_dict(),
                  "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                  "best_metric": best_metric, "bad_events": bad_events, "config": config,
                  "rng": random_state(generator)}
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def restore_checkpoint(checkpoint, model, optimizer, scheduler, scaler, ema, generator):
    model.load_state_dict(checkpoint["model"], strict=True)
    ema.model.load_state_dict(checkpoint["ema"], strict=True)
    ema.updates = checkpoint["ema_updates"]
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    restore_random_state(checkpoint["rng"], generator)
    return checkpoint["epoch"] + 1, checkpoint["best_metric"], checkpoint["bad_events"]


def new_run_directory(project, name, exist_ok):
    base = Path(project).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    if Path(name).name != name:
        raise ValueError("--name must be a simple directory name.")
    suffix = 1
    while True:
        candidate = base / (name if suffix == 1 else f"{name}{suffix}")
        try:
            candidate.mkdir(exist_ok=exist_ok)
            return candidate
        except FileExistsError:
            suffix += 1
