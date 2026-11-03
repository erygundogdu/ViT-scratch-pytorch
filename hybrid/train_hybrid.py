"""Single-GPU/CPU Hybrid training. Run directly or with -m hybrid.train_hybrid."""

import argparse
import csv
import json
import math
import multiprocessing
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from hybrid import Hybrid
from hybrid.data import YoloDataset, collate_fn, read_data_yaml, save_batch_preview, seed_worker
from hybrid.engine import (ModelEMA, build_optimizer, build_scheduler, new_run_directory,
                           restore_checkpoint, save_checkpoint, seed_everything, select_device)
from hybrid.evaluate import preprocess, validate
from hybrid.losses import FCOSLoss


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = r"C:\Users\statb\Desktop\yolov7-improved-ws\data\YOLODIOR-R\data.yaml"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--hyp", default=str(HERE / "hyp.hybrid.yaml"))
    parser.add_argument("--img-size", "--img", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, cuda:0; single GPU only")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default=str(HERE / "runs" / "train"))
    parser.add_argument("--name", default="hybrid_dior")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--pretrained-backbone", action="store_true")
    parser.add_argument("--backbone-checkpoint")
    parser.add_argument("--weights", help="Full detector weights for a NEW run")
    parser.add_argument("--resume", nargs="?", const="latest", help="Resume last.pt or latest run under project")
    parser.add_argument("--freeze-stages", nargs="*", type=int, default=[2, 3])
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable AMP (default for new runs); --no-amp also overrides resumed runs")
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=50, help="Unimproved validation events; 0 disables")
    parser.add_argument("--save-period", type=int, default=0)
    parser.add_argument("--cache", nargs="?", const="ram", choices=("ram", "none"), default="none")
    parser.add_argument("--multi-scale", action="store_true")
    parser.add_argument("--close-mosaic", type=int, default=None)
    parser.add_argument("--val-period", type=int, default=1)
    parser.add_argument("--backbone", choices=("resnet18", "resnet34"), default="resnet18")
    parser.add_argument("--neck-channels", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--swin-layers", type=int, default=2)
    parser.add_argument("--mlp-ratio", type=float, default=2.)
    parser.add_argument("--score-threshold", type=float)
    parser.add_argument("--pre-nms-topk", type=int)
    parser.add_argument("--nms-iou", type=float)
    parser.add_argument("--max-detections", type=int)
    parser.add_argument("--limit-train", type=int, help="Explicit image subset for diagnostics")
    parser.add_argument("--limit-val", type=int, help="Explicit image subset for diagnostics")
    return parser.parse_args(argv)


def resume_arguments(saved_args, overrides):
    """Restore run settings while honoring explicit runtime precision/device."""
    args = argparse.Namespace(**saved_args)
    if overrides.device != "auto":
        args.device = overrides.device
    if overrides.amp is not None:
        args.amp = overrides.amp
    return args


def check_config(args, hyp):
    if min(args.img_size, args.batch_size, args.epochs, args.accumulate, args.val_period) < 1:
        raise ValueError("Image size, batch size, epochs, accumulation and val period must be positive.")
    if args.img_size < 64 or args.img_size % 32:
        raise ValueError("--img-size must be a multiple of 32 and >=64.")
    if args.workers < 0 or args.patience < 0 or args.save_period < 0 or hyp["close_mosaic"] < 0:
        raise ValueError("Worker counts and interval/patience settings cannot be negative.")
    if not 0 <= hyp["scale"] < 1 or hyp["center_sampling_radius"] <= 0:
        raise ValueError("Require 0 <= scale < 1 and a positive center_sampling_radius.")
    for key in ("fliplr", "flipud", "mosaic", "mixup", "min_retained_area", "score_threshold", "nms_iou"):
        if not 0 <= hyp[key] <= 1:
            raise ValueError(f"{key} must be in [0,1].")
    if hyp["max_detections"] < 10 or hyp["pre_nms_topk"] < 1:
        raise ValueError("max_detections must be >=10 and pre_nms_topk positive.")


def make_loader(dataset, args, generator, shuffle):
    # Workers are recreated for each iterator. Setting mosaic_enabled before
    # iter(loader) therefore reaches every spawned Windows worker each epoch.
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                      collate_fn=collate_fn, worker_init_fn=seed_worker,
                      generator=generator, persistent_workers=False)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, ema, criterion,
                    device, amp, args, hyp, epoch, run_dir, names):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sums = {}
    batches = len(loader)
    rates = [group["lr"] for group in optimizer.param_groups]
    progress = tqdm(enumerate(loader), total=batches, desc=f"Epoch {epoch+1}/{args.epochs}",
                    unit="batch", dynamic_ncols=True, mininterval=0, miniters=1)
    for index, (images, targets) in progress:
        if index == 0 and epoch == 0:
            save_batch_preview(images, targets, names, run_dir / "train_batch0.jpg")
        if args.multi_scale:
            size = random.randrange(max(2, math.ceil(args.img_size * .5 / 32)),
                                    math.floor(args.img_size * 1.5 / 32)+1) * 32
            ratio = size / images.shape[-1]
            images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
            targets = [{**target, "boxes": target["boxes"] * ratio} for target in targets]
        with torch.autocast(device.type, enabled=amp):
            outputs = model(preprocess(images, device))
        loss, metrics = criterion(outputs, targets)
        if not torch.isfinite(loss):
            nonfinite = {key: [level+2 for level, tensor in enumerate(outputs[key])
                               if not torch.isfinite(tensor).all().item()]
                         for key in ("cls_logits", "box_raw", "centerness_logits")}
            raise FloatingPointError(f"Nonfinite loss epoch={epoch+1}, batch={index}, paths="
                                     f"{[t['path'] for t in targets]}, components={metrics}, "
                                     f"nonfinite_output_levels={nonfinite}, AMP={amp}")
        group_start = (index // args.accumulate) * args.accumulate
        group_length = min(args.accumulate, batches-group_start)
        scaler.scale(loss / group_length).backward()
        if (index+1) % args.accumulate == 0 or index+1 == batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                          hyp["grad_clip_norm"], error_if_nonfinite=not amp)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                ema.update(model)
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.) + value
        if index == 0:
            progress.write(f"Assignment diagnostic epoch {epoch+1}: {metrics['positives']} positives, "
                           f"{metrics['unmatched_gt']} unmatched GT (no forced assignment).")
        # YOLO-style running epoch means; batch_loss is the current batch total.
        progress.set_postfix(cls=f"{sums['cls_loss'] / (index+1):.4f}",
                             box=f"{sums['box_loss'] / (index+1):.4f}",
                             ctr=f"{sums['centerness_loss'] / (index+1):.4f}",
                             loss=f"{sums['total_loss'] / (index+1):.4f}",
                             batch_loss=f"{metrics['total_loss']:.4f}",
                             pos=metrics['positives'], refresh=False)
    result = {f"train_{key}": value / batches for key, value in sums.items()}
    result["learning_rates"] = rates
    print(f"Epoch {epoch+1}/{args.epochs} train mean: loss={result['train_total_loss']:.4f} "
          f"cls={result['train_cls_loss']:.4f} box={result['train_box_loss']:.4f} "
          f"ctr={result['train_centerness_loss']:.4f}; "
          f"mean positives/batch={result['train_positives']:.1f}", flush=True)
    return result


def run(args):
    # Fail before training if the required evaluator is not installed.
    try:
        import pycocotools.cocoeval  # noqa: F401
    except ImportError as error:
        raise ImportError("Install training dependencies: pip install -r hybrid/requirements.txt") from error
    checkpoint = None
    if args.resume:
        if args.resume == "latest":
            paths = list(Path(args.project).glob("*/weights/last.pt"))
            if not paths:
                raise FileNotFoundError(f"No last.pt checkpoint under {args.project}")
            resume_path = max(paths, key=lambda path: path.stat().st_mtime)
        else:
            resume_path = Path(args.resume).resolve()
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        args = resume_arguments(config["args"], args)
        config["args"] = vars(args).copy()
        hyp, data, model_config = config["hyp"], config["data"], config["model"]
        run_dir = Path(config["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Resuming {resume_path}; restoring saved configuration and run directory.")
    else:
        if args.amp is None:
            args.amp = True
        hyp = yaml.safe_load((HERE / "hyp.hybrid.yaml").read_text())
        hyp.update(yaml.safe_load(Path(args.hyp).read_text()) or {})
        for key in ("close_mosaic", "score_threshold", "pre_nms_topk", "nms_iou", "max_detections"):
            if getattr(args, key) is not None:
                hyp[key] = getattr(args, key)
        data = read_data_yaml(args.data)
        model_config = {"num_classes": data["nc"], "backbone_name": args.backbone,
                        "neck_channels": args.neck_channels, "num_heads": args.num_heads,
                        "window_size": args.window_size, "swin_layers": args.swin_layers,
                        "mlp_ratio": args.mlp_ratio, "freeze_stages": args.freeze_stages}
        run_dir = new_run_directory(args.project, args.name, args.exist_ok)
        for key in ("data", "hyp", "project", "weights", "backbone_checkpoint"):
            value = getattr(args, key)
            if value:
                setattr(args, key, str(Path(value).expanduser().resolve()))
        config = {"args": vars(args), "hyp": hyp, "data": data,
                  "model": model_config, "run_dir": str(run_dir)}
    check_config(args, hyp)
    seed_everything(args.seed)
    device = select_device(args.device)
    amp = args.amp and device.type == "cuda"
    print(f"Device={device}; AMP={amp}; run={run_dir}; classes={data['names']}")
    model = Hybrid(**model_config,
                   backbone_weights="DEFAULT" if args.pretrained_backbone and checkpoint is None else None,
                   backbone_checkpoint=args.backbone_checkpoint if checkpoint is None else None).to(device)
    if args.weights and checkpoint is None:
        weights = torch.load(args.weights, map_location="cpu", weights_only=True)
        state = weights.get("ema", weights.get("model", weights.get("state_dict", weights)))
        model.load_state_dict(state, strict=True)
        print(f"Initialized detector weights from {args.weights}; new optimizer/run.")
    print(f"Frozen stages {model.freeze_stages}: {model._frozen_module_names}; "
          f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}, "
          f"frozen={sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")
    train_data = YoloDataset(data["train"], data["nc"], args.img_size, hyp, True, args.cache == "ram", args.limit_train)
    val_data = YoloDataset(data["val"], data["nc"], args.img_size, hyp, False, args.cache == "ram", args.limit_val)
    generator = torch.Generator().manual_seed(args.seed)
    val_generator = torch.Generator().manual_seed(args.seed+1)
    train_loader = make_loader(train_data, args, generator, True)
    val_loader = make_loader(val_data, args, val_generator, False)
    optimizer = build_optimizer(model, hyp)
    updates_per_epoch = math.ceil(len(train_loader) / args.accumulate)
    scheduler = build_scheduler(optimizer, hyp, args.epochs, updates_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = ModelEMA(model, hyp["ema_decay"])
    criterion = FCOSLoss(hyp).to(device)
    start_epoch, best_metric, bad_events = 0, -1., 0
    if checkpoint is not None:
        start_epoch, best_metric, bad_events = restore_checkpoint(
            checkpoint, model, optimizer, scheduler, scaler, ema, generator)
        if start_epoch >= args.epochs:
            print(f"Run already completed {args.epochs} epochs.")
            return run_dir
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (run_dir / "hyp.yaml").write_text(yaml.safe_dump(hyp, sort_keys=False), encoding="utf-8")
    (run_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    fields = ["epoch", "train_cls_loss", "train_box_loss", "train_centerness_loss", "train_total_loss",
              "train_positives", "train_unmatched_gt", "learning_rates", "val_cls_loss", "val_box_loss",
              "val_centerness_loss", "val_total_loss", "val_positives", "val_unmatched_gt",
              "map50", "map", "precision", "recall", "max_detections", "pr_score", "pr_iou"]
    csv_path = run_dir / "metrics.csv"
    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if stream.tell() == 0:
            writer.writeheader()
        for epoch in range(start_epoch, args.epochs):
            train_data.mosaic_enabled = not (hyp["close_mosaic"] > 0 and epoch >= args.epochs-hyp["close_mosaic"])
            print(f"Epoch {epoch+1}: mosaic/mixup enabled={train_data.mosaic_enabled}")
            # Validation is deterministic; resetting its worker RNG avoids
            # introducing another persistent RNG stream into resume state.
            val_generator.manual_seed(args.seed+epoch+1)
            metrics = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, ema,
                                      criterion, device, amp, args, hyp, epoch, run_dir, data["names"])
            improved = False
            if (epoch+1) % args.val_period == 0 or epoch+1 == args.epochs:
                validation = validate(ema.model, val_loader, criterion, device, hyp, data["names"], amp)
                print(f"Epoch {epoch+1}/{args.epochs} val mean: loss={validation['val_total_loss']:.4f} "
                      f"cls={validation['val_cls_loss']:.4f} box={validation['val_box_loss']:.4f} "
                      f"ctr={validation['val_centerness_loss']:.4f}")
                print(f"Validation: mAP50={validation['map50']:.4f}, mAP50:95={validation['map']:.4f}, "
                      f"P={validation['precision']:.4f}, R={validation['recall']:.4f}; "
                      f"per-class AP={validation['per_class_ap']}")
                (run_dir / f"validation_epoch{epoch+1}.json").write_text(json.dumps(validation, indent=2))
                metrics.update(validation)
                improved = validation["map"] > best_metric
                if improved:
                    best_metric, bad_events = validation["map"], 0
                else:
                    bad_events += 1
            metrics["epoch"] = epoch+1
            metrics["learning_rates"] = json.dumps(metrics["learning_rates"])
            writer.writerow(metrics)
            stream.flush()
            save_args = (model, optimizer, scheduler, scaler, ema, epoch, best_metric, bad_events, config, generator)
            save_checkpoint(weights_dir / "last.pt", *save_args)
            if improved:
                save_checkpoint(weights_dir / "best.pt", *save_args)
            if args.save_period > 0 and (epoch+1) % args.save_period == 0:
                save_checkpoint(weights_dir / f"epoch{epoch+1}.pt", *save_args)
            if args.patience and bad_events >= args.patience:
                print(f"Early stopping after {bad_events} unimproved validation events.")
                break
    return run_dir


def main():
    multiprocessing.freeze_support()
    run(parse_args())


if __name__ == "__main__":
    main()
