"""Run from the repo root with python -m vit_cls.train_vit_cls."""

import argparse
from pathlib import Path

import torch
from matplotlib.figure import Figure
from torch import nn

from data_loader import load_data
from vit_cls.vit_arch import ViTClassifier


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = {}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        args.dataset = checkpoint["dataset"]
        args.size = checkpoint["size"]
    out = args.out or (args.resume.parent if args.resume else Path("runs/vit_cls"))
    start = checkpoint.get("epoch", 0) + 1
    if start > args.epochs:
        raise ValueError(f"Set --epochs to at least {start} to continue training")

    train_loader, val_loader, classes = load_data(args.dataset, args.batch_size, args.size)
    if args.num_classes is not None and args.num_classes != len(classes):
        raise ValueError(f"{args.dataset} has {len(classes)} classes")
    config = checkpoint.get("config", dict(l=2, d=256, num_heads=4, cls=len(classes)))
    model = ViTClassifier(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    if args.resume:
        if classes != checkpoint["classes"]:
            raise ValueError("Dataset class order differs from checkpoint")
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        else:
            print("Older checkpoint: starting with fresh AdamW state and loss history.")
        print(f"Resuming {args.dataset} at epoch {start}", flush=True)
    if args.lr is not None:
        optimizer.param_groups[0]["lr"] = args.lr

    out.mkdir(parents=True, exist_ok=True)
    best = checkpoint.get("best_acc", checkpoint.get("val_acc", -1))
    train_losses = checkpoint.get("train_losses", [])
    val_losses = checkpoint.get("val_losses", [])
    for epoch in range(start, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        print(f"Epoch {epoch}/{args.epochs}  train {train_loss:.4f} ({train_acc:.2%})  "
              f"val {val_loss:.4f} ({val_acc:.2%})", flush=True)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        state = {
            "model": model.state_dict(), "config": config, "epoch": epoch,
            "val_acc": val_acc, "best_acc": max(best, val_acc),
            "dataset": args.dataset, "classes": classes, "size": args.size,
            "optimizer": optimizer.state_dict(),
            "train_losses": train_losses, "val_losses": val_losses,
        }
        torch.save(state, out / "last.pt")
        if val_acc > best:
            best = val_acc
            torch.save(state, out / "best.pt")

        fig = Figure()
        ax = fig.subplots()
        epochs = range(epoch + 1 - len(train_losses), epoch + 1)
        ax.plot(epochs, train_losses, ".-", label="Train")
        ax.plot(epochs, val_losses, ".-", label="Validation")
        ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title=args.dataset)
        ax.legend()
        fig.savefig(out / "loss.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="CIFAR10")
    parser.add_argument("--num-classes", type=int, help="Defaults to the dataset's class count")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10, help="Total epochs including completed epochs")
    parser.add_argument("--lr", type=float, help="Override the saved learning rate (fresh default 3e-4)")
    parser.add_argument("--out", type=Path, help="Defaults to the checkpoint directory or runs/vit_cls")
    parser.add_argument("--resume", type=Path, help="Continue from best.pt or last.pt using its dataset and size")
    train(parser.parse_args())
