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
    train_loader, val_loader, classes = load_data(args.dataset, args.batch_size, args.size)
    if args.num_classes is not None and args.num_classes != len(classes):
        raise ValueError(f"{args.dataset} has {len(classes)} classes")
    config = dict(l=2, d=256, num_heads=4, cls=len(classes))
    model = ViTClassifier(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1
    train_losses, val_losses = [], []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        print(f"Epoch {epoch}/{args.epochs}  train {train_loss:.4f} ({train_acc:.2%})  "
              f"val {val_loss:.4f} ({val_acc:.2%})", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save({
                "model": model.state_dict(), "config": config, "epoch": epoch,
                "val_acc": best, "dataset": args.dataset, "classes": classes, "size": args.size,
            }, args.out / "best.pt")

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        fig = Figure()
        ax = fig.subplots()
        ax.plot(range(1, epoch + 1), train_losses, ".-", label="Train")
        ax.plot(range(1, epoch + 1), val_losses, ".-", label="Validation")
        ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title=args.dataset)
        ax.legend()
        fig.savefig(args.out / "loss.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="CIFAR10")
    parser.add_argument("--num-classes", type=int, help="Defaults to the dataset's class count")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=Path, default=Path("runs/vit_cls"))
    train(parser.parse_args())
