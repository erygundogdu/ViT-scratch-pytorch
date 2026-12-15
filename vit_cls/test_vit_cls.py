"""Run from the repo root with python -m vit_cls.test_vit_cls."""

import argparse
import csv
from pathlib import Path

import torch
from matplotlib.figure import Figure

from data_loader import load_data
from vit_cls.vit_arch import ViTClassifier


@torch.inference_mode()
def evaluate(weights, batch_size):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = ViTClassifier(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    loader, classes = load_data(checkpoint["dataset"], batch_size, checkpoint["size"], test=True)
    if classes != checkpoint["classes"]:
        raise ValueError("Test class order differs from training")

    out = weights.parent
    fig = Figure(figsize=(11, 9), layout="constrained")
    axes = fig.subplots(3, 4).flatten()
    for ax in axes:
        ax.axis("off")
    correct = 0
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "actual", "predicted", "confidence"])
        for batch, (images, labels) in enumerate(loader):
            scores, predictions = model(images.to(device)).softmax(1).max(1)
            predictions = predictions.cpu()
            correct += (predictions == labels).sum().item()
            for i, (label, pred, score) in enumerate(zip(labels.tolist(), predictions.tolist(), scores.tolist())):
                index = batch * batch_size + i
                writer.writerow([index, classes[label], classes[pred], score])
                if index < len(axes):
                    ax = axes[index]
                    ax.imshow(images[i].permute(1, 2, 0) * 0.5 + 0.5)
                    ax.set_title(f"True: {classes[label]}\n{classes[pred]} ({score:.1%})",
                                 color="green" if pred == label else "firebrick")

    total = len(loader.dataset)
    result = f"Epoch {checkpoint['epoch']} | Test accuracy: {correct}/{total} ({correct / total:.2%})"
    print(result)
    (out / "results.txt").write_text(result + "\n", encoding="utf-8")
    fig.suptitle(result)
    fig.savefig(out / "predictions.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("runs/vit_cls/best.pt"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    evaluate(args.weights, args.batch_size)
