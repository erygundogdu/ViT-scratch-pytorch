"""Shared image classification loaders. Use CIFAR10 or hf:uoft-cs/cifar10."""

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms


class HuggingFaceImages(Dataset):
    def __init__(self, name, split):
        from datasets import load_dataset

        self.data = load_dataset(name, split=split)
        self.key = "img" if "img" in self.data.column_names else "image"
        self.classes = self.data.features["label"].names

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]
        return row[self.key], row["label"]


class Images(Dataset):
    def __init__(self, source, size):
        self.source = source
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        image, label = self.source[index]
        return self.transform(image.convert("RGB")), label


def load_data(dataset="CIFAR10", batch_size=128, size=32, test=False):
    """Return (train, val, classes) or (test, classes) for classification."""
    if dataset.startswith("hf:"):
        source = HuggingFaceImages(dataset[3:], "test" if test else "train")
    else:
        name = {"cifar10": "CIFAR10", "cifar100": "CIFAR100"}.get(dataset.lower(), dataset)
        source = getattr(datasets, name)(root="data", train=not test, download=True)

    images = Images(source, size)
    if test:
        return DataLoader(images, batch_size), source.classes

    train, val = random_split(images, [0.9, 0.1], generator=torch.Generator().manual_seed(42))
    return DataLoader(train, batch_size, shuffle=True), DataLoader(val, batch_size), source.classes
