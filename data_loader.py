
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


DATASETS = {
    "MNIST": datasets.MNIST,
    "FASHIONMNIST": datasets.FashionMNIST,
    "CIFAR10": datasets.CIFAR10,
    "CIFAR100": datasets.CIFAR100,
}
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data"

# Python archive, containing both training and test data:
# https://www.cs.toronto.edu/~kriz/cifar.html
# About 170.5 MB (decimal), or 0.159 GiB; excludes protocol overhead/retries
# and installing dependencies. Valid cached data needs no further download.
CIFAR10_DOWNLOAD_BYTES = 170_498_071


def get_data_loaders(
    dataset_name: str = "CIFAR10",
    root: str | Path = DEFAULT_DATA_ROOT,
    batch_size: int = 8,
    num_workers: int = 0,
    download: bool = True,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    name = dataset_name.upper().replace("-", "").replace("_", "")
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset_name!r}. Choose: {', '.join(DATASETS)}")
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive; num_workers must be >= 0")

    transform = transforms.ToTensor()
    dataset_class = DATASETS[name]
    train_dataset = dataset_class(root=root, train=True, transform=transform, download=download)
    test_dataset = dataset_class(root=root, train=False, transform=transform, download=download)
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **loader_options,
    )
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)
    return train_loader, test_loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="CIFAR10", help="MNIST, FashionMNIST, CIFAR10, CIFAR100")
    parser.add_argument("--root", default=str(DEFAULT_DATA_ROOT), help="Download/cache directory (default: repo/data)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-download", action="store_true", help="Use existing local data only")
    parser.add_argument("--estimate-only", action="store_true", help="Print download information and exit")
    args = parser.parse_args()
    name = args.dataset.upper().replace("-", "").replace("_", "")
    if name not in DATASETS:
        parser.error(f"Choose a dataset from: {', '.join(DATASETS)}")
    if name == "CIFAR10":
        print(f"CIFAR10 initial download: approximately {CIFAR10_DOWNLOAD_BYTES / 2**30:.3f} GiB "
              "(170.5 MB), including train and test sets. Valid cached data: 0 GiB.")
    elif args.estimate_only:
        print(f"Download estimate is not provided for {args.dataset}.")
    if args.estimate_only:
        return
    train_loader, test_loader = get_data_loaders(
        dataset_name=args.dataset,
        root=args.root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=not args.no_download,
        seed=args.seed,
    )
    print(f"Prepared {len(train_loader.dataset)} training and {len(test_loader.dataset)} test images.")
    print(f"Cache directory: {Path(args.root).resolve()}")
    print(f"Input shape: (batch, {', '.join(map(str, train_loader.dataset[0][0].shape))}); "
          f"classes: {len(train_loader.dataset.classes)}")


if __name__ == "__main__":
    main()
