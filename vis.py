"""Save training and validation curves without opening a plot window."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


DEFAULT_PLOT_ROOT = Path(__file__).resolve().parent / "visualize" / "train_plots"


def create_experiment_dir(root: str | Path = DEFAULT_PLOT_ROOT) -> Path:
    """Reserve exp1, exp2, ... without overwriting an existing run."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(path.name[3:]) for path in root.iterdir()
        if path.name.startswith("exp") and path.name[3:].isdigit()
    ]
    number = max(numbers, default=0) + 1
    while True:
        experiment_dir = root / f"exp{number}"
        try:
            experiment_dir.mkdir()
        except FileExistsError:
            number += 1
        else:
            return experiment_dir


def plot_training_metrics(train_loss, val_loss, train_acc, val_acc, output_dir) -> Path:
    """Plot four equally sized histories; accuracies must be fractions in [0, 1]."""
    if not (len(train_loss) == len(val_loss) == len(train_acc) == len(val_acc)):
        raise ValueError("All four metric histories must have the same length.")
    if not len(train_loss):
        raise ValueError("Metric histories must contain at least one epoch.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(12, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    loss_axis, acc_axis = figure.subplots(1, 2)
    epochs = range(1, len(train_loss) + 1)
    for axis, training, validation, title, ylabel in (
        (loss_axis, train_loss, val_loss, "Loss", "Cross-entropy loss"),
        (acc_axis, train_acc, val_acc, "Accuracy", "Accuracy"),
    ):
        axis.plot(epochs, training, label="Train", marker="o")
        axis.plot(epochs, validation, label="Validation", marker="o")
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(True, alpha=0.3)
        axis.legend()
    acc_axis.set_ylim(0, 1)
    figure.suptitle(output_dir.name)
    output_path = output_dir / "training_curves.png"
    figure.savefig(output_path, dpi=150)
    return output_path
