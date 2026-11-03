import torch 
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, random_split
from vit_arch import ViTClassifier
from data_loader import get_data_loaders
from vis import create_experiment_dir, plot_training_metrics

full_train_loader, test_loader = get_data_loaders("CIFAR10")

# Hold out 20% of the official training set for validation.
# Split samples, rather than batches; leave the official test set separate.
val_size = int(0.2 * len(full_train_loader.dataset))
train_size = len(full_train_loader.dataset) - val_size
train_dataset, val_dataset = random_split(
    full_train_loader.dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42),
)
loader_options = {
    "batch_size": full_train_loader.batch_size,
    "num_workers": full_train_loader.num_workers,
    "pin_memory": full_train_loader.pin_memory,
}
train_loader = DataLoader(
    train_dataset, shuffle=True,
    generator=torch.Generator().manual_seed(42), **loader_options,
)
val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

epoch = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model = ViTClassifier(l=2,d=256,num_heads=4,cls=10).to(device)
optimizer = optim.AdamW(model.parameters(),lr = 0.01,weight_decay=0.001)
criterion = nn.CrossEntropyLoss()

def train(epochs = epoch, resume=False):
    if resume and Path("model.pt").is_file():
        model.load_state_dict(
            torch.load("model.pt", map_location=device, weights_only=True)
        )
        print("Loaded model weights from model.pt")

    experiment_dir = create_experiment_dir()
    print(f"Training plots: {experiment_dir}")
    best_acc = -10e8
    train_loss = []
    val_loss = []
    val_acc = []
    train_acc = []
    

    for epoch in range(1, epochs + 1):
        model.train()
        running_t_loss = 0.0
        running_t_acc = 0.0
        cnt = 0

        for x,y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logit = model(x)
            loss = criterion(logit,y)
            running_t_loss += loss.item() * y.size(0)
            loss.backward()
            optimizer.step()
            running_t_acc += (y == torch.argmax(logit,dim=-1)).sum().item()
            cnt += y.size(0)
        epoch_loss = running_t_loss / cnt
        train_loss.append(epoch_loss)
        epoch_acc = running_t_acc / cnt
        train_acc.append(epoch_acc)

        print(f"{epoch} train loss:", epoch_loss)
        print(f"{epoch} train acc:", epoch_acc)
        model.eval()
        running_v_loss = 0.0
        running_v_acc = 0.0
        cnt_v = 0
        for x_val,y_val in val_loader:
            x_val = x_val.to(device, non_blocking=True)
            y_val = y_val.to(device, non_blocking=True)
            with torch.no_grad():
                logit_val = model(x_val)
                loss_val = criterion(logit_val, y_val)
            running_v_loss += loss_val.item() * y_val.size(0)
            running_v_acc += (y_val == logit_val.argmax(dim=-1)).sum().item()
            cnt_v += y_val.size(0)
        epoch_loss_v = running_v_loss / cnt_v
        val_loss.append(epoch_loss_v)
        epoch_acc_v = running_v_acc / cnt_v
        val_acc.append(epoch_acc_v)
        print(f"{epoch} val loss:", epoch_loss_v)
        print(f"{epoch} val acc:", epoch_acc_v)

        if epoch_acc_v > best_acc:
            best_acc = epoch_acc_v
            torch.save(model.state_dict(), "model.pt")

        plot_training_metrics(train_loss, val_loss, train_acc, val_acc, experiment_dir)
def test(checkpoint_path="model.pt"):
    test_model = ViTClassifier(l=2, d=256, num_heads=4, cls=10).to(device)
    test_model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    test_model.eval()
    test_criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for x_t, y_t in test_loader:
            x_t = x_t.to(device, non_blocking=True)
            y_t = y_t.to(device, non_blocking=True)
            logit_t = test_model(x_t)
            total_loss += test_criterion(logit_t, y_t).item()
            total_correct += (logit_t.argmax(dim=-1) == y_t).sum().item()
            total_samples += y_t.size(0)

    if total_samples == 0:
        raise ValueError("The test loader contains no samples.")
    test_loss = total_loss / total_samples
    test_acc = total_correct / total_samples
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.2%} ({total_correct}/{total_samples})")
    return test_loss, test_acc


if __name__ == "__main__":
    train(50,resume=True)




        



        



