import torch
import torch.nn as nn
from torch.optim import Adam

from model import MNISTMLP
from utils import get_loaders, get_device, accuracy


def train(num_epochs: int = 20, batch_size: int = 64, lr: float = 1e-3, model_path: str = "mnist_mlp.pth"):
    device = get_device()
    train_loader, _ = get_loaders(batch_size=batch_size)

    model = MNISTMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        correct_total = 0
        sample_count = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct_total += accuracy(outputs, labels)
            sample_count += labels.size(0)

        epoch_loss = running_loss / sample_count
        epoch_acc = correct_total / sample_count * 100.0
        print(f"Epoch [{epoch}/{num_epochs}] - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")

    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    train()

