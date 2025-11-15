import torch
import torch.nn as nn

from model import MNISTMLP
from utils import get_loaders, get_device, accuracy


def test(batch_size: int = 64, model_path: str = "mnist_mlp.pth"):
    device = get_device()
    _, test_loader = get_loaders(batch_size=batch_size)

    model = MNISTMLP().to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0
    correct_total = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            correct_total += accuracy(outputs, labels)
            total_samples += labels.size(0)

    test_loss = running_loss / total_samples
    test_acc = correct_total / total_samples * 100.0
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.2f}%")


if __name__ == "__main__":
    test()

