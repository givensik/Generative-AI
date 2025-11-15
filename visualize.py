import torch
import matplotlib.pyplot as plt

from model import MNISTMLP
from utils import get_loaders, get_device


MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def visualize_samples(batch_size: int = 64, model_path: str = "mnist_mlp.pth"):
    device = get_device()
    _, test_loader = get_loaders(batch_size=batch_size)

    model = MNISTMLP().to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    samples = {}

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            for img, label, pred in zip(images, labels, preds):
                label_int = int(label.item())
                if label_int not in samples:
                    samples[label_int] = (img.cpu(), label_int, int(pred.item()))
                    if len(samples) == 10:
                        break
            if len(samples) == 10:
                break

    if len(samples) < 10:
        print("Could not find samples for all classes 0-9.")
        return

    ordered = [samples[i] for i in range(10)]

    fig, axes = plt.subplots(2, 5, figsize=(10, 4))

    for idx, ax in enumerate(axes.flat):
        img, label, pred = ordered[idx]
        img = img * MNIST_STD + MNIST_MEAN
        img = img.squeeze(0)
        img_np = img.numpy()

        ax.imshow(img_np, cmap="gray")
        ax.set_title(f"Label: {label}, Pred: {pred}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_samples()

