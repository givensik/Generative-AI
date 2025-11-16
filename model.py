import torch.nn as nn


class MNISTMLP(nn.Module):
    def __init__(self, input_size: int = 28 * 28, hidden1: int = 256, hidden2: int = 128, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            # MLP 구조 정의 : Input -> Hidden1(256) -> Hidden2(128) -> Output
            nn.Linear(input_size, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x):
        # x: (N, 1, 28, 28) -> (N, 784)
        x = x.view(x.size(0), -1)
        return self.net(x)

