import torch
import torch.nn as nn
from torch.optim import Adam

from model import MNISTMLP
from utils import get_loaders, get_device, accuracy


def train(num_epochs: int = 20, batch_size: int = 64, lr: float = 1e-3, model_path: str = "mnist_mlp.pth"):
    # gpu 확인
    device = get_device()
    # 데이터 로드
    train_loader, _ = get_loaders(batch_size=batch_size)

    # 모델, 손실함수, 옵티마이저 정의
    model = MNISTMLP().to(device) # 모델
    criterion = nn.CrossEntropyLoss() # 손실함수
    optimizer = Adam(model.parameters(), lr=lr) # 옵티마이저

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        correct_total = 0
        sample_count = 0

        for images, labels in train_loader:
            images = images.to(device) # gpu에 이미지 복사
            labels = labels.to(device) # gpu에 라벨 복사

            optimizer.zero_grad() # 기울기 초기화

            # 순전파 + 역전파 + 가중치 업데이트
            outputs = model(images) # 순전파
            loss = criterion(outputs, labels) # 손실 계산
            loss.backward() # 역전파
            optimizer.step() # 가중치 업데이트

            # 통계 업데이트
            running_loss += loss.item() * images.size(0)
            correct_total += accuracy(outputs, labels)
            sample_count += labels.size(0)
        # 에폭별 통계 출력
        epoch_loss = running_loss / sample_count
        epoch_acc = correct_total / sample_count * 100.0
        print(f"Epoch [{epoch}/{num_epochs}] - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")

    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    train()

