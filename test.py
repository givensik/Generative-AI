import torch
import torch.nn as nn

from model import MNISTMLP
from utils import get_loaders, get_device, accuracy


def test(batch_size: int = 64, model_path: str = "mnist_mlp.pth"):
    # gpu 확인
    device = get_device()

    # 데이터 로더
    _, test_loader = get_loaders(batch_size=batch_size)

    # 모델 가져오기
    model = MNISTMLP().to(device)

    # 모델 파라미터 로드
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    criterion = nn.CrossEntropyLoss()  # 손실함수

    # 테스트 관련 변수 초기화
    running_loss = 0.0
    correct_total = 0
    total_samples = 0

    # 테스트 수행
    with torch.no_grad():
        for images, labels in test_loader:
            # 이미지, 라벨 gpu에 복사
            images = images.to(device)
            labels = labels.to(device)

            # 순전파
            outputs = model(images)
            # 손실 계산
            loss = criterion(outputs, labels)
            # 통계 업데이트
            running_loss += loss.item() * images.size(0)
            correct_total += accuracy(outputs, labels)
            total_samples += labels.size(0)

    # 최종 통계 출력
    test_loss = running_loss / total_samples
    test_acc = correct_total / total_samples * 100.0
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.2f}%")


if __name__ == "__main__":
    test()

