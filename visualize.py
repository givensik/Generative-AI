import torch
import matplotlib.pyplot as plt

from model import MNISTMLP
from utils import get_loaders, get_device


MNIST_MEAN = 0.1307 # 평균 값
MNIST_STD = 0.3081 # 표준편차 값


def visualize_samples(batch_size: int = 64, model_path: str = "mnist_mlp.pth"):
    # gpu 확인
    device = get_device()
    _, test_loader = get_loaders(batch_size=batch_size) # 테스트 데이터 로더


    model = MNISTMLP().to(device) # 모델 생성 및 GPU 할당
    state_dict = torch.load(model_path, map_location=device) # 모델 파라미터 로드
    model.load_state_dict(state_dict) # 모델에 파라미터 할당
    model.eval() # 평가 모드 전환

    samples = {} # 샘플 저장하기 위한 딕셔너리

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device) # 이미지 gpu에 복사
            labels = labels.to(device) # 라벨 gpu에 복사

            outputs = model(images) # 모델에 이미지 입력하여 출력 계산
            preds = outputs.argmax(dim=1) # 예측 결과 계산

            for img, label, pred in zip(images, labels, preds):
                # 샘플 저장
                label_int = int(label.item())
                if label_int not in samples:
                    samples[label_int] = (img.cpu(), label_int, int(pred.item()))
                    if len(samples) == 10:
                        break
            if len(samples) == 10:
                break

    if len(samples) < 10:
        print("샘플 10개 다 못찾음")
        return

    # 샘플을 라벨 순서대로 정렬
    ordered = list(samples.values())

    # 시각화
    fig, axes = plt.subplots(2, 5, figsize=(10, 4)) # 2행 5열 생성

    # 각 샘플 시각화
    for idx, ax in enumerate(axes.flat):
        img, label, pred = ordered[idx]
        img = img * MNIST_STD + MNIST_MEAN
        img = img.squeeze(0) # 채널 차원 제거
        img_np = img.numpy()

        ax.imshow(img_np, cmap="gray")
        ax.set_title(f"Label: {label}, Pred: {pred}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_samples()

