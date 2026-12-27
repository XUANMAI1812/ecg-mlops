"""1D-CNN (mô hình cơ sở) cho phân loại ECG đa nhãn."""

import torch
from torch import nn

from ecg.data.labels import SUPERCLASSES
from ecg.data.load import N_LEADS

NUM_CLASSES = len(SUPERCLASSES)


class ECG1DCNN(nn.Module):
    """1D-CNN gọn nhẹ cho tín hiệu 12 đạo trình, 10 giây.

    3 khối tích chập (Conv1d, BatchNorm, ReLU), pooling trung bình toàn cục, rồi
    Dropout và một lớp tuyến tính ra 5 logits.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(N_LEADS, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về logits (chưa qua sigmoid), shape [batch_size, num_classes]."""
        if x.ndim != 3:
            raise ValueError(
                f"Đầu vào phải có shape [batch_size, {N_LEADS}, time_steps], "
                f"nhận {tuple(x.shape)}"
            )

        if x.shape[1] != N_LEADS:
            raise ValueError(f"Cần {N_LEADS} đạo trình, nhận {x.shape[1]}")

        return self.classifier(self.features(x))
