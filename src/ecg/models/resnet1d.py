"""ResNet1D cho phân loại ECG đa nhãn."""

import torch
from torch import nn

from ecg.data.labels import SUPERCLASSES
from ecg.data.load import N_LEADS

NUM_CLASSES = len(SUPERCLASSES)


class ResidualBlock1D(nn.Module):
    """Khối residual cơ bản: 2 lớp Conv1d (kernel 7) cộng nhánh tắt.

    Nhánh tắt dùng Conv1d 1x1 khi đổi số kênh hoặc stride, ngược lại giữ nguyên đầu vào.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=7,
            stride=stride,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=7,
            stride=1,
            padding=3,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        return self.relu(out)


class ECGResNet1D(nn.Module):
    """ResNet1D cỡ vừa cho ECG 12 đạo trình: stem, 3 tầng x 2 khối residual (32, 64,
    128 kênh), pooling trung bình toàn cục, lớp tuyến tính ra 5 logits.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(
                N_LEADS,
                32,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.stage1 = self._make_stage(32, 32, num_blocks=2, stride=1)
        self.stage2 = self._make_stage(32, 64, num_blocks=2, stride=2)
        self.stage3 = self._make_stage(64, 128, num_blocks=2, stride=2)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        layers = [
            ResidualBlock1D(
                in_channels,
                out_channels,
                stride=stride,
            )
        ]

        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về logits (chưa qua sigmoid), shape [batch_size, num_classes]."""
        if x.ndim != 3:
            raise ValueError(
                f"Đầu vào phải có shape [batch_size, {N_LEADS}, time_steps], "
                f"nhận {tuple(x.shape)}"
            )

        if x.shape[1] != N_LEADS:
            raise ValueError(f"Cần {N_LEADS} đạo trình, nhận {x.shape[1]}")

        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)

        return self.classifier(x)
