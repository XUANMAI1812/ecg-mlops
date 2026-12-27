"""Tạo model phân loại ECG theo tên (dùng cho tham số --model)."""

from torch import nn

from ecg.data.labels import SUPERCLASSES
from ecg.models.cnn1d import ECG1DCNN
from ecg.models.resnet1d import ECGResNet1D

SUPPORTED_MODELS = ("cnn1d", "resnet1d")


def build_model(
    model_name: str,
    num_classes: int = len(SUPERCLASSES),
) -> nn.Module:
    """Tạo model theo tên trong SUPPORTED_MODELS (không phân biệt hoa thường)."""
    name = model_name.lower().strip()

    if name == "cnn1d":
        return ECG1DCNN(num_classes=num_classes)

    if name == "resnet1d":
        return ECGResNet1D(num_classes=num_classes)

    supported = ", ".join(SUPPORTED_MODELS)
    raise ValueError(
        f"Không hỗ trợ model '{model_name}'. Các model hỗ trợ: {supported}"
    )
