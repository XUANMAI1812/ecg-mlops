"""Dữ liệu và tracker giả dùng chung cho test train() và tinh chỉnh tham số."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import Dataset

from ecg.data.labels import SUPERCLASSES
from ecg.train.train import train


class FakeDataset(Dataset):
    """Dữ liệu giả cùng giao diện ECGDataset: (tín hiệu 12x1000, nhãn 5 lớp) + metadata."""

    def __init__(self, size: int, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.signals = torch.randn(size, 12, 1000, generator=generator)
        # Mỗi lớp có cả nhãn 0 và 1 để AUC xác định được.
        self.targets = torch.tensor(
            [
                [float((i + k) % 2) for k in range(len(SUPERCLASSES))]
                for i in range(size)
            ]
        )
        self.metadata = pd.DataFrame(
            {
                "diagnostic_superclass": [
                    [name for name, flag in zip(SUPERCLASSES, row) if flag]
                    for row in self.targets.tolist()
                ]
            }
        )

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.signals[index], self.targets[index]


class FakeTracker:
    """Ghi lại các lời gọi thay cho RunTracker, không cần MLflow."""

    run_id = "0" * 32

    def __init__(self) -> None:
        self.tags: dict = {}
        self.params: dict = {}
        self.epochs: list[int] = []
        self.summary: dict = {}
        self.artifacts: list[str] = []
        self.models = 0

    def set_tags(self, tags) -> None:
        self.tags.update(tags)

    def log_params(self, params) -> None:
        self.params.update(params)

    def log_epoch(self, epoch, metrics) -> None:
        self.epochs.append(epoch)

    def log_summary(self, metrics) -> None:
        self.summary.update(metrics)

    def log_artifact(self, path, artifact_dir=None) -> None:
        self.artifacts.append(Path(path).name)

    def log_model(self, model, input_shape) -> None:
        self.models += 1


@pytest.fixture
def make_args(tmp_path: Path):
    """Tham số train tối thiểu: CNN1D, batch 8, ghi kết quả vào thư mục tạm."""

    def _make(epochs: int = 2) -> argparse.Namespace:
        return argparse.Namespace(
            data_dir=str(tmp_path / "khong-co-du-lieu"),
            output_dir=str(tmp_path / "out"),
            model="cnn1d",
            epochs=epochs,
            batch_size=8,
            learning_rate=1e-3,
            seed=42,
            sample_n=None,
        )

    return _make


@pytest.fixture
def datasets() -> tuple[FakeDataset, FakeDataset]:
    """Tập train 32 và validation 16 bản ghi giả."""
    return FakeDataset(32, seed=1), FakeDataset(16, seed=2)


@pytest.fixture
def run_tuning_train():
    """Gọi train() như khi tinh chỉnh: không đánh giá fold 10, không log model."""

    def _run(args, datasets, **kwargs) -> tuple[dict, FakeTracker]:
        tracker = FakeTracker()
        summary = train(
            args,
            tracker,
            evaluate_test=False,
            log_model=False,
            datasets=datasets,
            **kwargs,
        )
        return summary, tracker

    return _run


@pytest.fixture
def fake_tracker() -> FakeTracker:
    return FakeTracker()
