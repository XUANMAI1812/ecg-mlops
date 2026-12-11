
"""PyTorch Dataset for preprocessed multi-label PTB-XL data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ecg.data.labels import SUPERCLASSES, add_superclass_column
from ecg.data.load import load_metadata, load_scp_statements


class ECGDataset(Dataset):
    """Load preprocessed ECG records from fold-specific NPZ files."""

    def __init__(
        self,
        data_dir: str | Path,
        folds: tuple[int, ...],
        sampling_rate: int = 100,
        sample_n: int | None = None,
        seed: int = 42,
        processed_dir: str | Path | None = None,
    ) -> None:
        if sampling_rate != 100:
            raise ValueError(
                "Processed PTB-XL hiện chỉ hỗ trợ sampling_rate=100"
            )
        if sample_n is not None and sample_n < 1:
            raise ValueError("sample_n phải >= 1")
        if not folds or any(fold not in range(1, 11) for fold in folds):
            raise ValueError("folds phải chứa các giá trị từ 1 đến 10")

        self.data_dir = Path(data_dir)

        # data/raw/ptb-xl -> data/processed
        self.processed_dir = (
            Path(processed_dir)
            if processed_dir is not None
            else self.data_dir.parents[1] / "processed"
        )

        # Cache giữ tất cả fold đã tải, tránh giải nén NPZ lặp lại
        # khi DataLoader xáo trộn dữ liệu.
        self._fold_cache: dict[
            int, tuple[np.ndarray, dict[int, int]]
        ] = {}

        metadata = load_metadata(self.data_dir)
        statements = load_scp_statements(self.data_dir)
        metadata = add_superclass_column(metadata, statements)

        self.metadata = metadata[
            metadata["strat_fold"].isin(folds)
        ].copy()

        if self.metadata.empty:
            raise ValueError(f"Không có bản ghi cho folds={folds}")

        if sample_n is not None and sample_n < len(self.metadata):
            self.metadata = self.metadata.sample(
                n=sample_n, random_state=seed
            ).sort_index()

        self.label_to_index = {
            name: index for index, name in enumerate(SUPERCLASSES)
        }

        # Kiểm tra các file processed cần thiết.
        for fold in folds:
            path = self.processed_dir / f"fold_{fold}.npz"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Không tìm thấy dữ liệu processed: {path}"
                )

        self._ecg_id_to_fold = self.metadata["strat_fold"].to_dict()

    def __len__(self) -> int:
        return len(self.metadata)

    def _load_fold(
        self, fold: int
    ) -> tuple[np.ndarray, dict[int, int]]:
        """Load one fold once and cache it."""
        if fold in self._fold_cache:
            return self._fold_cache[fold]

        path = self.processed_dir / f"fold_{fold}.npz"

        with np.load(path, allow_pickle=False) as data:
            signals = data["signals"]
            ecg_ids = data["ecg_ids"]

        if signals.shape != (len(ecg_ids), 12, 1000):
            raise ValueError(
                f"Fold {fold}: shape signals không hợp lệ: {signals.shape}"
            )

        if signals.dtype != np.float32:
            raise ValueError(
                f"Fold {fold}: dtype phải là float32, "
                f"nhận được {signals.dtype}"
            )

        if len(np.unique(ecg_ids)) != len(ecg_ids):
            raise ValueError(f"Fold {fold}: ecg_ids bị trùng")

        id_to_position = {
            int(ecg_id): position
            for position, ecg_id in enumerate(ecg_ids)
        }

        result = (signals, id_to_position)
        self._fold_cache[fold] = result

        return result

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.metadata.iloc[index]
        ecg_id = int(self.metadata.index[index])
        fold = int(self._ecg_id_to_fold[ecg_id])

        signals, id_to_position = self._load_fold(fold)

        if ecg_id not in id_to_position:
            raise KeyError(
                f"ECG ID {ecg_id} không tồn tại trong processed fold {fold}"
            )

        signal = np.array(
            signals[id_to_position[ecg_id]],
            dtype=np.float32,
            copy=True,
        )

        target = np.zeros(len(SUPERCLASSES), dtype=np.float32)

        for label in row["diagnostic_superclass"]:
            target[self.label_to_index[label]] = 1.0

        return torch.from_numpy(signal), torch.from_numpy(target)
