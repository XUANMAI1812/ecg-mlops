"""PyTorch Dataset cho bài toán phân loại đa nhãn trên PTB-XL.

Hai cách đọc tín hiệu:
- processed_dir=None: đọc WFDB thô và tiền xử lý từng bản ghi khi được gọi.
- processed_dir=<thư mục>: đọc tín hiệu đã tiền xử lý từ data/processed/fold_<k>.npz
  (stage DVC `preprocess`). Nhãn vẫn lấy từ metadata theo ecg_id.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ecg.data.labels import SUPERCLASSES, add_superclass_column
from ecg.data.load import (
    N_LEADS,
    RECORD_SECONDS,
    load_metadata,
    load_record,
    load_scp_statements,
    validate_signal,
)
from ecg.data.preprocess import preprocess_ecg

TARGET_RATE = 100  # tần số của dữ liệu đưa vào model (bản 100 Hz của PTB-XL)
N_SAMPLES = RECORD_SECONDS * TARGET_RATE


def processed_file(processed_dir: str | Path, fold: int) -> Path:
    """Đường dẫn file đã tiền xử lý của một fold."""
    return Path(processed_dir) / f"fold_{fold}.npz"


def serving_params() -> dict[str, float]:
    """Tham số preprocess_ecg mà serving dùng (giá trị mặc định của hàm)."""
    defaults = inspect.signature(preprocess_ecg).parameters
    params = {name: defaults[name].default for name in ("lowcut", "highcut", "order")}
    return {"sampling_rate": TARGET_RATE, **params}


class ECGDataset(Dataset):
    """Trả về (tín hiệu (12, 1000) float32, nhãn (5,) float32) cho từng bản ghi."""

    def __init__(
        self,
        data_dir: str | Path,
        folds: tuple[int, ...],
        sampling_rate: int = 100,
        sample_n: int | None = None,
        seed: int = 42,
        processed_dir: str | Path | None = None,
    ) -> None:
        if sampling_rate not in (100, 500):
            raise ValueError("sampling_rate phải là 100 hoặc 500")
        if processed_dir is not None and sampling_rate != 100:
            raise ValueError("Dữ liệu processed chỉ có bản sampling_rate=100")
        if sample_n is not None and sample_n < 1:
            raise ValueError("sample_n phải >= 1")
        if not folds or any(fold not in range(1, 11) for fold in folds):
            raise ValueError("folds phải chứa các giá trị từ 1 đến 10")

        self.data_dir = Path(data_dir)
        self.sampling_rate = sampling_rate
        self.filename_column = "filename_lr" if sampling_rate == 100 else "filename_hr"

        metadata = load_metadata(self.data_dir)
        statements = load_scp_statements(self.data_dir)
        metadata = add_superclass_column(metadata, statements)

        self.metadata = metadata[metadata["strat_fold"].isin(folds)].copy()

        if self.metadata.empty:
            raise ValueError(f"Không có bản ghi cho folds={folds}")

        # Tập mẫu nhỏ: chọn ngẫu nhiên theo seed trong chính các fold đã chọn,
        # giữ thứ tự ecg_id để lần chạy sau lấy đúng các bản ghi đó.
        if sample_n is not None and sample_n < len(self.metadata):
            self.metadata = self.metadata.sample(
                n=sample_n, random_state=seed
            ).sort_index()

        self.label_to_index = {name: index for index, name in enumerate(SUPERCLASSES)}

        self.processed_dir = Path(processed_dir) if processed_dir is not None else None
        self.signals: np.ndarray | None = None
        if self.processed_dir is not None:
            self.signals = self._load_processed(self.processed_dir)

    def _load_processed(self, processed_dir: Path) -> np.ndarray:
        """Lấy tín hiệu của đúng các bản ghi trong self.metadata, theo cùng thứ tự."""
        expected = serving_params()
        wanted = self.metadata.index.to_numpy(dtype=np.int64)
        result = np.empty((len(wanted), N_LEADS, N_SAMPLES), dtype=np.float32)
        filled = np.zeros(len(wanted), dtype=bool)
        position_of = {int(ecg_id): i for i, ecg_id in enumerate(wanted)}

        for fold in sorted(int(f) for f in self.metadata["strat_fold"].unique()):
            path = processed_file(processed_dir, fold)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Không thấy {path}; chạy dvc pull hoặc dvc repro preprocess"
                )
            with np.load(path, allow_pickle=False) as data:
                for name, value in expected.items():
                    if name not in data.files:
                        raise ValueError(
                            f"{path} thiếu {name}; chạy lại dvc repro preprocess"
                        )
                    if float(data[name]) != float(value):
                        raise ValueError(
                            f"{path}: {name}={float(data[name])}, preprocess_ecg dùng "
                            f"{value}; params.yaml phải trùng với serving"
                        )
                signals = data["signals"]
                ecg_ids = data["ecg_ids"]
            if signals.shape != (len(ecg_ids), N_LEADS, N_SAMPLES):
                raise ValueError(f"{path}: shape signals không hợp lệ: {signals.shape}")
            if signals.dtype != np.float32:
                raise ValueError(f"{path}: dtype phải là float32, nhận {signals.dtype}")
            for source, ecg_id in enumerate(ecg_ids):
                target = position_of.get(int(ecg_id))
                if target is not None:
                    result[target] = signals[source]
                    filled[target] = True

        if not filled.all():
            missing = wanted[~filled]
            raise ValueError(
                f"{processed_dir} thiếu {len(missing)} bản ghi (ví dụ ecg_id "
                f"{missing[0]}); chạy lại dvc repro preprocess"
            )
        return result

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.metadata.iloc[index]

        if self.signals is not None:
            signal = self.signals[index].copy()
        else:
            raw, fields = load_record(self.data_dir, row[self.filename_column])
            validate_signal(raw, fields, self.sampling_rate)
            signal = preprocess_ecg(
                raw,
                original_rate=self.sampling_rate,
                target_rate=TARGET_RATE,
            )
            # (time, leads) -> (leads, time)
            signal = np.ascontiguousarray(signal.T, dtype=np.float32)

        target = np.zeros(len(SUPERCLASSES), dtype=np.float32)
        for label in row["diagnostic_superclass"]:
            target[self.label_to_index[label]] = 1.0

        return torch.from_numpy(signal), torch.from_numpy(target)
