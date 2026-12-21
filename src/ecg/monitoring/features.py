"""Đặc trưng tín hiệu mỗi bản ghi, dùng làm cột cho báo cáo drift.

Model nhận tín hiệu đã lọc 0,5-40 Hz và z-score từng đạo trình, nên biên độ sau tiền
xử lý luôn gần 1 và không dùng làm đặc trưng. Các đặc trưng dưới đây đo hình dạng và
phổ của tín hiệu model nhận; riêng baseline_ratio đo trên tín hiệu mV gốc (trước lọc)
để thấy được trôi đường nền, thứ mà bộ lọc thông cao đã chặn.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis

FEATURE_COLUMNS = (
    "hf_ratio",
    "lf_ratio",
    "diff_std",
    "kurtosis",
    "zero_cross_rate",
    "baseline_ratio",
)

EPS = 1e-12


def _band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float):
    """Tổng công suất trong [low, high) Hz cho từng đạo trình; psd shape (leads, freqs)."""
    mask = (freqs >= low) & (freqs < high)
    return psd[:, mask].sum(axis=1)


def signal_features(
    processed: np.ndarray, raw_mv: np.ndarray, sampling_rate: int = 100
) -> dict[str, float]:
    """Tính đặc trưng của một bản ghi.

    processed: tín hiệu model nhận, shape (12, số mẫu), đã lọc và z-score.
    raw_mv: tín hiệu gốc đơn vị mV, shape (số mẫu, 12), trước khi lọc.
    Mỗi đặc trưng là trung bình của 12 đạo trình.
    """
    processed = np.asarray(processed, dtype=np.float64)
    raw = np.asarray(raw_mv, dtype=np.float64).T
    if processed.ndim != 2 or raw.shape != processed.shape:
        raise ValueError(
            f"processed (leads, samples) và raw_mv (samples, leads) phải cùng kích "
            f"thước, nhận {processed.shape} và {np.asarray(raw_mv).shape}"
        )
    n_samples = processed.shape[1]
    duration_s = n_samples / sampling_rate

    # Welch 256 mẫu (2,56 s ở 100 Hz): độ phân giải khoảng 0,4 Hz, đủ cho các dải 0,5-40 Hz.
    freqs, psd = welch(
        processed, fs=sampling_rate, nperseg=min(256, n_samples), axis=-1
    )
    total = _band_power(freqs, psd, 0.5, 40.0) + EPS
    hf_ratio = _band_power(freqs, psd, 15.0, 40.0) / total
    lf_ratio = _band_power(freqs, psd, 0.5, 5.0) / total

    diff_std = np.diff(processed, axis=-1).std(axis=-1)
    kurt = kurtosis(processed, axis=-1, fisher=True, bias=True)
    centered = processed - processed.mean(axis=-1, keepdims=True)
    crossings = (np.diff(np.signbit(centered), axis=-1)).sum(axis=-1) / duration_s

    # Cả bản ghi một đoạn (0,1 Hz mỗi bin ở 10 s) để tách được phần dưới 0,5 Hz.
    raw_freqs, raw_psd = welch(raw, fs=sampling_rate, nperseg=n_samples, axis=-1)
    raw_total = raw_psd[:, raw_freqs > 0].sum(axis=1) + EPS
    baseline_ratio = _band_power(raw_freqs, raw_psd, EPS, 0.5) / raw_total

    values = {
        "hf_ratio": hf_ratio,
        "lf_ratio": lf_ratio,
        "diff_std": diff_std,
        "kurtosis": np.nan_to_num(kurt, nan=0.0),
        "zero_cross_rate": crossings,
        "baseline_ratio": baseline_ratio,
    }
    return {name: float(np.mean(values[name])) for name in FEATURE_COLUMNS}
