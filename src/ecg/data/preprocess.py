"""Tiền xử lý tín hiệu ECG: lọc thông dải, đổi tần số lấy mẫu, chuẩn hoá z-score.

Train, tạo dữ liệu DVC và serving cùng gọi preprocess_ecg để tín hiệu được xử lý
giống hệt nhau.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def filter_ecg(
    signal: np.ndarray,
    sampling_rate: int,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Lọc thông dải Butterworth, lọc hai chiều nên không lệch pha.

    Bỏ trôi đường nền (dưới lowcut) và nhiễu tần số cao, gồm cả nhiễu điện lưới
    50/60 Hz (trên highcut). Shape vào và ra: (số mẫu, số đạo trình).
    """
    signal = _validate_signal(signal, sampling_rate)

    if not 0 < lowcut < highcut < sampling_rate / 2:
        raise ValueError("Cần 0 < lowcut < highcut < Nyquist frequency")
    if order < 1:
        raise ValueError("order phải >= 1")

    sos = butter(
        order,
        [lowcut, highcut],
        btype="bandpass",
        fs=sampling_rate,
        output="sos",
    )
    return sosfiltfilt(sos, signal, axis=0)


def resample_ecg(
    signal: np.ndarray,
    original_rate: int,
    target_rate: int = 100,
) -> np.ndarray:
    """Đổi tần số lấy mẫu, giữ nguyên số đạo trình."""
    signal = _validate_signal(signal, original_rate)

    if target_rate <= 0:
        raise ValueError("target_rate phải > 0")

    ratio = Fraction(target_rate, original_rate)
    result = resample_poly(
        signal,
        up=ratio.numerator,
        down=ratio.denominator,
        axis=0,
    )
    return result.astype(np.float64, copy=False)


def normalize_ecg(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Chuẩn hoá z-score riêng từng đạo trình theo trục thời gian.

    Đạo trình gần như phẳng (độ lệch chuẩn < eps) chỉ bị trừ trung bình.
    """
    signal = _validate_signal(signal, sampling_rate=None)

    if eps <= 0:
        raise ValueError("eps phải > 0")

    mean = signal.mean(axis=0, keepdims=True)
    std = signal.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)

    return (signal - mean) / std


def preprocess_ecg(
    signal: np.ndarray,
    original_rate: int,
    target_rate: int = 100,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Lọc, đổi tần số rồi chuẩn hoá một bản ghi; shape (số mẫu, số đạo trình)."""
    signal = _validate_signal(signal, original_rate)

    filtered = filter_ecg(
        signal,
        sampling_rate=original_rate,
        lowcut=lowcut,
        highcut=highcut,
        order=order,
    )
    resampled = resample_ecg(filtered, original_rate, target_rate)
    return normalize_ecg(resampled)


def _validate_signal(
    signal: np.ndarray,
    sampling_rate: int | None,
) -> np.ndarray:
    """Kiểm tra shape, giá trị hữu hạn và tần số lấy mẫu; trả về mảng float64."""
    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 2 or signal.shape[0] < 2 or signal.shape[1] < 1:
        raise ValueError("signal phải có shape (samples, leads)")
    if not np.isfinite(signal).all():
        raise ValueError("signal chứa NaN hoặc Inf")
    if sampling_rate is not None and sampling_rate <= 0:
        raise ValueError("sampling_rate phải > 0")

    return signal
