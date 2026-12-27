"""Tạo tập dữ liệu drift có kiểm soát từ PTB-XL (bản 100 Hz).

Mỗi bản ghi được đọc từ WFDB gốc (mV). Một phần bản ghi (--fraction, chọn theo --seed)
bị thêm nhiễu theo kịch bản, rồi tất cả đi qua preprocess_ecg như lúc train và serving.
Kịch bản:
- none: không thêm gì (tập tham chiếu và tập đối chứng).
- gaussian: nhiễu Gaussian trắng, đặt theo SNR (dB) riêng từng đạo trình.
- baseline: trôi đường nền, sóng sin tần số thấp (bộ lọc thông cao 0,5 Hz chặn phần lớn).

Đầu ra trong --output-dir, mỗi fold:
- fold_<k>.npz: cùng schema với data/processed (signals, ecg_ids, sampling_rate, lowcut,
  highcut, order), cộng mảng drifted (bản ghi nào bị thêm nhiễu). Dùng được với
  --processed-dir của train/evaluate.
- features_fold_<k>.csv: ecg_id, drifted và các cột trong features.FEATURE_COLUMNS.
- wfdb/: --wfdb-samples bản ghi đã thêm nhiễu dạng .dat + .hea để gửi qua /predict.
- drift_set.json: tham số đã dùng.

Ví dụ (từ gốc repo, venv đã kích hoạt):
    PYTHONPATH=src python -m ecg.monitoring.make_drift_set --scenario none \
        --folds 9 10 --output-dir data/drift/clean
    PYTHONPATH=src python -m ecg.monitoring.make_drift_set --scenario gaussian \
        --snr-db 10 --fraction 0.5 --folds 10 --output-dir data/drift/gaussian-snr10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from ecg.data.dataset import N_LEADS, N_SAMPLES, TARGET_RATE, serving_params
from ecg.data.load import load_metadata, load_validated_record
from ecg.data.preprocess import preprocess_ecg
from ecg.monitoring.features import FEATURE_COLUMNS, signal_features

SCENARIOS = ("none", "gaussian", "baseline")
# PTB-XL bản 100 Hz ghi định dạng 16, gain 1000 đơn vị ADC/mV, baseline 0.
WFDB_GAIN = 1000.0


def select_drifted(n: int, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Chọn đúng round(n * fraction) bản ghi để thêm nhiễu; trả mảng bool độ dài n."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction phải trong [0, 1]")
    mask = np.zeros(n, dtype=bool)
    k = round(n * fraction)
    if k:
        mask[rng.choice(n, size=k, replace=False)] = True
    return mask


def add_gaussian_noise(
    signal: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Thêm nhiễu trắng sao cho SNR của từng đạo trình bằng snr_db.

    signal shape (số mẫu, đạo trình), đơn vị mV. Công suất tín hiệu là phương sai của
    đạo trình (đã trừ trung bình); đạo trình phẳng (phương sai 0) không thêm nhiễu.
    """
    power = signal.var(axis=0)
    noise_std = np.sqrt(power / (10.0 ** (snr_db / 10.0)))
    return signal + rng.standard_normal(signal.shape) * noise_std


def add_baseline_wander(
    signal: np.ndarray,
    sampling_rate: int,
    amplitude_mv: float,
    freq_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Cộng sóng sin amplitude_mv * sin(2*pi*freq_hz*t + pha), pha ngẫu nhiên mỗi đạo trình."""
    t = np.arange(signal.shape[0]) / sampling_rate
    phase = rng.uniform(0.0, 2.0 * np.pi, size=signal.shape[1])
    return signal + amplitude_mv * np.sin(2.0 * np.pi * freq_hz * t[:, None] + phase)


def apply_scenario(
    signal: np.ndarray, args: argparse.Namespace, rng: np.random.Generator
) -> np.ndarray:
    """Thêm nhiễu theo kịch bản đã chọn; kịch bản none trả lại tín hiệu gốc."""
    if args.scenario == "gaussian":
        return add_gaussian_noise(signal, args.snr_db, rng)
    if args.scenario == "baseline":
        return add_baseline_wander(
            signal, TARGET_RATE, args.amplitude_mv, args.freq_hz, rng
        )
    return signal


def write_wfdb(path_dir: Path, name: str, signal: np.ndarray, sig_name: list) -> None:
    """Ghi bản ghi (số mẫu, 12) mV thành .dat + .hea định dạng 16, giống PTB-XL."""
    path_dir.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        name,
        fs=TARGET_RATE,
        units=["mV"] * N_LEADS,
        sig_name=list(sig_name),
        p_signal=signal,
        fmt=["16"] * N_LEADS,
        adc_gain=[WFDB_GAIN] * N_LEADS,
        baseline=[0] * N_LEADS,
        write_dir=str(path_dir),
    )


def make_fold(
    metadata: pd.DataFrame,
    fold: int,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> int:
    """Tạo tập drift cho một fold; trả về số bản ghi bị thêm nhiễu."""
    fold_meta = metadata.loc[metadata["strat_fold"] == fold]
    if fold_meta.empty:
        raise ValueError(f"Fold {fold} không có bản ghi nào")

    params = serving_params()
    drifted = select_drifted(len(fold_meta), args.fraction, rng)
    if args.scenario == "none":
        drifted[:] = False
    signals = np.empty((len(fold_meta), N_LEADS, N_SAMPLES), dtype=np.float32)
    ecg_ids = fold_meta.index.to_numpy(dtype=np.int64)
    rows = []
    n_wfdb = 0

    for position, (ecg_id, row) in enumerate(fold_meta.iterrows()):
        raw, fields = load_validated_record(
            args.raw_dir, row["filename_lr"], sampling_rate=TARGET_RATE
        )
        if drifted[position]:
            raw = apply_scenario(raw, args, rng)
        processed = preprocess_ecg(raw, original_rate=TARGET_RATE)
        processed = np.ascontiguousarray(processed.T, dtype=np.float32)
        signals[position] = processed

        rows.append(
            {
                "ecg_id": int(ecg_id),
                "drifted": bool(drifted[position]),
                **signal_features(processed, raw, TARGET_RATE),
            }
        )
        if drifted[position] and n_wfdb < args.wfdb_samples:
            write_wfdb(
                args.output_dir / "wfdb",
                f"{int(ecg_id):05d}_{args.scenario}",
                raw,
                fields["sig_name"],
            )
            n_wfdb += 1

    np.savez_compressed(
        args.output_dir / f"fold_{fold}.npz",
        signals=signals,
        ecg_ids=ecg_ids,
        sampling_rate=np.int64(params["sampling_rate"]),
        lowcut=np.float64(params["lowcut"]),
        highcut=np.float64(params["highcut"]),
        order=np.int64(params["order"]),
        drifted=drifted,
    )
    columns = ["ecg_id", "drifted", *FEATURE_COLUMNS]
    pd.DataFrame(rows, columns=columns).to_csv(
        args.output_dir / f"features_fold_{fold}.csv", index=False
    )
    print(
        f"Fold {fold}: {len(fold_meta)} bản ghi, {int(drifted.sum())} bản ghi drift "
        f"-> {args.output_dir}/fold_{fold}.npz",
        flush=True,
    )
    return int(drifted.sum())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ptb-xl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[10])
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.5,
        help="Tỉ lệ bản ghi bị thêm nhiễu trong mỗi fold (bỏ qua khi --scenario none).",
    )
    parser.add_argument("--snr-db", type=float, default=10.0, help="Kịch bản gaussian.")
    parser.add_argument(
        "--amplitude-mv", type=float, default=0.5, help="Kịch bản baseline."
    )
    parser.add_argument("--freq-hz", type=float, default=0.2, help="Kịch bản baseline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--wfdb-samples",
        type=int,
        default=5,
        help="Số bản ghi drift ghi thêm dạng .dat + .hea (0: không ghi).",
    )
    args = parser.parse_args(argv)

    if any(fold not in range(1, 11) for fold in args.folds):
        parser.error("--folds chỉ nhận giá trị 1..10")
    if not 0.0 <= args.fraction <= 1.0:
        parser.error("--fraction phải trong [0, 1]")
    if args.amplitude_mv < 0:
        parser.error("--amplitude-mv phải >= 0")
    if not 0 < args.freq_hz < TARGET_RATE / 2:
        parser.error("--freq-hz phải trong (0, 50)")
    if args.wfdb_samples < 0:
        parser.error("--wfdb-samples phải >= 0")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(args.raw_dir)
    rng = np.random.default_rng(args.seed)

    counts = {}
    for fold in sorted(set(args.folds)):
        counts[fold] = make_fold(metadata, fold, args, rng)

    config = {
        "scenario": args.scenario,
        "folds": sorted(set(args.folds)),
        "fraction": 0.0 if args.scenario == "none" else args.fraction,
        "snr_db": args.snr_db if args.scenario == "gaussian" else None,
        "amplitude_mv": args.amplitude_mv if args.scenario == "baseline" else None,
        "freq_hz": args.freq_hz if args.scenario == "baseline" else None,
        "seed": args.seed,
        "drifted_records": {str(fold): n for fold, n in counts.items()},
        "preprocess": serving_params(),
    }
    (args.output_dir / "drift_set.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {args.output_dir / 'drift_set.json'}", flush=True)


if __name__ == "__main__":
    main()
