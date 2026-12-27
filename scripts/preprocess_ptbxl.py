"""Tiền xử lý PTB-XL thành một file NPZ nén cho mỗi strat_fold (stage DVC preprocess).

Mỗi file data/processed/fold_<k>.npz gồm signals (N, 12, 1000) float32, ecg_ids và
các tham số lọc đã dùng (sampling_rate, lowcut, highcut, order).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecg.data.load import load_metadata, load_validated_record
from ecg.data.preprocess import preprocess_ecg


def preprocess_fold(
    raw_dir: Path,
    output_dir: Path,
    metadata: pd.DataFrame,
    fold: int,
    lowcut: float,
    highcut: float,
    order: int,
    target_rate: int,
) -> None:
    """Tiền xử lý một fold, lưu tín hiệu kèm ecg_id của từng bản ghi."""
    fold_metadata = metadata.loc[metadata["strat_fold"] == fold]

    if fold_metadata.empty:
        raise ValueError(f"Fold {fold} không có bản ghi nào")

    signals = np.empty(
        (len(fold_metadata), 12, 10 * target_rate),
        dtype=np.float32,
    )
    ecg_ids = fold_metadata.index.to_numpy(dtype=np.int64)

    for position, (ecg_id, row) in enumerate(fold_metadata.iterrows()):
        signal, _ = load_validated_record(
            raw_dir,
            row["filename_lr"],
            sampling_rate=100,
        )

        processed = preprocess_ecg(
            signal,
            original_rate=100,
            target_rate=target_rate,
            lowcut=lowcut,
            highcut=highcut,
            order=order,
        )

        expected_shape = (10 * target_rate, 12)
        if processed.shape != expected_shape:
            raise ValueError(
                f"ecg_id={ecg_id}: shape {processed.shape}, kỳ vọng {expected_shape}"
            )

        signals[position] = processed.T.astype(np.float32)

        if (position + 1) % 250 == 0 or position + 1 == len(fold_metadata):
            print(
                f"Fold {fold}: đã xử lý {position + 1}/{len(fold_metadata)} bản ghi",
                flush=True,
            )

    output_path = output_dir / f"fold_{fold}.npz"
    np.savez_compressed(
        output_path,
        signals=signals,
        ecg_ids=ecg_ids,
        sampling_rate=np.int64(target_rate),
        lowcut=np.float64(lowcut),
        highcut=np.float64(highcut),
        order=np.int64(order),
    )

    print(
        f"Đã lưu {output_path}: "
        f"signals={signals.shape}, dtype={signals.dtype}, "
        f"ecg_ids={ecg_ids.shape}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tiền xử lý PTB-XL thành 10 file NPZ theo strat_fold."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ptb-xl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--lowcut", type=float, default=0.5)
    parser.add_argument("--highcut", type=float, default=40.0)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--target-rate", type=int, default=100)
    parser.add_argument("--fold", type=int, choices=range(1, 11), default=None)
    args = parser.parse_args()

    if not 0 < args.lowcut < args.highcut < 50:
        parser.error("Cần 0 < lowcut < highcut < 50 (Nyquist của 100 Hz)")
    if args.order < 1:
        parser.error("--order phải >= 1")
    if args.target_rate != 100:
        parser.error("PTB-XL pipeline hiện yêu cầu target-rate=100")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(args.raw_dir)

    print(f"Tổng số bản ghi: {len(metadata)}", flush=True)

    folds = [args.fold] if args.fold is not None else range(1, 11)
    for fold in folds:
        preprocess_fold(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            metadata=metadata,
            fold=fold,
            lowcut=args.lowcut,
            highcut=args.highcut,
            order=args.order,
            target_rate=args.target_rate,
        )

    if args.fold is None:
        print("Đã tiền xử lý xong cả 10 fold.", flush=True)
    else:
        print(f"Đã tiền xử lý xong fold {args.fold}.", flush=True)


if __name__ == "__main__":
    main()
