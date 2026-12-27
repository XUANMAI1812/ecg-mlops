"""Huấn luyện model phân loại ECG đa nhãn (CNN1D hoặc ResNet1D) trên PTB-XL.

Fold 1-8 để train, fold 9 để chọn epoch tốt nhất (theo val_loss), fold 10 chỉ để
đánh giá cuối. Params, metrics theo epoch, artifact và model được ghi vào MLflow.

Ví dụ (từ gốc repo, venv đã kích hoạt, MLflow server đang chạy):
    PYTHONPATH=src python -m ecg.train.train --model cnn1d --epochs 5
    PYTHONPATH=src python -m ecg.train.train --processed-dir data/processed --sample-n 200
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ecg.data.dataset import N_LEADS, N_SAMPLES, TARGET_RATE, ECGDataset
from ecg.data.labels import SUPERCLASSES
from ecg.models.model_factory import SUPPORTED_MODELS, build_model
from ecg.train.tracking import DEFAULT_TRACKING_URI, RunTracker

REPO_ROOT = Path(__file__).resolve().parents[3]
DRIFT_SET_FILE = "drift_set.json"  # tham số tạo tập của ecg.monitoring.make_drift_set
INPUT_SHAPE = (N_LEADS, N_SAMPLES)  # một bản ghi, không gồm chiều batch


def set_seed(seed: int) -> None:
    """Cố định seed của random, numpy và torch để lần chạy sau ra cùng kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_tags(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Commit đang chạy và trạng thái sửa đổi, để biết run dùng code nào.

    Trả về dict rỗng khi không có git hoặc không phải repo git (ví dụ trong image).
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {}
    return {"git_commit": commit, "git_dirty": str(bool(status)).lower()}


def data_files(data_dir: Path, processed_dir: str | None) -> list[Path]:
    """File mô tả phiên bản dữ liệu của run, nếu có.

    - <data_dir>.dvc: hash dữ liệu thô.
    - dvc.lock (khi đọc data/processed): hash dữ liệu đã tiền xử lý của stage preprocess.
    - <processed_dir>/drift_set.json: tham số tạo tập drift (kịch bản, SNR, seed).
    """
    files = [Path(f"{data_dir}.dvc")]
    if processed_dir is not None:
        processed = Path(processed_dir)
        if processed.resolve() == (REPO_ROOT / "data" / "processed").resolve():
            files.append(REPO_ROOT / "dvc.lock")
        files.append(processed / DRIFT_SET_FILE)
    return [path for path in files if path.is_file()]


def calculate_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict:
    """F1 từng lớp ở ngưỡng 0,5 và AUC macro/micro."""
    predictions = probabilities >= 0.5
    per_class_f1 = {}

    for index, name in enumerate(SUPERCLASSES):
        truth = targets[:, index].astype(bool)
        pred = predictions[:, index]

        tp = int(np.logical_and(truth, pred).sum())
        fp = int(np.logical_and(~truth, pred).sum())
        fn = int(np.logical_and(truth, ~pred).sum())

        denominator = 2 * tp + fp + fn
        f1 = 2 * tp / denominator if denominator else 0.0
        per_class_f1[name] = f1

    # AUC của từng lớp không xác định nếu targets chỉ có một giá trị.
    valid_classes = [
        index
        for index in range(targets.shape[1])
        if np.unique(targets[:, index]).size == 2
    ]

    if valid_classes:
        per_class_auc = {
            SUPERCLASSES[index]: float(
                roc_auc_score(targets[:, index], probabilities[:, index])
            )
            for index in valid_classes
        }
        macro_auc = float(np.mean(list(per_class_auc.values())))
    else:
        per_class_auc = {}
        macro_auc = float("nan")

    # Micro AUC cần cả nhãn 0 và 1 trong toàn bộ ma trận.
    if np.unique(targets).size == 2:
        micro_auc = float(roc_auc_score(targets.ravel(), probabilities.ravel()))
    else:
        micro_auc = float("nan")

    return {
        "macro_f1": float(np.mean(list(per_class_f1.values()))),
        "per_class_f1": per_class_f1,
        "macro_auc": macro_auc,
        "micro_auc": micro_auc,
        "per_class_auc": per_class_auc,
    }


def calculate_pos_weight(
    targets: np.ndarray,
) -> torch.Tensor:
    """pos_weight cho BCE: số mẫu âm / số mẫu dương của từng lớp, chỉ tính trên tập train."""
    targets = np.asarray(targets, dtype=np.float32)

    if targets.ndim != 2 or targets.shape[1] != len(SUPERCLASSES):
        raise ValueError(f"targets phải có shape (n_samples, {len(SUPERCLASSES)})")
    if targets.shape[0] == 0:
        raise ValueError("Không thể tính pos_weight từ tập train rỗng")

    positive_counts = targets.sum(axis=0)
    negative_counts = targets.shape[0] - positive_counts

    # Nếu một lớp không có mẫu dương, đặt trọng số 1 để tránh chia cho 0.
    weights = np.divide(
        negative_counts,
        positive_counts,
        out=np.ones_like(negative_counts, dtype=np.float32),
        where=positive_counts > 0,
    )

    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Chạy một lượt qua loader; có optimizer thì train, không có thì chỉ đánh giá.

    Trả về (loss trung bình theo bản ghi, nhãn, xác suất sau sigmoid).
    """
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_records = 0
    all_targets = []
    all_probabilities = []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for signals, targets in loader:
            signals = signals.to(device)
            targets = targets.to(device)

            logits = model(signals)
            loss = criterion(logits, targets)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = signals.shape[0]
            total_loss += loss.item() * batch_size
            total_records += batch_size

            all_targets.append(targets.cpu().numpy())
            all_probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())

    return (
        total_loss / total_records,
        np.concatenate(all_targets),
        np.concatenate(all_probabilities),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw/ptb-xl")
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="Thư mục fold_<k>.npz (stage DVC preprocess); bỏ trống: đọc WFDB thô.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Thư mục lưu checkpoint và kết quả (mặc định: artifacts/<model>).",
    )
    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="cnn1d",
        help="Kiến trúc model cần train.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sample-n",
        type=int,
        default=None,
        help="Chỉ dùng N bản ghi mỗi tập train/val/test, chọn theo --seed (mặc định: toàn bộ).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    parser.add_argument("--experiment", default="ecg-superdiagnostic")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs và --batch-size phải >= 1")
    if args.sample_n is not None and args.sample_n < 1:
        parser.error("--sample-n phải >= 1")
    if args.output_dir is None:
        args.output_dir = f"artifacts/{args.model}"

    with RunTracker(args.tracking_uri, args.experiment, args.run_name) as tracker:
        train(args, tracker)


def train(
    args: argparse.Namespace,
    tracker: RunTracker,
    *,
    evaluate_test: bool = True,
    log_model: bool = True,
    epoch_callback: Callable[[int, dict], None] | None = None,
    datasets: tuple[Dataset, Dataset] | None = None,
) -> dict[str, float]:
    """Huấn luyện một model, trả về metrics tổng kết (best_* và test_* nếu có).

    Giá trị mặc định giữ đúng hành vi khi chạy bằng CLI. Khi tinh chỉnh tham số
    (ecg.train.tune):
    - evaluate_test=False: không nạp và không đánh giá fold 10 (fold 10 chỉ dùng để
      đánh giá cuối, không dùng khi chọn tham số).
    - log_model=False: không log model lên MLflow.
    - epoch_callback(epoch, record): gọi sau mỗi epoch, sau khi đã log metrics và
      lưu checkpoint; ngoại lệ ném ra từ callback dừng huấn luyện và được ném tiếp.
    - datasets=(train, val): dữ liệu fold 1-8 và fold 9 nạp sẵn, dùng lại qua nhiều
      lần gọi. Mỗi tập cần thuộc tính metadata như ECGDataset (để tính pos_weight).
    """
    set_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cpu")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample = {
        "sample_n": args.sample_n,
        "seed": args.seed,
        "processed_dir": getattr(args, "processed_dir", None),
    }
    if datasets is None:
        train_ds = ECGDataset(data_dir, folds=tuple(range(1, 9)), **sample)
        val_ds = ECGDataset(data_dir, folds=(9,), **sample)
    else:
        train_ds, val_ds = datasets
    # Fold 10 chỉ nạp khi cần đánh giá test; tinh chỉnh tham số không dùng fold 10.
    test_ds = ECGDataset(data_dir, folds=(10,), **sample) if evaluate_test else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        if test_ds is not None
        else None
    )

    print(f"Thiết bị: {device}")
    print(f"Số bản ghi train: {len(train_ds)}")
    print(f"Số bản ghi validation: {len(val_ds)}")
    print(f"Số bản ghi test: {len(test_ds) if test_ds is not None else 'bỏ qua'}")
    print(f"Batch size: {args.batch_size}; epochs: {args.epochs}")
    print(f"Thứ tự superclass: {SUPERCLASSES}")

    train_targets = np.stack(
        [
            np.array(
                [1.0 if label in labels else 0.0 for label in SUPERCLASSES],
                dtype=np.float32,
            )
            for labels in train_ds.metadata["diagnostic_superclass"]
        ]
    )
    pos_weight = calculate_pos_weight(train_targets).to(device)

    tracker.set_tags({"model": args.model, "task": "superdiagnostic", **git_tags()})
    tracker.log_params(
        {
            "model": args.model,
            "pos_weight": json.dumps(pos_weight.cpu().tolist()),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "sample_n": args.sample_n if args.sample_n is not None else "all",
            "data_dir": str(data_dir),
            "processed_dir": str(sample["processed_dir"]),
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_test": len(test_ds) if test_ds is not None else "skipped",
            "device": str(device),
            "torch_version": torch.__version__,
        }
    )
    # File mô tả phiên bản dữ liệu (hash DVC, tham số tập drift), để truy vết run.
    for path in data_files(data_dir, sample["processed_dir"]):
        tracker.log_artifact(str(path), "data")

    model = build_model(args.model).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_loss = float("inf")
    checkpoint_path = output_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_targets, val_probs = run_epoch(
            model, val_loader, criterion, None, device
        )
        val_metrics = calculate_metrics(val_targets, val_probs)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_metrics["macro_f1"],
            "val_per_class_f1": val_metrics["per_class_f1"],
            "val_auc_macro": val_metrics["macro_auc"],
            "val_auc_micro": val_metrics["micro_auc"],
        }
        history.append(record)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )
        tracker.log_epoch(
            epoch,
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                **{
                    f"val_f1_{name}": score
                    for name, score in val_metrics["per_class_f1"].items()
                },
                "val_auc_macro": val_metrics["macro_auc"],
                "val_auc_micro": val_metrics["micro_auc"],
            },
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model": args.model,
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "superclasses": list(SUPERCLASSES),
                    "sampling_rate": TARGET_RATE,
                    "seed": args.seed,
                    "val_auc_macro": val_metrics["macro_auc"],
                    "val_auc_micro": val_metrics["micro_auc"],
                },
                checkpoint_path,
            )

        if epoch_callback is not None:
            epoch_callback(epoch, record)

    with (output_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)
    tracker.log_artifact(str(output_dir / "history.json"), "metrics")

    # Nạp checkpoint tốt nhất (theo val loss) để tổng kết, đánh giá test và log model.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    summary = {
        "best_epoch": checkpoint["epoch"],
        "best_val_loss": best_val_loss,
        "best_val_auc_macro": checkpoint.get("val_auc_macro", float("nan")),
        "best_val_auc_micro": checkpoint.get("val_auc_micro", float("nan")),
    }

    if test_loader is not None:
        # Chỉ đánh giá fold 10 sau khi train xong, bằng checkpoint đã chọn.
        test_loss, test_targets, test_probs = run_epoch(
            model, test_loader, criterion, None, device
        )
        test_metrics = calculate_metrics(test_targets, test_probs)

        results = {
            "test_loss": test_loss,
            "test_macro_f1": test_metrics["macro_f1"],
            "test_per_class_f1": test_metrics["per_class_f1"],
            "checkpoint_epoch": checkpoint["epoch"],
            "superclasses": list(SUPERCLASSES),
            "test_fold": 10,
            "test_auc_macro": test_metrics["macro_auc"],
            "test_auc_micro": test_metrics["micro_auc"],
            "test_per_class_auc": test_metrics["per_class_auc"],
        }
        with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(results, file, ensure_ascii=False, indent=2)
        tracker.log_artifact(str(output_dir / "test_metrics.json"), "metrics")
        summary.update(
            {
                "test_loss": test_loss,
                "test_auc_macro": test_metrics["macro_auc"],
                "test_auc_micro": test_metrics["micro_auc"],
                "test_macro_f1": test_metrics["macro_f1"],
                **{
                    f"test_f1_{name}": score
                    for name, score in test_metrics["per_class_f1"].items()
                },
            }
        )

    tracker.log_summary(summary)
    if log_model:
        # Model đã nạp checkpoint tốt nhất ở trên; log lên MLflow ở dạng logits.
        tracker.log_model(model, input_shape=INPUT_SHAPE)

    if test_loader is not None:
        print("\nKết quả test (fold 10):")
        print(f"test_loss={test_loss:.4f}")
        print(f"test_macro_f1={test_metrics['macro_f1']:.4f}")
        for name, score in test_metrics["per_class_f1"].items():
            print(f"  {name}: F1={score:.4f}")

    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Lịch sử: {output_dir / 'history.json'}")
    if test_loader is not None:
        print(f"Metrics test: {output_dir / 'test_metrics.json'}")
    print(f"MLflow run: {tracker.run_id}")
    return summary


if __name__ == "__main__":
    main()
