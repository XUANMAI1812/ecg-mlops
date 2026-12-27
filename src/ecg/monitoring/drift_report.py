"""Báo cáo drift bằng Evidently: so tập tham chiếu với tập hiện tại theo PSI và KS.

Cột so sánh:
- Đặc trưng tín hiệu (features_fold_<k>.csv do make_drift_set tạo).
- Tuỳ chọn --model-uri: xác suất 5 lớp của model trên tín hiệu trong fold_<k>.npz và số
  nhãn dương theo ngưỡng 0,5 (cột prob_<lớp>, n_positive).

Mỗi cột chạy cả PSI và KS. Drift của một cột theo PSI khi PSI >= --psi-threshold, theo KS
khi p-value < --ks-threshold. Kết luận chung theo PSI: có drift khi tỉ lệ cột drift
>= --drift-share. Ngưỡng truyền tường minh cho Evidently, không dựa vào mặc định.

Đầu ra trong --output-dir: report.html, report.json (Evidently), summary.json.
Tuỳ chọn --log-mlflow ghi một run vào experiment --experiment (không ghi vào run của model).

Ví dụ (từ gốc repo, venv đã kích hoạt; --model-uri cần tunnel tới MLflow):
    DO_NOT_TRACK=1 PYTHONPATH=src python -m ecg.monitoring.drift_report \
        --reference-dir data/drift/clean --reference-fold 9 \
        --current-dir data/drift/gaussian-snr10 --current-fold 10 \
        --model-uri models:/ecg_classifier@production \
        --output-dir reports/drift/gaussian-snr10
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift

from ecg.data.labels import SUPERCLASSES
from ecg.monitoring.features import FEATURE_COLUMNS
from ecg.train.tracking import DEFAULT_TRACKING_URI

PROB_COLUMNS = tuple(f"prob_{name}" for name in SUPERCLASSES)
MODEL_COLUMNS = (*PROB_COLUMNS, "n_positive")


def load_features(drift_dir: Path, fold: int) -> pd.DataFrame:
    """Đọc bảng đặc trưng tín hiệu features_fold_<k>.csv do make_drift_set ghi."""
    path = Path(drift_dir) / f"features_fold_{fold}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy {path}; chạy make_drift_set trước")
    frame = pd.read_csv(path)
    missing = [c for c in ("ecg_id", *FEATURE_COLUMNS) if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} thiếu cột {missing}")
    return frame


def load_signals(drift_dir: Path, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Đọc tín hiệu đã tiền xử lý và ecg_id từ fold_<k>.npz của tập drift."""
    path = Path(drift_dir) / f"fold_{fold}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy {path}; chạy make_drift_set trước")
    with np.load(path, allow_pickle=False) as data:
        return data["signals"], data["ecg_ids"]


def model_columns(model, signals: np.ndarray, batch_size: int = 64) -> pd.DataFrame:
    """Xác suất 5 lớp (sigmoid của logits) và số nhãn dương ở ngưỡng 0,5."""
    parts = []
    for start in range(0, len(signals), batch_size):
        logits = np.asarray(model.predict(signals[start : start + batch_size]))
        parts.append(1.0 / (1.0 + np.exp(-logits.astype(np.float64))))
    probs = np.concatenate(parts)
    if probs.shape != (len(signals), len(SUPERCLASSES)):
        raise ValueError(f"model trả shape {probs.shape}, kỳ vọng (n, 5)")
    frame = pd.DataFrame(probs, columns=list(PROB_COLUMNS))
    frame["n_positive"] = (probs >= 0.5).sum(axis=1).astype(float)
    return frame


def build_table(drift_dir: Path, fold: int, model=None) -> pd.DataFrame:
    """Bảng một dòng mỗi bản ghi: đặc trưng tín hiệu (+ cột của model nếu có)."""
    features = load_features(drift_dir, fold)
    if model is None:
        return features
    signals, ecg_ids = load_signals(drift_dir, fold)
    if not np.array_equal(ecg_ids, features["ecg_id"].to_numpy()):
        raise ValueError(f"{drift_dir}: ecg_id trong npz và csv fold {fold} không khớp")
    return pd.concat([features, model_columns(model, signals)], axis=1)


def run_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    psi_threshold: float,
    ks_threshold: float,
    drift_share: float,
):
    """Chạy Evidently; trả về (snapshot, summary dict)."""
    definition = DataDefinition(numerical_columns=list(columns))
    metrics = []
    for column in columns:
        metrics.append(ValueDrift(column=column, method="psi", threshold=psi_threshold))
        metrics.append(ValueDrift(column=column, method="ks", threshold=ks_threshold))
    metrics.append(
        DriftedColumnsCount(
            columns=list(columns),
            method="psi",
            threshold=psi_threshold,
            drift_share=drift_share,
        )
    )
    snapshot = Report(metrics).run(
        reference_data=Dataset.from_pandas(
            reference[list(columns)], data_definition=definition
        ),
        current_data=Dataset.from_pandas(
            current[list(columns)], data_definition=definition
        ),
    )

    per_column = {column: {} for column in columns}
    for item in snapshot.dict()["metrics"]:
        config = item.get("config", {})
        if config.get("type", "").endswith("ValueDrift"):
            per_column[config["column"]][config["method"]] = float(item["value"])

    rows = {}
    for column, values in per_column.items():
        if set(values) != {"psi", "ks"}:
            raise RuntimeError(f"Evidently không trả đủ PSI/KS cho cột {column}")
        rows[column] = {
            "psi": values["psi"],
            "psi_drift": values["psi"] >= psi_threshold,
            "ks_p_value": values["ks"],
            "ks_drift": values["ks"] < ks_threshold,
        }
    n_psi = sum(r["psi_drift"] for r in rows.values())
    n_ks = sum(r["ks_drift"] for r in rows.values())
    summary = {
        "n_reference": len(reference),
        "n_current": len(current),
        "psi_threshold": psi_threshold,
        "ks_threshold": ks_threshold,
        "drift_share": drift_share,
        "columns": rows,
        "psi_drifted_columns": int(n_psi),
        "ks_drifted_columns": int(n_ks),
        "psi_drifted_share": n_psi / len(rows),
        "dataset_drift": n_psi / len(rows) >= drift_share,
    }
    return snapshot, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--reference-fold", type=int, default=9)
    parser.add_argument("--current-dir", type=Path, required=True)
    parser.add_argument("--current-fold", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-uri",
        default=None,
        help="Ví dụ models:/ecg_classifier@production; bỏ trống: chỉ đặc trưng tín hiệu.",
    )
    parser.add_argument("--psi-threshold", type=float, default=0.1)
    parser.add_argument("--ks-threshold", type=float, default=0.05)
    parser.add_argument("--drift-share", type=float, default=0.5)
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument("--experiment", default="ecg-drift")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)

    for name in ("reference_fold", "current_fold"):
        if getattr(args, name) not in range(1, 11):
            parser.error(f"--{name.replace('_', '-')} chỉ nhận giá trị 1..10")
    if args.psi_threshold <= 0:
        parser.error("--psi-threshold phải > 0")
    if not 0 < args.ks_threshold < 1:
        parser.error("--ks-threshold phải trong (0, 1)")
    if not 0 < args.drift_share <= 1:
        parser.error("--drift-share phải trong (0, 1]")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    model = None
    mlflow.set_tracking_uri(args.tracking_uri)
    if args.model_uri is not None:
        model = mlflow.pyfunc.load_model(args.model_uri)

    reference = build_table(args.reference_dir, args.reference_fold, model)
    current = build_table(args.current_dir, args.current_fold, model)
    columns = list(FEATURE_COLUMNS) + (list(MODEL_COLUMNS) if model else [])

    snapshot, summary = run_report(
        reference,
        current,
        columns,
        args.psi_threshold,
        args.ks_threshold,
        args.drift_share,
    )
    summary = {
        "reference": f"{args.reference_dir}/fold_{args.reference_fold}",
        "current": f"{args.current_dir}/fold_{args.current_fold}",
        "model_uri": args.model_uri,
        **summary,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(args.output_dir / "report.html"))
    snapshot.save_json(str(args.output_dir / "report.json"))
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Tham chiếu: {summary['reference']} ({summary['n_reference']} bản ghi)")
    print(f"Hiện tại:   {summary['current']} ({summary['n_current']} bản ghi)")
    for column, row in summary["columns"].items():
        print(
            f"  {column:16s} PSI={row['psi']:.4f}{' DRIFT' if row['psi_drift'] else ''}"
            f" | KS p={row['ks_p_value']:.3g}{' DRIFT' if row['ks_drift'] else ''}"
        )
    print(
        f"PSI: {summary['psi_drifted_columns']}/{len(columns)} cột drift "
        f"-> dataset_drift={summary['dataset_drift']}"
    )
    print(f"Saved {args.output_dir}/report.html, report.json, summary.json")

    if args.log_mlflow:
        mlflow.set_experiment(args.experiment)
        run_name = args.run_name or args.output_dir.name
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "reference": summary["reference"],
                    "current": summary["current"],
                    "model_uri": args.model_uri or "",
                    "psi_threshold": args.psi_threshold,
                    "ks_threshold": args.ks_threshold,
                    "drift_share": args.drift_share,
                }
            )
            mlflow.log_metrics(
                {
                    **{f"psi_{c}": r["psi"] for c, r in summary["columns"].items()},
                    "psi_drifted_share": summary["psi_drifted_share"],
                    "dataset_drift": float(summary["dataset_drift"]),
                }
            )
            for name in ("report.html", "report.json", "summary.json"):
                mlflow.log_artifact(str(args.output_dir / name), "drift")
        print(f"MLflow run: {run.info.run_id} (experiment {args.experiment})")


if __name__ == "__main__":
    main()
