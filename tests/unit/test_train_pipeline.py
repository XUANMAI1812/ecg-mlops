"""Tests for the DVC step and the arguments of flows/train_pipeline.py."""

import importlib.util
import logging
from pathlib import Path

import pytest

FLOW_PATH = Path(__file__).resolve().parents[2] / "flows" / "train_pipeline.py"


@pytest.fixture
def pipeline(monkeypatch):
    spec = importlib.util.spec_from_file_location("train_pipeline", FLOW_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Task gọi trực tiếp qua .fn, ngoài flow run của Prefect.
    monkeypatch.setattr(module, "get_run_logger", lambda: logging.getLogger("test"))
    return module


def test_stale_stages_reads_dvc_json(pipeline):
    assert pipeline.stale_stages("{}") == []
    assert pipeline.stale_stages("") == []
    output = '{"preprocess": [{"changed deps": {"data/raw/ptb-xl": "modified"}}]}'
    assert pipeline.stale_stages(output) == ["preprocess"]


def test_prepare_data_skips_repro_when_up_to_date(pipeline, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "_run_module", lambda args: calls.append(args) or "")
    monkeypatch.setattr(pipeline, "_dvc_status", lambda stage: [])

    assert pipeline.prepare_data.fn() is False
    assert calls == [["-m", "dvc", "pull"]]


def test_prepare_data_repros_stale_stage(pipeline, monkeypatch):
    calls = []
    statuses = iter([["preprocess"], []])
    monkeypatch.setattr(pipeline, "_run_module", lambda args: calls.append(args) or "")
    monkeypatch.setattr(pipeline, "_dvc_status", lambda stage: next(statuses))

    assert pipeline.prepare_data.fn() is True
    assert calls == [["-m", "dvc", "pull"], ["-m", "dvc", "repro", "preprocess"]]


def test_prepare_data_continues_after_failed_pull(pipeline, monkeypatch):
    calls = []
    statuses = iter([["preprocess"], []])

    def run_module(args):
        calls.append(args)
        if args[-1] == "pull":
            raise RuntimeError("Lệnh lỗi (mã 1): -m dvc pull")
        return ""

    monkeypatch.setattr(pipeline, "_run_module", run_module)
    monkeypatch.setattr(pipeline, "_dvc_status", lambda stage: next(statuses))

    assert pipeline.prepare_data.fn() is True
    assert calls[-1] == ["-m", "dvc", "repro", "preprocess"]


def test_prepare_data_fails_when_still_stale(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "_run_module", lambda args: "")
    monkeypatch.setattr(pipeline, "_dvc_status", lambda stage: ["preprocess"])

    with pytest.raises(RuntimeError, match="vẫn cũ"):
        pipeline.prepare_data.fn()


@pytest.mark.parametrize(
    ("processed_dir", "expected"),
    [("data/processed", ["--processed-dir", "data/processed"]), (None, [])],
)
def test_train_and_evaluate_pass_processed_dir(
    pipeline, monkeypatch, processed_dir, expected
):
    calls = []
    run_id = "0" * 32

    def run_module(args):
        calls.append(args)
        return f"MLflow run: {run_id}"

    monkeypatch.setattr(pipeline, "_run_module", run_module)

    result = pipeline.train.fn(
        "cnn1d", 1, 16, 0.001, 42, 200, "data/raw/ptb-xl", processed_dir, "r"
    )
    path = pipeline.evaluate.fn(
        run_id, 16, 42, 200, "data/raw/ptb-xl", processed_dir, "artifacts/r/t.json"
    )

    assert result == run_id
    assert path == "artifacts/r/t.json"
    train_args, evaluate_args = calls
    if expected:
        assert train_args[-2:] == expected
    assert ("--processed-dir" in train_args) is bool(expected)
    # Dữ liệu sạch: giữ tên evaluation/val.json, chỉ thêm file ngưỡng.
    assert "--artifact-name" not in evaluate_args
    assert evaluate_args[-2:] == ["--save-thresholds", "artifacts/r/t.json"]
    assert ("--processed-dir" in evaluate_args) is bool(expected)


def test_evaluate_names_artifact_for_other_processed_dir(pipeline, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "_run_module", lambda args: calls.append(args) or "")

    pipeline.evaluate.fn(
        "0" * 32, 16, 42, None, "data/raw/ptb-xl", "data/drift/train-x", "t.json"
    )

    args = calls[0]
    index = args.index("--artifact-name")
    assert args[index + 1] == "val-train-x.json"
    assert args[-2:] == ["--save-thresholds", "t.json"]


def test_val_artifact_name(pipeline):
    assert pipeline.val_artifact_name(None) is None
    assert pipeline.val_artifact_name("data/processed") is None
    assert pipeline.val_artifact_name("data/processed/") is None
    assert pipeline.val_artifact_name("data/drift/train-x") == "val-train-x.json"


def test_check_processed_dir_requires_all_folds(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "REPO_ROOT", tmp_path)
    folder = tmp_path / "data" / "drift" / "x"
    folder.mkdir(parents=True)
    for fold in range(1, 10):
        (folder / f"fold_{fold}.npz").write_bytes(b"")

    with pytest.raises(FileNotFoundError, match="fold_10.npz"):
        pipeline.check_processed_dir.fn("data/drift/x")

    (folder / "fold_10.npz").write_bytes(b"")
    assert pipeline.check_processed_dir.fn("data/drift/x") == 10


def test_register_passes_thresholds_and_alias(pipeline, monkeypatch):
    calls = []
    output = "Run abc đã có version 1, dùng lại\nModel: models:/ecg_classifier@staging -> version 2\n"
    monkeypatch.setattr(
        pipeline, "_run_module", lambda args: calls.append(args) or output
    )

    assert pipeline.register.fn("0" * 32, "t.json", "staging") == "2"
    assert calls == [
        [
            "scripts/register_model.py",
            "--run-id",
            "0" * 32,
            "--thresholds",
            "t.json",
            "--alias",
            "staging",
        ]
    ]


def test_parse_version_requires_model_line(pipeline):
    with pytest.raises(ValueError, match="version"):
        pipeline.parse_version("Đã tạo version 2 của ecg_classifier")


def test_flow_refuses_to_register_sample_run(pipeline):
    with pytest.raises(ValueError, match="sample_n"):
        pipeline.train_pipeline.fn(sample_n=200, register_alias="staging")
