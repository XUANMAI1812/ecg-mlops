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
    pipeline.evaluate.fn(run_id, 16, 42, 200, "data/raw/ptb-xl", processed_dir)

    assert result == run_id
    for args in calls:
        tail = args[-2:] if expected else []
        assert tail == expected
        assert ("--processed-dir" in args) is bool(expected)
