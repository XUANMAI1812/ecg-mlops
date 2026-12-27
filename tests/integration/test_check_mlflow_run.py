"""Kiểm thử scripts/check_mlflow_run.py trên MLflow SQLite tạm, không cần server."""

import importlib.util
from pathlib import Path

import mlflow
import pytest
from torch import nn

from ecg.train.tracking import RunTracker

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_mlflow_run.py"
_spec = importlib.util.spec_from_file_location("check_mlflow_run", SCRIPT)
check_mlflow_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_mlflow_run)


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(12, 4, 3)
        self.fc = nn.Linear(4, 5)

    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=-1))


@pytest.fixture
def uri(tmp_path):
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.create_experiment("t", artifact_location=(tmp_path / "artifacts").as_uri())
    return tracking_uri


def _log_run(uri: str, tmp_path: Path, *, epochs: int = 2, with_model: bool = True):
    """Run giống run train thật: đủ params, metrics theo epoch, artifact, model."""
    artifact = tmp_path / "history.json"
    artifact.write_text("[]", encoding="utf-8")
    with RunTracker(uri, "t", "run") as tracker:
        tracker.log_params({name: 1 for name in check_mlflow_run.REQUIRED_PARAMS})
        for epoch in range(1, epochs + 1):
            tracker.log_epoch(
                epoch, {name: 0.5 for name in check_mlflow_run.EPOCH_METRICS}
            )
        tracker.log_summary({"test_auc_macro": 0.9, "test_auc_micro": 0.9})
        tracker.log_artifact(str(artifact), "metrics")
        if with_model:
            tracker.log_model(TinyNet(), input_shape=(12, 1000))
        return tracker.run_id


def test_complete_run_passes_every_check(uri, tmp_path, capsys):
    run_id = _log_run(uri, tmp_path)

    code = check_mlflow_run.main(
        ["--tracking-uri", uri, "--experiment", "t", "--run-id", run_id]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "LỖI" not in out
    assert "model predict batch=5 -> (5, 5)" in out


def test_missing_model_and_short_history_fail(uri, tmp_path):
    run_id = _log_run(uri, tmp_path, epochs=1, with_model=False)
    client = mlflow.MlflowClient()

    checks = check_mlflow_run.run_checks(client, client.get_run(run_id), min_epochs=2)

    assert checks["có đúng 1 logged model"] is False
    assert checks["metrics có lịch sử theo epoch (>= 2 điểm)"] is False
    assert check_mlflow_run.main(["--tracking-uri", uri, "--experiment", "t"]) == 1


def test_latest_run_is_checked_when_no_run_id(uri, tmp_path):
    _log_run(uri, tmp_path, with_model=False)
    latest = _log_run(uri, tmp_path)

    run = check_mlflow_run.find_run(mlflow.MlflowClient(), "t", None)

    assert run.info.run_id == latest


def test_unknown_experiment_exits_with_code_2(uri):
    assert (
        check_mlflow_run.main(["--tracking-uri", uri, "--experiment", "khong-co"]) == 2
    )


def test_server_check_skips_non_http_uri(uri):
    assert check_mlflow_run.server_is_reachable(uri) is True
