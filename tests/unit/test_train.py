import numpy as np
import pytest
import torch

from ecg.data.labels import SUPERCLASSES
from ecg.train.train import (
    REPO_ROOT,
    calculate_metrics,
    calculate_pos_weight,
    data_files,
    git_tags,
    train,
)


def test_calculate_pos_weight_uses_positive_negative_counts():
    targets = np.zeros((10, len(SUPERCLASSES)), dtype=np.float32)
    targets[:2, 0] = 1.0
    targets[:5, 1] = 1.0

    weights = calculate_pos_weight(targets)

    assert isinstance(weights, torch.Tensor)
    assert weights.shape == (len(SUPERCLASSES),)
    assert weights[0].item() == pytest.approx(4.0)
    assert weights[1].item() == pytest.approx(1.0)
    assert torch.all(weights[2:] == 1.0)


def test_calculate_pos_weight_rejects_empty_targets():
    with pytest.raises(ValueError, match="rỗng"):
        calculate_pos_weight(np.empty((0, len(SUPERCLASSES))))


def test_calculate_pos_weight_rejects_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        calculate_pos_weight(np.zeros((4, 3)))


def test_calculate_metrics_preserves_f1_and_adds_auc():
    targets = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    probabilities = np.array(
        [
            [0.1, 0.2, 0.1, 0.1, 0.1],
            [0.2, 0.8, 0.1, 0.1, 0.1],
            [0.7, 0.3, 0.1, 0.1, 0.1],
            [0.9, 0.9, 0.1, 0.1, 0.1],
        ],
        dtype=np.float32,
    )

    metrics = calculate_metrics(targets, probabilities)

    assert "macro_f1" in metrics
    assert "per_class_f1" in metrics
    assert metrics["macro_auc"] == pytest.approx(1.0)
    assert metrics["micro_auc"] == pytest.approx(1.0)
    assert set(metrics["per_class_auc"]) == {
        SUPERCLASSES[0],
        SUPERCLASSES[1],
    }


def test_calculate_metrics_handles_classes_with_one_target_value():
    targets = np.zeros((4, len(SUPERCLASSES)), dtype=np.float32)
    targets[:, 0] = [0, 1, 0, 1]
    probabilities = np.full_like(targets, 0.2)
    probabilities[:, 0] = [0.1, 0.8, 0.2, 0.9]

    metrics = calculate_metrics(targets, probabilities)

    assert SUPERCLASSES[0] in metrics["per_class_auc"]
    assert len(metrics["per_class_auc"]) == 1
    assert not np.isnan(metrics["macro_auc"])
    assert not np.isnan(metrics["micro_auc"])


def test_calculate_pos_weight_uses_one_when_class_has_no_positives():
    targets = np.zeros((4, len(SUPERCLASSES)), dtype=np.float32)
    targets[:, 0] = 1.0

    weights = calculate_pos_weight(targets)

    assert weights[0].item() == pytest.approx(0.0)
    assert torch.all(weights[1:] == 1.0)


def test_calculate_metrics_returns_nan_auc_when_all_targets_are_zero():
    targets = np.zeros((4, len(SUPERCLASSES)), dtype=np.float32)
    probabilities = np.full_like(targets, 0.2)

    metrics = calculate_metrics(targets, probabilities)

    assert np.isnan(metrics["macro_auc"])
    assert np.isnan(metrics["micro_auc"])
    assert metrics["per_class_auc"] == {}


def test_git_tags_outside_repo_is_empty(tmp_path):
    assert git_tags(tmp_path) == {}


def test_git_tags_in_repo_has_commit():
    tags = git_tags()
    if not tags:
        pytest.skip("không chạy trong repo git")
    assert len(tags["git_commit"]) == 40
    assert tags["git_dirty"] in ("true", "false")


def test_data_files_includes_drift_set(tmp_path):
    raw = tmp_path / "ptb-xl"
    raw.with_suffix(".dvc").write_text("outs: []", encoding="utf-8")
    drift = tmp_path / "drift"
    drift.mkdir()
    (drift / "drift_set.json").write_text("{}", encoding="utf-8")

    assert data_files(raw, None) == [tmp_path / "ptb-xl.dvc"]
    assert data_files(raw, str(drift)) == [
        tmp_path / "ptb-xl.dvc",
        drift / "drift_set.json",
    ]


def test_data_files_adds_dvc_lock_for_default_processed_dir(tmp_path):
    files = data_files(tmp_path / "ptb-xl", str(REPO_ROOT / "data" / "processed"))
    assert files == (
        [REPO_ROOT / "dvc.lock"] if (REPO_ROOT / "dvc.lock").is_file() else []
    )


# Các tham số dùng khi tinh chỉnh (evaluate_test, log_model, epoch_callback, datasets).


def test_train_without_test_fold_returns_val_summary(
    tmp_path, make_args, run_tuning_train, datasets
):
    summary, tracker = run_tuning_train(make_args(), datasets)

    assert set(summary) == {
        "best_epoch",
        "best_val_loss",
        "best_val_auc_macro",
        "best_val_auc_micro",
    }
    assert not any(key.startswith("test_") for key in tracker.summary)
    assert tracker.params["n_test"] == "skipped"
    assert tracker.models == 0
    assert "test_metrics.json" not in tracker.artifacts
    assert not (tmp_path / "out" / "test_metrics.json").exists()


def test_epoch_callback_called_after_each_epoch(make_args, run_tuning_train, datasets):
    calls = []
    run_tuning_train(
        make_args(epochs=3),
        datasets,
        epoch_callback=lambda epoch, record: calls.append(
            (epoch, record["val_auc_macro"])
        ),
    )

    assert [epoch for epoch, _ in calls] == [1, 2, 3]
    assert all(0.0 <= value <= 1.0 for _, value in calls)


def test_exception_from_callback_stops_training(make_args, fake_tracker, datasets):
    class Stop(Exception):
        pass

    def stop_at_two(epoch, record):
        if epoch == 2:
            raise Stop

    tracker = fake_tracker
    with pytest.raises(Stop):
        train(
            make_args(epochs=4),
            tracker,
            evaluate_test=False,
            log_model=False,
            epoch_callback=stop_at_two,
            datasets=datasets,
        )
    # Metrics epoch 2 đã log trước khi callback dừng; không có epoch 3, 4.
    assert tracker.epochs == [1, 2]


def test_train_is_reproducible_in_same_process(make_args, run_tuning_train, datasets):
    first, _ = run_tuning_train(make_args(), datasets)
    second, _ = run_tuning_train(make_args(), datasets)

    assert first == pytest.approx(second, abs=1e-7)
