"""Tests for ECGDataset using synthetic PTB-XL metadata and NPZ files."""

import numpy as np
import pandas as pd
import pytest

from ecg.data.dataset import ECGDataset


@pytest.fixture
def fake_dataset_files(tmp_path, monkeypatch):
    """Create synthetic metadata and one processed fold."""
    metadata = pd.DataFrame(
        {
            "ecg_id": [1, 2],
            "scp_codes": [
                {"NORM": 100.0},
                {"SR": 0.0},
            ],
            "strat_fold": [1, 1],
            "filename_lr": ["fake/record1", "fake/record2"],
            "filename_hr": ["fake/record1_hr", "fake/record2_hr"],
        }
    ).set_index("ecg_id")

    statements = pd.DataFrame(
        {
            "diagnostic": [1.0],
            "diagnostic_class": ["NORM"],
        },
        index=["NORM"],
    )

    # Tạo cấu trúc thư mục giống dự án thật:
    # data/raw/ptb-xl
    # data/processed
    data_dir = tmp_path / "data" / "raw" / "ptb-xl"
    processed_dir = tmp_path / "data" / "processed"

    data_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    monkeypatch.setattr(
        "ecg.data.dataset.load_metadata",
        lambda data_dir: metadata.copy(),
    )
    monkeypatch.setattr(
        "ecg.data.dataset.load_scp_statements",
        lambda data_dir: statements.copy(),
    )

    signals = np.stack(
        [
            np.full((12, 1000), 1.0, dtype=np.float32),
            np.full((12, 1000), 2.0, dtype=np.float32),
        ]
    )

    np.savez_compressed(
        processed_dir / "fold_1.npz",
        signals=signals,
        ecg_ids=np.array([1, 2], dtype=np.int64),
    )

    return data_dir


def test_dataset_keeps_record_without_superclass(fake_dataset_files):
    dataset = ECGDataset(fake_dataset_files, folds=(1,))

    assert len(dataset) == 2
    assert dataset.metadata.loc[2, "diagnostic_superclass"] == []


def test_unlabeled_record_returns_all_zero_target(fake_dataset_files):
    dataset = ECGDataset(fake_dataset_files, folds=(1,))

    signal, target = dataset[1]

    assert signal.shape == (12, 1000)
    assert target.shape == (5,)
    assert target.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]

    # ECG ID 2 phải lấy đúng tín hiệu của ID 2 trong file NPZ.
    assert torch_value(signal[0, 0]) == 2.0


def torch_value(value):
    """Convert a scalar tensor to a Python float."""
    return float(value.item())


@pytest.fixture
def many_records(tmp_path, monkeypatch, fake_dataset_files):
    """Create 20 NORM records split between folds 1 and 9."""
    metadata = pd.DataFrame(
        {
            "ecg_id": list(range(1, 21)),
            "scp_codes": [{"NORM": 100.0}] * 20,
            "strat_fold": [1] * 10 + [9] * 10,
            "filename_lr": [
                f"fake/record{i}" for i in range(1, 21)
            ],
            "filename_hr": [
                f"fake/record{i}_hr" for i in range(1, 21)
            ],
        }
    ).set_index("ecg_id")

    monkeypatch.setattr(
        "ecg.data.dataset.load_metadata",
        lambda data_dir: metadata.copy(),
    )

    processed_dir = fake_dataset_files.parents[1] / "processed"

    for fold, ecg_ids in (
        (1, np.arange(1, 11)),
        (9, np.arange(11, 21)),
    ):
        signals = np.stack(
            [
                np.full(
                    (12, 1000),
                    float(ecg_id),
                    dtype=np.float32,
                )
                for ecg_id in ecg_ids
            ]
        )

        np.savez_compressed(
            processed_dir / f"fold_{fold}.npz",
            signals=signals,
            ecg_ids=ecg_ids.astype(np.int64),
        )

    return fake_dataset_files


def test_sample_n_keeps_requested_folds_and_is_reproducible(many_records):
    first = ECGDataset(many_records, folds=(9,), sample_n=4, seed=7)
    second = ECGDataset(many_records, folds=(9,), sample_n=4, seed=7)

    assert len(first) == 4
    assert set(first.metadata["strat_fold"]) == {9}
    assert list(first.metadata.index) == list(second.metadata.index)
    assert first.metadata.index.is_monotonic_increasing


def test_sample_n_larger_than_fold_keeps_all_records(many_records):
    dataset = ECGDataset(many_records, folds=(1,), sample_n=100)

    assert len(dataset) == 10


def test_sample_n_must_be_positive(many_records):
    with pytest.raises(ValueError, match="sample_n"):
        ECGDataset(many_records, folds=(1,), sample_n=0)


def test_dataset_loads_signal_from_correct_fold(many_records):
    dataset = ECGDataset(many_records, folds=(9,))

    signal, target = dataset[0]

    assert signal.shape == (12, 1000)
    assert signal.dtype.name == "float32" if hasattr(signal.dtype, "name") else True
    assert float(signal[0, 0].item()) == 11.0
    assert target.shape == (5,)
    assert target[0].item() == 1.0
