"""Kiểm thử ECGDataset đọc dữ liệu đã tiền xử lý data/processed/fold_<k>.npz."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ecg.data.dataset import ECGDataset, processed_file, serving_params


def write_fold(processed_dir, fold, ecg_ids, signals, **overrides):
    params = {**serving_params(), **overrides}
    np.savez_compressed(
        processed_file(processed_dir, fold),
        signals=signals.astype(np.float32),
        ecg_ids=np.asarray(ecg_ids, dtype=np.int64),
        sampling_rate=np.int64(params["sampling_rate"]),
        lowcut=np.float64(params["lowcut"]),
        highcut=np.float64(params["highcut"]),
        order=np.int64(params["order"]),
    )


@pytest.fixture
def records(tmp_path, monkeypatch):
    """20 bản ghi NORM, ecg_id 1-10 ở fold 1, 11-20 ở fold 9; tín hiệu = ecg_id."""
    metadata = pd.DataFrame(
        {
            "ecg_id": list(range(1, 21)),
            "scp_codes": [{"NORM": 100.0}] * 20,
            "strat_fold": [1] * 10 + [9] * 10,
            "filename_lr": [f"fake/record{i}_lr" for i in range(1, 21)],
            "filename_hr": [f"fake/record{i}_hr" for i in range(1, 21)],
        }
    ).set_index("ecg_id")
    statements = pd.DataFrame(
        {"diagnostic": [1.0], "diagnostic_class": ["NORM"]}, index=["NORM"]
    )
    monkeypatch.setattr(
        "ecg.data.dataset.load_metadata", lambda data_dir: metadata.copy()
    )
    monkeypatch.setattr(
        "ecg.data.dataset.load_scp_statements", lambda data_dir: statements.copy()
    )

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    for fold, ids in ((1, range(1, 11)), (9, range(11, 21))):
        # Ghi ngược thứ tự để kiểm dataset tự xếp theo ecg_id.
        ids = list(ids)[::-1]
        signals = np.stack([np.full((12, 1000), float(i)) for i in ids])
        write_fold(processed_dir, fold, ids, signals)
    return tmp_path, processed_dir


def test_reads_signal_of_matching_ecg_id(records):
    data_dir, processed_dir = records
    dataset = ECGDataset(data_dir, folds=(9,), processed_dir=processed_dir)

    signal, target = dataset[0]

    assert signal.shape == (12, 1000)
    assert signal.dtype == torch.float32
    assert signal[0, 0].item() == 11.0
    assert target.sum().item() == 1.0


def test_sample_n_picks_same_records_as_raw_mode(records):
    data_dir, processed_dir = records
    lazy = ECGDataset(data_dir, folds=(1, 9), sample_n=5, seed=3)
    fast = ECGDataset(
        data_dir, folds=(1, 9), sample_n=5, seed=3, processed_dir=processed_dir
    )

    assert list(fast.metadata.index) == list(lazy.metadata.index)
    for i, ecg_id in enumerate(fast.metadata.index):
        assert fast[i][0][0, 0].item() == float(ecg_id)


def test_missing_fold_file_raises(records):
    data_dir, processed_dir = records
    processed_file(processed_dir, 9).unlink()

    with pytest.raises(FileNotFoundError, match="dvc"):
        ECGDataset(data_dir, folds=(9,), processed_dir=processed_dir)


def test_missing_record_raises(records):
    data_dir, processed_dir = records
    signals = np.stack([np.full((12, 1000), float(i)) for i in range(11, 20)])
    write_fold(processed_dir, 9, list(range(11, 20)), signals)

    with pytest.raises(ValueError, match="ecg_id 20"):
        ECGDataset(data_dir, folds=(9,), processed_dir=processed_dir)


def test_filter_params_must_match_serving(records):
    data_dir, processed_dir = records
    signals = np.stack([np.full((12, 1000), float(i)) for i in range(11, 21)])
    write_fold(processed_dir, 9, list(range(11, 21)), signals, highcut=30.0)

    with pytest.raises(ValueError, match="highcut"):
        ECGDataset(data_dir, folds=(9,), processed_dir=processed_dir)


def load_script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "preprocess_ptbxl.py"
    spec = importlib.util.spec_from_file_location("preprocess_ptbxl", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_output_matches_raw_mode(records, monkeypatch):
    """File do script ghi phải cho đúng tín hiệu như đường đọc WFDB thô (= serving)."""
    data_dir, processed_dir = records
    rng = np.random.default_rng(0)
    raw = {i: rng.normal(size=(1000, 12)) for i in range(1, 21)}

    def fake_load(data_dir, filename, sampling_rate=100):
        return raw[int(filename.split("record")[1].split("_")[0])], {"fs": 100}

    monkeypatch.setattr("ecg.data.dataset.load_record", fake_load)
    monkeypatch.setattr(
        "ecg.data.dataset.validate_signal", lambda signal, fields, rate: None
    )
    script = load_script()
    monkeypatch.setattr(script, "load_validated_record", fake_load)

    lazy = ECGDataset(data_dir, folds=(9,))
    params = serving_params()
    script.preprocess_fold(
        raw_dir=data_dir,
        output_dir=processed_dir,
        metadata=lazy.metadata,
        fold=9,
        lowcut=params["lowcut"],
        highcut=params["highcut"],
        order=params["order"],
        target_rate=params["sampling_rate"],
    )
    fast = ECGDataset(data_dir, folds=(9,), processed_dir=processed_dir)

    for i in range(len(lazy)):
        assert torch.allclose(lazy[i][0], fast[i][0], atol=1e-6)
        assert torch.equal(lazy[i][1], fast[i][1])
