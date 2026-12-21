"""Tests cho tập drift (make_drift_set), đặc trưng tín hiệu và báo cáo Evidently."""

import json

import numpy as np
import pandas as pd
import pytest
import wfdb

from ecg.data.dataset import ECGDataset
from ecg.data.preprocess import preprocess_ecg
from ecg.monitoring import drift_report, make_drift_set
from ecg.monitoring.features import FEATURE_COLUMNS, signal_features
from ecg.train.evaluate import parse_args as evaluate_args

FS = 100
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def synthetic_ecg(seed: int) -> np.ndarray:
    """Tín hiệu giả (1000, 12) mV: xung nhọn mỗi giây (giống QRS) cộng sóng chậm."""
    rng = np.random.default_rng(seed)
    t = np.arange(10 * FS) / FS
    beats = np.exp(-(((t % 1.0) - 0.5) ** 2) / (2 * 0.02**2))
    slow = 0.1 * np.sin(2 * np.pi * 1.2 * t)
    gains = rng.uniform(0.5, 1.5, size=12)
    return (beats[:, None] + slow[:, None]) * gains + 0.01 * rng.standard_normal(
        (t.size, 12)
    )


def test_select_drifted_picks_exact_count_and_is_repeatable():
    a = make_drift_set.select_drifted(101, 0.5, np.random.default_rng(1))
    b = make_drift_set.select_drifted(101, 0.5, np.random.default_rng(1))

    assert a.sum() == 50
    assert np.array_equal(a, b)
    assert make_drift_set.select_drifted(10, 0.0, np.random.default_rng(1)).sum() == 0


def test_gaussian_noise_matches_requested_snr():
    rng = np.random.default_rng(0)
    signal = rng.standard_normal((200_000, 2)) * np.array([1.0, 3.0])
    noisy = make_drift_set.add_gaussian_noise(signal, 10.0, rng)
    noise = noisy - signal

    snr = 10 * np.log10(signal.var(axis=0) / noise.var(axis=0))
    assert np.allclose(snr, 10.0, atol=0.1)


def test_gaussian_noise_leaves_flat_lead_unchanged():
    signal = np.zeros((1000, 12))
    signal[:, 0] = np.sin(np.arange(1000))
    noisy = make_drift_set.add_gaussian_noise(signal, 5.0, np.random.default_rng(0))

    assert np.array_equal(noisy[:, 1:], signal[:, 1:])


def test_baseline_wander_has_requested_amplitude_and_frequency():
    signal = np.zeros((1000, 12))
    out = make_drift_set.add_baseline_wander(
        signal, FS, 0.5, 0.2, np.random.default_rng(0)
    )

    assert np.allclose(np.abs(out).max(axis=0), 0.5, atol=1e-3)
    spectrum = np.abs(np.fft.rfft(out[:, 0]))
    assert np.fft.rfftfreq(1000, 1 / FS)[spectrum.argmax()] == pytest.approx(0.2)


def test_signal_features_react_to_each_scenario():
    raw = synthetic_ecg(0)
    rng = np.random.default_rng(0)

    def features(signal):
        processed = preprocess_ecg(signal, original_rate=FS).T
        return signal_features(processed, signal, FS)

    clean = features(raw)
    noisy = features(make_drift_set.add_gaussian_noise(raw, 5.0, rng))
    wander = features(make_drift_set.add_baseline_wander(raw, FS, 1.0, 0.2, rng))

    assert set(clean) == set(FEATURE_COLUMNS)
    assert noisy["hf_ratio"] > clean["hf_ratio"]
    assert noisy["kurtosis"] < clean["kurtosis"]
    assert wander["baseline_ratio"] > clean["baseline_ratio"]
    # Bộ lọc thông cao 0,5 Hz chặn trôi đường nền: tín hiệu model nhận gần như không đổi.
    assert wander["hf_ratio"] == pytest.approx(clean["hf_ratio"], rel=0.05)


def test_signal_features_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="cùng kích"):
        signal_features(np.zeros((12, 1000)), np.zeros((12, 1000)))


@pytest.fixture
def fake_ptbxl(tmp_path, monkeypatch):
    """6 bản ghi WFDB giả: ecg_id 1-3 ở fold 9, 4-6 ở fold 10."""
    raw_dir = tmp_path / "raw"
    (raw_dir / "records100").mkdir(parents=True)
    rows = []
    for ecg_id in range(1, 7):
        name = f"{ecg_id:05d}_lr"
        wfdb.wrsamp(
            name,
            fs=FS,
            units=["mV"] * 12,
            sig_name=LEADS,
            p_signal=synthetic_ecg(ecg_id),
            fmt=["16"] * 12,
            adc_gain=[1000.0] * 12,
            baseline=[0] * 12,
            write_dir=str(raw_dir / "records100"),
        )
        rows.append(
            {
                "ecg_id": ecg_id,
                "scp_codes": {"NORM": 100.0},
                "strat_fold": 9 if ecg_id <= 3 else 10,
                "filename_lr": f"records100/{name}",
                "filename_hr": f"records500/{ecg_id:05d}_hr",
            }
        )
    metadata = pd.DataFrame(rows).set_index("ecg_id")
    statements = pd.DataFrame(
        {"diagnostic": [1.0], "diagnostic_class": ["NORM"]}, index=["NORM"]
    )
    for module in ("ecg.monitoring.make_drift_set", "ecg.data.dataset"):
        monkeypatch.setattr(f"{module}.load_metadata", lambda d: metadata.copy())
    monkeypatch.setattr(
        "ecg.data.dataset.load_scp_statements", lambda d: statements.copy()
    )
    return raw_dir


def run_make(raw_dir, out_dir, *extra):
    make_drift_set.main(
        ["--raw-dir", str(raw_dir), "--output-dir", str(out_dir), *extra]
    )


def test_make_drift_set_writes_dataset_compatible_files(fake_ptbxl, tmp_path):
    out = tmp_path / "gaussian"
    run_make(fake_ptbxl, out, "--scenario", "gaussian", "--folds", "10")

    with np.load(out / "fold_10.npz") as data:
        assert data["signals"].shape == (3, 12, 1000)
        assert data["signals"].dtype == np.float32
        assert list(data["ecg_ids"]) == [4, 5, 6]
        assert data["drifted"].sum() == 2  # round(3 * 0.5)
    features = pd.read_csv(out / "features_fold_10.csv")
    assert list(features.columns) == ["ecg_id", "drifted", *FEATURE_COLUMNS]
    config = json.loads((out / "drift_set.json").read_text(encoding="utf-8"))
    assert config["snr_db"] == 10.0
    assert config["drifted_records"] == {"10": 2}

    # Đọc được bằng ECGDataset như data/processed.
    dataset = ECGDataset(fake_ptbxl, folds=(10,), processed_dir=out)
    assert dataset[0][0].shape == (12, 1000)

    # Bản ghi WFDB drift đọc lại được, 100 Hz, 10 giây.
    names = sorted(p.stem for p in (out / "wfdb").glob("*.hea"))
    assert len(names) == 2
    signal, fields = wfdb.rdsamp(str(out / "wfdb" / names[0]))
    assert signal.shape == (1000, 12) and fields["fs"] == FS


def test_make_drift_set_is_repeatable_and_none_is_clean(fake_ptbxl, tmp_path):
    for name in ("a", "b"):
        run_make(fake_ptbxl, tmp_path / name, "--scenario", "gaussian", "--folds", "10")
    with (
        np.load(tmp_path / "a" / "fold_10.npz") as a,
        np.load(tmp_path / "b" / "fold_10.npz") as b,
    ):
        assert np.array_equal(a["signals"], b["signals"])

    run_make(fake_ptbxl, tmp_path / "clean", "--scenario", "none", "--folds", "9", "10")
    with np.load(tmp_path / "clean" / "fold_10.npz") as data:
        assert not data["drifted"].any()
    assert not (tmp_path / "clean" / "wfdb").exists()


def drift_frames(shift: float, n: int = 2000):
    rng = np.random.default_rng(0)
    columns = list(FEATURE_COLUMNS)
    reference = pd.DataFrame(rng.normal(0, 1, (n, len(columns))), columns=columns)
    current = pd.DataFrame(rng.normal(0, 1, (n, len(columns))), columns=columns)
    current["hf_ratio"] += shift
    return reference, current, columns


def test_run_report_flags_only_shifted_column():
    reference, current, columns = drift_frames(shift=1.0)

    _, summary = drift_report.run_report(reference, current, columns, 0.1, 0.05, 0.5)

    assert summary["columns"]["hf_ratio"]["psi_drift"]
    assert summary["columns"]["hf_ratio"]["ks_drift"]
    assert summary["psi_drifted_columns"] == 1
    assert summary["dataset_drift"] is False


def test_run_report_dataset_drift_when_share_reached():
    reference, current, columns = drift_frames(shift=1.0)

    _, summary = drift_report.run_report(
        reference, current, columns, 0.1, 0.05, 1 / len(columns)
    )

    assert summary["dataset_drift"] is True


def test_drift_report_main_writes_outputs(fake_ptbxl, tmp_path):
    run_make(fake_ptbxl, tmp_path / "clean", "--scenario", "none", "--folds", "9")
    run_make(fake_ptbxl, tmp_path / "noisy", "--scenario", "gaussian", "--folds", "10")
    out = tmp_path / "report"

    drift_report.main(
        [
            "--reference-dir",
            str(tmp_path / "clean"),
            "--current-dir",
            str(tmp_path / "noisy"),
            "--output-dir",
            str(out),
        ]
    )

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_reference"] == 3 and summary["n_current"] == 3
    assert set(summary["columns"]) == set(FEATURE_COLUMNS)
    assert (out / "report.html").stat().st_size > 0
    assert (out / "report.json").is_file()


def test_evaluate_requires_artifact_name_for_other_processed_dir():
    base = ["--run-id", "abc", "--split", "test", "--allow-test"]
    drift = ["--processed-dir", "data/drift/gaussian-snr10"]

    with pytest.raises(SystemExit):
        evaluate_args(base + drift)
    with pytest.raises(SystemExit):
        evaluate_args(base + drift + ["--artifact-name", "test.json"])
    with pytest.raises(SystemExit):
        evaluate_args(base + drift + ["--artifact-name", "sub/x.json"])

    args = evaluate_args(base + drift + ["--artifact-name", "test-gaussian.json"])
    assert args.artifact_name == "test-gaussian.json"
    assert (
        evaluate_args(base + ["--processed-dir", "./data/processed"]).artifact_name
        is None
    )
    assert evaluate_args(base).processed_dir is None
