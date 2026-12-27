import json

import numpy as np
import pytest

from ecg.data.labels import SUPERCLASSES
from ecg.train.evaluate import (
    evaluate_predictions,
    load_thresholds,
    parse_args,
    select_thresholds,
    validate_thresholds,
    write_thresholds,
)


def test_evaluate_predictions_counts_confusion_matrix_per_class():
    targets = np.array(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    probabilities = np.array(
        [
            [0.9, 0.1, 0.1, 0.1, 0.1],
            [0.4, 0.8, 0.1, 0.1, 0.1],
            [0.6, 0.7, 0.1, 0.1, 0.1],
            [0.1, 0.2, 0.1, 0.1, 0.1],
        ],
        dtype=np.float32,
    )

    result = evaluate_predictions(targets, probabilities)

    assert result["n_records"] == 4
    assert result["threshold"] == 0.5
    assert result["thresholds"] == {name: 0.5 for name in SUPERCLASSES}
    assert result["confusion_matrix"]["NORM"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert result["confusion_matrix"]["MI"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert result["confusion_matrix"]["HYP"] == {"tn": 4, "fp": 0, "fn": 0, "tp": 0}
    assert set(result["per_class_f1"]) == set(SUPERCLASSES)
    assert result["auc_micro"] is not None


def test_evaluate_predictions_writes_null_when_auc_is_undefined():
    targets = np.zeros((3, len(SUPERCLASSES)), dtype=np.float32)
    probabilities = np.full((3, len(SUPERCLASSES)), 0.2, dtype=np.float32)

    result = evaluate_predictions(targets, probabilities)

    assert result["auc_macro"] is None
    assert result["auc_micro"] is None


def test_evaluate_predictions_rejects_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        evaluate_predictions(np.zeros((2, 3)), np.zeros((2, 3)))


def test_test_split_requires_allow_test():
    with pytest.raises(SystemExit):
        parse_args(["--run-id", "abc", "--split", "test"])

    args = parse_args(["--run-id", "abc", "--split", "test", "--allow-test"])
    assert args.split == "test"


def test_default_split_is_validation():
    assert parse_args(["--run-id", "abc"]).split == "val"


def test_select_thresholds_returns_one_threshold_per_class():
    targets = np.zeros((4, len(SUPERCLASSES)), dtype=np.float32)
    probabilities = np.full_like(targets, 0.1)

    targets[:, 0] = [1, 1, 0, 0]
    probabilities[:, 0] = [0.8, 0.7, 0.2, 0.1]

    result = select_thresholds(
        targets,
        probabilities,
        threshold_grid=np.array([0.3, 0.5, 0.7]),
    )

    assert set(result) == set(SUPERCLASSES)
    assert result[SUPERCLASSES[0]] == 0.5


def test_select_thresholds_tie_prefers_threshold_closest_to_half():
    targets = np.zeros((2, len(SUPERCLASSES)), dtype=np.float32)
    probabilities = np.full_like(targets, 0.1)

    targets[:, 0] = [1, 0]
    probabilities[:, 0] = [0.8, 0.2]

    result = select_thresholds(
        targets,
        probabilities,
        threshold_grid=np.array([0.3, 0.5, 0.7]),
    )

    assert result[SUPERCLASSES[0]] == 0.5


def test_evaluate_predictions_uses_per_class_thresholds():
    targets = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    probabilities = np.array(
        [
            [0.6, 0.4, 0.1, 0.1, 0.1],
            [0.4, 0.6, 0.1, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    thresholds = {name: 0.5 for name in SUPERCLASSES}
    thresholds["NORM"] = 0.7
    thresholds["MI"] = 0.3

    result = evaluate_predictions(targets, probabilities, thresholds)

    assert result["threshold"] is None
    assert result["thresholds"] == thresholds
    assert result["confusion_matrix"]["NORM"]["fn"] == 1
    assert result["confusion_matrix"]["MI"]["fp"] == 1


def testvalidate_thresholds_rejects_missing_class():
    thresholds = {name: 0.5 for name in SUPERCLASSES}
    thresholds.pop(SUPERCLASSES[0])

    with pytest.raises(ValueError, match="Thiếu"):
        validate_thresholds(thresholds)


@pytest.mark.parametrize("invalid_value", [-0.1, 1.1, float("nan"), "0.5"])
def testvalidate_thresholds_rejects_invalid_values(invalid_value):
    thresholds = {name: 0.5 for name in SUPERCLASSES}
    thresholds[SUPERCLASSES[0]] = invalid_value

    with pytest.raises((TypeError, ValueError)):
        validate_thresholds(thresholds)


def testload_thresholds_reads_json(tmp_path):
    expected = {name: 0.5 for name in SUPERCLASSES}
    path = tmp_path / "thresholds.json"
    path.write_text(
        json.dumps({"thresholds": expected}),
        encoding="utf-8",
    )

    assert load_thresholds(path) == expected


def testload_thresholds_checks_run_id(tmp_path):
    thresholds = {name: 0.5 for name in SUPERCLASSES}
    path = tmp_path / "thresholds.json"
    path.write_text(
        json.dumps({"run_id": "abc", "thresholds": thresholds}),
        encoding="utf-8",
    )

    assert load_thresholds(path, "abc") == thresholds
    with pytest.raises(ValueError, match="run_id"):
        load_thresholds(path, "xyz")


def test_parse_args_accepts_thresholds_file():
    args = parse_args(
        [
            "--run-id",
            "abc",
            "--thresholds",
            "thresholds.json",
        ]
    )

    assert args.thresholds == "thresholds.json"


def test_select_thresholds_rejects_non_binary_targets():
    targets = np.zeros((2, len(SUPERCLASSES)), dtype=np.float32)
    probabilities = np.full_like(targets, 0.5)
    targets[0, 0] = 2

    with pytest.raises(ValueError, match="0 hoặc 1"):
        select_thresholds(targets, probabilities)


@pytest.mark.parametrize(
    "invalid_probability",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_select_thresholds_rejects_invalid_probabilities(invalid_probability):
    targets = np.zeros((2, len(SUPERCLASSES)), dtype=np.float32)
    probabilities = np.full_like(targets, 0.5)
    probabilities[0, 0] = invalid_probability

    with pytest.raises(ValueError):
        select_thresholds(targets, probabilities)


def test_save_thresholds_only_on_validation():
    args = parse_args(["--run-id", "abc", "--save-thresholds", "thr.json"])
    assert args.save_thresholds == "thr.json"

    with pytest.raises(SystemExit):
        parse_args(
            [
                "--run-id",
                "abc",
                "--split",
                "test",
                "--allow-test",
                "--save-thresholds",
                "thr.json",
            ]
        )


def test_write_thresholds_is_readable_byload_thresholds(tmp_path):
    thresholds = {name: 0.3 + 0.1 * i for i, name in enumerate(SUPERCLASSES)}
    path = write_thresholds(
        tmp_path / "run" / "thresholds.json", "abc", thresholds, "data/drift/x"
    )

    content = json.loads(path.read_text(encoding="utf-8"))
    assert content["run_id"] == "abc"
    assert content["folds"] == [9]
    assert content["processed_dir"] == "data/drift/x"
    assert load_thresholds(path, "abc") == thresholds


def test_write_thresholds_rejects_missing_class(tmp_path):
    with pytest.raises(ValueError, match="Thiếu"):
        write_thresholds(tmp_path / "t.json", "abc", {"NORM": 0.5}, None)


def test_evaluate_requires_artifact_name_for_other_processed_dir():
    base = ["--run-id", "abc", "--split", "test", "--allow-test"]
    drift = ["--processed-dir", "data/drift/gaussian-snr10"]

    with pytest.raises(SystemExit):
        parse_args(base + drift)
    with pytest.raises(SystemExit):
        parse_args(base + drift + ["--artifact-name", "test.json"])
    with pytest.raises(SystemExit):
        parse_args(base + drift + ["--artifact-name", "sub/x.json"])

    args = parse_args(base + drift + ["--artifact-name", "test-gaussian.json"])
    assert args.artifact_name == "test-gaussian.json"
    assert (
        parse_args(base + ["--processed-dir", "./data/processed"]).artifact_name is None
    )
    assert parse_args(base).processed_dir is None
