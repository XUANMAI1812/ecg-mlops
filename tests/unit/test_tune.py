"""Kiểm thử tinh chỉnh tham số (tune.py): cache dữ liệu trong bộ nhớ, cấu hình study, tham số CLI.

Các hook của train() mà tune.py dùng được kiểm ở test_train.py.
"""

from __future__ import annotations

import optuna
import pytest
import torch

from ecg.train.tune import InMemoryDataset, ensure_study_config, parse_args


def test_in_memory_dataset_matches_source(datasets):
    source = datasets[0]
    cached = InMemoryDataset(source)

    assert len(cached) == len(source)
    assert cached.metadata is source.metadata
    for index in range(len(source)):
        signal, target = cached[index]
        assert torch.equal(signal, source[index][0])
        assert torch.equal(target, source[index][1])


def test_train_same_result_with_in_memory_cache(make_args, run_tuning_train, datasets):
    plain, _ = run_tuning_train(make_args(), datasets)
    cached, _ = run_tuning_train(
        make_args(), tuple(InMemoryDataset(ds) for ds in datasets)
    )

    assert plain == pytest.approx(cached, abs=1e-7)


def test_study_config_saved_then_must_match():
    study = optuna.create_study(direction="maximize")
    config = {"model": "cnn1d", "epochs": 5, "batch_sizes": [16, 32, 64]}

    ensure_study_config(study, config)
    assert study.user_attrs == config
    ensure_study_config(study, dict(config))  # cùng cấu hình: không lỗi

    with pytest.raises(SystemExit, match="epochs"):
        ensure_study_config(study, {**config, "epochs": 3})


def test_default_study_name():
    full = parse_args(["run", "--model", "cnn1d", "--n-trials", "2"])
    sample = parse_args(
        ["run", "--model", "resnet1d", "--n-trials", "2", "--sample-n", "200"]
    )

    assert full.study_name == "cnn1d-aucmacro-v1"
    assert sample.study_name == "resnet1d-aucmacro-v1-s200"
    assert full.experiment == "ecg-tuning"


@pytest.mark.parametrize(
    "extra",
    [["--lr-min", "0.01", "--lr-max", "0.001"], ["--n-trials", "0"]],
)
def test_invalid_arguments_rejected(extra):
    with pytest.raises(SystemExit):
        parse_args(["run", "--model", "cnn1d", "--n-trials", "2", *extra])
