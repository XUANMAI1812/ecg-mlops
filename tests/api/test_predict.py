"""Smoke test cho service BentoML: /predict trả 200 và đúng schema, bản ghi sai trả 422.

Model thay bằng model giả (không cần MLflow); bản ghi WFDB là dữ liệu tổng hợp tạo
bằng wfdb.wrsamp, không phải PTB-XL.
"""

from pathlib import Path

import numpy as np
import pytest
import wfdb
from starlette.testclient import TestClient

from ecg.data.labels import SUPERCLASSES
from ecg.serving import bento_service

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
THRESHOLDS = {"NORM": 0.44, "MI": 0.71, "STTC": 0.6, "CD": 0.7, "HYP": 0.68}
# sigmoid: 0.881, 0.119, 0.5, ~0, ~1
LOGITS = [2.0, -2.0, 0.0, -10.0, 10.0]


class FakeModel:
    def __init__(self):
        self.inputs = []

    def predict(self, data):
        self.inputs.append(data)
        return np.array([LOGITS], dtype=np.float32)


@pytest.fixture(scope="module")
def service():
    """Tạo app một lần cho cả file: BentoML đăng ký metric Prometheus mỗi lần tạo
    app, tạo lại trong cùng tiến trình sẽ báo trùng metric."""
    fake = FakeModel()

    def fake_load(**_):
        return bento_service.LoadedModel(fake, THRESHOLDS, "7")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bento_service, "load_from_registry", fake_load)
        with TestClient(bento_service.ECGService.to_asgi()) as test_client:
            yield test_client, fake


@pytest.fixture
def client(service):
    return service[0]


@pytest.fixture
def model(service):
    fake = service[1]
    fake.inputs.clear()
    return fake


def write_record(
    directory: Path, fs: int = 100, seconds: int = 10, n_leads: int = 12
) -> tuple[Path, Path]:
    signal = np.random.default_rng(0).normal(0, 0.1, size=(fs * seconds, n_leads))
    wfdb.wrsamp(
        "00001_lr",
        fs=fs,
        units=["mV"] * n_leads,
        sig_name=LEADS[:n_leads],
        p_signal=signal,
        fmt=["16"] * n_leads,
        write_dir=str(directory),
    )
    return directory / "00001_lr.dat", directory / "00001_lr.hea"


def post_record(client, dat: Path, hea: Path):
    # Tên file upload khác tên bản ghi, giống khi người dùng tải file lên.
    return client.post(
        "/predict",
        files={
            "dat": ("upload.dat", dat.read_bytes()),
            "hea": ("upload.hea", hea.read_bytes()),
        },
    )


def test_health_endpoints(client):
    assert client.get("/livez").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_predict_returns_schema(client, model, tmp_path):
    response = post_record(client, *write_record(tmp_path))

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "probabilities",
        "predictions",
        "thresholds",
        "model_version",
        "latency_ms",
        "disclaimer",
    }
    assert list(body["probabilities"]) == list(SUPERCLASSES)
    assert body["probabilities"]["STTC"] == pytest.approx(0.5)
    assert all(0 <= p <= 1 for p in body["probabilities"].values())
    assert body["predictions"] == {
        "NORM": True,
        "MI": False,
        "STTC": False,
        "CD": False,
        "HYP": True,
    }
    assert body["thresholds"] == THRESHOLDS
    assert body["model_version"] == "7"
    assert body["latency_ms"] >= 0
    assert body["disclaimer"]

    (batch,) = model.inputs
    assert batch.shape == (1, 12, 1000)
    assert batch.dtype == np.float32


@pytest.mark.parametrize(
    "record",
    [
        {"fs": 500},
        {"seconds": 5},
        {"n_leads": 6},
    ],
    ids=["500hz", "5-giay", "6-dao-trinh"],
)
def test_predict_rejects_record_unlike_training_data(client, model, tmp_path, record):
    response = post_record(client, *write_record(tmp_path, **record))

    assert response.status_code == 422
    assert model.inputs == []


def test_predict_rejects_broken_dat(client, tmp_path):
    _, hea = write_record(tmp_path)
    broken = tmp_path / "broken.dat"
    broken.write_bytes(b"xx")

    assert post_record(client, broken, hea).status_code == 422


def test_predict_rejects_header_pointing_outside(client, tmp_path):
    dat, hea = write_record(tmp_path)
    hea.write_text(hea.read_text().replace("00001_lr.dat", "../etc.dat"))

    assert post_record(client, dat, hea).status_code == 422


def test_predict_requires_both_files(client, tmp_path):
    dat, _ = write_record(tmp_path)

    response = client.post("/predict", files={"dat": ("upload.dat", dat.read_bytes())})

    assert response.status_code == 400


def test_ui_page_is_served(client):
    response = client.get("/ui/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'fetch("/predict"' in response.text
    # Không chặn theo tên tệp; .dat không khớp checksum của .hea thì chỉ cảnh báo.
    assert "nameMismatch" not in response.text
    assert "checkPair" in response.text and "doneMismatch" in response.text
    # Vẽ tín hiệu 12 đạo trình trên giấy ECG 25 mm/s, 10 mm/mV.
    assert 'id="ecg"' in response.text
    assert "drawEcg" in response.text and "speed: 25, gain: 10" in response.text
