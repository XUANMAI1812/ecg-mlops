"""Service BentoML phục vụ dự đoán ECG đa nhãn (5 superclass PTB-XL).

POST /predict nhận một bản ghi WFDB gồm 2 file: dat (.dat) và hea (.hea). Bản ghi phải
giống dữ liệu train: 100 Hz, 10 giây, 12 đạo trình. Tín hiệu được kiểm tra bằng
validate_signal và tiền xử lý bằng preprocess_ecg như lúc train, rồi đưa vào model nạp
từ MLflow Model Registry. Kết quả: xác suất từng lớp, nhãn sau khi áp ngưỡng riêng từng
lớp (artifact ngưỡng đi kèm version model), ngưỡng đã dùng, version model, thời gian xử
lý. Bản ghi sai định dạng trả 422.

Kiểm tra sức khoẻ: GET /livez, GET /readyz (có sẵn trong BentoML).

Biến môi trường:
    MLFLOW_TRACKING_URI  địa chỉ MLflow (mặc định http://127.0.0.1:5000)
    ECG_MODEL_NAME       registered model (mặc định ecg_classifier)
    ECG_MODEL_ALIAS      alias cần nạp (mặc định staging)

Chạy cục bộ (từ gốc repo, venv đã kích hoạt, MLflow server đang chạy):
    PYTHONPATH=src bentoml serve ecg.serving.bento_service:ECGService \
        --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import bentoml
import mlflow
import numpy as np
import torch
import wfdb
from bentoml.exceptions import UnprocessableEntity
from starlette.applications import Starlette
from starlette.responses import FileResponse
from starlette.routing import Route

from ecg.data.dataset import TARGET_RATE
from ecg.data.labels import SUPERCLASSES
from ecg.data.load import validate_signal
from ecg.data.preprocess import preprocess_ecg
from ecg.train.evaluate import validate_thresholds
from ecg.train.tracking import (
    DEFAULT_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    THRESHOLDS_TAG,
)

SAMPLING_RATE = TARGET_RATE  # chỉ nhận bản ghi cùng tần số với dữ liệu train
DEFAULT_MODEL_ALIAS = "staging"
DISCLAIMER = (
    "Kết quả chỉ phục vụ mục đích học thuật, không phải thiết bị y tế, "
    "không dùng để chẩn đoán."
)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")

STATIC_DIR = Path(__file__).parent / "static"


async def serve_ui(request):
    """Trả trang giao diện demo (static/index.html)."""
    return FileResponse(STATIC_DIR / "index.html")


class Predictor(Protocol):
    """Model nhận mảng (batch, 12, 1000) và trả logits; mlflow.pyfunc và model giả trong test đều khớp."""

    def predict(self, data: np.ndarray) -> Any: ...


@dataclass(frozen=True)
class LoadedModel:
    """Model kèm bộ ngưỡng và version trong Registry."""

    model: Predictor
    thresholds: dict[str, float]
    version: str


def load_from_registry(
    name: str = DEFAULT_MODEL_NAME,
    alias: str = DEFAULT_MODEL_ALIAS,
    tracking_uri: str = DEFAULT_TRACKING_URI,
) -> LoadedModel:
    """Nạp version đang mang alias cùng file ngưỡng đi kèm version đó."""
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(name, alias)

    artifact = version.tags.get(THRESHOLDS_TAG)
    if not artifact:
        raise RuntimeError(
            f"Version {version.version} của {name} thiếu tag {THRESHOLDS_TAG}; "
            "đăng ký lại bằng scripts/register_model.py"
        )
    path = mlflow.artifacts.download_artifacts(
        run_id=version.run_id, artifact_path=artifact
    )
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    if content.get("run_id") != version.run_id:
        raise RuntimeError(
            f"File ngưỡng ghi run_id {content.get('run_id')}, "
            f"version {version.version} thuộc run {version.run_id}"
        )

    # Nạp theo số version (không theo alias) để model và ngưỡng chắc chắn cùng version.
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version.version}")
    return LoadedModel(
        model=model,
        thresholds=validate_thresholds(content["thresholds"]),
        version=str(version.version),
    )


def read_record(dat: Path, hea: Path) -> tuple[np.ndarray, dict]:
    """Đọc bản ghi WFDB từ 2 file upload; sai định dạng thì raise ValueError.

    File upload có tên tạm, nên chép vào thư mục riêng theo đúng tên ghi trong header:
    tên bản ghi (dòng đầu) cho file .hea và tên file tín hiệu cho file .dat.
    """
    lines = [
        line
        for line in hea.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not lines:
        raise ValueError("File .hea rỗng")
    record_name = lines[0].split()[0]
    if not _SAFE_NAME.match(record_name):
        raise ValueError(f"Tên bản ghi trong .hea không hợp lệ: {record_name!r}")

    with tempfile.TemporaryDirectory() as tmp:
        record = Path(tmp) / record_name
        shutil.copyfile(hea, record.with_suffix(".hea"))
        try:
            header = wfdb.rdheader(str(record))
        except Exception as exc:  # wfdb báo lỗi header bằng nhiều loại
            raise ValueError(f"Không đọc được .hea: {exc}") from exc

        file_names = set(header.file_name or [])
        if len(file_names) != 1:
            raise ValueError(f".hea phải trỏ tới đúng 1 file .dat, có {file_names}")
        dat_name = file_names.pop()
        if not (dat_name.endswith(".dat") and _SAFE_NAME.match(dat_name[:-4])):
            raise ValueError(f"Tên file tín hiệu trong .hea không hợp lệ: {dat_name!r}")
        shutil.copyfile(dat, Path(tmp) / dat_name)

        try:
            signal, fields = wfdb.rdsamp(str(record))
        except Exception as exc:  # wfdb báo lỗi dữ liệu bằng nhiều loại
            raise ValueError(f"Không đọc được tín hiệu: {exc}") from exc

    validate_signal(signal, fields, SAMPLING_RATE)
    return signal, fields


def predict_record(
    loaded: LoadedModel, signal: np.ndarray
) -> tuple[dict[str, float], dict[str, bool]]:
    """Tiền xử lý như lúc train, chạy model, đổi logits thành xác suất và nhãn."""
    x = preprocess_ecg(signal, original_rate=SAMPLING_RATE, target_rate=SAMPLING_RATE)
    batch = np.ascontiguousarray(x.T[np.newaxis], dtype=np.float32)  # (1, 12, 1000)
    logits = torch.as_tensor(np.asarray(loaded.model.predict(batch)))
    # torch.sigmoid trên float32, giống evaluate.py, để xác suất khớp lúc đánh giá.
    probabilities = torch.sigmoid(logits).numpy().reshape(-1)
    if probabilities.shape != (len(SUPERCLASSES),):
        raise RuntimeError(f"Model trả shape {probabilities.shape}, kỳ vọng (5,)")

    probs = {
        name: float(p) for name, p in zip(SUPERCLASSES, probabilities, strict=True)
    }
    labels = {name: probs[name] >= loaded.thresholds[name] for name in SUPERCLASSES}
    return probs, labels


@bentoml.service(name="ecg_service", traffic={"timeout": 30})
class ECGService:
    """Nạp model và ngưỡng từ Registry một lần khi service khởi động."""

    def __init__(self) -> None:
        self.loaded = load_from_registry(
            name=os.environ.get("ECG_MODEL_NAME", DEFAULT_MODEL_NAME),
            alias=os.environ.get("ECG_MODEL_ALIAS", DEFAULT_MODEL_ALIAS),
            tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        )

    @bentoml.api(route="/predict")
    def predict(self, dat: Path, hea: Path) -> dict[str, Any]:
        """Dự đoán một bản ghi WFDB; bản ghi không hợp lệ trả 422."""
        start = time.perf_counter()
        try:
            signal, _ = read_record(dat, hea)
        except ValueError as exc:
            raise UnprocessableEntity(f"Bản ghi không hợp lệ: {exc}") from exc

        probabilities, predictions = predict_record(self.loaded, signal)
        return {
            "probabilities": probabilities,
            "predictions": predictions,
            "thresholds": self.loaded.thresholds,
            "model_version": self.loaded.version,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "disclaimer": DISCLAIMER,
        }


# Giao diện demo được phục vụ cùng BentoML service tại /ui.
ui_app = Starlette(
    routes=[
        Route("/", endpoint=serve_ui, methods=["GET"]),
    ]
)

ECGService.mount_asgi_app(ui_app, path="/ui", name="ecg-ui")
