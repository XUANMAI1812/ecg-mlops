# Kiến trúc hệ thống

![Kiến trúc tổng thể của hệ thống](images/kien-truc-tong-the.png)

## 1. Luồng hoạt động

1. **Dữ liệu.** PTB-XL v1.0.3 thô (`data/raw/ptb-xl`) và dữ liệu đã tiền xử lý
   (`data/processed/fold_<k>.npz`) được quản lý bằng DVC, lưu trên AWS S3. Stage `preprocess`
   trong `dvc.yaml` tạo lại dữ liệu đã tiền xử lý từ dữ liệu thô và `params.yaml`.
2. **Huấn luyện.** Flow Prefect `ecg-train-pipeline` chạy trên máy huấn luyện: chuẩn bị dữ liệu
   bằng DVC, kiểm tra dữ liệu, train (fold 1–8), đánh giá và chọn ngưỡng riêng từng lớp trên
   fold 9, kiểm tra run, rồi (tuỳ chọn) đăng ký model vào Model Registry với alias `staging`.
   Mọi run ghi vào MLflow.
3. **Đăng ký và chuyển bản.** Model đăng ký với tên `ecg_classifier`; alias `staging` là bản
   đang thử, `production` là bản chạy demo. Chuyển `production` làm bằng tay sau khi kiểm.
4. **Đóng gói và triển khai.** Mỗi lần merge vào `main`, GitHub Actions kiểm code, build và quét
   image, đẩy image serving lên Amazon ECR, rồi ra lệnh cho máy triển khai (EC2) kéo image mới
   qua AWS SSM Run Command. Lỗi thì máy triển khai tự quay về bản cũ.
5. **Phục vụ.** Service BentoML trên máy triển khai nạp `models:/ecg_classifier@production`
   cùng file ngưỡng đi kèm, nhận bản ghi WFDB qua `POST /predict` và phục vụ giao diện demo ở
   `/ui`. Giao diện và `/predict` ra internet qua Tailscale Funnel.
6. **Giám sát và huấn luyện lại.** Script Evidently so phân phối đặc trưng tín hiệu và xác suất
   của model giữa tập tham chiếu và tập hiện tại (PSI, KS). Khi có drift, huấn luyện lại trên dữ
   liệu có cùng loại nhiễu qua flow ở bước 2, so với bản đang chạy, rồi chuyển `production` và
   chạy lại service bằng tay.

## 2. Nơi chạy

| Máy | Chạy | Không chạy |
|---|---|---|
| Máy huấn luyện (máy ảo hoặc máy cá nhân, CPU) | Train, đánh giá, Optuna, Prefect server và worker, DVC, tạo tập drift, báo cáo Evidently | Service phục vụ người dùng |
| Máy triển khai (AWS EC2, Docker Compose) | `mlflow` (tracking + Model Registry) và `api` (BentoML), chỉ nghe `127.0.0.1` | Huấn luyện |
| GitHub Actions | Lint, test, build và quét image, đẩy ECR, gửi lệnh deploy | Huấn luyện, dữ liệu thật |

Máy triển khai chỉ mở cổng SSH. MLflow không ra internet: máy huấn luyện vào qua SSH tunnel.
Actions lấy quyền AWS bằng OIDC, không lưu access key; máy triển khai dùng IAM role.

## 3. Hợp đồng giữa các thành phần

### 3.1 Dữ liệu đã tiền xử lý

`data/processed/fold_<k>.npz` (k = 1..10), tạo bởi `scripts/preprocess_ptbxl.py`:

| Mảng | Kiểu | Ý nghĩa |
|---|---|---|
| `signals` | float32 (N, 12, 1000) | Tín hiệu đã lọc 0,5–40 Hz và chuẩn hoá z-score theo từng đạo trình |
| `ecg_ids` | int64 (N,) | `ecg_id` của từng bản ghi |
| `sampling_rate`, `lowcut`, `highcut`, `order` | số | Tham số đã dùng; phải trùng mặc định của `preprocess_ecg` |

Nhãn không lưu trong file: `ECGDataset` lấy nhãn và `strat_fold` từ `ptbxl_database.csv`. Chia
dữ liệu luôn theo `strat_fold`: fold 1–8 train, fold 9 validation (chọn epoch, chọn ngưỡng),
fold 10 chỉ để đánh giá cuối.

### 3.2 MLflow và Model Registry

- Experiment: `ecg-superdiagnostic` (train), `ecg-tuning` (Optuna), `ecg-drift` (báo cáo drift).
- Registered model `ecg_classifier`, alias `staging` và `production` (không dùng stage).
- Mỗi version có tag `thresholds_artifact` trỏ tới `serving/thresholds.json` trong run gốc:
  `{"run_id": "...", "thresholds": {"NORM": ..., "MI": ..., "STTC": ..., "CD": ..., "HYP": ...}}`.
- Model nhận mảng float32 (batch, 12, 1000) và trả logits (batch, 5); service tự áp sigmoid.
- Run train có tag `git_commit`, `git_dirty` và artifact `data/` (file mô tả phiên bản dữ liệu).

### 3.3 API dự đoán

| Endpoint | Vào | Ra |
|---|---|---|
| `POST /predict` | multipart, 2 file `dat` (`.dat`) và `hea` (`.hea`) của một bản ghi WFDB 100 Hz, 10 giây, 12 đạo trình | `probabilities`, `predictions`, `thresholds`, `model_version`, `latency_ms`, `disclaimer` |
| `GET /livez`, `GET /readyz` | | 200 khi service chạy, khi model đã nạp |
| `GET /ui/` | | Trang giao diện demo |

Mã lỗi: 400 thiếu file; 422 bản ghi không đọc được hoặc khác dữ liệu train. Chi tiết:
[deployment.md](deployment.md) mục 2.

### 3.4 Biến môi trường

| Biến | Dùng ở | Mặc định |
|---|---|---|
| `PTBXL_DIR` | Script khảo sát dữ liệu | (không có) |
| `MLFLOW_TRACKING_URI` | Train, đánh giá, đăng ký model, service | `http://127.0.0.1:5000` |
| `ECG_MODEL_NAME`, `ECG_MODEL_ALIAS` | Service | `ecg_classifier`, `staging` (Compose đặt `production`) |
| `ECG_SERVE_REPO`, `ECG_SERVE_TAG` | `docker/docker-compose.yml` | `ecg-serve`, `main` |

Mẫu: `.env.example`. Không commit `.env`.
