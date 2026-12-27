# Thiết kế và triển khai quy trình MLOps cho hệ thống phân loại tín hiệu điện tim

Đồ án học thuật. Hệ thống **không phải thiết bị y tế** và không dùng để chẩn đoán.

Thành viên:

1. Phạm Thị Xuân Mai (23520911)
2. Phạm Thị Khánh Linh (23520848)

## 1. Giới thiệu và mục đích

Hệ thống phân loại đa nhãn bản ghi điện tâm đồ (ECG) 12 đạo trình, 10 giây, vào 5 nhóm chẩn đoán
của bộ dữ liệu PTB-XL: NORM (bình thường), MI (nhồi máu cơ tim), STTC (biến đổi ST/T), CD (rối
loạn dẫn truyền), HYP (phì đại). Trọng tâm của đồ án là quy trình MLOps vận hành mô hình từ
đầu đến cuối:

- Quản lý phiên bản dữ liệu và tái tạo bước tiền xử lý.
- Theo dõi thực nghiệm, tinh chỉnh tham số và quản lý phiên bản mô hình.
- Điều phối pipeline huấn luyện, đánh giá, chọn ngưỡng và đăng ký mô hình.
- Kiểm tra tự động, đóng gói container, quét lỗ hổng và triển khai tự động lên cloud.
- Phục vụ mô hình qua API và giao diện web.
- Phát hiện dữ liệu thay đổi (drift), huấn luyện lại và triển khai lại có đo thời gian.

Mô hình: 1D-CNN và ResNet1D (PyTorch), hàm mất mát BCE có trọng số theo lớp, ngưỡng quyết định
riêng cho từng lớp chọn trên fold validation.

Demo: <https://ecg-demo.tayra-opah.ts.net/ui/> (chỉ hoạt động khi máy triển khai đang bật).

## 2. Kiến trúc và luồng hoạt động

![Kiến trúc tổng thể của hệ thống](docs/images/kien-truc-tong-the.png)

Dữ liệu PTB-XL (DVC, S3) -> flow Prefect: tiền xử lý, train, đánh giá, chọn ngưỡng -> MLflow
(tracking, Model Registry với alias `staging`, `production`) -> GitHub Actions: test, build,
quét image, đẩy ECR, deploy -> service BentoML trên EC2 (`/predict`, `/ui`) -> báo cáo drift
Evidently -> huấn luyện lại qua flow -> chuyển `production`, chạy lại service.

Chi tiết từng bước, nơi chạy và hợp đồng giữa các thành phần: [docs/architecture.md](docs/architecture.md).

## 3. Công cụ sử dụng

| Vai trò | Công cụ | Phiên bản |
|---|---|---|
| Ngôn ngữ, học sâu | Python, PyTorch (CPU) | 3.12, 2.14.1 |
| Xử lý tín hiệu, dữ liệu | wfdb, SciPy, NumPy, pandas, scikit-learn | 4.3.1, 1.18.1, 2.5.3, 3.0.6, 1.9.1 |
| Quản lý phiên bản dữ liệu | DVC (remote AWS S3) | 3.67.1 |
| Theo dõi thực nghiệm, Model Registry | MLflow | 3.18.2 |
| Điều phối pipeline | Prefect | 3.9.0 |
| Tinh chỉnh tham số | Optuna | 5.0.0 |
| Phục vụ mô hình | BentoML | 1.4.40 |
| Giám sát drift | Evidently | 0.7.23 |
| Container | Docker, Docker Compose | |
| CI/CD | GitHub Actions, ruff, pytest, hadolint, Trivy | ruff 0.16.9, pytest 9.1.1, hadolint 2.15.1, Trivy 0.76.2 |
| Cloud | AWS EC2, ECR, S3, IAM (OIDC), SSM Run Command | |
| Mở giao diện ra internet | Tailscale Funnel | |

Phiên bản thư viện Python ghim trong `requirements/serve.txt` và `requirements/dev.txt`.

## 4. Cây thư mục

```
ecg-mlops/
├── README.md
├── LICENSE                   # MIT, áp dụng cho mã nguồn
├── pyproject.toml            # cấu hình pytest
├── .env.example              # mẫu biến môi trường (không commit .env)
├── requirements/             # serve.txt (image serving), dev.txt (= serve.txt + công cụ phát triển)
├── dvc.yaml, params.yaml, dvc.lock   # stage DVC tiền xử lý
├── data/raw/ptb-xl.dvc       # con trỏ DVC tới dữ liệu thô (dữ liệu không nằm trong git)
├── src/ecg/
│   ├── data/                 # đọc PTB-XL, gán nhãn, tiền xử lý, Dataset, khảo sát dữ liệu
│   ├── models/               # 1D-CNN, ResNet1D, tạo model theo tên
│   ├── train/                # train, đánh giá và chọn ngưỡng, tinh chỉnh (Optuna), ghi log MLflow
│   ├── serving/              # service BentoML, giao diện demo (static/index.html)
│   └── monitoring/           # tạo tập drift, đặc trưng tín hiệu, báo cáo Evidently
├── flows/                    # flow Prefect huấn luyện
├── scripts/                  # tiền xử lý (stage DVC), đăng ký model, kiểm tra run, deploy, kiểm thử toàn luồng
├── tests/                    # unit/, integration/, api/ (dữ liệu giả, không cần PTB-XL)
├── docker/                   # Dockerfile.train, Dockerfile.serve, docker-compose.yml
├── reports/s3-baseline/      # kết quả baseline đầu tiên (2 epoch)
├── .github/workflows/ci.yml  # CI/CD
└── docs/                     # tài liệu (xem mục 5)
```

## 5. Dựng và kiểm thử từ mã nguồn

Các bước dưới chỉ cần mã nguồn trong repo. Hướng dẫn đầy đủ: [docs/setup.md](docs/setup.md).

```bash
git clone https://github.com/XUANMAI1812/ecg-mlops.git && cd ecg-mlops
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements/dev.txt
pytest -q                     # dữ liệu giả, không cần PTB-XL, MLflow hay mạng
```

Phần còn lại cần tài nguyên mà repo không chứa. Người ngoài nhóm tự chuẩn bị như sau:

| Cần | Nhóm dùng | Tự chuẩn bị | Hướng dẫn |
|---|---|---|---|
| Dữ liệu PTB-XL (~3 GB) | `dvc pull` từ S3 của nhóm | Tải từ PhysioNet vào `data/raw/ptb-xl`, rồi `dvc repro preprocess` | [setup.md](docs/setup.md) mục 7.2, 9 |
| MLflow tracking server | MLflow chung trên máy triển khai, qua SSH tunnel | Chạy MLflow cục bộ ở `127.0.0.1:5000` | [training.md](docs/training.md) mục 1 |
| Prefect server và worker | Dịch vụ systemd trên máy huấn luyện | Chạy cục bộ, tạo work pool `ecg-local` | [training.md](docs/training.md) mục 2 |
| Model trong Registry | `ecg_classifier` alias `production` | Train qua flow với `register_alias=staging` | [training.md](docs/training.md) mục 3, 5 |
| Service dự đoán | Container `api` trên EC2 | Chạy cục bộ bằng `bentoml serve` hoặc image `ecg-serve` | [deployment.md](docs/deployment.md) mục 1, 2 |
| Deploy tự động, link demo | AWS (EC2, ECR, IAM OIDC, SSM), Tailscale, biến GitHub Actions | Tài khoản AWS, Tailscale riêng; đặt các biến Actions | [deployment.md](docs/deployment.md) mục 3–7 |

Tài liệu khác: [docs/monitoring.md](docs/monitoring.md) (drift, huấn luyện lại).

## 6. Kết quả chính

Model đang chạy (`production`, version 2): 1D-CNN, train lại trên dữ liệu có 50% bản ghi nhiễu
Gaussian SNR 0 dB. Version 1: cùng cấu hình, train trên dữ liệu sạch. Cả hai: learning rate
0.0085974, batch 16, 5 epoch, seed 42 (tham số chọn bằng Optuna).

Fold 10 (đánh giá cuối), ngưỡng riêng từng lớp của mỗi model:

| Tập | Model | AUC macro | AUC micro | F1 macro |
|---|---|---|---|---|
| Sạch | v1 | 0.903888 | 0.9119 | 0.7031 |
| Sạch | v2 | 0.899365 | 0.9057 | 0.6905 |
| 50% nhiễu Gaussian SNR 0 dB | v1 | 0.874818 | 0.8477 | 0.6198 |
| 50% nhiễu Gaussian SNR 0 dB | v2 | 0.896503 | 0.9022 | 0.6902 |
| 50% trôi đường nền | v1 | 0.903895 | 0.9120 | 0.7032 |
| 50% trôi đường nền | v2 | 0.899360 | 0.9057 | 0.6911 |

Báo cáo drift (tham chiếu fold 9 sạch, 12 cột: 6 đặc trưng tín hiệu, xác suất 5 lớp, số lớp dương):

| Tập hiện tại | Model | Cột drift theo PSI | Drift chung |
|---|---|---|---|
| Fold 10, 50% nhiễu Gaussian | v1 | 10/12 | Có |
| Fold 10, 50% nhiễu Gaussian | v2 | 5/12 | Không |
| Fold 10 sạch (đối chứng) | v2 | 0/12 | Không |

Vận hành:

| Chỉ số | Kết quả |
|---|---|
| Thời gian từ phát hiện drift đến khi bản mới chạy và qua kiểm thử toàn luồng | 37 phút 28 giây |
| Thời gian xử lý một request trong service (trung vị / p95) | 22.9 ms / 23.8 ms |
| Kiểm thử toàn luồng trên máy triển khai | 18/18 đạt |

Giới hạn: v2 được train trên đúng loại và mức nhiễu dùng để kiểm tra (khác seed), nên kết quả
trên tập nhiễu có phần lạc quan; mỗi model chỉ train với một seed.

## 7. Dữ liệu, giấy phép và trích dẫn

Dữ liệu: PTB-XL v1.0.3, PhysioNet, giấy phép CC BY 4.0. Dữ liệu không nằm trong repo.

Mã nguồn của đồ án: giấy phép MIT, xem [LICENSE](LICENSE). Giấy phép này không áp dụng cho dữ liệu PTB-XL.

- P. Wagner, N. Strodthoff, R. Bousseljot, W. Samek, and T. Schaeffter, "PTB-XL, a large
  publicly available electrocardiography dataset (version 1.0.3)," PhysioNet, 2022.
  doi: 10.13026/kfzx-aw45.
- P. Wagner, N. Strodthoff, R.-D. Bousseljot, D. Kreiseler, F. I. Lunze, W. Samek, and
  T. Schaeffter, "PTB-XL, a large publicly available electrocardiography dataset," *Scientific
  Data*, vol. 7, no. 1, p. 154, 2020. doi: 10.1038/s41597-020-0495-6.
- A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new
  research resource for complex physiologic signals," *Circulation*, vol. 101, no. 23,
  pp. e215–e220, 2000.
- T. Pollard et al., "PhysioNet as a global platform for biomedical research," *Nature Health*,
  2026. doi: 10.1038/s44360-026-00096-z.
