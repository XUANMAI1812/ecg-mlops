# Đóng gói, service dự đoán, CI/CD và triển khai

Image Docker cho huấn luyện và serving, service BentoML, kiểm tra tự động bằng GitHub Actions,
triển khai lên AWS EC2 và mở giao diện demo ra internet. Mục 1–3 chạy được trên một máy bất kỳ.
Mục 4–7 mô tả máy triển khai của nhóm: dựng lại ở nơi khác cần tài khoản AWS (EC2, ECR, IAM,
SSM) và Tailscale của riêng bạn, thay các giá trị `<...>` bằng tài nguyên đó.

## 1. Docker: image huấn luyện và image serving

Hai image build từ gốc repo. `.dockerignore` chỉ cho `requirements/`, `src/`, `scripts/` vào build context, nên dữ liệu, `.venv/`, `mlflow_data/` và `.env` không bao giờ nằm trong image.

| Image | Dockerfile | Dùng để |
|---|---|---|
| `ecg-train:dev` | `docker/Dockerfile.train` | Chạy `ecg.train.train`, `ecg.train.tune`, `ecg.train.evaluate` trên CPU |
| `ecg-serve:dev` | `docker/Dockerfile.serve` | Chạy service dự đoán BentoML (mục 2), cổng 8000 |

Cả hai dùng `python:3.12.16-slim-bookworm`, cập nhật gói Debian lên bản vá mới nhất (`apt-get upgrade`), cài torch bản CPU từ `https://download.pytorch.org/whl/cpu`, và chạy bằng user không phải root. Image serving chỉ cài `requirements/serve.txt` (thư viện service cần lúc chạy); image huấn luyện cài `requirements/dev.txt` (gồm `serve.txt` cộng công cụ phát triển, huấn luyện). Thư viện mới cho service thêm vào `serve.txt`.

Khi build lại để lấy bản vá Debian mới, thêm `--pull --no-cache` để Docker không dùng lại lớp cũ.

### 1.1 Build

```bash
docker build -f docker/Dockerfile.train -t ecg-train:dev .
docker build -f docker/Dockerfile.serve -t ecg-serve:dev .
docker run --rm --entrypoint python ecg-train:dev -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Lệnh cuối phải in `2.14.1+cpu None`.

### 1.2 Chạy huấn luyện trong container

Container dùng mạng của máy (`--network host`) để gửi log tới MLflow server ở `127.0.0.1:5000` (mục 1 của [training.md](training.md)); không mở thêm cổng nào. Dữ liệu mount chỉ đọc; `artifacts/` và `optuna_data/` mount để giữ checkpoint và file study trên máy. Chạy bằng uid/gid của user hiện tại để file tạo ra thuộc về user đó.

```bash
mkdir -p artifacts optuna_data
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/artifacts:/app/artifacts" \
  -v "$PWD/optuna_data:/app/optuna_data" \
  ecg-train:dev ecg.train.train --model cnn1d --epochs 1 --batch-size 16 \
  --sample-n 200 --run-name cnn1d-1ep-s200-docker --output-dir artifacts/cnn1d-1ep-s200-docker
```

Tham số đầu tiên sau tên image là module cần chạy (`ecg.train.train`, `ecg.train.tune`, `ecg.train.evaluate`); phần sau giống hệt khi chạy trên máy. Chạy test trong container: thay module bằng `pytest -q -p no:cacheprovider tests` và mount thêm `-v "$PWD/tests:/app/tests:ro"`.

### 1.3 Chạy service dự đoán

Cần MLflow server đang chạy (mục 1 của [training.md](training.md)) và model đã đăng ký alias `staging` (mục 5 của [training.md](training.md)). Container
dùng mạng của máy (`--network host`) để tới MLflow ở `127.0.0.1:5000`; lệnh chạy thêm
`--host 127.0.0.1` để service chỉ nghe trên máy, không mở ra ngoài.

```bash
docker run -d --name ecg-api --network host ecg-serve:dev \
  bentoml serve ecg.serving.bento_service:ECGService --host 127.0.0.1 --port 8000
sleep 30
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/readyz
docker inspect --format '{{.State.Health.Status}}' ecg-api
docker logs --tail 20 ecg-api
docker rm -f ecg-api
```

`/readyz` trả `200` khi model đã nạp xong; trạng thái health chuyển sang `healthy` sau khoảng
30 giây. Gọi `/predict` như mục 2.2.

## 2. Service dự đoán (BentoML)

`src/ecg/serving/bento_service.py` là service BentoML. Lúc khởi động, service nạp version
đang mang alias trong Model Registry (mục 5 của [training.md](training.md)) cùng file ngưỡng đi kèm version đó.

| Endpoint | Mô tả |
|---|---|
| `POST /predict` | Nhận một bản ghi WFDB: 2 file `dat` (`.dat`) và `hea` (`.hea`), dạng multipart |
| `GET /livez` | Service còn chạy |
| `GET /readyz` | Service sẵn sàng nhận request (model đã nạp) |

Bản ghi phải giống dữ liệu train: 100 Hz, 10 giây (1000 mẫu), 12 đạo trình, như các file
`records100/` của PTB-XL. Tín hiệu được tiền xử lý bằng `preprocess_ecg` giống lúc train.

Kết quả của `/predict`:

```json
{
  "probabilities": {"NORM": 0.0, "MI": 0.0, "STTC": 0.0, "CD": 0.0, "HYP": 0.0},
  "predictions": {"NORM": false, "MI": false, "STTC": false, "CD": false, "HYP": false},
  "thresholds": {"NORM": 0.0, "MI": 0.0, "STTC": 0.0, "CD": 0.0, "HYP": 0.0},
  "model_version": "1",
  "latency_ms": 0.0,
  "disclaimer": "..."
}
```

`probabilities` là xác suất từng lớp; `predictions` là nhãn sau khi so với ngưỡng riêng của lớp
(`thresholds`, đi kèm version model); `model_version` là version trong Registry; `latency_ms` là
thời gian xử lý trong service, không gồm thời gian truyền file.

| Mã | Khi nào |
|---|---|
| 200 | Dự đoán thành công |
| 400 | Thiếu file `dat` hoặc `hea` |
| 422 | Bản ghi không đọc được hoặc khác dữ liệu train (tần số, độ dài, tên hoặc thứ tự đạo trình) |

### 2.1 Chạy cục bộ

Từ gốc repo, venv đã kích hoạt, MLflow server đang chạy:

```bash
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1
PYTHONPATH=src bentoml serve ecg.serving.bento_service:ECGService --host 127.0.0.1 --port 8000
```

Biến môi trường: `MLFLOW_TRACKING_URI` (mặc định `http://127.0.0.1:5000`), `ECG_MODEL_NAME`
(mặc định `ecg_classifier`), `ECG_MODEL_ALIAS` (mặc định `staging`). Đổi alias hoặc đăng ký
version mới thì khởi động lại service để nạp lại.

### 2.2 Gọi `/predict`

Ví dụ với một bản ghi PTB-XL đã tải về (mục 7 của [setup.md](setup.md)):

```bash
REC=data/raw/ptb-xl/records100/00000/00001_lr
curl -s -F dat=@$REC.dat -F hea=@$REC.hea http://127.0.0.1:8000/predict
```

## 3. Kiểm tra tự động (GitHub Actions)

Workflow `.github/workflows/ci.yml` chạy trên mọi Pull Request vào `main` và mọi lần push lên
`main`, gồm 2 job chạy song song.

Job `lint-test`:

| Bước | Lệnh |
|---|---|
| Cài thư viện | torch bản CPU từ `https://download.pytorch.org/whl/cpu`, sau đó `requirements/dev.txt` (gồm `serve.txt`), rồi `pip check` |
| Code style | `ruff check src tests scripts flows` |
| Định dạng | `ruff format --check src tests scripts flows` |
| Test | `pytest -q` |

Test dùng dữ liệu giả lập và MLflow SQLite trong thư mục tạm, nên CI không cần dữ liệu PTB-XL,
không cần MLflow server và không dùng secret nào.

Push lên `main` còn chạy thêm: job `docker` đẩy image serving lên ECR, job `deploy` triển khai
lên EC2 (mục 5).

Job `docker`:

| Bước | Nội dung |
|---|---|
| hadolint | Kiểm tra `docker/Dockerfile.train`, `docker/Dockerfile.serve`; chỉ lỗi mức error làm job đỏ |
| Build | Build `ecg-train:ci` và `ecg-serve:ci` (mục 1); image không push lên registry |
| Kiểm tra torch | Image train phải có torch bản `+cpu`, `cuda None` |
| Kiểm tra image serving | Import được `ecg.serving.bento_service` (không thiếu thư viện) và không có prefect, optuna, dvc, pytest, ruff |
| Trivy | Quét lỗ hổng CRITICAL và HIGH của 2 image; bảng tóm tắt hiện ở trang Summary của lần chạy |

Với Pull Request, job `docker` chỉ build và quét khi PR đổi `docker/`, `requirements/`, `src/`,
`scripts/`, `.dockerignore`, `.trivyignore` hoặc `.github/workflows/ci.yml`; PR khác chỉ chạy hadolint, job
vẫn xanh. Push lên `main` luôn build và quét. hadolint và Trivy tải bản phát hành cố định từ
GitHub và kiểm tra SHA-256 trước khi chạy.

Trivy chặn lỗ hổng CRITICAL và HIGH đã có bản vá: có lỗ hổng như vậy thì job `docker` đỏ. Lỗ
hổng chưa có bản vá chỉ báo cáo ở trang Summary. Lỗ hổng bỏ qua có chủ đích ghi trong
`.trivyignore` ở gốc repo, mỗi mục có lý do và hạn xem lại (`exp:YYYY-MM-DD`); quá hạn thì
Trivy báo lại và job đỏ. Danh sách bỏ qua in ở trang Summary.

Khi job đỏ vì lỗ hổng mới: xem bảng trong log bước quét (cột Library, Installed, Fixed). Gói
Debian thì build lại để lấy bản vá; gói Python thì nâng pin trong `requirements/`. Chỉ thêm vào
`.trivyignore` khi không nâng được và lỗ hổng không ảnh hưởng tới cách dự án dùng gói đó.

Nhánh `main` được bảo vệ: chỉ thay đổi qua Pull Request, và các check bắt buộc phải xanh thì mới
merge được. Trước khi push, chạy cùng các lệnh của `lint-test` ở máy (venv đã kích hoạt):

```bash
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1
ruff check src tests scripts flows
ruff format --check src tests scripts flows
pytest -q
```

Nếu `ruff` báo lỗi định dạng, chạy `ruff format src tests scripts flows` rồi commit lại. Lỗi
`ruff check` có dấu `[*]` sửa được bằng `ruff check --fix src tests scripts flows`.

## 4. Triển khai trên EC2 (Docker Compose)

Máy triển khai chạy hai service trong `docker/docker-compose.yml`: `mlflow` (tracking và
Model Registry) và `api` (service BentoML, image build từ `docker/Dockerfile.serve`). Cả hai
chỉ nghe `127.0.0.1` (MLflow cổng 5000, api cổng 8000); truy cập từ máy khác qua SSH tunnel.
Prefect server và worker không chạy trên máy này. Không train trên máy này.

1. Image `ecg-serve` lấy từ ECR: CI đẩy lên mỗi lần push vào `main` và tự deploy (mục 5).
   Khi cần dùng image build tại máy thay vì ECR (thử nhanh, không có mạng tới ECR):

       docker build -f docker/Dockerfile.serve -t ecg-serve:dev .
       docker save ecg-serve:dev | gzip -1 > ecg-serve.tar.gz
       scp ecg-serve.tar.gz <may-trien-khai>:~/
       ssh <may-trien-khai> 'docker load -i ecg-serve.tar.gz'

   rồi chạy với `ECG_SERVE_REPO=ecg-serve ECG_SERVE_TAG=dev docker compose up -d api`.

2. Chép `docker/docker-compose.yml` thành `~/mlflow/compose.yaml` trên máy triển khai. Dữ
   liệu MLflow nằm ở `~/mlflow/mlflow_data` (chủ sở hữu UID 1000).
3. `cd ~/mlflow && docker compose up -d`. Service `api` chờ `mlflow` ở trạng thái healthy rồi
   nạp `models:/ecg_classifier@production`. Registry phải có alias `production` trước (mục 5 của [training.md](training.md)),
   nếu không `api` không sẵn sàng. Kiểm tra:

       curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/readyz

Biến môi trường (đặt trong `~/mlflow/.env`): `ECG_SERVE_REPO` (mặc định `ecg-serve`; trên máy
triển khai là `<account>.dkr.ecr.<region>.amazonaws.com/ecg-serve`), `ECG_SERVE_TAG` (mặc định
`main`; `scripts/deploy_ec2.sh` ghi tag `sha-...` đang chạy), `ECG_MODEL_ALIAS` (mặc định
`production`; đặt `staging` để thử bản staging, rồi `docker compose up -d api`). MLflow chỉ chấp nhận header `Host` là `mlflow:5000`, `localhost:*`, `127.0.0.1:*`
(`--allowed-hosts`); thêm tên khác vào đây nếu truy cập MLflow bằng tên khác.

Nâng phiên bản MLflow server (ví dụ 3.17.2 lên 3.18.2): bản mới có thể thêm bảng hoặc cột vào cơ
sở dữ liệu. Với SQLite, server bản mới tự nâng schema ngay lần khởi động đầu tiên, và sau đó bản
cũ không mở được cơ sở dữ liệu này nữa (báo `Detected out-of-date database schema`). Vì vậy:

1. Sao lưu `~/mlflow/mlflow_data` trước (bản sao lưu là cách duy nhất để quay về bản cũ).
2. Thử bản mới trên một bản sao của dữ liệu ở máy khác, không trên dữ liệu đang chạy.
3. Đổi dòng `image:` của service `mlflow` trong `~/mlflow/compose.yaml` (giống
   `docker/docker-compose.yml`), rồi `cd ~/mlflow && docker compose up -d mlflow`. Service `api`
   vẫn chạy; client `mlflow` bản cũ trong image `api` gọi được server bản mới qua HTTP.
4. Nâng `mlflow` trong `requirements/serve.txt` cùng bản với server, và cài lại requirements ở
   mọi máy huấn luyện.

Không trỏ client `mlflow` bản mới thẳng vào file SQLite của server (`sqlite:///...`): client
cũng tự nâng schema như server.

## 5. Triển khai tự động (ECR, SSM Run Command)

Mỗi lần push lên `main` (thường là merge một Pull Request), sau khi `lint-test` và `docker` xanh:

1. Job `docker` đẩy image serving lên ECR repo `ecg-serve` với tag `sha-<7 ký tự commit>`.
   Tag `sha-...` không ghi đè được; ECR giữ 5 image gần nhất.
2. Job `deploy` kiểm trạng thái máy triển khai. Máy đang tắt thì bỏ qua (không tự bật máy).
   Máy đang chạy thì gửi lệnh qua SSM Run Command: `deploy.sh sha-...` chạy bằng user `ubuntu`.
3. `deploy.sh` (bản trong repo: `scripts/deploy_ec2.sh`) đăng nhập ECR bằng IAM role của máy,
   kéo image, ghi `ECG_SERVE_TAG` vào `.env`, chạy lại `api`, chờ `/readyz` trả 200 (tối đa 180
   giây), rồi gửi `/predict` với bản ghi mẫu `smoke/00001_lr.dat`, `.hea` và kiểm đủ 6 trường.
   Kiểm tra lỗi thì ghi lại tag cũ, chạy lại bản cũ và báo lỗi; job `deploy` đỏ.
4. Deploy thành công (hoặc máy tắt) thì gắn tag `main` cho image này.

Quyền AWS của workflow lấy bằng OIDC (`aws-actions/configure-aws-credentials`), không lưu access
key trong GitHub; role chỉ nhận token của nhánh `main`. Biến Actions (Settings, Secrets and
variables, Actions, Variables): `AWS_REGION`, `AWS_ROLE_ARN`, `ECR_REPOSITORY`, `EC2_INSTANCE_ID`.
Máy triển khai không mở thêm cổng nào; SSM Agent kết nối ra ngoài.

Trên máy triển khai (thư mục `~/mlflow/`): `compose.yaml` (chép từ `docker/docker-compose.yml`),
`deploy.sh` (chép từ `scripts/deploy_ec2.sh`), `e2e_check.sh` (chép từ `scripts/e2e_check.sh`,
mục 6), `.env` có `ECG_SERVE_REPO`, thư mục `smoke/` có bản ghi mẫu. Các file này chép tay khi
đổi trong repo; workflow không tự cập nhật chúng.

Deploy bằng tay (sau khi bật máy, hoặc quay về một bản cũ):

    ssh <may-trien-khai> 'bash ~/mlflow/deploy.sh'                # bản mới nhất (tag main)
    ssh <may-trien-khai> 'bash ~/mlflow/deploy.sh sha-1234abc'    # một bản cụ thể

Xem bản đang chạy: `ssh <may-trien-khai> 'grep ECG_SERVE_TAG ~/mlflow/.env'`.

## 6. Kiểm thử toàn luồng trên máy triển khai

`scripts/e2e_check.sh` kiểm MLflow, Model Registry, `api`, `/predict` (bản ghi hợp lệ và 7 trường
hợp sai), giao diện `/ui/` và thời gian xử lý. Chạy trên máy triển khai, trong `~/mlflow/`, sau
mỗi lần deploy hoặc chuyển alias:

    cd ~/mlflow && bash e2e_check.sh                 # bản ghi smoke/00001_lr, 20 request đo thời gian
    cd ~/mlflow && bash e2e_check.sh smoke 50        # 50 request

Alias được kiểm lấy từ `ECG_MODEL_ALIAS` trong `~/mlflow/.env` (mặc định `production`). Kết quả
in bảng PASS/FAIL và lưu vào `e2e_report_<thời gian>.txt` trong thư mục đang đứng. Tất cả PASS
thì mã thoát 0.

## 7. Mở giao diện ra internet (Tailscale Funnel)

Giao diện `/ui` và `/predict` được mở ra internet qua [Tailscale Funnel](https://tailscale.com/docs/features/tailscale-funnel),
không mở thêm cổng nào trong Security Group (vẫn chỉ cổng 22) và không lộ IP máy triển khai.
MLflow (cổng 5000) và các đường khác của `api` (`/metrics`, `/livez`, `/readyz`) không ra internet.

Cần: tài khoản Tailscale, tailnet bật MagicDNS và HTTPS certificates. Trên máy triển khai:

    curl -fsSL https://tailscale.com/install.sh | sh
    sudo tailscale up --hostname=<tên-máy>
    sudo tailscale funnel --bg --set-path /ui http://127.0.0.1:8000/ui
    sudo tailscale funnel --bg --set-path /predict http://127.0.0.1:8000/predict
    tailscale funnel status

Lần đầu chạy `tailscale funnel`, Tailscale mở trang web xin phép bật Funnel cho tailnet.
`tailscale funnel status` phải có 2 đường `/ui` và `/predict` (Funnel on). Địa chỉ có dạng
`https://<tên-máy>.<tên-tailnet>.ts.net/ui/`. `--bg` giữ cấu hình qua các lần khởi động lại máy,
nên sau mỗi lần bật máy link tự hoạt động lại.

Kiểm từ một mạng khác (ví dụ 4G): `/ui/` trả 200, `/metrics` và `/livez` trả 404.
Đóng hẳn: `sudo tailscale funnel reset` (`tailscale funnel status` in `No serve config`).

Nếu một máy không mở được link trong khi máy khác mở được: Funnel đi qua relay của Tailscale và
DNS trả về nhiều IP relay; mạng của máy đó có thể không tới được một relay. Kiểm bằng
`curl -v --resolve <tên-máy>.<tên-tailnet>.ts.net:443:<IP-relay> https://<tên-máy>.<tên-tailnet>.ts.net/ui/`
với từng IP trong `nslookup <tên-máy>.<tên-tailnet>.ts.net`; IP nào trả 200 thì ghi vào file
`hosts` của máy đó. Không vào được qua relay nào thì xem giao diện qua SSH tunnel
(`ssh -L 8200:127.0.0.1:8000 <may-trien-khai>`, mở `http://127.0.0.1:8200/ui/`).
