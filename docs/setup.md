# Cài đặt môi trường và tái tạo bước khảo sát dữ liệu

## 1. Môi trường mục tiêu

| Thành phần | Yêu cầu |
|---|---|
| Hệ điều hành | Ubuntu Server 24.04 LTS (amd64) |
| Python | 3.12 (bản `python3` của Ubuntu 24.04), không cài thêm bản khác |
| Docker | Docker Engine cài từ apt repository chính thức của Docker (xem mục 3) |
| Ổ đĩa trống | Tối thiểu khoảng 15 GB (dữ liệu PTB-XL giải nén khoảng 3,0 GB, chưa kể môi trường Python và image Docker) |
| RAM | Khuyến nghị từ 4 GB |

Nếu chạy trong máy ảo, không cần cấu hình GPU: việc huấn luyện mô hình chạy ngoài máy này
(Colab/Kaggle/máy cá nhân); máy này chỉ dùng cho phát triển, serving và hạ tầng.

## 2. Gói hệ thống

```bash
sudo apt update
sudo apt full-upgrade -y
sudo timedatectl set-timezone Asia/Ho_Chi_Minh
sudo apt install -y git curl wget ca-certificates python3-venv
df -h /
```

Nếu `full-upgrade` cập nhật kernel, chạy `sudo reboot` rồi đăng nhập lại. Lệnh `df -h /` để
kiểm tra còn đủ chỗ trống (xem mục 1).

## 3. Docker Engine

Các lệnh dưới đây lấy từ tài liệu chính thức: <https://docs.docker.com/engine/install/ubuntu/>
(mục "Install using the apt repository") và
<https://docs.docker.com/engine/install/linux-postinstall/>. Nếu hai trang này khác với tài
liệu này, làm theo trang chính thức.

Gỡ gói không chính thức nếu có (apt có thể báo không có gói nào, bình thường). Không cài Docker
bằng snap hoặc `docker.io` của Ubuntu vì sẽ xung đột.

```bash
sudo apt remove $(dpkg --get-selections docker.io docker-compose docker-compose-v2 docker-doc docker-buildx podman-docker containerd runc | cut -f1)
```

Thêm repository của Docker:

```bash
sudo apt update
sudo apt install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt update
```

Cài Docker và chạy thử:

```bash
sudo apt install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo docker run hello-world
```

Cho phép chạy Docker không cần `sudo` (lưu ý của Docker: thành viên nhóm `docker` có quyền
tương đương root trên máy đó):

```bash
sudo groupadd docker
sudo usermod -aG docker $USER
```

(`groupadd` có thể báo nhóm đã tồn tại, bình thường.) Thoát hẳn phiên đăng nhập rồi vào lại;
nếu vẫn chưa nhận nhóm, khởi động lại máy. Sau đó kiểm tra:

```bash
docker run hello-world
docker --version
docker compose version
```

Đạt khi `docker run hello-world` (không `sudo`) in "Hello from Docker!".

Lưu ý: cổng mà container công bố ra ngoài (`-p`) bỏ qua luật `ufw`, nên `ufw` không thay thế
việc chỉ publish những cổng thật sự cần.

## 4. Lấy mã nguồn từ GitHub

### 4.1 Cấu hình Git
```bash
git config --global user.name "Ten Cua Ban"
git config --global user.email "email-github-cua-ban@example.com"
git config --global init.defaultBranch main
```

### 4.2 Tạo SSH key và thêm vào GitHub
Theo GitHub Docs, dùng Ed25519 (nên đặt passphrase; Enter để nhận vị trí file mặc định):

```bash
ssh-keygen -t ed25519 -C "email-github-cua-ban@example.com"
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub
```

Copy toàn bộ dòng in ra (bắt đầu bằng `ssh-ed25519`). Trên GitHub: ảnh đại diện → Settings →
SSH and GPG keys → New SSH key → dán vào và đặt tiêu đề dễ nhận biết. Không bao giờ copy hay
gửi file private `id_ed25519` (file không có đuôi `.pub`).

### 4.3 Kiểm tra kết nối
```bash
ssh -T git@github.com
```

Lần đầu, SSH hiện fingerprint của GitHub và hỏi có tiếp tục không. Chỉ gõ `yes` nếu fingerprint
Ed25519 hiển thị đúng bằng giá trị GitHub công bố
(<https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints>):

```text
SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU
```

Đạt khi có thông báo dạng "Hi <username>! You've successfully authenticated, but GitHub does
not provide shell access."

### 4.4 Clone
```bash
cd ~
git clone git@github.com:XUANMAI1812/ecg-mlops.git
cd ecg-mlops
```

Từ đây trở đi, mọi lệnh chạy từ thư mục gốc repo (`ecg-mlops/`). Các đường dẫn tương đối và
`PYTHONPATH=src` bên dưới đều dựa vào điều này.

## 5. Tạo môi trường Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/dev.txt
```

Các phiên bản thư viện được ghim trong `requirements/dev.txt`. Mỗi lần mở terminal mới, kích
hoạt lại bằng `source .venv/bin/activate`. Nếu `pip install` báo `externally-managed-environment`
nghĩa là bạn chưa kích hoạt venv.

## 6. Chạy kiểm thử

Kiểm thử dùng dữ liệu tổng hợp nhỏ, model giả và MLflow SQLite tạm, không cần tải PTB-XL
và không cần MLflow server. Đây cũng là các lệnh CI chạy (mục 16):

```bash
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1
ruff check src tests scripts flows
ruff format --check src tests scripts flows
PYTHONPATH=src pytest -q
```

Đạt khi: `All checks passed!`, `ruff format --check` báo các file đã đúng định dạng, và
`pytest` không có test `failed` hay `error`. Các test này dùng dữ liệu giả lập nên không thay
thế bước khảo sát trên dữ liệu thật ở mục 8.

## 7. Lấy dữ liệu PTB-XL v1.0.3 qua DVC

Nguồn gốc dữ liệu: <https://physionet.org/content/ptb-xl/1.0.3/> (giấy phép CC BY 4.0). Dữ liệu
không nằm trực tiếp trong git — được quản lý bằng DVC, lưu thật trên AWS S3; git chỉ theo dõi
file con trỏ nhỏ `data/raw/ptb-xl.dvc` (đã có sẵn khi `git clone` ở mục 4).

Xin access key (access key ID + secret access key) từ người quản lý AWS của nhóm, qua kênh an
toàn (chat riêng, không dán vào file repo hoặc gửi qua commit message). Cấu hình key — lệnh
`--local` ghi vào `.dvc/config.local`, file này không commit vào git:

```bash
dvc remote modify --local s3remote access_key_id '<ACCESS_KEY_ID_CỦA_BẠN>'
dvc remote modify --local s3remote secret_access_key '<SECRET_ACCESS_KEY_CỦA_BẠN>'
```

Kéo dữ liệu từ S3:

```bash
dvc pull
ls data/raw/ptb-xl
```

Đạt khi `ls` cho ra đủ: `records100/`, `records500/`, `ptbxl_database.csv`,
`scp_statements.csv`, `SHA256SUMS.txt`, `example_physionet.py`, `LICENSE.txt`, `RECORDS`,
hai file changelog. DVC tự kiểm tra tính toàn vẹn qua hash nội dung khi `pull`, không cần chạy
`sha256sum` thủ công.

Cấu hình đường dẫn dữ liệu:

```bash
cp .env.example .env
set -a; . ./.env; set +a
echo "$PTBXL_DIR"
ls "$PTBXL_DIR"
```

Lệnh `set -a; . ./.env; set +a` nạp các biến trong `.env` vào phiên terminal hiện tại. Cần chạy
lại mỗi khi mở terminal mới (hoặc truyền `--data-dir` thay thế). Không commit file `.env`.

## 8. Khảo sát dữ liệu

### 8.1 Đọc thử một bản ghi

Nếu đang ở phiên terminal mới thì venv chưa được kích hoạt lại — kích hoạt trước (thiếu bước
này, lệnh `python` báo `Command 'python' not found`, chỉ `python3` có sẵn trên hệ thống):

```bash
source .venv/bin/activate
PYTHONPATH=src python -m ecg.data.load --ecg-id 1
```

Script đọc bản ghi 100 Hz, rồi tự kiểm tra: shape phải là `(1000, 12)` (10 giây × 100 Hz,
12 chuyển đạo), `fs` trong header phải là 100, header có 12 tên chuyển đạo, không có NaN/inf.
Đạt thì in thông tin bản ghi (`shape`, `dtype`, `fs`, `leads`, `min / max`, `scp_codes`,
`strat_fold`) kèm dòng `validate     : OK ...` và thoát mã 0. Sai thì in `LỖI: ...` kèm lý do và
thoát mã 1. Lưu ý: script chưa kiểm tra tên và thứ tự chuyển đạo, chỉ kiểm tra số lượng.

Thử bản 500 Hz (kỳ vọng `shape` là `(5000, 12)`):

```bash
PYTHONPATH=src python -m ecg.data.load --ecg-id 1 --sampling-rate 500
```

`ecg_id` không liên tục (một số bản ghi bị gỡ ở các bản phát hành sau), nên nếu một `ecg_id`
báo không có trong `ptbxl_database.csv` thì thử id khác.

### 8.2 Thống kê nhãn và fold

```bash
PYTHONPATH=src python -m ecg.data.labels
```

Script in: số bản ghi, số bệnh nhân, số fold tối đa mà một bệnh nhân xuất hiện, số bản ghi
theo `strat_fold`, số bản ghi theo 5 superclass (bản ghi đa nhãn được đếm ở mọi lớp của nó nên
tổng có thể lớn hơn số bản ghi), số bản ghi không có superclass nào, số bản ghi có từ 2
superclass trở lên, và tỉ lệ `validated_by_human` theo fold.

Cách gộp nhãn bám theo `example_physionet.py` đi kèm dataset: chỉ giữ mã SCP có
`diagnostic == 1` trong `scp_statements.csv`, rồi tra cột `diagnostic_class`; không lọc theo
độ chắc chắn (likelihood) của từng mã.

### 8.3 Đối chiếu số liệu

Cột giữa là số ghi trên trang dataset v1.0.3, KHÔNG phải số đã đo. Số đo thật là số bạn chạy
ra ở mục 8.2; nếu lệch, ghi cả hai con số và báo nhóm, không tự sửa vào báo cáo.

| Mục | Trang PhysioNet v1.0.3 |
|---|---|
| Số bản ghi | 21799 (phần meta của trang ghi 21801) |
| Số bệnh nhân | 18869 |
| NORM | 9514 |
| MI | 5469 |
| STTC | 5235 |
| CD | 4898 |
| HYP | 2649 |

Trang dataset cũng ghi mọi bản ghi của một bệnh nhân nằm cùng một fold (nên "số fold tối đa
của một bệnh nhân" kỳ vọng là 1), và fold 9, 10 đã qua ít nhất một lần đánh giá của bác sĩ.

## 9. MLflow tracking server (cục bộ, dùng cho huấn luyện)

Server chạy trên máy huấn luyện, chỉ nhận kết nối từ chính máy đó (127.0.0.1). Không mở cổng này ra ngoài.

Chạy từ thư mục gốc của repo (đường dẫn trong lệnh là đường dẫn tương đối):

    source .venv/bin/activate
    mkdir -p mlflow_data
    export MLFLOW_DISABLE_TELEMETRY=true
    nohup mlflow server \
      --backend-store-uri sqlite:///mlflow_data/mlflow.db \
      --artifacts-destination ./mlflow_data/artifacts \
      --host 127.0.0.1 --port 5000 --workers 1 \
      > mlflow_data/server.log 2>&1 &

Kiểm tra: `curl -s http://127.0.0.1:5000/health` in `OK`.

Xem giao diện từ máy khác: mở SSH tunnel từ máy cá nhân, rồi vào http://127.0.0.1:5000

    ssh -L 5000:127.0.0.1:5000 <user>@<địa chỉ máy huấn luyện>

Dừng server: `pkill -f "[m]lflow server"`. Trên máy có systemd, nên chạy server bằng dịch vụ `ecg-mlflow` (mục 12.3) để server tự chạy lại sau khi khởi động lại máy; khi đó dừng bằng `sudo systemctl stop ecg-mlflow`.

Dữ liệu của server nằm trong `mlflow_data/` (đã gitignore). Xoá thư mục này là xoá toàn bộ lịch sử run.

### 9.1 Chạy train và ghi log vào MLflow

Điều kiện: server MLflow đang chạy (mục 9), dữ liệu PTB-XL đã `dvc pull` về `data/raw/ptb-xl` (mục 7), venv đã kích hoạt.

Cài PyTorch bản CPU (máy không có GPU), rồi kiểm tra:

    pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

Kết quả đúng: `2.14.1+cpu False`. Không chạy `pip install torch==2.14.1` mặc định, vì lệnh đó có thể tải bản CUDA rất nặng.

Chạy train ở chế độ nền (đóng cửa sổ SSH không làm dừng):

    export MLFLOW_DISABLE_TELEMETRY=true
    mkdir -p artifacts
    nohup env PYTHONPATH=src PYTHONUNBUFFERED=1 python -m ecg.models.train --epochs 2 --batch-size 16 --run-name baseline-2ep > artifacts/train-2ep.log 2>&1 &

Theo dõi bằng `tail -3 artifacts/train-2ep.log`. Mỗi epoch in một dòng `Epoch k/2 | train_loss=... | val_loss=... | val_macro_f1=...`; khi xong in `MLflow run: <run_id>`. Trên `ecg-vm` (4 CPU, không GPU), 2 epoch với batch 16 mất khoảng 14 phút.

Ba tham số ghi log: `--tracking-uri` (mặc định lấy biến môi trường `MLFLOW_TRACKING_URI`, nếu không có thì `http://127.0.0.1:5000`), `--experiment` (mặc định `ecg-superdiagnostic`), `--run-name`. Server chưa chạy thì script dừng ngay với thông báo `Không kết nối được MLflow`.

### 9.2 Kiểm tra run trên giao diện

Mở SSH tunnel (mục 9), vào http://127.0.0.1:5000, chọn experiment `ecg-superdiagnostic` rồi chọn run vừa tạo. Run đạt khi:

- Status là Finished.
- Params có `epochs`, `batch_size`, `learning_rate`, `seed`, `data_dir`, `n_train`, `n_val`, `n_test`, `device`, `torch_version`.
- Metrics `train_loss`, `val_loss`, `val_macro_f1` có từ 2 điểm (mỗi epoch một điểm).
- Artifacts có `metrics/history.json` và `metrics/test_metrics.json`.
- Run có một logged model tên `model`.

Lỗi thường gặp: `Không kết nối được MLflow` nghĩa là server chưa chạy (chạy lại lệnh ở mục 9); `python` hoặc `pytest` báo `not found` nghĩa là chưa kích hoạt venv.

### 9.3 Kiểm tra run bằng script

Thay cho việc xem từng mục trên giao diện (9.2), chạy script từ gốc repo (venv đã kích hoạt, server đang chạy, cần PyTorch trong venv để nạp model):

    python scripts/check_mlflow_run.py

Mặc định script kiểm tra run mới nhất của experiment `ecg-superdiagnostic` tại `http://127.0.0.1:5000`. Tuỳ chọn: `--tracking-uri`, `--experiment`, `--run-id` (kiểm tra một run cụ thể), `--min-epochs` (số điểm tối thiểu của mỗi metric theo epoch, mặc định 2). Nếu không truyền tuỳ chọn, script đọc biến môi trường `MLFLOW_TRACKING_URI` và `EXPERIMENT`.

Kết quả đúng: mọi dòng bắt đầu bằng `OK` và `echo $?` in `0`. Có dòng `LỖI` thì mã thoát là 1; không kết nối được server, hoặc không có experiment hay run, thì mã thoát là 2.

## 10. Xử lý sự cố nhanh

| Triệu chứng | Hướng xử lý |
|---|---|
| `Permission denied (publickey)` khi clone | Chưa thêm SSH key vào GitHub, chưa chấp nhận lời mời collaborator, hoặc chưa chạy `ssh-add`. Chạy lại mục 4.1, 4.3, 4.4 |
| `docker: permission denied` | Chưa vào lại phiên sau `usermod -aG docker`; thoát và đăng nhập lại (hoặc khởi động lại máy) |
| `externally-managed-environment` | Chưa kích hoạt venv: `source .venv/bin/activate` |
| `Command 'python' not found` | Chưa kích hoạt venv trong phiên này: `source .venv/bin/activate` (lệnh `python` chỉ có khi venv active, hệ thống chỉ có `python3`) |
| `ModuleNotFoundError: ecg` | Chạy từ thư mục gốc repo và thêm `PYTHONPATH=src` trước lệnh |
| `Không thấy .../ptbxl_database.csv` | `PTBXL_DIR` chưa được nạp hoặc sai. Chạy `echo "$PTBXL_DIR"`, hoặc truyền `--data-dir` |
| `dvc pull` báo `AccessDenied` | Access key chưa đúng hoặc chưa cấu hình — hỏi lại người quản lý AWS, chạy lại `dvc remote modify --local` ở mục 7 |
| `dvc pull` báo không thấy remote / lỗi đọc `.dvc/config` | Kiểm tra `dvc remote list`; đảm bảo đã `git clone`/`git pull` đầy đủ để có `.dvc/config` |
| `dvc: command not found` | Chưa kích hoạt venv (`source .venv/bin/activate`) hoặc `pip install -r requirements/dev.txt` chưa chạy xong |
| Đĩa đầy | `df -h /`, `docker system df`; mở rộng ổ đĩa |

## 11. Trích dẫn dữ liệu

- Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2022). PTB-XL, a
  large publicly available electrocardiography dataset (version 1.0.3). PhysioNet.
  <https://doi.org/10.13026/kfzx-aw45>
- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F.I., Samek, W.,
  Schaeffter, T. (2020). PTB-XL: A Large Publicly Available ECG Dataset. Scientific Data.
  <https://doi.org/10.1038/s41597-020-0495-6>

## 12. Prefect (điều phối pipeline, cục bộ)

Prefect server và worker chạy trên máy huấn luyện, chỉ nhận kết nối từ chính máy đó (127.0.0.1:4200). Không mở cổng này ra ngoài. Dữ liệu của Prefect (cơ sở dữ liệu SQLite `prefect.db`, file cấu hình `profiles.toml`) nằm ở `~/.prefect/`, ngoài repo.

Các lệnh dưới chạy từ thư mục gốc của repo, venv đã kích hoạt (`source .venv/bin/activate`). `prefect` đã có sau khi cài `requirements/dev.txt` (mục 5).

### 12.1 Cấu hình lần đầu

    prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api PREFECT_SERVER_ANALYTICS_ENABLED=false
    prefect config view

Kết quả đúng: `prefect config view` có hai dòng `PREFECT_API_URL='http://127.0.0.1:4200/api' (from profile)` và `PREFECT_SERVER_ANALYTICS_ENABLED='false' (from profile)`. Biến thứ hai tắt việc server gửi thống kê sử dụng ẩn danh khi khởi động.

Phía client (lệnh `prefect`, flow chạy qua worker) chỉ gửi thống kê khi server bật analytics. Muốn tắt hẳn phía client, không phụ thuộc server:

    echo 'export DO_NOT_TRACK=1' >> ~/.bashrc

### 12.2 Chạy server và worker bằng tay

Dùng khi máy không có systemd (ví dụ WSL) hoặc khi cần thử nhanh:

    mkdir -p artifacts
    nohup prefect server start --host 127.0.0.1 --port 4200 > artifacts/prefect-server.log 2>&1 &

Kiểm tra, sau khoảng 15 giây: `curl -s http://127.0.0.1:4200/api/health` in `true`.

Tạo work pool (một lần cho mỗi server):

    prefect work-pool create ecg-local --type process

Chạy worker ở một terminal khác (cũng đã kích hoạt venv):

    export MLFLOW_DISABLE_TELEMETRY=true
    nohup prefect worker start --pool ecg-local --type process > artifacts/prefect-worker.log 2>&1 &

Worker chạy mỗi flow run thành một tiến trình con và truyền biến môi trường của nó xuống tiến trình đó, nên `MLFLOW_DISABLE_TELEMETRY` phải được đặt trước khi chạy worker. `--type process` giúp worker vẫn khởi động được khi server chưa sẵn sàng.

Dừng: `pkill -f "[p]refect worker"` rồi `pkill -f "[p]refect server"`.

### 12.3 Chạy MLflow, Prefect server và worker bằng systemd

Trên máy huấn luyện có systemd (`ecg-vm`), ba dịch vụ `ecg-mlflow`, `ecg-prefect-server`, `ecg-prefect-worker` tự chạy khi máy khởi động và tự chạy lại khi bị lỗi. Dịch vụ chạy bằng user hiện tại, dùng venv và thư mục dữ liệu của repo này. Trước khi bật, dừng các tiến trình đã chạy bằng tay (mục 9, 12.2) để tránh trùng cổng.

Tạo file unit (chạy từ gốc repo; `$USER`, `$HOME` và đường dẫn repo được điền tự động khi chạy lệnh):

    REPO="$(pwd)"
    sudo tee /etc/systemd/system/ecg-mlflow.service > /dev/null <<EOF
    [Unit]
    Description=MLflow tracking server (ecg-mlops, dev)
    After=network.target

    [Service]
    Type=simple
    User=$USER
    WorkingDirectory=$REPO
    Environment=MLFLOW_DISABLE_TELEMETRY=true
    ExecStartPre=/usr/bin/mkdir -p $REPO/mlflow_data
    ExecStart=$REPO/.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow_data/mlflow.db --artifacts-destination ./mlflow_data/artifacts --host 127.0.0.1 --port 5000 --workers 1
    Restart=on-failure
    RestartSec=5

    [Install]
    WantedBy=multi-user.target
    EOF
    sudo tee /etc/systemd/system/ecg-prefect-server.service > /dev/null <<EOF
    [Unit]
    Description=Prefect server (ecg-mlops, dev)
    After=network.target

    [Service]
    Type=simple
    User=$USER
    WorkingDirectory=$REPO
    Environment=PREFECT_HOME=$HOME/.prefect
    Environment=PREFECT_SERVER_ANALYTICS_ENABLED=false
    ExecStart=$REPO/.venv/bin/prefect server start --host 127.0.0.1 --port 4200
    Restart=on-failure
    RestartSec=5

    [Install]
    WantedBy=multi-user.target
    EOF
    sudo tee /etc/systemd/system/ecg-prefect-worker.service > /dev/null <<EOF
    [Unit]
    Description=Prefect process worker, pool ecg-local (ecg-mlops, dev)
    After=network.target ecg-prefect-server.service ecg-mlflow.service
    Wants=ecg-prefect-server.service ecg-mlflow.service

    [Service]
    Type=simple
    User=$USER
    WorkingDirectory=$REPO
    Environment=PREFECT_HOME=$HOME/.prefect
    Environment=PREFECT_API_URL=http://127.0.0.1:4200/api
    Environment=MLFLOW_DISABLE_TELEMETRY=true
    ExecStart=$REPO/.venv/bin/prefect worker start --pool ecg-local --type process
    Restart=on-failure
    RestartSec=10

    [Install]
    WantedBy=multi-user.target
    EOF
    systemd-analyze verify /etc/systemd/system/ecg-mlflow.service /etc/systemd/system/ecg-prefect-server.service /etc/systemd/system/ecg-prefect-worker.service

Kết quả đúng: `systemd-analyze verify` không in gì.

Bật và kiểm tra:

    sudo systemctl daemon-reload
    sudo systemctl enable --now ecg-mlflow ecg-prefect-server ecg-prefect-worker
    systemctl is-active ecg-mlflow ecg-prefect-server ecg-prefect-worker

Kết quả đúng: ba dòng `active`. Sau khoảng 15 giây, `curl -s http://127.0.0.1:5000/health` in `OK` và `curl -s http://127.0.0.1:4200/api/health` in `true`.

Xem log: `journalctl -u ecg-prefect-worker -n 50` (thay tên dịch vụ tương ứng). Dừng: `sudo systemctl stop ecg-prefect-worker ecg-prefect-server ecg-mlflow`. Tắt tự khởi động: `sudo systemctl disable <tên dịch vụ>`.

Nếu sửa file unit, chạy lại `sudo systemctl daemon-reload` rồi `sudo systemctl restart <tên dịch vụ>`. Nếu đổi vị trí repo hoặc venv, tạo lại cả ba file unit.

### 12.4 Xem giao diện và thống kê flow run

Mở SSH tunnel từ máy cá nhân, rồi vào http://127.0.0.1:4200

    ssh -L 4200:127.0.0.1:4200 <user>@<địa chỉ máy huấn luyện>

Liệt kê các flow run gần nhất kèm trạng thái (dùng cho tiêu chí "tỷ lệ flow run thành công, thời gian chạy"):

    prefect flow-run ls --limit 20

## 13. Flow huấn luyện `ecg-train-pipeline` (Prefect)

`flows/train_pipeline.py` chạy các task theo thứ tự. Task nào lỗi thì flow dừng ở trạng thái `Failed`:

1. `prepare_data` (chỉ khi `processed=true` và `processed_dir=data/processed`, mặc định): chạy `dvc pull` (mục 7), rồi `dvc status preprocess`. Stage `preprocess` đã cũ (đổi `params.yaml`, code tiền xử lý hoặc dữ liệu thô) thì chạy `dvc repro preprocess` (mục 20). `dvc pull` lỗi (ví dụ remote chưa có bản processed mới) thì flow ghi cảnh báo và để `dvc status` quyết định. Sau khi tạo lại dữ liệu, flow nhắc chạy `dvc push`; flow không tự push.
   Với `processed_dir` khác (ví dụ tập huấn luyện lại ở mục 25), flow chạy `check_processed_dir` thay cho bước này: chỉ kiểm thư mục có đủ `fold_1.npz` tới `fold_10.npz`, không dùng DVC.
2. `check_data`: kiểm tra `ptbxl_database.csv` (21799 bản ghi) và thư mục `records100/` đã có (mục 7). Nhãn và `strat_fold` luôn đọc từ đây, kể cả khi dùng dữ liệu processed.
3. `train`: chạy `python -m ecg.models.train`, thêm `--processed-dir data/processed` khi `processed=true`, lưu checkpoint vào `artifacts/<tên run>/` và log run lên MLflow.
4. `evaluate`: chạy `python -m ecg.train.evaluate` trên fold 9 (validation), cùng `--processed-dir` với `train`, ghi `evaluation/val.json` (AUC, F1, confusion matrix từng lớp ở ngưỡng 0,5) vào chính run đó. Với `processed_dir` khác `data/processed`, tên kết quả là `evaluation/val-<tên thư mục>.json`. Task này cũng chọn ngưỡng D7 trên fold 9 (`--save-thresholds`), ghi `artifacts/<tên run>/thresholds.json` và bản sao `evaluation/thresholds-<tên kết quả>` trong run.
5. `check_run`: chạy `scripts/check_mlflow_run.py` để kiểm tra run.
6. `register` (chỉ khi `register_alias` khác `null`): chạy `scripts/register_model.py` với file ngưỡng vừa chọn và gắn alias (mục 17). Chỉ nhận khi `sample_n=null`.

Flow không đánh giá fold 10. Metric test do `train.py` tự tính như trước.

Tham số và giá trị mặc định: `model=cnn1d`, `epochs=1`, `batch_size=16`, `learning_rate=0.001`, `seed=42`, `sample_n=200`, `data_dir=data/raw/ptb-xl`, `processed=true`, `processed_dir=data/processed`, `register_alias=null`. `processed=false` bỏ bước DVC và đọc WFDB thô, tiền xử lý từng bản ghi khi đọc như trước. `sample_n` là số bản ghi lấy ngẫu nhiên (theo `seed`) trong mỗi tập train, val và test. `sample_n=null` dùng toàn bộ các fold. Tên run có dạng `<model>-<epochs>ep` khi dùng toàn bộ dữ liệu, và `<model>-<epochs>ep-s<sample_n>` khi chạy tập mẫu; `processed_dir` khác `data/processed` thêm tên thư mục vào cuối (ví dụ `cnn1d-5ep-train-gaussian-snr0`).

Run train ghi thêm tag `git_commit`, `git_dirty` (code đã dùng) và artifact `data/` gồm file mô tả phiên bản dữ liệu: `data/raw/ptb-xl.dvc`, `dvc.lock` (khi dùng `data/processed`) hoặc `drift_set.json` (khi dùng tập do `make_drift_set` tạo).

Cần có: MLflow server, Prefect server và worker của pool `ecg-local` đang chạy (mục 12.3).

### 13.1 Tạo deployment

Chạy một lần từ gốc repo. Chạy lại khi đổi vị trí repo, hoặc khi đổi tên hay tham số của hàm `train_pipeline`:

```bash
cd ~/ecg-mlops && source .venv/bin/activate
prefect --no-prompt deploy flows/train_pipeline.py:train_pipeline --name sample --pool ecg-local
```

Lệnh in cảnh báo không có `prefect.yaml`. Cảnh báo này không ảnh hưởng: deployment ghi lại đường dẫn repo, worker chạy code ngay trong thư mục đó. Vì vậy sửa code trong repo thì lần chạy sau dùng code mới, không cần deploy lại.

### 13.2 Chạy flow

```bash
# Tập mẫu 200 bản ghi, 1 epoch: kiểm tra nhanh pipeline
prefect deployment run 'ecg-train-pipeline/sample' --watch
# Đổi model
prefect deployment run 'ecg-train-pipeline/sample' -p model=resnet1d --watch
# Toàn bộ dữ liệu, 2 epoch
prefect deployment run 'ecg-train-pipeline/sample' -p sample_n=null -p epochs=2 --watch
# Đọc WFDB thô, không dùng DVC
prefect deployment run 'ecg-train-pipeline/sample' -p processed=false --watch
```

Giá trị sau `-p` được đọc theo JSON, nên `null` nghĩa là không lấy mẫu. `--watch` chờ đến khi flow kết thúc. Lệnh trả mã 0 khi `Completed` và mã 1 khi `Failed`.

### 13.3 Xem kết quả

```bash
COLUMNS=150 prefect flow-run ls --limit 5
prefect flow-run logs <flow_run_id> | grep -E "OK  |LỖI|Xong"
```

Trên MLflow, run có tên như trên. Mục Artifacts của run có `evaluation/val.json`, cạnh `metrics/history.json` và `metrics/test_metrics.json`.

### 13.4 Chạy từng bước bằng tay

```bash
export MLFLOW_DISABLE_TELEMETRY=true
PYTHONPATH=src python -m ecg.models.train --model cnn1d --epochs 1 --batch-size 16 --sample-n 200
PYTHONPATH=src python -m ecg.train.evaluate --run-id <run_id> --batch-size 16 --sample-n 200
```

`evaluate.py` mặc định đánh giá fold 9. Muốn ra đúng metric val đã log khi train, truyền cùng `--batch-size`, `--sample-n` và `--seed` như lúc train (flow tự làm việc này). Fold 10 chỉ dùng cho đánh giá cuối: `--split test --allow-test`.

## 14. Tinh chỉnh tham số bằng Optuna

`src/ecg/train/tune.py` tìm `learning_rate` và `batch_size` cho một model bằng Optuna, tối ưu `best_val_auc_macro` (maximize). Chỉ dùng fold 1–8 (train) và fold 9 (val); trial không đánh giá fold 10 và không log model. Sampler `TPESampler` (seed theo `--seed`), pruner `MedianPruner` dừng sớm trial kém sau mỗi epoch.

Kết quả:
- File study SQLite: `optuna_data/<study>.db` (không commit). Tên study mặc định `<model>-aucmacro-v1`, thêm `-s<N>` khi chạy tập mẫu.
- MLflow, experiment `ecg-tuning`: mỗi lần chạy study là một run cha (tag `role=study`, artifact `study/trials.csv`), mỗi trial là một run con (tag `trial_number`, `trial_state` = `complete` hoặc `pruned`).
- Checkpoint của từng trial: `artifacts/tuning/<study>/t<số trial>/`.

### 14.1 Chạy study

Cần MLflow server đang chạy (mục 9). Từ gốc repo, venv đã kích hoạt:

```bash
export MLFLOW_DISABLE_TELEMETRY=true
# Thử nhanh trên tập mẫu
PYTHONPATH=src python -m ecg.train.tune run --model cnn1d --n-trials 3 --epochs 2 --sample-n 200 --n-startup-trials 1
# Study thật: 5 epoch, toàn bộ dữ liệu
PYTHONPATH=src python -m ecg.train.tune run --model cnn1d --n-trials <N>
PYTHONPATH=src python -m ecg.train.tune run --model resnet1d --n-trials <N>
```

Mặc định giữ dữ liệu train và val đã tiền xử lý trong RAM cho cả study; thêm `--no-cache` nếu máy thiếu RAM. Chạy lại cùng lệnh thì study chạy tiếp từ file `.db` (thêm `--n-trials` trial nữa). Cấu hình study (model, epoch, seed, khoảng tìm kiếm, pruner) lưu trong file study; chạy tiếp với cấu hình khác sẽ báo lỗi.

Các tham số khác: `PYTHONPATH=src python -m ecg.train.tune run --help`.

### 14.2 Đưa study chạy ở máy khác lên MLflow chung

Chép file `optuna_data/<study>.db` vào `optuna_data/` trên máy có MLflow chung, rồi:

```bash
PYTHONPATH=src python -m ecg.train.tune summarize --storage-file optuna_data/<study>.db --source <nơi-chạy>
```

Lệnh tạo một run `<study>-summary` trong `ecg-tuning` (tag `role=summary`), gồm cấu hình study, tham số tốt nhất (`best_learning_rate`, `best_batch_size`), artifact `study/trials.csv` và chính file `.db`. Lệnh không train.

### 14.3 Sau khi có tham số tốt nhất

Chạy lại cấu hình tốt nhất bằng `ecg.models.train` (mục 9.1) trong experiment `ecg-superdiagnostic`, cùng 5 epoch và seed của study, rồi đánh giá bằng `ecg.train.evaluate` trên fold 9. Fold 10 chỉ dùng cho đánh giá cuối.

## 15. Docker: image huấn luyện và image serving

Hai image build từ gốc repo. `.dockerignore` chỉ cho `requirements/`, `src/`, `scripts/` vào build context, nên dữ liệu, `.venv/`, `mlflow_data/` và `.env` không bao giờ nằm trong image.

| Image | Dockerfile | Dùng để |
|---|---|---|
| `ecg-train:dev` | `docker/Dockerfile.train` | Chạy `ecg.models.train`, `ecg.train.tune`, `ecg.train.evaluate` trên CPU |
| `ecg-serve:dev` | `docker/Dockerfile.serve` | Chạy service dự đoán BentoML (mục 18), cổng 8000 |

Cả hai dùng `python:3.12.16-slim-bookworm`, cập nhật gói Debian lên bản vá mới nhất (`apt-get upgrade`), cài torch bản CPU từ `https://download.pytorch.org/whl/cpu`, và chạy bằng user không phải root. Image serving chỉ cài `requirements/serve.txt` (thư viện service cần lúc chạy); image huấn luyện cài `requirements/dev.txt` (gồm `serve.txt` cộng công cụ phát triển, huấn luyện). Thư viện mới cho service thêm vào `serve.txt`.

Khi build lại để lấy bản vá Debian mới, thêm `--pull --no-cache` để Docker không dùng lại lớp cũ.

### 15.1 Build

```bash
docker build -f docker/Dockerfile.train -t ecg-train:dev .
docker build -f docker/Dockerfile.serve -t ecg-serve:dev .
docker run --rm --entrypoint python ecg-train:dev -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Lệnh cuối phải in `2.14.1+cpu None`.

### 15.2 Chạy huấn luyện trong container

Container dùng mạng của máy (`--network host`) để gửi log tới MLflow server ở `127.0.0.1:5000` (mục 9); không mở thêm cổng nào. Dữ liệu mount chỉ đọc; `artifacts/` và `optuna_data/` mount để giữ checkpoint và file study trên máy. Chạy bằng uid/gid của user hiện tại để file tạo ra thuộc về user đó.

```bash
mkdir -p artifacts optuna_data
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/artifacts:/app/artifacts" \
  -v "$PWD/optuna_data:/app/optuna_data" \
  ecg-train:dev ecg.models.train --model cnn1d --epochs 1 --batch-size 16 \
  --sample-n 200 --run-name cnn1d-1ep-s200-docker --output-dir artifacts/cnn1d-1ep-s200-docker
```

Tham số đầu tiên sau tên image là module cần chạy (`ecg.models.train`, `ecg.train.tune`, `ecg.train.evaluate`); phần sau giống hệt khi chạy trên máy. Chạy test trong container: thay module bằng `pytest -q -p no:cacheprovider tests` và mount thêm `-v "$PWD/tests:/app/tests:ro"`.

### 15.3 Chạy service dự đoán

Cần MLflow server đang chạy (mục 9) và model đã đăng ký alias `staging` (mục 17). Container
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
30 giây. Gọi `/predict` như mục 18.2.

## 16. Kiểm tra tự động (GitHub Actions)

Workflow `.github/workflows/ci.yml` chạy trên mọi Pull Request vào `main` và mọi lần push lên
`main`, gồm 2 job chạy song song.

Job `lint-test`:

| Bước | Lệnh |
|---|---|
| Cài thư viện | torch bản CPU từ `https://download.pytorch.org/whl/cpu`, sau đó `requirements/dev.txt` (gồm `serve.txt`), rồi `pip check` |
| Code style | `ruff check src tests scripts flows` |
| Định dạng | `ruff format --check src tests scripts flows` |
| Test | `PYTHONPATH=src pytest -q` |

Test dùng dữ liệu giả lập và MLflow SQLite trong thư mục tạm, nên CI không cần dữ liệu PTB-XL,
không cần MLflow server và không dùng secret nào.

Push lên `main` còn chạy thêm: job `docker` đẩy image serving lên ECR, job `deploy` triển khai
lên EC2 (mục 21).

Job `docker`:

| Bước | Nội dung |
|---|---|
| hadolint | Kiểm tra `docker/Dockerfile.train`, `docker/Dockerfile.serve`; chỉ lỗi mức error làm job đỏ |
| Build | Build `ecg-train:ci` và `ecg-serve:ci` (mục 15); image không push lên registry |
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
PYTHONPATH=src pytest -q
```

Nếu `ruff` báo lỗi định dạng, chạy `ruff format src tests scripts flows` rồi commit lại. Lỗi
`ruff check` có dấu `[*]` sửa được bằng `ruff check --fix src tests scripts flows`.

## 17. Đăng ký model vào Model Registry

Model dùng cho serving lấy từ Model Registry của MLflow, tên `ecg_classifier`, qua alias:
`staging` (bản đang thử) và `production` (bản chạy demo). Không dùng stage (MLflow đã bỏ từ 2.9).

`scripts/register_model.py` đăng ký logged model của một run trong experiment
`ecg-superdiagnostic` và gắn alias. Cần file ngưỡng của đúng run đó (JSON có trường `run_id` và
`thresholds`, chọn trên fold 9). Script làm 4 việc:
1. Kiểm tra `run_id` trong file ngưỡng trùng `--run-id`.
2. Ghi ngưỡng vào run thành artifact `serving/thresholds.json`.
3. Đăng ký model thành một version mới; run đã đăng ký trước đó thì dùng lại version cũ.
4. Gắn tag `thresholds_artifact` cho version và chuyển alias sang version đó.

Cần MLflow server đang chạy (mục 9). Từ gốc repo, venv đã kích hoạt:

```bash
export MLFLOW_DISABLE_TELEMETRY=true
PYTHONPATH=src python scripts/register_model.py --run-id <run_id> --thresholds <file ngưỡng>
# Chuyển alias production sang version của cùng run
PYTHONPATH=src python scripts/register_model.py --run-id <run_id> --thresholds <file ngưỡng> --alias production
```

Kết quả in dòng `Model: models:/ecg_classifier@staging -> version <N>`. Trên giao diện MLflow,
mục Models, `ecg_classifier`: version mang alias và tag `thresholds_artifact`.

Service trên máy triển khai nạp alias `production` (mục 19); service chạy cục bộ mặc định nạp
`staging` (mục 18). Chỉ chuyển `production` sau khi version đó đã chạy thử với `staging`.
Service chỉ nạp model lúc khởi động: chuyển alias xong thì chạy lại `api` (mục 19, bước 3).

Mỗi lần train lại: chọn lại ngưỡng trên fold 9 cho run mới, rồi đăng ký run mới. Chọn ngưỡng bằng
`python -m ecg.train.evaluate --run-id <run_id> --save-thresholds <file ngưỡng>` (chỉ với fold 9),
hoặc để flow làm cả hai bước (mục 13, `register_alias`). Chạy lại script với run đã có version chỉ
chuyển alias và ghi lại `serving/thresholds.json`, nên luôn truyền file ngưỡng của chính run đó. Version cũ vẫn
nằm trong Registry, chuyển alias về version cũ là quay lại được.

## 18. Service dự đoán (BentoML)

`src/ecg/serving/bento_service.py` là service BentoML. Lúc khởi động, service nạp version
đang mang alias trong Model Registry (mục 17) cùng file ngưỡng đi kèm version đó.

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
| 422 | Bản ghi không đọc được hoặc khác dữ liệu train (tần số, độ dài, số đạo trình) |

### 18.1 Chạy cục bộ

Từ gốc repo, venv đã kích hoạt, MLflow server đang chạy:

```bash
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1
PYTHONPATH=src bentoml serve ecg.serving.bento_service:ECGService --host 127.0.0.1 --port 8000
```

Biến môi trường: `MLFLOW_TRACKING_URI` (mặc định `http://127.0.0.1:5000`), `ECG_MODEL_NAME`
(mặc định `ecg_classifier`), `ECG_MODEL_ALIAS` (mặc định `staging`). Đổi alias hoặc đăng ký
version mới thì khởi động lại service để nạp lại.

### 18.2 Gọi `/predict`

Ví dụ với một bản ghi PTB-XL đã tải qua DVC (mục 7):

```bash
REC=data/raw/ptb-xl/records100/00000/00001_lr
curl -s -F dat=@$REC.dat -F hea=@$REC.hea http://127.0.0.1:8000/predict
```

## 19. Triển khai trên EC2 (Docker Compose)

Máy triển khai chạy hai service trong `docker/docker-compose.yml`: `mlflow` (tracking và
Model Registry) và `api` (service BentoML, image build từ `docker/Dockerfile.serve`). Cả hai
chỉ nghe `127.0.0.1` (MLflow cổng 5000, api cổng 8000); truy cập từ máy khác qua SSH tunnel.
Prefect server và worker không chạy trên máy này. Không train trên máy này.

1. Image `ecg-serve` lấy từ ECR: CI đẩy lên mỗi lần push vào `main` và tự deploy (mục 21).
   Khi cần dùng image build tại máy thay vì ECR (thử nhanh, không có mạng tới ECR):

       docker build -f docker/Dockerfile.serve -t ecg-serve:dev .
       docker save ecg-serve:dev | gzip -1 > ecg-serve.tar.gz
       scp ecg-serve.tar.gz <may-trien-khai>:~/
       ssh <may-trien-khai> 'docker load -i ecg-serve.tar.gz'

   rồi chạy với `ECG_SERVE_REPO=ecg-serve ECG_SERVE_TAG=dev docker compose up -d api`.

2. Chép `docker/docker-compose.yml` thành `~/mlflow/compose.yaml` trên máy triển khai. Dữ
   liệu MLflow nằm ở `~/mlflow/mlflow_data` (chủ sở hữu UID 1000).
3. `cd ~/mlflow && docker compose up -d`. Service `api` chờ `mlflow` ở trạng thái healthy rồi
   nạp `models:/ecg_classifier@production`. Registry phải có alias `production` trước (mục 17),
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

## 20. Dữ liệu đã tiền xử lý (DVC stage `preprocess`)

Stage `preprocess` trong `dvc.yaml` đọc `data/raw/ptb-xl`, chạy `scripts/preprocess_ptbxl.py`
với tham số trong `params.yaml` và ghi `data/processed/fold_<k>.npz` (k = 1..10). Mỗi file có
`signals` (N, 12, 1000) float32, `ecg_ids` (N,) int64 và các tham số đã dùng (`sampling_rate`,
`lowcut`, `highcut`, `order`). Nhãn không lưu trong file, `ECGDataset` lấy từ metadata.

Lấy dữ liệu có sẵn trên remote:

    dvc pull data/processed

Tạo lại sau khi đổi `params.yaml`, `src/ecg/data/preprocess.py` hoặc dữ liệu thô:

    dvc repro preprocess
    dvc push

`params.yaml` phải trùng giá trị mặc định của `preprocess_ecg` (serving dùng giá trị mặc định);
lệch thì `ECGDataset` báo lỗi khi đọc.

Dùng khi train, tinh chỉnh, đánh giá: thêm `--processed-dir data/processed`. Bỏ trống thì đọc
WFDB thô như trước.
Flow `ecg-train-pipeline` tự làm việc này (mục 13).

    PYTHONPATH=src python -m ecg.models.train --model cnn1d --processed-dir data/processed

## 21. Triển khai tự động (ECR, SSM Run Command)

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
mục 22), `.env` có `ECG_SERVE_REPO`, thư mục `smoke/` có bản ghi mẫu. Các file này chép tay khi
đổi trong repo; workflow không tự cập nhật chúng.

Deploy bằng tay (sau khi bật máy, hoặc quay về một bản cũ):

    ssh <may-trien-khai> 'bash ~/mlflow/deploy.sh'                # bản mới nhất (tag main)
    ssh <may-trien-khai> 'bash ~/mlflow/deploy.sh sha-1234abc'    # một bản cụ thể

Xem bản đang chạy: `ssh <may-trien-khai> 'grep ECG_SERVE_TAG ~/mlflow/.env'`.

## 22. Kiểm thử toàn luồng trên máy triển khai

`scripts/e2e_check.sh` kiểm MLflow, Model Registry, `api`, `/predict` (bản ghi hợp lệ và 7 trường
hợp sai), giao diện `/ui/` và thời gian xử lý. Chạy trên máy triển khai, trong `~/mlflow/`, sau
mỗi lần deploy hoặc chuyển alias:

    cd ~/mlflow && bash e2e_check.sh                 # bản ghi smoke/00001_lr, 20 request đo thời gian
    cd ~/mlflow && bash e2e_check.sh smoke 50        # 50 request

Alias được kiểm lấy từ `ECG_MODEL_ALIAS` trong `~/mlflow/.env` (mặc định `production`). Kết quả
in bảng PASS/FAIL và lưu vào `e2e_report_<thời gian>.txt` trong thư mục đang đứng. Tất cả PASS
thì mã thoát 0.

## 23. Mở giao diện ra internet (Tailscale Funnel)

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

## 24. Kịch bản drift và báo cáo Evidently

Mô phỏng thiết bị đo khác bằng cách thêm nhiễu vào một phần bản ghi, rồi so phân phối với
tập tham chiếu bằng PSI và KS (Evidently, chạy như script, không phải dashboard). Chạy trên máy
có dữ liệu PTB-XL (`dvc pull`), không chạy trên máy triển khai. Đặt `DO_NOT_TRACK=1` để
Evidently không gửi telemetry.

1. Tạo tập dữ liệu (`ecg.monitoring.make_drift_set`). Nhiễu thêm vào tín hiệu mV gốc, trước
   `preprocess_ecg`, rồi tiền xử lý như lúc train. Kết quả cùng schema với `data/processed`
   (thêm mảng `drifted`), cộng `features_fold_<k>.csv` (đặc trưng tín hiệu), `wfdb/` (vài bản
   ghi drift dạng `.dat` + `.hea` để gửi qua `/predict`) và `drift_set.json` (tham số).

       PYTHONPATH=src python -m ecg.monitoring.make_drift_set --scenario none \
           --folds 9 10 --output-dir data/drift/clean
       PYTHONPATH=src python -m ecg.monitoring.make_drift_set --scenario gaussian \
           --snr-db 0 --fraction 0.5 --folds 10 --output-dir data/drift/gaussian-snr0
       PYTHONPATH=src python -m ecg.monitoring.make_drift_set --scenario baseline \
           --amplitude-mv 0.5 --freq-hz 0.2 --fraction 0.5 --folds 10 \
           --output-dir data/drift/baseline

   Kịch bản: `none` (không thêm gì), `gaussian` (nhiễu trắng theo SNR từng đạo trình),
   `baseline` (trôi đường nền, sóng sin tần số thấp). Cùng `--seed` thì ra cùng kết quả.
   `data/drift/` không đưa vào git.

   Mức SNR chọn trên fold 9 (fold 10 chỉ dùng để đánh giá cuối): tạo tập fold 9 có 50% bản ghi
   nhiễu ở từng mức, đánh giá model `production`, lấy mức cao nhất làm AUC macro giảm ít nhất
   0,03 so với fold 9 sạch (0.906843). Kết quả (2026-12-21):

   | SNR (dB) | 20 | 10 | 5 | 0 | -5 |
   |---|---|---|---|---|---|
   | AUC macro fold 9 | 0.906563 | 0.903498 | 0.895676 | 0.876410 | 0.846829 |
   | Giảm | 0.0003 | 0.0033 | 0.0112 | 0.0304 | 0.0600 |

   Chọn SNR 0 dB.

2. Báo cáo (`ecg.monitoring.drift_report`). Tham chiếu là fold 9 sạch; `--model-uri` thêm cột
   xác suất 5 lớp của model (cần SSH tunnel tới MLflow).

       DO_NOT_TRACK=1 PYTHONPATH=src python -m ecg.monitoring.drift_report \
           --reference-dir data/drift/clean --reference-fold 9 \
           --current-dir data/drift/gaussian-snr0 --current-fold 10 \
           --model-uri models:/ecg_classifier@production \
           --output-dir reports/drift/gaussian-snr0 --log-mlflow

   Mỗi cột chạy PSI (drift khi PSI >= 0,1) và KS (drift khi p-value < 0,05); có drift chung
   khi ít nhất một nửa số cột drift theo PSI. Đổi bằng `--psi-threshold`, `--ks-threshold`,
   `--drift-share`. Kết quả: `report.html`, `report.json`, `summary.json` trong
   `--output-dir`; `--log-mlflow` ghi thêm một run vào experiment `ecg-drift` (tên run là tên
   thư mục `--output-dir`, metrics là PSI từng cột, artifact là 3 file trên trong `drift/`).
   Với `--model-uri`, báo cáo có 12 cột: 6 đặc trưng tín hiệu, xác suất 5 lớp và `n_positive`
   (số lớp có xác suất >= 0,5).

   Kết quả với tham chiếu fold 9 sạch, hiện tại fold 10 (2026-12-21, model `production`):

   | Tập hiện tại | Cột drift theo PSI | `dataset_drift` | Cột model drift |
   |---|---|---|---|
   | Sạch (đối chứng) | 0/12 | False | Không |
   | Nhiễu Gaussian SNR 0 dB | 10/12 | True | 5 cột xác suất (PSI 0,22–0,33) |
   | Trôi đường nền 0,5 mV, 0,2 Hz | 1/12 (`baseline_ratio`) | False | Không (PSI <= 0,015) |

   Trôi đường nền làm dữ liệu thô đổi nhưng bộ lọc 0,5–40 Hz chặn được, model không đổi. Nhiễu
   Gaussian nằm trong dải model nhận, làm cả đặc trưng tín hiệu lẫn xác suất của model đổi.

   Xem `report.html`: mở giao diện MLflow, experiment `ecg-drift`, chọn run, tab Artifacts,
   thư mục `drift/`, tải `report.html` về rồi mở bằng trình duyệt.

3. Đánh giá model trên tập drift: `evaluate.py` với `--processed-dir` trỏ vào thư mục drift.
   Thư mục khác `data/processed` bắt buộc `--artifact-name`, để không ghi đè kết quả của dữ
   liệu sạch:

       PYTHONPATH=src python -m ecg.train.evaluate --run-id <run_id> --split test --allow-test \
           --thresholds thresholds.json --processed-dir data/drift/gaussian-snr0 \
           --artifact-name test-gaussian-snr0.json

## 25. Huấn luyện lại khi có drift

Khi báo cáo drift (mục 24) cho thấy model bị ảnh hưởng (có drift chung và các cột xác suất của
model drift), huấn luyện lại trên dữ liệu có cùng loại nhiễu, đăng ký version mới và triển khai
lại thủ công. Không tự động retrain.

1. Tạo tập huấn luyện: fold 1–9 có nhiễu như kịch bản đã phát hiện, seed khác tập đánh giá
   (tập fold 10 dùng seed 42). Fold 10 lấy từ tập đánh giá để metric test của run mới so được
   với model cũ:

       PYTHONPATH=src python -m ecg.monitoring.make_drift_set --scenario gaussian \
           --snr-db 0 --fraction 0.5 --seed 43 --folds 1 2 3 4 5 6 7 8 9 \
           --wfdb-samples 0 --output-dir data/drift/train-gaussian-snr0
       cp data/drift/gaussian-snr0/fold_10.npz data/drift/train-gaussian-snr0/

2. Chạy flow (mục 13) trên toàn bộ dữ liệu với cấu hình của model đang chạy, đăng ký vào
   `staging`:

       prefect deployment run 'ecg-train-pipeline/sample' \
           -p sample_n=null -p epochs=5 -p batch_size=16 -p learning_rate=0.0085974 \
           -p processed_dir=data/drift/train-gaussian-snr0 -p register_alias=staging --watch

3. So version mới với version đang chạy trên fold 9 sạch và fold 9 nhiễu (cùng tập đã dùng khi
   chọn SNR), bằng `evaluate.py` với ngưỡng của từng run. Chỉ chuyển `production` khi version
   mới tốt hơn trên fold 9 nhiễu và không kém quá 0,01 AUC macro trên fold 9 sạch.
4. Chuyển `production` (mục 17), chạy lại `api` trên máy triển khai, kiểm bằng
   `scripts/e2e_check.sh` (mục 22). Quay lại: chuyển `production` về version cũ với file ngưỡng
   của run cũ, rồi chạy lại `api`.
