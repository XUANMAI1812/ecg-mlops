# Huấn luyện, theo dõi thực nghiệm và Model Registry

MLflow ghi params, metrics, artifact và model của mỗi lần train; Prefect điều phối pipeline
chuẩn bị dữ liệu, train, đánh giá, chọn ngưỡng, đăng ký model; Optuna tinh chỉnh tham số.
Cần môi trường và dữ liệu đã chuẩn bị theo [setup.md](setup.md).

## 1. MLflow tracking server

Nhóm dùng một MLflow chung chạy trên máy triển khai ([deployment.md](deployment.md) mục 4), chỉ
nghe `127.0.0.1:5000` trên máy đó; máy huấn luyện mở SSH tunnel tới đó rồi dùng
`http://127.0.0.1:5000` như server cục bộ:

    ssh -N -L 5000:127.0.0.1:5000 <user>@<máy triển khai>

Không có MLflow chung (ví dụ dựng lại dự án ở nơi khác) thì chạy server cục bộ như dưới. Server
chỉ nhận kết nối từ chính máy đó (127.0.0.1). Không mở cổng này ra ngoài.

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

Dừng server: `pkill -f "[m]lflow server"`. Trên máy có systemd, nên chạy server bằng dịch vụ `ecg-mlflow` (mục 2.3) để server tự chạy lại sau khi khởi động lại máy; khi đó dừng bằng `sudo systemctl stop ecg-mlflow`.

Dữ liệu của server nằm trong `mlflow_data/` (đã gitignore). Xoá thư mục này là xoá toàn bộ lịch sử run.

### 1.1 Chạy train và ghi log vào MLflow

Điều kiện: server MLflow đang chạy (mục 1), dữ liệu PTB-XL đã `dvc pull` về `data/raw/ptb-xl` (mục 7 của [setup.md](setup.md)), venv đã kích hoạt.

Chạy train ở chế độ nền (đóng cửa sổ SSH không làm dừng):

    export MLFLOW_DISABLE_TELEMETRY=true
    mkdir -p artifacts
    nohup env PYTHONPATH=src PYTHONUNBUFFERED=1 python -m ecg.train.train --epochs 2 --batch-size 16 --run-name baseline-2ep > artifacts/train-2ep.log 2>&1 &

Theo dõi bằng `tail -3 artifacts/train-2ep.log`. Mỗi epoch in một dòng `Epoch k/2 | train_loss=... | val_loss=... | val_macro_f1=...`; khi xong in `MLflow run: <run_id>`. Trên máy 4 CPU, không GPU, 2 epoch với batch 16 mất khoảng 14 phút.

Ba tham số ghi log: `--tracking-uri` (mặc định lấy biến môi trường `MLFLOW_TRACKING_URI`, nếu không có thì `http://127.0.0.1:5000`), `--experiment` (mặc định `ecg-superdiagnostic`), `--run-name`. Server chưa chạy thì script dừng ngay với thông báo `Không kết nối được MLflow`.

### 1.2 Kiểm tra run trên giao diện

Mở SSH tunnel (mục 1), vào http://127.0.0.1:5000, chọn experiment `ecg-superdiagnostic` rồi chọn run vừa tạo. Run đạt khi:

- Status là Finished.
- Params có `epochs`, `batch_size`, `learning_rate`, `seed`, `data_dir`, `n_train`, `n_val`, `n_test`, `device`, `torch_version`.
- Metrics `train_loss`, `val_loss`, `val_macro_f1` có từ 2 điểm (mỗi epoch một điểm).
- Artifacts có `metrics/history.json` và `metrics/test_metrics.json`.
- Run có một logged model tên `model`.

Lỗi thường gặp: `Không kết nối được MLflow` nghĩa là server chưa chạy (chạy lại lệnh ở mục 1); `python` hoặc `pytest` báo `not found` nghĩa là chưa kích hoạt venv.

### 1.3 Kiểm tra run bằng script

Thay cho việc xem từng mục trên giao diện (mục 1.2), chạy script từ gốc repo (venv đã kích hoạt, server đang chạy, cần PyTorch trong venv để nạp model):

    python scripts/check_mlflow_run.py

Mặc định script kiểm tra run mới nhất của experiment `ecg-superdiagnostic` tại `http://127.0.0.1:5000`. Tuỳ chọn: `--tracking-uri`, `--experiment`, `--run-id` (kiểm tra một run cụ thể), `--min-epochs` (số điểm tối thiểu của mỗi metric theo epoch, mặc định 2). Nếu không truyền tuỳ chọn, script đọc biến môi trường `MLFLOW_TRACKING_URI` và `EXPERIMENT`.

Kết quả đúng: mọi dòng bắt đầu bằng `OK` và `echo $?` in `0`. Có dòng `LỖI` thì mã thoát là 1; không kết nối được server, hoặc không có experiment hay run, thì mã thoát là 2.

## 2. Prefect (điều phối pipeline, cục bộ)

Prefect server và worker chạy trên máy huấn luyện, chỉ nhận kết nối từ chính máy đó (127.0.0.1:4200). Không mở cổng này ra ngoài. Dữ liệu của Prefect (cơ sở dữ liệu SQLite `prefect.db`, file cấu hình `profiles.toml`) nằm ở `~/.prefect/`, ngoài repo.

Các lệnh dưới chạy từ thư mục gốc của repo, venv đã kích hoạt (`source .venv/bin/activate`). `prefect` đã có sau khi cài `requirements/dev.txt` (mục 5 của [setup.md](setup.md)).

### 2.1 Cấu hình lần đầu

    prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api PREFECT_SERVER_ANALYTICS_ENABLED=false
    prefect config view

Kết quả đúng: `prefect config view` có hai dòng `PREFECT_API_URL='http://127.0.0.1:4200/api' (from profile)` và `PREFECT_SERVER_ANALYTICS_ENABLED='false' (from profile)`. Biến thứ hai tắt việc server gửi thống kê sử dụng ẩn danh khi khởi động.

Phía client (lệnh `prefect`, flow chạy qua worker) chỉ gửi thống kê khi server bật analytics. Muốn tắt hẳn phía client, không phụ thuộc server:

    echo 'export DO_NOT_TRACK=1' >> ~/.bashrc

### 2.2 Chạy server và worker bằng tay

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

### 2.3 Chạy MLflow, Prefect server và worker bằng systemd

Trên máy huấn luyện có systemd, ba dịch vụ `ecg-mlflow`, `ecg-prefect-server`, `ecg-prefect-worker` tự chạy khi máy khởi động và tự chạy lại khi bị lỗi. Dịch vụ chạy bằng user hiện tại, dùng venv và thư mục dữ liệu của repo này. Trước khi bật, dừng các tiến trình đã chạy bằng tay (mục 1, 2.2) để tránh trùng cổng.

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

### 2.4 Xem giao diện và thống kê flow run

Mở SSH tunnel từ máy cá nhân, rồi vào http://127.0.0.1:4200

    ssh -L 4200:127.0.0.1:4200 <user>@<địa chỉ máy huấn luyện>

Liệt kê các flow run gần nhất kèm trạng thái (dùng cho tiêu chí "tỷ lệ flow run thành công, thời gian chạy"):

    prefect flow-run ls --limit 20

## 3. Flow huấn luyện `ecg-train-pipeline` (Prefect)

`flows/train_pipeline.py` chạy các task theo thứ tự. Task nào lỗi thì flow dừng ở trạng thái `Failed`:

1. `prepare_data` (chỉ khi `processed=true` và `processed_dir=data/processed`, mặc định): chạy `dvc pull` (mục 7 của [setup.md](setup.md)), rồi `dvc status preprocess`. Stage `preprocess` đã cũ (đổi `params.yaml`, code tiền xử lý hoặc dữ liệu thô) thì chạy `dvc repro preprocess` (mục 9 của [setup.md](setup.md)). `dvc pull` lỗi (ví dụ remote chưa có bản processed mới) thì flow ghi cảnh báo và để `dvc status` quyết định. Sau khi tạo lại dữ liệu, flow nhắc chạy `dvc push`; flow không tự push.
   Với `processed_dir` khác (ví dụ tập huấn luyện lại ở mục 2 của [monitoring.md](monitoring.md)), flow chạy `check_processed_dir` thay cho bước này: chỉ kiểm thư mục có đủ `fold_1.npz` tới `fold_10.npz`, không dùng DVC.
2. `check_data`: kiểm tra `ptbxl_database.csv` (21799 bản ghi) và thư mục `records100/` đã có (mục 7 của [setup.md](setup.md)). Nhãn và `strat_fold` luôn đọc từ đây, kể cả khi dùng dữ liệu processed.
3. `train`: chạy `python -m ecg.train.train`, thêm `--processed-dir data/processed` khi `processed=true`, lưu checkpoint vào `artifacts/<tên run>/` và log run lên MLflow.
4. `evaluate`: chạy `python -m ecg.train.evaluate` trên fold 9 (validation), cùng `--processed-dir` với `train`, ghi `evaluation/val.json` (AUC, F1, confusion matrix từng lớp ở ngưỡng 0,5) vào chính run đó. Với `processed_dir` khác `data/processed`, tên kết quả là `evaluation/val-<tên thư mục>.json`. Task này cũng chọn ngưỡng riêng từng lớp trên fold 9 (`--save-thresholds`), ghi `artifacts/<tên run>/thresholds.json` và bản sao `evaluation/thresholds-<tên kết quả>` trong run.
5. `check_run`: chạy `scripts/check_mlflow_run.py` để kiểm tra run.
6. `register` (chỉ khi `register_alias` khác `null`): chạy `scripts/register_model.py` với file ngưỡng vừa chọn và gắn alias (mục 5). Chỉ nhận khi `sample_n=null`.

Flow không đánh giá fold 10. Metric test do `train.py` tự tính như trước.

Tham số và giá trị mặc định: `model=cnn1d`, `epochs=1`, `batch_size=16`, `learning_rate=0.001`, `seed=42`, `sample_n=200`, `data_dir=data/raw/ptb-xl`, `processed=true`, `processed_dir=data/processed`, `register_alias=null`. `processed=false` bỏ bước DVC và đọc WFDB thô, tiền xử lý từng bản ghi khi đọc như trước. `sample_n` là số bản ghi lấy ngẫu nhiên (theo `seed`) trong mỗi tập train, val và test. `sample_n=null` dùng toàn bộ các fold. Tên run có dạng `<model>-<epochs>ep` khi dùng toàn bộ dữ liệu, và `<model>-<epochs>ep-s<sample_n>` khi chạy tập mẫu; `processed_dir` khác `data/processed` thêm tên thư mục vào cuối (ví dụ `cnn1d-5ep-train-gaussian-snr0`).

Run train ghi thêm tag `git_commit`, `git_dirty` (code đã dùng) và artifact `data/` gồm file mô tả phiên bản dữ liệu: `data/raw/ptb-xl.dvc`, `dvc.lock` (khi dùng `data/processed`) hoặc `drift_set.json` (khi dùng tập do `make_drift_set` tạo).

Cần có: MLflow server, Prefect server và worker của pool `ecg-local` đang chạy (mục 2.3).

### 3.1 Tạo deployment

Chạy một lần từ gốc repo. Chạy lại khi đổi vị trí repo, hoặc khi đổi tên hay tham số của hàm `train_pipeline`:

```bash
cd ~/ecg-mlops && source .venv/bin/activate
prefect --no-prompt deploy flows/train_pipeline.py:train_pipeline --name sample --pool ecg-local
```

Lệnh in cảnh báo không có `prefect.yaml`. Cảnh báo này không ảnh hưởng: deployment ghi lại đường dẫn repo, worker chạy code ngay trong thư mục đó. Vì vậy sửa code trong repo thì lần chạy sau dùng code mới, không cần deploy lại.

### 3.2 Chạy flow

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

### 3.3 Xem kết quả

```bash
COLUMNS=150 prefect flow-run ls --limit 5
prefect flow-run logs <flow_run_id> | grep -E "OK  |LỖI|Xong"
```

Trên MLflow, run có tên như trên. Mục Artifacts của run có `evaluation/val.json`, cạnh `metrics/history.json` và `metrics/test_metrics.json`.

### 3.4 Chạy từng bước bằng tay

```bash
export MLFLOW_DISABLE_TELEMETRY=true
PYTHONPATH=src python -m ecg.train.train --model cnn1d --epochs 1 --batch-size 16 --sample-n 200
PYTHONPATH=src python -m ecg.train.evaluate --run-id <run_id> --batch-size 16 --sample-n 200
```

`evaluate.py` mặc định đánh giá fold 9. Muốn ra đúng metric val đã log khi train, truyền cùng `--batch-size`, `--sample-n` và `--seed` như lúc train (flow tự làm việc này). Fold 10 chỉ dùng cho đánh giá cuối: `--split test --allow-test`.

## 4. Tinh chỉnh tham số bằng Optuna

`src/ecg/train/tune.py` tìm `learning_rate` và `batch_size` cho một model bằng Optuna, tối ưu `best_val_auc_macro` (maximize). Chỉ dùng fold 1–8 (train) và fold 9 (val); trial không đánh giá fold 10 và không log model. Sampler `TPESampler` (seed theo `--seed`), pruner `MedianPruner` dừng sớm trial kém sau mỗi epoch.

Kết quả:
- File study SQLite: `optuna_data/<study>.db` (không commit). Tên study mặc định `<model>-aucmacro-v1`, thêm `-s<N>` khi chạy tập mẫu.
- MLflow, experiment `ecg-tuning`: mỗi lần chạy study là một run cha (tag `role=study`, artifact `study/trials.csv`), mỗi trial là một run con (tag `trial_number`, `trial_state` = `complete` hoặc `pruned`).
- Checkpoint của từng trial: `artifacts/tuning/<study>/t<số trial>/`.

### 4.1 Chạy study

Cần MLflow server đang chạy (mục 1). Từ gốc repo, venv đã kích hoạt:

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

### 4.2 Đưa study chạy ở máy khác lên MLflow chung

Chép file `optuna_data/<study>.db` vào `optuna_data/` trên máy có MLflow chung, rồi:

```bash
PYTHONPATH=src python -m ecg.train.tune summarize --storage-file optuna_data/<study>.db --source <nơi-chạy>
```

Lệnh tạo một run `<study>-summary` trong `ecg-tuning` (tag `role=summary`), gồm cấu hình study, tham số tốt nhất (`best_learning_rate`, `best_batch_size`), artifact `study/trials.csv` và chính file `.db`. Lệnh không train.

### 4.3 Sau khi có tham số tốt nhất

Chạy lại cấu hình tốt nhất bằng `ecg.train.train` (mục 1.1) trong experiment `ecg-superdiagnostic`, cùng 5 epoch và seed của study, rồi đánh giá bằng `ecg.train.evaluate` trên fold 9. Fold 10 chỉ dùng cho đánh giá cuối.

## 5. Đăng ký model vào Model Registry

Model dùng cho serving lấy từ Model Registry của MLflow, tên `ecg_classifier`, qua alias:
`staging` (bản đang thử) và `production` (bản chạy demo). Không dùng stage (MLflow đã bỏ từ 2.9).

`scripts/register_model.py` đăng ký logged model của một run trong experiment
`ecg-superdiagnostic` và gắn alias. Cần file ngưỡng của đúng run đó (JSON có trường `run_id` và
`thresholds`, chọn trên fold 9). Script làm 4 việc:
1. Kiểm tra `run_id` trong file ngưỡng trùng `--run-id`.
2. Ghi ngưỡng vào run thành artifact `serving/thresholds.json`.
3. Đăng ký model thành một version mới; run đã đăng ký trước đó thì dùng lại version cũ.
4. Gắn tag `thresholds_artifact` cho version và chuyển alias sang version đó.

Cần MLflow server đang chạy (mục 1). Từ gốc repo, venv đã kích hoạt:

```bash
export MLFLOW_DISABLE_TELEMETRY=true
PYTHONPATH=src python scripts/register_model.py --run-id <run_id> --thresholds <file ngưỡng>
# Chuyển alias production sang version của cùng run
PYTHONPATH=src python scripts/register_model.py --run-id <run_id> --thresholds <file ngưỡng> --alias production
```

Kết quả in dòng `Model: models:/ecg_classifier@staging -> version <N>`. Trên giao diện MLflow,
mục Models, `ecg_classifier`: version mang alias và tag `thresholds_artifact`.

Service trên máy triển khai nạp alias `production` (mục 4 của [deployment.md](deployment.md)); service chạy cục bộ mặc định nạp
`staging` (mục 2 của [deployment.md](deployment.md)). Chỉ chuyển `production` sau khi version đó đã chạy thử với `staging`.
Service chỉ nạp model lúc khởi động: chuyển alias xong thì chạy lại `api` (mục 4 của [deployment.md](deployment.md), bước 3).

Mỗi lần train lại: chọn lại ngưỡng trên fold 9 cho run mới, rồi đăng ký run mới. Chọn ngưỡng bằng
`python -m ecg.train.evaluate --run-id <run_id> --save-thresholds <file ngưỡng>` (chỉ với fold 9),
hoặc để flow làm cả hai bước (mục 3, `register_alias`). Chạy lại script với run đã có version chỉ
chuyển alias và ghi lại `serving/thresholds.json`, nên luôn truyền file ngưỡng của chính run đó. Version cũ vẫn
nằm trong Registry, chuyển alias về version cũ là quay lại được.
