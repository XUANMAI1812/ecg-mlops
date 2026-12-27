# Giám sát drift và huấn luyện lại

Phát hiện dữ liệu thay đổi (drift) bằng báo cáo Evidently chạy như script, rồi huấn luyện lại,
đăng ký version mới và triển khai lại thủ công. Không có dashboard giám sát liên tục và không tự
động huấn luyện lại. Cần dữ liệu ([setup.md](setup.md)) và MLflow ([training.md](training.md)).

## 1. Kịch bản drift và báo cáo Evidently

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

## 2. Huấn luyện lại khi có drift

Khi báo cáo drift (mục 1) cho thấy model bị ảnh hưởng (có drift chung và các cột xác suất của
model drift), huấn luyện lại trên dữ liệu có cùng loại nhiễu, đăng ký version mới và triển khai
lại thủ công. Không tự động retrain.

1. Tạo tập huấn luyện: fold 1–9 có nhiễu như kịch bản đã phát hiện, seed khác tập đánh giá
   (tập fold 10 dùng seed 42). Fold 10 lấy từ tập đánh giá để metric test của run mới so được
   với model cũ:

       PYTHONPATH=src python -m ecg.monitoring.make_drift_set --scenario gaussian \
           --snr-db 0 --fraction 0.5 --seed 43 --folds 1 2 3 4 5 6 7 8 9 \
           --wfdb-samples 0 --output-dir data/drift/train-gaussian-snr0
       cp data/drift/gaussian-snr0/fold_10.npz data/drift/train-gaussian-snr0/

2. Chạy flow (mục 3 của [training.md](training.md)) trên toàn bộ dữ liệu với cấu hình của model đang chạy, đăng ký vào
   `staging`:

       prefect deployment run 'ecg-train-pipeline/sample' \
           -p sample_n=null -p epochs=5 -p batch_size=16 -p learning_rate=0.0085974 \
           -p processed_dir=data/drift/train-gaussian-snr0 -p register_alias=staging --watch

3. So version mới với version đang chạy trên fold 9 sạch và fold 9 nhiễu (cùng tập đã dùng khi
   chọn SNR), bằng `evaluate.py` với ngưỡng của từng run. Chỉ chuyển `production` khi version
   mới tốt hơn trên fold 9 nhiễu và không kém quá 0,01 AUC macro trên fold 9 sạch.
4. Chuyển `production` (mục 5 của [training.md](training.md)), chạy lại `api` trên máy triển khai, kiểm bằng
   `scripts/e2e_check.sh` (mục 6 của [deployment.md](deployment.md)). Quay lại: chuyển `production` về version cũ với file ngưỡng
   của run cũ, rồi chạy lại `api`.
