#!/usr/bin/env bash
# Kiểm thử toàn bộ luồng trên máy triển khai (EC2 chung): MLflow -> api (BentoML) -> /predict -> /ui.
# Chạy trên máy triển khai, cạnh ~/mlflow (cần curl, python3; không cần wfdb).
#
# Dùng: bash e2e_check.sh [THU_MUC_BAN_GHI] [SO_LAN_DO_LATENCY]
#   THU_MUC_BAN_GHI: chứa 00001_lr.dat và 00001_lr.hea (mặc định ~/mlflow/smoke)
#   SO_LAN_DO_LATENCY: số request đo thời gian (mặc định 20)
# Alias kiểm tra lấy từ ECG_MODEL_ALIAS trong ~/mlflow/.env, không có thì production (giống compose).
# Kết quả: bảng PASS/FAIL in ra màn hình và lưu vào e2e_report_<thời gian>.txt
set -uo pipefail

REC_DIR="${1:-$HOME/mlflow/smoke}"
N_LATENCY="${2:-20}"
REC="00001_lr"
API="http://127.0.0.1:8000"
MLFLOW="http://127.0.0.1:5000"
ALIAS="$(grep -E '^ECG_MODEL_ALIAS=' "$HOME/mlflow/.env" 2>/dev/null | tail -n 1 | cut -d= -f2-)"
ALIAS="${ALIAS:-production}"
WORK="$(mktemp -d)"
REPORT="e2e_report_$(date +%Y%m%d_%H%M%S).txt"
PASS=0
FAIL=0
trap 'rm -rf "${WORK}"' EXIT

exec > >(tee "${REPORT}") 2>&1

result() {  # result <mã-test> <mô tả> <kỳ vọng> <thực tế>
  if [ "$3" = "$4" ]; then
    PASS=$((PASS + 1)); printf "PASS  %-5s %-48s ky vong=%s thuc te=%s\n" "$1" "$2" "$3" "$4"
  else
    FAIL=$((FAIL + 1)); printf "FAIL  %-5s %-48s ky vong=%s thuc te=%s\n" "$1" "$2" "$3" "$4"
  fi
}

# curl in 000 khi không kết nối được, nên chỉ cần bỏ qua mã thoát.
http_code() { curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$@" || true; }

post() {  # post <dat> <hea> -> in mã HTTP, body lưu ở ${WORK}/body.json
  local args=()
  [ -n "$1" ] && args+=(-F "dat=@$1")
  [ -n "$2" ] && args+=(-F "hea=@$2")
  curl -s -o "${WORK}/body.json" -w '%{http_code}' --max-time 30 "${args[@]}" "${API}/predict" || true
}

echo "== E2E check $(date '+%Y-%m-%d %H:%M:%S %z') tren $(hostname)"
[ -f "${REC_DIR}/${REC}.dat" ] && [ -f "${REC_DIR}/${REC}.hea" ] \
  || { echo "Thieu ${REC_DIR}/${REC}.dat/.hea"; exit 2; }
grep -E '^ECG_(SERVE_TAG|MODEL_ALIAS)=' "$HOME/mlflow/.env" 2>/dev/null | sed 's/^/   .env: /'
docker ps --format '   {{.Names}}  {{.Image}}  {{.Status}}' 2>/dev/null | grep -E 'mlflow|api' || true

echo
echo "-- 1. Ha tang"
result T01 "MLflow /health" 200 "$(http_code "${MLFLOW}/health")"
ALIAS_JSON="$(curl -s --max-time 10 \
  "${MLFLOW}/api/2.0/mlflow/registered-models/alias?name=ecg_classifier&alias=${ALIAS}")"
ALIAS_VER="$(python3 -c 'import json,sys
try: print(json.loads(sys.argv[1])["model_version"]["version"])
except Exception: print("khong_co")' "${ALIAS_JSON}")"
result T02 "Registry co ecg_classifier@${ALIAS}" co "$([ "${ALIAS_VER}" != khong_co ] && echo co || echo khong)"
echo "      ${ALIAS} -> version ${ALIAS_VER}"
result T03 "api /livez" 200 "$(http_code "${API}/livez")"
result T04 "api /readyz (model da nap)" 200 "$(http_code "${API}/readyz")"

echo
echo "-- 2. /predict ban ghi hop le"
CODE="$(post "${REC_DIR}/${REC}.dat" "${REC_DIR}/${REC}.hea")"
result T05 "Ban ghi hop le tra 200" 200 "${CODE}"
SCHEMA="$(python3 -c 'import json,sys
d = json.load(open(sys.argv[1]))
keys = ["probabilities","predictions","thresholds","model_version","latency_ms","disclaimer"]
ok = all(k in d for k in keys) and len(d["probabilities"]) == 5 \
  and all(0 <= p <= 1 for p in d["probabilities"].values())
print("dung" if ok else "sai")' "${WORK}/body.json" 2>/dev/null || echo sai)"
result T06 "Du 6 truong, 5 lop, xac suat trong [0,1]" dung "${SCHEMA}"
API_VER="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("model_version"))' \
  "${WORK}/body.json" 2>/dev/null || echo ?)"
result T07 "model_version khop alias ${ALIAS}" "${ALIAS_VER}" "${API_VER}"
cp "${WORK}/body.json" "${WORK}/first.json"
post "${REC_DIR}/${REC}.dat" "${REC_DIR}/${REC}.hea" >/dev/null
SAME="$(python3 -c 'import json,sys
a, b = (json.load(open(p))["probabilities"] for p in sys.argv[1:3])
print("giong" if a == b else "khac")' "${WORK}/first.json" "${WORK}/body.json" 2>/dev/null || echo khac)"
result T08 "Gui lai cung ban ghi -> ket qua giong het" giong "${SAME}"
echo "      ket qua: $(cat "${WORK}/first.json")"

echo
echo "-- 3. /predict ban ghi sai (phai bi tu choi)"
result T09 "Thieu file .hea" 400 "$(post "${REC_DIR}/${REC}.dat" "")"
result T10 "Thieu file .dat" 400 "$(post "" "${REC_DIR}/${REC}.hea")"
sed '1s/ 100 / 500 /' "${REC_DIR}/${REC}.hea" > "${WORK}/fs500.hea"
result T11 "Header ghi 500 Hz (khac du lieu train)" 422 "$(post "${REC_DIR}/${REC}.dat" "${WORK}/fs500.hea")"
head -c 1000 "${REC_DIR}/${REC}.dat" > "${WORK}/short.dat"
result T12 "File .dat bi cat ngan" 422 "$(post "${WORK}/short.dat" "${REC_DIR}/${REC}.hea")"
echo "khong phai header" > "${WORK}/junk.hea"
result T13 "File .hea rac" 422 "$(post "${REC_DIR}/${REC}.dat" "${WORK}/junk.hea")"
sed "2,\$s/^${REC}\.dat/..\/x.dat/" "${REC_DIR}/${REC}.hea" > "${WORK}/outside.hea"
result T14 ".hea tro ra ngoai thu muc (../)" 422 "$(post "${REC_DIR}/${REC}.dat" "${WORK}/outside.hea")"
result T15 "Hoan doi .dat va .hea" 422 "$(post "${REC_DIR}/${REC}.hea" "${REC_DIR}/${REC}.dat")"
result T16 "api van song sau cac request loi" 200 "$(http_code "${API}/readyz")"

echo
echo "-- 4. Giao dien"
UI_CODE="$(curl -s -L -o "${WORK}/ui.html" -w '%{http_code}' --max-time 10 "${API}/ui/" || true)"
result T17 "GET /ui/ tra trang HTML" 200 "${UI_CODE}"
result T18 "Trang co form tai file va goi /predict" co \
  "$(grep -q 'id="files"' "${WORK}/ui.html" && grep -q '"/predict"' "${WORK}/ui.html" && echo co || echo khong)"

echo
echo "-- 5. Thoi gian xu ly (${N_LATENCY} request)"
: > "${WORK}/lat.txt"
for ((i = 0; i < N_LATENCY; i++)); do
  curl -s -o "${WORK}/b.json" -w '%{time_total}' --max-time 30 \
    -F "dat=@${REC_DIR}/${REC}.dat" -F "hea=@${REC_DIR}/${REC}.hea" "${API}/predict" > "${WORK}/t.txt"
  python3 -c 'import json,sys
print(json.load(open(sys.argv[1]))["latency_ms"], float(open(sys.argv[2]).read())*1000)' \
    "${WORK}/b.json" "${WORK}/t.txt" >> "${WORK}/lat.txt" 2>/dev/null || echo "loi" >> "${WORK}/lat.txt"
done
python3 - "${WORK}/lat.txt" <<'PY'
import statistics, sys
rows = [l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith("loi")]
errors = sum(1 for l in open(sys.argv[1]) if l.startswith("loi"))
def summary(xs):
    xs = sorted(xs)
    p95 = xs[max(0, int(round(0.95 * len(xs))) - 1)]
    return f"tb={statistics.mean(xs):.1f} ms  trung vi={statistics.median(xs):.1f} ms  p95={p95:.1f} ms  max={xs[-1]:.1f} ms"
if rows:
    print("      trong service (latency_ms):", summary([float(r[0]) for r in rows]))
    print("      ca vong curl (time_total): ", summary([float(r[1]) for r in rows]))
print(f"      request loi: {errors}")
PY

echo
echo "== Tong: ${PASS} PASS, ${FAIL} FAIL. Bao cao: $(pwd)/${REPORT}"
[ "${FAIL}" -eq 0 ]
