#!/usr/bin/env bash
# Deploy image ecg-serve từ ECR lên máy triển khai (EC2), chạy bằng user ubuntu.
# Chép thành ~/mlflow/deploy.sh trên máy triển khai, cạnh compose.yaml và .env.
#
# Dùng: bash ~/mlflow/deploy.sh [TAG]
#   TAG: sha-<7 ký tự commit> hoặc main (mặc định). main được đổi thành tag sha-... của
#   cùng image, để .env luôn ghi một tag cố định.
#
# Các bước: đăng nhập ECR bằng IAM role của máy -> kéo image -> ghi ECG_SERVE_TAG vào .env
# -> docker compose up -d api -> chờ /readyz -> gửi /predict với bản ghi mẫu.
# Lỗi ở bước kiểm tra thì ghi lại tag cũ và chạy lại bản cũ (exit 1).
#
# .env cần có: ECG_SERVE_REPO=<account>.dkr.ecr.<region>.amazonaws.com/ecg-serve
# Bản ghi mẫu: smoke/00001_lr.dat và smoke/00001_lr.hea cạnh file này.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${DIR}/.env"
SMOKE_DIR="${DIR}/smoke"
SMOKE_RECORD="00001_lr"
READY_TIMEOUT=180
API_URL="http://127.0.0.1:8000"

log() { echo "[deploy $(date -u +%H:%M:%S)] $*"; }
die() { log "LOI: $*"; exit 1; }

env_get() {
  grep -E "^$1=" "${ENV_FILE}" 2>/dev/null | tail -n 1 | cut -d= -f2- || true
}

env_set() {
  if grep -qE "^$1=" "${ENV_FILE}" 2>/dev/null; then
    sed -i "s|^$1=.*|$1=$2|" "${ENV_FILE}"
  else
    echo "$1=$2" >> "${ENV_FILE}"
  fi
}

compose() { docker compose -f "${DIR}/compose.yaml" --env-file "${ENV_FILE}" "$@"; }

wait_ready() {
  local i code
  for ((i = 0; i < READY_TIMEOUT; i += 5)); do
    code="$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' "${API_URL}/readyz" || true)"
    [ "${code}" = 200 ] && return 0
    sleep 5
  done
  return 1
}

smoke_predict() {
  local out
  out="$(curl -s --max-time 30 \
    -F "dat=@${SMOKE_DIR}/${SMOKE_RECORD}.dat" \
    -F "hea=@${SMOKE_DIR}/${SMOKE_RECORD}.hea" \
    "${API_URL}/predict")" || return 1
  python3 -c '
import json, sys
data = json.loads(sys.argv[1])
keys = ["probabilities", "predictions", "thresholds", "model_version", "latency_ms", "disclaimer"]
missing = [k for k in keys if k not in data]
if missing or len(data["probabilities"]) != 5:
    sys.exit(f"thieu truong {missing} hoac khong du 5 lop: {data}")
print("predict ok, model_version", data["model_version"], "NORM", round(data["probabilities"]["NORM"], 4))
' "${out}"
}

REPO="$(env_get ECG_SERVE_REPO)"
[ -n "${REPO}" ] || die "thieu ECG_SERVE_REPO trong ${ENV_FILE}"
REGISTRY="${REPO%%/*}"
REPO_NAME="${REPO#*/}"
REGION="$(echo "${REGISTRY}" | cut -d. -f4)"
[ -f "${SMOKE_DIR}/${SMOKE_RECORD}.dat" ] && [ -f "${SMOKE_DIR}/${SMOKE_RECORD}.hea" ] \
  || die "thieu ban ghi mau ${SMOKE_DIR}/${SMOKE_RECORD}.dat/.hea"

TAG="${1:-main}"
if [ "${TAG}" = main ]; then
  TAG="$(aws ecr describe-images --region "${REGION}" --repository-name "${REPO_NAME}" \
    --image-ids imageTag=main --query 'imageDetails[0].imageTags' --output text \
    | tr '\t' '\n' | grep -E '^sha-' | head -n 1 || true)"
  [ -n "${TAG}" ] || die "khong tim thay tag sha-... cua image main trong ECR"
  log "main = ${TAG}"
fi
[[ "${TAG}" =~ ^sha-[0-9a-f]{7}$ ]] || die "tag khong hop le: ${TAG}"

OLD_TAG="$(env_get ECG_SERVE_TAG)"
if [ "${TAG}" = "${OLD_TAG}" ] && wait_ready && smoke_predict; then
  log "dang chay dung ${TAG}, khong can deploy"
  exit 0
fi

log "dang nhap ECR ${REGISTRY}"
aws ecr get-login-password --region "${REGION}" \
  | docker login --username AWS --password-stdin "${REGISTRY}" >/dev/null
log "keo ${REPO}:${TAG}"
docker pull --quiet "${REPO}:${TAG}"

log "chuyen api: ${OLD_TAG:-<chua co>} -> ${TAG}"
env_set ECG_SERVE_TAG "${TAG}"
compose up -d api

if wait_ready && smoke_predict; then
  log "DEPLOY OK ${TAG}"
else
  log "kiem tra loi, log api:"
  compose logs --tail 40 api || true
  if [ -n "${OLD_TAG}" ] && [ "${OLD_TAG}" != "${TAG}" ]; then
    log "quay ve ${OLD_TAG}"
    env_set ECG_SERVE_TAG "${OLD_TAG}"
    compose up -d api
    if wait_ready; then
      log "da quay ve ${OLD_TAG}"
    else
      log "ban cu ${OLD_TAG} cung chua san sang, kiem tra tay"
    fi
  fi
  die "deploy ${TAG} that bai"
fi

# Giữ 2 image gần nhất của repo trên đĩa: bản đang chạy và bản trước đó.
KEEP="${TAG} ${OLD_TAG}"
docker image ls "${REPO}" --format '{{.Tag}}' | sort -u | while read -r old; do
  case " ${KEEP} " in
    *" ${old} "*) ;;
    *) docker image rm "${REPO}:${old}" >/dev/null && log "da xoa image ${old}" || true ;;
  esac
done
docker image prune -f >/dev/null
