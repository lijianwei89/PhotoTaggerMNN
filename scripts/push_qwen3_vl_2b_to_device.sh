#!/usr/bin/env bash
set -euo pipefail

PACKAGE_NAME="com.local.phototaggermnn"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_SRC="${PROJECT_ROOT}/models/MNN/Qwen3-VL-2B-Instruct-MNN"
TMP_DEST="/data/local/tmp/qwen3-vl-2b"
APP_DEST="files/mnn_models/qwen3-vl-2b"
ADB="${ADB:-$(command -v adb || true)}"

if [[ -z "${ADB}" && -x "${HOME}/Library/Android/sdk/platform-tools/adb" ]]; then
  ADB="${HOME}/Library/Android/sdk/platform-tools/adb"
fi

if [[ -z "${ADB}" ]]; then
  echo "adb not found. Set ADB=/path/to/adb or add Android platform-tools to PATH." >&2
  exit 1
fi

if [[ ! -d "${MODEL_SRC}" ]]; then
  echo "Model directory not found: ${MODEL_SRC}" >&2
  exit 1
fi

"${ADB}" shell rm -rf "${TMP_DEST}"
"${ADB}" push "${MODEL_SRC}" "${TMP_DEST}"
"${ADB}" shell chmod -R 755 "${TMP_DEST}"
"${ADB}" shell run-as "${PACKAGE_NAME}" mkdir -p "${APP_DEST}"
"${ADB}" shell run-as "${PACKAGE_NAME}" cp -r "${TMP_DEST}/." "${APP_DEST}/"
"${ADB}" shell rm -rf "${TMP_DEST}"

echo "Model copied to ${PACKAGE_NAME}:${APP_DEST}"
