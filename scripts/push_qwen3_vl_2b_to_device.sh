#!/usr/bin/env bash
set -euo pipefail

PACKAGE_NAME="com.local.phototaggermnn"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_SRC="${PROJECT_ROOT}/models/MNN/Qwen3-VL-2B-Instruct-MNN"
TMP_DEST="/data/local/tmp/qwen3-vl-2b"
APP_DEST="files/mnn_models/qwen3-vl-2b"
ADB="${ADB:-$(command -v adb || true)}"
ADB_TARGET=()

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

if [[ -n "${ANDROID_SERIAL:-}" ]]; then
  ADB_TARGET=(-s "${ANDROID_SERIAL}")
else
  ONLINE_DEVICES="$("${ADB}" devices | awk 'NR > 1 && $2 == "device" { print $1 }')"
  ONLINE_DEVICE_COUNT="$(printf '%s\n' "${ONLINE_DEVICES}" | sed '/^$/d' | wc -l | tr -d ' ')"
  if [[ "${ONLINE_DEVICE_COUNT}" -eq 1 ]]; then
    ADB_TARGET=(-s "$(printf '%s\n' "${ONLINE_DEVICES}" | sed '/^$/d')")
  else
    echo "Expected exactly one online adb device, found ${ONLINE_DEVICE_COUNT}." >&2
    echo "Set ANDROID_SERIAL=<device-serial> and rerun this script." >&2
    "${ADB}" devices -l >&2
    exit 1
  fi
fi

"${ADB}" "${ADB_TARGET[@]}" shell rm -rf "${TMP_DEST}"
"${ADB}" "${ADB_TARGET[@]}" push "${MODEL_SRC}" "${TMP_DEST}"
"${ADB}" "${ADB_TARGET[@]}" shell chmod -R 755 "${TMP_DEST}"
"${ADB}" "${ADB_TARGET[@]}" shell run-as "${PACKAGE_NAME}" mkdir -p "${APP_DEST}"
"${ADB}" "${ADB_TARGET[@]}" shell run-as "${PACKAGE_NAME}" cp -r "${TMP_DEST}/." "${APP_DEST}/"
"${ADB}" "${ADB_TARGET[@]}" shell rm -rf "${TMP_DEST}"

echo "Model copied to ${PACKAGE_NAME}:${APP_DEST}"
