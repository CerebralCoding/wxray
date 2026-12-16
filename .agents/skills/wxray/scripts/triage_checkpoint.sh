#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <checkpoint_path> [output_dir] [--full]" >&2
  exit 1
fi

CKPT_PATH="$1"
OUT_DIR="${2:-./wxray_triage_out}"
MODE_FLAG="${3:---sample}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

if [[ -z "${WXRAY_BIN:-}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/wxray" ]]; then
    WXRAY_BIN="${REPO_ROOT}/.venv/bin/wxray"
  else
    WXRAY_BIN="wxray"
  fi
fi

mkdir -p "${OUT_DIR}"

"${WXRAY_BIN}" scan "${CKPT_PATH}" "${MODE_FLAG}" -f xray -o "${OUT_DIR}/digest.xray.md" > /dev/null
"${WXRAY_BIN}" scan "${CKPT_PATH}" "${MODE_FLAG}" -f json -o "${OUT_DIR}/report.json" > /dev/null

echo "Wrote X-Ray digest to ${OUT_DIR}/digest.xray.md and JSON report to ${OUT_DIR}/report.json"
