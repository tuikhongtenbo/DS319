#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
exec "${PYTHON_BIN:-python3}" -m src.inference.inference_api_benchmarks \
  --datasets embspatial --models gemini --workers 32 --delay 0 \
  --env-file "${ROOT_DIR}/../ASTRA/.env" "$@"
