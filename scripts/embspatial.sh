#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec /home/is/mh-lam/miniconda3/envs/spatial/bin/python -u -m src.embspatial.run "$@"
