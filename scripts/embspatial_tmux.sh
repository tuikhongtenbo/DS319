#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python=/home/is/mh-lam/miniconda3/envs/spatial/bin/python
session=embspatial
if ! tmux has-session -t "$session" 2>/dev/null; then
    tmux new-session -d -s "$session" -n monitor -c "$repo" -x 200 -y 60 "$python -u -m src.embspatial.monitor overview"
    tmux split-window -h -t "$session:monitor" -c "$repo" "$python -u -m src.embspatial.monitor metrics"
    tmux split-window -v -t "$session:monitor.0" -c "$repo" "$python -u -m src.embspatial.monitor logs"
    tmux split-window -v -t "$session:monitor.1" -c "$repo" "$python -u -m src.embspatial.monitor gpu"
    tmux select-layout -t "$session:monitor" tiled >/dev/null
    tmux set-option -t "$session" mouse on
    tmux set-option -t "$session" remain-on-exit on
fi
echo 'Dashboard ready. Attach: tmux attach -t embspatial | detach: Ctrl-b d'
