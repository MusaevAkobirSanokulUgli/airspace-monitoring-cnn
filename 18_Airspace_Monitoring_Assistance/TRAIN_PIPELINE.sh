#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
P2="$(dirname "$ROOT")"
mkdir -p "$ROOT/results" "$ROOT/videos" "$ROOT/documentation/images" "$ROOT/isaac_sim/scenes" "$ROOT/.work"
exec bash "$P2/shared/run_lab.sh" "$ROOT/code/src/airspace.py" --mode train --seed 1815 "$@"
