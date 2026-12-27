#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
P2="$(dirname "$ROOT")"
# Separate, cooperative low-speed physics demonstration. Never a high-speed-aircraft pursuit.
exec bash "$P2/shared/run_lab.sh" "$P2/shared/aerial_mission.py" --root "$ROOT" --episodes 1 --seconds 18 --seed 1820 --record "$@"
