#!/usr/bin/env bash
# Run this script on the compute machine. It never resets existing experiments.
set -euo pipefail
usv_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$usv_root"
usv_mode="${1:-smoke}"
usv_out="${2:-}"
case "$usv_mode" in
    smoke|research|long|evaluate|source-check|archive) ;;
    *) echo "Usage: bash reproduce.sh {smoke|research|long|evaluate|source-check|archive} [output-directory]" >&2; exit 2 ;;
esac
if [[ -n "${USV_PYTHON:-}" ]]; then
    usv_python="$USV_PYTHON"
else
    usv_python="$usv_root/.venv/bin/python"
    if [[ ! -x "$usv_python" ]]; then
        usv_bootstrap="${USV_BOOTSTRAP_PYTHON:-}"
        if [[ -z "$usv_bootstrap" ]]; then
            for usv_candidate in python3.12 python3.11 python3; do
                if command -v "$usv_candidate" >/dev/null 2>&1 &&
                   "$usv_candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))' 2>/dev/null; then
                    usv_bootstrap="$usv_candidate"
                    break
                fi
            done
        fi
        if [[ -z "$usv_bootstrap" ]]; then
            echo "Python 3.11+ is required; set USV_BOOTSTRAP_PYTHON to Python 3.12." >&2
            exit 2
        fi
        "$usv_bootstrap" -m venv "$usv_root/.venv"
    fi
fi
if ! "$usv_python" -X utf8 - "$usv_root/requirements.txt" <<'PY'
import importlib.metadata as m
from pathlib import Path
import sys
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line.strip() or line.lstrip().startswith('#'):
        continue
    name, expected = line.strip().split('==')
    try:
        actual = m.version(name).split('+', 1)[0]
    except m.PackageNotFoundError:
        raise SystemExit(1)
    if actual != expected:
        raise SystemExit(1)
PY
then
    "$usv_python" -X utf8 -m pip install -r "$usv_root/requirements.txt"
fi
if [[ "$usv_mode" == archive ]]; then
    exec "$usv_python" -B -X utf8 archive_refs.py
fi
if [[ "$usv_mode" == research || "$usv_mode" == long || "$usv_mode" == source-check ]]; then
    if [[ ! -f ../refs/HeteroMRTA/model/save/checkpoint.pth || ! -f ../refs/ARBoids/train/policy/networks.py ]]; then
        "$usv_python" -B -X utf8 archive_refs.py
    fi
fi
if [[ -z "$usv_out" ]]; then
    usv_out="runs/$usv_mode-$(date -u +%Y%m%dT%H%M%SZ)-$$"
fi
mkdir -p -- "$usv_out"
if [[ "$usv_mode" == source-check ]]; then
    "$usv_python" -B -X utf8 -u source_check.py --out "$usv_out/source_check.json" 2>&1 | tee -a "$usv_out/console.log"
    exit 0
fi
usv_stage=all
usv_config="configs/$usv_mode.json"
usv_weights=()
if [[ "$usv_mode" == evaluate ]]; then
    usv_stage=evaluate
    usv_config=configs/research.json
    usv_weights=(--lower-weights "${USV_LOWER_WEIGHTS:-results/research/lower.pt}" --upper-weights "${USV_UPPER_WEIGHTS:-results/research/upper.pt}")
fi
"$usv_python" -B -X utf8 -u run.py "$usv_stage" --config "$usv_config" --out "$usv_out" "${usv_weights[@]}" 2>&1 | tee -a "$usv_out/console.log"
printf 'Saved run: %s\n' "$usv_out"

