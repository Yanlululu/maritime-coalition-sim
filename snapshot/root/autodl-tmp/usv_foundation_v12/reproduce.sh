#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode="${1:-smoke}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$mode" == smoke && $# -eq 0 ]]; then
  python -X utf8 foundation.py smoke --out results/smoke-foundation
else
  python -X utf8 foundation.py "$mode" "$@"
fi
