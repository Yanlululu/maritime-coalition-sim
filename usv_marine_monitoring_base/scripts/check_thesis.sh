#!/usr/bin/env bash
# Local protocol checks only. Does not launch training, acceptance or formal evaluation.
set -euo pipefail
: "${1:?supply a fresh output directory}"
out=$(realpath -m "$1")
mkdir "$out"
cd "$(dirname "$0")/.."
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_batch_contract.py tests/test_thesis_*.py \
  tests/test_execution_diagnostics.py tests/test_feedback.py tests/test_relay_events.py \
  tests/test_audit_calibration_cohort.py tests/test_calibration_cohort.py tests/test_dispatch_alns.py tests/test_trained_course.py \
  tests/test_course_*.py tests/test_tracking_feedback.py tests/test_dispatch_baseline.py tests/test_midpoint.py \
  tests/test_rolling_config.py tests/test_dispatch_portfolio.py tests/test_encounter_guard.py tests/test_crew_regret.py \
  ../evidence/test_diagnose_development.py --junitxml="$out/checks.xml"
python - "$out" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree
out = Path(sys.argv[1])
cases = list(ElementTree.parse(out/"checks.xml").iter('testcase'))
if not cases or any(c.find(k) is not None for c in cases for k in ['skipped','error','failure']):
    raise SystemExit('Missing, skipped or failed thesis checks')
sources = sorted(p for base in ['env','control','scheduling','data','scripts','tests','../evidence','baselines']
                 for p in Path(base).glob('*.py'))
digest = sha256()
for p in sources:
    digest.update(p.as_posix().encode() + b'\0' + sha256(p.read_bytes()).digest())
result = dict(suite="thesis-development", passed=len(cases), skipped=0, failed=0,
              core_and_checks_sha256=digest.hexdigest(),
              tests=[c.attrib["classname"]+"."+c.attrib["name"] for c in cases])
(out/"checked.json").write_text(json.dumps(result, indent=2)+"\n")
PY
