"""Pre-execution checks (owner requirement, 2026-11-26). Writes freeze/PREFLIGHT.json; exit 0 only if all pass."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402
from verify_freeze import verify  # noqa: E402

R = H.ROOT
py = str(R / '.venv/bin/python')
res = {'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'checks': {}}
c = res['checks']
t = subprocess.run([py, '-W', 'ignore', '-m', 'unittest', 'discover', '-s', 'tests'], cwd=R, capture_output=True, text=True)
c['test_suite_rc0'] = t.returncode == 0
res['test_suite_tail'] = (t.stderr or t.stdout).strip().splitlines()[-3:]
# pipelines propagate failures: a failing command inside `set -o pipefail; false | cat` must return nonzero,
# and our gate pattern (`cmd > f; rc=$?`) must see the failure
p1 = subprocess.run(['bash', '-c', 'set -o pipefail; false | cat'], capture_output=True)
p2 = subprocess.run(['bash', '-c', f'{py} -c "import sys; sys.exit(3)" > /dev/null 2>&1; rc=$?; [ $rc -eq 3 ]'])
c['pipefail_propagates'] = p1.returncode != 0
c['gate_pattern_sees_failure'] = p2.returncode == 0
v = verify(replay_all=True)
c['verify_freeze_all_pass'] = bool(v['all_pass'])
res['verify_checks'] = v['checks']
sets = json.loads((R / 'freeze/families.json').read_text())
conf = {f['episode'] for f in json.loads((R / 'freeze/confirmatory_final.json').read_text())['families']}
other = set()
for k, fs in sets.items():
    if k not in ('confirmatory', 'meta'):
        other |= {f['episode'] for f in fs}
c['confirmatory_disjoint_from_calibration_dev_r2_reserve'] = not (conf & other)
res['population_sizes'] = {k: len(v) for k, v in sets.items() if k != 'meta'} | {'confirmatory_final': len(conf)}
outs = [p for p in (R / 'results', R / 'runs') if p.exists() and any(p.iterdir())]
c['no_confirmatory_outputs_exist'] = not outs
res['all_pass'] = all(c.values())
(R / 'freeze/PREFLIGHT.json').write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(c, indent=1), 'ALL_PASS' if res['all_pass'] else 'FAIL')
sys.exit(0 if res['all_pass'] else 1)
