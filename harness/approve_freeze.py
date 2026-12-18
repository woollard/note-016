"""Record the owner's approval in the manifest (status FROZEN) and write freeze/AUTHORIZATION.json.
Refuses unless the full verification passes first and no confirmatory outputs exist."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402
from verify_freeze import verify  # noqa: E402

APPROVAL = {
    'by': 'owner', 'date': '2026-11-26', 'channel': 'chat instruction to the agent',
    'scope': 'freeze and execute the Note 16 confirmatory experiment and its frozen analysis once',
    'conditions': ['Amendment 1: C1 excluded from the primary; all-8 and no-C1/C8 secondaries; C1 positive control',
                   'agent-weight sweep and expert exclusions labelled calibration-informed, pre-confirmatory',
                   'local CPU only; no cloud resources; note cap $10'],
}

if __name__ == '__main__':
    if (H.ROOT / 'results').exists() and any((H.ROOT / 'results').iterdir()):
        sys.exit('confirmatory outputs already exist; refusing')
    r = verify()
    if not r['all_pass']:
        sys.exit(f'verification failed: {r}')
    p = H.ROOT / 'freeze/MANIFEST-n16-v1.json'
    m = json.loads(p.read_text())
    m['status'] = 'FROZEN - confirmatory run authorised by owner 2026-11-26'
    m['owner_approval'] = APPROVAL
    p.write_text(json.dumps(m, indent=1))
    (H.ROOT / 'freeze/AUTHORIZATION.json').write_text(json.dumps(
        {'confirmatory_authorized': True, 'manifest': 'freeze/MANIFEST-n16-v1.json', 'single_run': True, **APPROVAL}, indent=1))
    print('FROZEN; authorization written')
