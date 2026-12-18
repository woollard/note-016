"""Workflow B: run the original independent verifier (verification/verify.py, unchanged) on this repository (NEW wrapper).

  python verification/run_independent.py

verification/verify.py is the numpy-only verifier written for the Note 16 handoff package (handoff/verify.py at tag
handoff-final-r2). It imports no project code and recomputes d_native, native success, per-family agreement for all
three candidate sets, S1, S2, reversals, inclusion, the bootstrap intervals and the C1 rank counts from the raw
terminal states and raw latent costs, then checks them against the frozen analysis and summary.
It expects the package layout, so this wrapper copies the files it reads into runs/independent/ under the names it
expects (nothing is renamed in the repository) and runs it there.
"""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import common as Cm  # noqa: E402

LAYOUT = {"scripts/verify.py": "verification/verify.py",
          "data/frozen/confirmatory_final.json": "freeze/confirmatory_final.json",
          "data/raw/families.json": "results/n16-v1/families.json",
          "results/analysis.json": "results/n16-v1-analysis/analysis.json",
          "results/summary_stats.json": "results/summary_stats.json"}


def main():
    pkg = Cm.output_dir("independent", fresh=True)
    for dst, src in LAYOUT.items():
        (pkg / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Cm.ROOT / src, pkg / dst)
    for f in sorted(Cm.FROZEN_RECORDS.glob("ep*.npz")):
        shutil.copyfile(f, pkg / "data/raw" / f.name)
    r = subprocess.run([sys.executable, "-I", str(pkg / "scripts/verify.py")], cwd=pkg, capture_output=True, text=True)
    (pkg / "verify.log").write_text(r.stdout + r.stderr)
    lines = r.stdout.splitlines()
    n_pass = sum(l.startswith("PASS ") for l in lines)
    n_fail = sum(l.startswith("FAIL ") for l in lines)
    print("\n".join(l for l in lines if not l.startswith("PASS ")))
    print(f"{n_pass} checks passed, {n_fail} failed (full log: {(pkg / 'verify.log').relative_to(Cm.ROOT)})")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
