"""Write SHA256SUMS for every repository file (new code; run before committing a change).

  python3 publication/build_sha256sums.py           # write
  python3 publication/build_sha256sums.py --check   # verify; exit 1 on any difference

Covered: every file in the working tree except .git/, runs/, checkpoints/, data/, .venv/, venv/, __pycache__/, *.egg-info/ and
.DS_Store (the git-ignored, fetched or generated locations), and SHA256SUMS itself.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = (".git/", "runs/", "checkpoints/", "data/", ".venv/", "venv/")


def files():
    out = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_dir() or rel.startswith(SKIP) or "__pycache__/" in rel or ".egg-info/" in rel or p.name == ".DS_Store" \
                or rel == "SHA256SUMS":
            continue
        out.append(rel)
    return out


def main():
    lines = [f"{hashlib.sha256((ROOT / f).read_bytes()).hexdigest()}  {f}" for f in files()]
    text = "\n".join(lines) + "\n"
    if "--check" in sys.argv:
        ok = (ROOT / "SHA256SUMS").read_text() == text
        print("SHA256SUMS OK" if ok else "SHA256SUMS differs from the working tree")
        sys.exit(0 if ok else 1)
    (ROOT / "SHA256SUMS").write_text(text)
    print(f"{len(lines)} files")


if __name__ == "__main__":
    main()
