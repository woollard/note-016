"""Obtain and verify the upstream resources the original harness expects (NEW; workflows C, D, E, K).

  python experiment/setup_upstream.py --check                 # report what is present and whether it verifies
  python experiment/setup_upstream.py --dataset               # low-dim Push-T columns -> data/ (about 98 MB file)
  python experiment/setup_upstream.py --model                 # LeWM Push-T checkpoint -> checkpoints/ (72 MB)
  python experiment/setup_upstream.py --model-from DIR        # use a checkpoint you already have (verified, copied)
  python experiment/setup_upstream.py --dataset-from FILE     # use a low-dim file you already have (verified, copied)

Paths are the ones the original harness reads (harness/lewm_harness.py):
  checkpoints/lewm-pusht/{weights.pt,config.json}   data/pusht_expert_train_lowdim.npz
Both are git-ignored and never redistributed here.

Model   Hugging Face quentinll/lewm-pusht @ 22b330c28c27ead4bfd1888615af1340e3fe9052 (MIT).
Dataset Hugging Face galilai-group/lewm-pusht @ ea321e392348e3c65a18ab0d685f00e57be2c3e0, pusht_expert_train.lance
        (lance version 1; MIT). Only the low-dimensional columns (episode_idx, step_idx, action, proprio, state)
        are read; the pixels column is not downloaded. The lance reader cannot open a pinned revision, so this
        script reads the repository's current files only if the repository HEAD is still the pinned revision and
        the lance version is 1, and refuses otherwise; the written file must equal the original byte for byte
        (sha256 below), or it is deleted.
The simulator and model library (stable-worldmodel @ 21446f1) is installed by pip; see README.md.
Nothing is downloaded without one of the flags above.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "quentinll/lewm-pusht"
MODEL_REV = "22b330c28c27ead4bfd1888615af1340e3fe9052"
MODEL_FILES = {"weights.pt": ("48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607", 72290721),
               "config.json": ("2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09", 1313)}
CKPT_DIR = ROOT / "checkpoints/lewm-pusht"
DATA_REPO = "galilai-group/lewm-pusht"
DATA_REV = "ea321e392348e3c65a18ab0d685f00e57be2c3e0"
LANCE_URI = f"hf://datasets/{DATA_REPO}/pusht_expert_train.lance"
LOWDIM = ROOT / "data/pusht_expert_train_lowdim.npz"
LOWDIM_SHA = "96d0ac1509a59634ce6dc56ded3646a83e1ae538857cf21a4aabac6008c009aa"
LOWDIM_COLS = ("episode_idx", "step_idx", "action", "proprio", "state")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check() -> dict:
    out = {}
    for name, (h, n) in MODEL_FILES.items():
        p = CKPT_DIR / name
        out[f"checkpoints/lewm-pusht/{name}"] = "missing" if not p.exists() else ("ok" if sha256(p) == h else "DIFFERS")
    out["data/pusht_expert_train_lowdim.npz"] = "missing" if not LOWDIM.exists() else (
        "ok" if sha256(LOWDIM) == LOWDIM_SHA else "DIFFERS")
    try:
        import importlib.metadata as md
        d = md.distribution("stable-worldmodel")
        url = json.loads(d.read_text("direct_url.json") or "{}")
        commit = url.get("vcs_info", {}).get("commit_id")
        out["stable-worldmodel"] = f"installed {d.version}" + (f" @ {commit}" + (" (pinned)" if commit == "21446f1ede6d5284e981bd7b47f432b994e6d812" else " (NOT the pinned commit)") if commit else "")
    except Exception:
        out["stable-worldmodel"] = "not installed"
    return out


def _download(url: str, dest: Path, expect_sha: str, expect_size: int):
    tmp = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if tmp.stat().st_size != expect_size or sha256(tmp) != expect_sha:
        tmp.unlink()
        sys.exit(f"{dest.name}: size or sha256 differs from the pinned file; nothing written")
    tmp.replace(dest)


def get_model(yes: bool):
    total = sum(n for _, n in MODEL_FILES.values())
    print(f"model: {MODEL_REPO} @ {MODEL_REV[:12]} -> {CKPT_DIR.relative_to(ROOT)} ({total / 1e6:.1f} MB)")
    if not yes and input("download? [y/N] ").strip().lower() != "y":
        sys.exit("not downloaded")
    for name, (h, n) in MODEL_FILES.items():
        p = CKPT_DIR / name
        if p.exists() and sha256(p) == h:
            print(f"  {name}: present and verified")
            continue
        _download(f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{name}", p, h, n)
        print(f"  {name}: downloaded and verified")


def model_from(src: Path):
    for name, (h, n) in MODEL_FILES.items():
        s = Path(src) / name
        if not s.exists() or sha256(s) != h:
            sys.exit(f"{s}: missing or sha256 differs from the pinned file")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        shutil.copyfile(Path(src) / name, CKPT_DIR / name)
    print("checkpoint copied and verified")


def get_dataset(yes: bool):
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATA_REPO}") as r:
        head = json.load(r).get("sha")
    if head != DATA_REV:
        sys.exit(f"{DATA_REPO} HEAD is {head}, not the pinned {DATA_REV}: the original columns cannot be read "
                 "reproducibly with the lance reader; see README.md (Dataset).")
    print(f"dataset: {DATA_REPO} @ {DATA_REV[:12]} (HEAD), low-dim columns of 2,336,736 rows -> "
          f"{LOWDIM.relative_to(ROOT)} (about 98 MB; the pixels column is not read)")
    if not yes and input("read? [y/N] ").strip().lower() != "y":
        sys.exit("not downloaded")
    import numpy as np
    try:
        import lance
    except ImportError:
        sys.exit("pylance is needed: pip install -e '.[dataset]'")
    ds = lance.dataset(LANCE_URI)
    if ds.version != 1:
        sys.exit(f"lance version {ds.version}, expected 1")
    tb = ds.to_table(columns=list(LOWDIM_COLS))
    arr = {}
    for k in LOWDIM_COLS:
        col = tb.column(k)
        arr[k] = col.to_numpy() if k in ("episode_idx", "step_idx") else np.stack(col.to_numpy(zero_copy_only=False))
    LOWDIM.parent.mkdir(parents=True, exist_ok=True)
    tmp = LOWDIM.with_name(LOWDIM.stem + ".part.npz")
    np.savez_compressed(tmp, **arr)
    if sha256(tmp) != LOWDIM_SHA:
        got = sha256(tmp)
        tmp.unlink()
        sys.exit(f"extracted file sha256 {got} differs from the original {LOWDIM_SHA}; nothing written")
    tmp.replace(LOWDIM)
    print("low-dim file written and verified byte-identical to the original")


def dataset_from(src: Path):
    if sha256(Path(src)) != LOWDIM_SHA:
        sys.exit(f"{src}: sha256 differs from the original low-dim file")
    LOWDIM.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, LOWDIM)
    print("low-dim file copied and verified")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--dataset", action="store_true")
    ap.add_argument("--model-from", type=Path)
    ap.add_argument("--dataset-from", type=Path)
    ap.add_argument("--yes", action="store_true", help="do not ask before downloading")
    a = ap.parse_args()
    if a.model_from:
        model_from(a.model_from)
    if a.dataset_from:
        dataset_from(a.dataset_from)
    if a.model:
        get_model(a.yes)
    if a.dataset:
        get_dataset(a.yes)
    st = check()
    for k, v in st.items():
        print(f"{k:42s} {v}")
    if a.check:
        sys.exit(0 if all(v == "ok" or v.startswith("installed") for v in st.values()) else 1)


if __name__ == "__main__":
    main()
