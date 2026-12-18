"""Shared helpers for the public Note 16 workflows (NEW; not part of the original experiment).

The original harness (harness/) is used unchanged. harness/lewm_harness.py imports torch, torchvision,
transformers and the stable-worldmodel simulator at module level, although the analysis (harness/analyze.py)
and the physical/ranking mathematics (harness/n16/metrics.py) use none of them: analyze.py imports
lewm_harness only for its ROOT path. `import_offline()` therefore imports the original modules with
inert placeholders for those packages, registered only while importing and removed afterwards. Placeholders
compute nothing: attribute access and calls return further placeholders, and subclassing one raises, so any code
path that needs the model, the simulator or the image transform cannot produce numbers offline. If the real
packages are installed they are imported instead.
"""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "harness"
RUNS = ROOT / "runs"
FROZEN_RECORDS = ROOT / "results/n16-v1"
FROZEN_ANALYSIS = ROOT / "results/n16-v1-analysis/analysis.json"
MANIFEST = ROOT / "freeze/MANIFEST-n16-v1.json"
HEAVY = ("torch", "torchvision", "transformers", "stable_worldmodel")
NAMES = ("C1_expert", "C2_zero", "C3_agent_goal", "C4_agent_decoy",
         "C5_push_toward", "C6_push_away", "C7_push_offset", "C8_expert_rev")
SHORT = {n: n[:2] for n in NAMES}

if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))


class _Placeholder(types.ModuleType):
    """Inert stand-in for a heavy package during offline import."""

    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []  # behaves as a package so that submodule imports resolve

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _Placeholder(f"{self.__name__}.{item}")

    def __call__(self, *args, **kwargs):
        # decorator use (@torch.no_grad()) returns the wrapped function; anything else is inert
        if len(args) == 1 and callable(args[0]) and not kwargs and not isinstance(args[0], _Placeholder):
            return args[0]
        return _Placeholder(f"{self.__name__}()")

    def __mro_entries__(self, bases):
        raise RuntimeError(f"{self.__name__} is an offline placeholder")


class _Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.split(".")[0] in HEAVY:
            import importlib.machinery
            return importlib.machinery.ModuleSpec(name, _Loader())
        return None


class _Loader:
    def create_module(self, spec):
        return _Placeholder(spec.name)

    def exec_module(self, module):
        pass


def heavy_available() -> bool:
    import importlib.util
    try:
        return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "stable_worldmodel"))
    except (ImportError, ValueError):
        return False


def import_offline(*names):
    """Import original harness modules with placeholders for the model/simulator stack (see module docstring)."""
    import importlib
    if heavy_available():
        return [importlib.import_module(n) for n in names]
    before = set(sys.modules)
    finder = _Finder()
    sys.meta_path.insert(0, finder)
    try:
        mods = [importlib.import_module(n) for n in names]
    finally:
        sys.meta_path.remove(finder)
        for m in set(sys.modules) - before:
            if m.split(".")[0] in HEAVY:
                del sys.modules[m]
    return mods


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(p: Path):
    return json.loads(Path(p).read_text())


def output_dir(name: str, fresh: bool = False) -> Path:
    """A directory under runs/ (git-ignored). Refuses anything that would resolve outside runs/."""
    d = (RUNS / name).resolve()
    if RUNS.resolve() not in d.parents:
        raise ValueError(f"outputs must be written under {RUNS}")
    if fresh and d.exists():
        import shutil
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def manifest() -> dict:
    return load_json(MANIFEST)


def confirmatory_families() -> list[dict]:
    return load_json(ROOT / "freeze/confirmatory_final.json")["families"]
