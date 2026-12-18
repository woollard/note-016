"""Offline tests for the public repository (NEW). numpy only; no model, simulator, dataset or network.

  python -m unittest discover -s tests/offline -v

The original tests (tests/test_n16.py) need the simulator and model environment; see README.md.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import common as Cm  # noqa: E402

M, = Cm.import_offline("n16.metrics")


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


class TestOfflineImport(unittest.TestCase):
    def test_no_heavy_modules_left(self):
        if Cm.heavy_available():
            self.skipTest("model stack installed; real packages are used")
        Cm.import_offline("analyze")
        self.assertEqual([m for m in sys.modules if m.split(".")[0] in Cm.HEAVY], [])

    def test_outputs_confined_to_runs(self):
        with self.assertRaises(ValueError):
            Cm.output_dir("../results")


class TestMetricsSynthetic(unittest.TestCase):
    """Synthetic fixtures for the original metric definitions."""

    def test_physical_ties_dropped_not_scored(self):
        a = M.agreement([0.0, 0.05, 1.0], [1.0, 2.0, 3.0])
        self.assertEqual((a["ref_ties"], a["retained"], a["concordant"]), (1, 2, 2))
        self.assertEqual(a["A"], 1.0)

    def test_reversal_equals_one_minus_A_only_without_latent_ties(self):
        a = M.agreement([0.0, 1.0, 2.0], [3.0, 2.0, 1.0])
        self.assertEqual((a["A"], a["reversal_rate"]), (0.0, 1.0))
        t = M.agreement([0.0, 1.0, 2.0], [1.0, 1.0, 0.5])  # one latent tie scores 0.5
        self.assertEqual(t["latent_ties"], 1)
        self.assertNotAlmostEqual(t["reversal_rate"], 1 - t["A"])

    def test_attribution_cells(self):
        phys, enc, pred = [0.0, 1.0, 2.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]
        c = M.attribution(phys, enc, pred)
        self.assertEqual((c["both_ok"], c["enc_wrong_pred_ok"], c["enc_ok_pred_wrong"], c["both_wrong"]), (2, 1, 0, 0))

    def test_block_only_ignores_agent(self):
        g = np.array([100.0, 100.0, 250.0, 250.0, 1.0, 0, 0])
        c = g.copy()
        c[:2] += 300.0
        self.assertEqual(M.physical(g, c)["d_block"], 0.0)
        self.assertGreater(M.physical(g, c)["d_native"], 1.0)
        self.assertEqual(M.d_weighted(g, c, 0.0), 0.0)

    def test_dnative_success_threshold(self):
        g = np.array([100.0, 100.0, 250.0, 250.0, 0.0, 0, 0])
        for dx, ok in ((19.9, True), (20.0, False)):
            c = g.copy()
            c[2] += dx
            p = M.physical(g, c)
            self.assertEqual(p["success_native"], ok)
            self.assertEqual(p["d_native"] < 1, ok)


class TestReproduction(unittest.TestCase):
    def test_reproduce_note(self):
        r = run("analysis/reproduce_note.py", "--out", "test-reproduce")
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
        rep = json.loads((ROOT / "runs/test-reproduce/report.json").read_text())
        self.assertTrue(all(rep["byte_identical_to_frozen"].values()))

    def test_independent_verifier(self):
        r = run("verification/run_independent.py")
        self.assertEqual(r.returncode, 0, r.stdout[-3000:])

    def test_freeze_offline(self):
        r = run("verification/verify_freeze_offline.py")
        self.assertEqual(r.returncode, 0, r.stdout[-3000:])

    def test_costs_from_latents(self):
        r = run("verification/verify_costs.py")
        self.assertEqual(r.returncode, 0, r.stdout[-3000:])

    def test_examples_run(self):
        for s in ("examples/inspect_family.py", "examples/inspect_disagreement.py"):
            r = run(s)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])


class TestCandidateIndependence(unittest.TestCase):
    def test_generator_imports_no_model_code(self):
        import ast
        src = (ROOT / "harness/n16/candidates.py").read_text()
        mods = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                mods |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mods.add(node.module or "")
        banned = {"torch", "transformers", "n16.scoring", "scoring"}
        self.assertFalse({m for m in mods if m.split(".")[0] in banned or m in banned}, mods)
        import re
        # lewm_harness holds both simulator and model helpers; the generator may use only simulator ones
        self.assertEqual(set(re.findall(r"\bH\.(\w+)", src)), {"reset_to", "block_polygons"})


class TestRecordsAndPins(unittest.TestCase):
    def test_sha256sums(self):
        lines = (ROOT / "SHA256SUMS").read_text().splitlines()
        self.assertGreater(len(lines), 250)
        for line in lines:
            h, p = line.split("  ", 1)
            self.assertEqual(Cm.sha256(ROOT / p), h, p)

    def test_pins_match_manifest(self):
        sys.path.insert(0, str(ROOT / "experiment"))
        import setup_upstream as U
        m = Cm.manifest()
        self.assertEqual(U.MODEL_REV, m["model"]["revision"])
        self.assertEqual(U.MODEL_FILES["weights.pt"][0], m["model"]["weights_sha256"])
        self.assertEqual(U.MODEL_FILES["config.json"][0], m["model"]["config_sha256"])
        self.assertEqual(U.DATA_REV, m["data"]["lance_revision"])
        self.assertEqual(U.LOWDIM_SHA, m["data"]["lowdim_npz_sha256"])

    def test_invalid_candidates_not_physical_ties(self):
        rec = Cm.load_json(Cm.FROZEN_RECORDS / "families.json")
        fin = {f["episode"]: f for f in Cm.confirmatory_families()}
        n_invalid = 0
        for r in rec:
            self.assertEqual(set(r["valid"]) | set(r["invalid"]), set(Cm.NAMES))
            for c in r["invalid"]:
                self.assertNotIn(c, r["C_pred"])  # invalid candidates are never scored
            n_invalid += len(r["invalid"])
            self.assertIn("C1_expert", r["valid"])
            self.assertEqual(set(r["invalid"]), set(fin[r["episode"]]["invalid"]))  # reasons are in freeze/confirmatory_final.json
        self.assertEqual(n_invalid, 17)


if __name__ == "__main__":
    unittest.main()
