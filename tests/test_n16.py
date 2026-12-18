"""Note 16 verification tests. Run: .venv/bin/python -W ignore -m unittest discover -s tests -v

None of these score a confirmatory family with the model.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'harness'))
import lewm_harness as H  # noqa: E402
from n16 import candidates as C  # noqa: E402
from n16 import metrics as M  # noqa: E402
from n16 import scoring  # noqa: E402

SETS = json.loads((ROOT / 'freeze/families.json').read_text())


class TestMetrics(unittest.TestCase):
    def test_zero_error_is_goal(self):
        g = np.array([200., 300., 250., 260., 6.2, 5., -3.])
        p = M.physical(g, g)
        self.assertEqual(p['d_native'], 0.0)
        self.assertTrue(p['success_native'])

    def test_angle_wrap(self):
        g = np.array([200., 300., 250., 260., 0.01, 0, 0])
        c = g.copy(); c[4] = 2 * np.pi - 0.01
        self.assertAlmostEqual(M.physical(g, c)['angle_err'], 0.02, places=9)

    def test_dnative_iff_native_success_random(self):
        env = H.make_env(); env.reset(seed=0)
        rng = np.random.default_rng(0)
        for _ in range(2000):
            g = np.r_[rng.uniform(20, 490, 4), rng.uniform(0, 2 * np.pi), 0, 0]
            c = g + np.r_[rng.normal(0, 12, 4), rng.normal(0, 0.3), 0, 0]
            succ, _ = env.eval_state(g, c)
            self.assertEqual(M.physical(g, c)['d_native'] < 1, bool(succ))
            self.assertEqual(M.physical(g, c)['success_native'], bool(succ))

    def test_weighted_family_endpoints(self):
        g = np.array([200., 300., 250., 260., 1.0, 0, 0]); c = np.array([230., 280., 240., 270., 1.2, 0, 0])
        self.assertAlmostEqual(M.d_weighted(g, c, 1.0), M.physical(g, c)['d_native'])
        self.assertAlmostEqual(M.d_weighted(g, c, 0.0), M.physical(g, c)['d_block'])

    def test_agreement_ties_and_extremes(self):
        d = [0.0, 1.0, 2.0, 3.0]
        self.assertEqual(M.agreement(d, [0, 1, 2, 3])['A'], 1.0)
        self.assertEqual(M.agreement(d, [3, 2, 1, 0])['A'], 0.0)
        r = M.agreement([0.0, 0.05, 2.0], [5.0, 1.0, 1.0])  # first pair is a physical tie
        self.assertEqual(r['ref_ties'], 1)
        self.assertEqual(r['latent_ties'], 1)        # (0.05, 2.0) with equal costs
        self.assertEqual(r['discordant'], 1)         # (0.0, 2.0): costs 5 > 1, physics 0 < 2
        self.assertAlmostEqual(r['A'], (0 + 0.5) / 2)

    def test_attribution_cells(self):
        a = M.attribution([0, 1], [0, 1], [1, 0])
        self.assertEqual(a['enc_ok_pred_wrong'], 1)


class TestSetsAndGuard(unittest.TestCase):
    def test_disjoint(self):
        eps = {k: {f['episode'] for f in v} for k, v in SETS.items() if k != 'meta'}
        ks = list(eps)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                self.assertFalse(eps[ks[i]] & eps[ks[j]], (ks[i], ks[j]))
        self.assertEqual(len(eps['calibration']), 16)
        self.assertEqual(len(eps['confirmatory']), 96)

    def test_sets_deterministic(self):
        from n16 import states as S
        env = H.make_env(); env.reset(seed=0)
        rebuilt = S.build_sets(np.load(H.LOWDIM), env)
        self.assertEqual(json.loads(json.dumps(rebuilt)), SETS)

    def test_confirmatory_scoring_refused(self):
        if scoring.AUTH.exists():
            self.skipTest('authorisation file present')
        with self.assertRaises(PermissionError):
            scoring.assert_allowed('confirmatory')


class TestCandidates(unittest.TestCase):
    def test_generation_deterministic_and_valid(self):
        env = H.make_env(); env.reset(seed=0)
        act = np.load(H.LOWDIM)['action'].astype(np.float64)
        f = SETS['dev'][0]
        a = C.generate(env, f['s0'], f['sg'], act[f['start_row']:f['start_row'] + 25])
        b = C.generate(env, f['s0'], f['sg'], act[f['start_row']:f['start_row'] + 25])
        for n in C.NAMES:
            self.assertTrue(np.array_equal(a[n]['actions'], b[n]['actions']))
            self.assertTrue(np.array_equal(C.replay(env, f['s0'], f['sg'], a[n]['actions']), a[n]['states']))
            if a[n]['valid'] and n not in ('C1_expert', 'C8_expert_rev'):
                self.assertLessEqual(np.linalg.norm(a[n]['actions'], axis=1).max(), C.AMAX + 1e-9)


class TestModelOnCalibration(unittest.TestCase):
    """Native cost == decomposed cost, on a CALIBRATION family (never confirmatory)."""

    def test_native_cost_equality(self):
        import torch
        model, scaler = H.build_model('cpu'), H.ActionScaler()
        env = H.make_env(); env.reset(seed=0)
        f = SETS['calibration'][0]
        z = np.load(ROOT / 'calib/v1' / f"ep{f['episode']:05d}.npz")
        cands = {n: {'actions': z[f'{n}__actions'], 'states': z[f'{n}__states']} for n in C.NAMES[:3]}
        sc = scoring.score_family(model, scaler, env, f, cands, 'calibration')
        for n, c in sc['cand'].items():
            self.assertLessEqual(abs(c['C_pred'] - c['C_pred_decomposed']), 1e-5 * max(1, c['C_pred']))
        self.assertTrue(sc['goal_emb_native_matches'])
        rec = json.loads((ROOT / 'calib/v1/families.json').read_text())[0]
        for n in cands:
            self.assertAlmostEqual(sc['cand'][n]['C_pred'], rec['C_pred'][n], places=4)


class TestFreeze(unittest.TestCase):
    def test_manifest_integrity(self):
        from verify_freeze import verify
        r = verify(replay_all=False)
        self.assertTrue(all(dict(r['checks']).values()), r['checks'])


class TestAmendment1(unittest.TestCase):
    """Candidate-set hierarchy (C1 excluded from primary), on CALIBRATION records only."""

    @classmethod
    def setUpClass(cls):
        import analyze
        cls.A = analyze
        cls.res = analyze.analyze(ROOT / 'calib/v1')

    def test_primary_set_excludes_c1(self):
        self.assertEqual(self.A.PRIMARY_SET, 'noC1')
        self.assertEqual(self.A.SETS['noC1'], {'C1_expert'})
        self.assertEqual(self.res['primary'], self.res['noC1']['A'])
        for p in self.res['per_family']:
            self.assertLessEqual(p['noC1']['retained'], 21)
            self.assertLessEqual(p['noC1C8']['retained'], 15)
            self.assertEqual(p['noC1']['K'], len([n for n in p['valid'] if n != 'C1_expert']))

    def test_all_candidates_matches_pre_amendment(self):
        # the all-candidate secondary equals the pre-amendment calibration primary (0.802)
        self.assertAlmostEqual(self.res['all']['A']['mean'], 0.802, places=3)

    def test_positive_control_ranks(self):
        pc = self.res['positive_control_C1']
        self.assertEqual(sum(pc['rank_C_pred_counts'].values()), pc['n'])
        self.assertGreaterEqual(pc['success_rate'], 0.0)

    def test_rank_helper(self):
        self.assertEqual(self.A._rank([3.0, 1.0, 2.0], 1), 1)
        self.assertEqual(self.A._rank([3.0, 1.0, 2.0], 0), 3)


if __name__ == '__main__':
    unittest.main()
