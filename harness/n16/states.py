"""Start-state family selection (model-free).

One family = one dataset episode -> one start row r and its native goal row r+25
(same episode). Episodes are visited in a single seeded permutation; the first
16 eligible episodes are calibration, the next 96 are confirmatory, the next 24
are the ordered replacement reserve, the next 16 are a fresh calibration set used only after a documented
redesign, and engineering ("dev") states are drawn
from the END of the permutation. The sets are disjoint by construction.

Nothing here touches the world model.
"""
from __future__ import annotations

import numpy as np

PERM_SEED = 16100
HORIZON = 25
N_CALIB, N_CONF, N_RESERVE, N_DEV, N_CALIB_R2 = 16, 96, 24, 6, 16

ELIG = {
    'min_block_move_px': 10.0,      # expert segment must move the block >= 10 px ...
    'min_block_rot_deg': 10.0,      # ... or rotate it >= 10 deg (start -> goal)
    'arena_lo': 20.0,               # all 26 states: agent and block centres in [20, 491]
    'arena_hi': 491.0,              #   (wall at 5/506 + 15 px)
    'agent_block_clearance_px': 1.0,  # start: agent disc (r=15) must not overlap the T
    'dup_pos_px': 2.0, 'dup_ang_deg': 2.0,  # semantic-duplicate tolerance (start AND goal)
}


def angdiff(a, b, sym=2 * np.pi):
    d = np.abs(a - b) % sym
    return np.minimum(d, sym - d)


def _numeric_ok(state, st, ep_len, ep, rows):
    """Vectorised cheap conditions for candidate start rows of one episode."""
    r = rows
    g = r + HORIZON
    ok = st[r] <= ep_len[ep] - HORIZON - 1   # same rule as le-wm eval.py:110
    mv = np.linalg.norm(state[g, 2:4] - state[r, 2:4], axis=1)
    rot = np.degrees(angdiff(state[g, 4], state[r, 4]))
    ok &= (mv >= ELIG['min_block_move_px']) | (rot >= ELIG['min_block_rot_deg'])
    lo, hi = ELIG['arena_lo'], ELIG['arena_hi']
    for k in range(HORIZON + 1):
        s = state[np.minimum(r + k, len(state) - 1)]
        ok &= np.all((s[:, :4] > lo) & (s[:, :4] < hi), axis=1)
    return ok


def agent_clear_of_block(env, s) -> bool:
    from shapely.geometry import Point
    import lewm_harness as H
    poly = H.block_polygons(env, [s[2], s[3], s[4]])
    return poly.distance(Point(float(s[0]), float(s[1]))) > 15.0 + ELIG['agent_block_clearance_px']


def is_duplicate(s0, sg, chosen) -> bool:
    for (a0, ag) in chosen:
        if all(np.linalg.norm(x[:4] - y[:4]) < ELIG['dup_pos_px'] and
               np.degrees(angdiff(x[4], y[4])) < ELIG['dup_ang_deg'] for x, y in ((s0, a0), (sg, ag))):
            return True
    return False


def build_sets(d, env) -> dict:
    ep, st, state = d['episode_idx'], d['step_idx'], d['state'].astype(np.float64)
    ep_len = np.bincount(ep)
    starts = np.r_[0, np.cumsum(ep_len)[:-1]]
    assert np.all(np.diff(ep) >= 0), 'episodes must be contiguous and sorted'
    perm = np.random.default_rng(PERM_SEED).permutation(len(ep_len))

    def family_for(e):
        rows = np.arange(starts[e], starts[e] + ep_len[e])
        rows = rows[st[rows] <= ep_len[e] - HORIZON - 1]
        if len(rows) == 0:
            return None, 'too short'
        ok = _numeric_ok(state, st, ep_len, e, rows)
        cand = rows[ok]
        if len(cand) == 0:
            return None, 'no row passes numeric rules'
        order = np.random.default_rng([PERM_SEED, int(e)]).permutation(cand)
        for r in order[:20]:
            if agent_clear_of_block(env, state[r]):
                return int(r), None
        return None, 'agent overlaps block in first 20 tries'

    out = {'calibration': [], 'confirmatory': [], 'reserve': [], 'dev': [], 'calibration_r2': []}
    chosen, rejected = [], {}

    def take(seq, target, n):
        for e in seq:
            if len(out[target]) >= n:
                return
            if e in used:
                continue
            r, why = family_for(e)
            used.add(e)
            if r is None:
                rejected[int(e)] = why
                continue
            s0, sg = state[r], state[r + HORIZON]
            if is_duplicate(s0, sg, chosen):
                rejected[int(e)] = 'semantic duplicate'
                continue
            chosen.append((s0, sg))
            out[target].append({'episode': int(e), 'start_row': r, 'goal_row': r + HORIZON,
                                'start_step': int(st[r]), 's0': s0.tolist(), 'sg': sg.tolist()})

    used: set = set()
    take(perm[::-1], 'dev', N_DEV)                 # engineering states from the end
    take(perm, 'calibration', N_CALIB)
    take(perm, 'confirmatory', N_CONF)
    take(perm, 'reserve', N_RESERVE)
    take(perm, 'calibration_r2', N_CALIB_R2)   # used only if one documented redesign is needed
    eps = {k: {f['episode'] for f in v} for k, v in out.items()}
    names = list(eps)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (eps[names[i]] & eps[names[j]]), 'sets not disjoint'
    out['meta'] = {'perm_seed': PERM_SEED, 'elig': ELIG, 'n_rejected_visited': len(rejected),
                   'rejection_reasons': {k: sum(1 for v in rejected.values() if v == k)
                                         for k in set(rejected.values())}}
    return out
