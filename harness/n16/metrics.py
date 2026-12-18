"""Physical objectives, ranking agreement, attribution and bootstrap (model-free maths).

Physical objective (pre-declared; see docs/PHYSICAL-OBJECTIVE.md):
  native success (env.py:353-372):  ||(agent,block)_xy - goal||_2 < 20 px  AND  angle_err < pi/9
  d_native = max(pos4_err / 20 px, angle_err / (pi/9))          [dimensionless]
      -> d_native < 1  <=>  native success (exactly); d_native = 0 <=> agent xy, block xy and
         block angle (mod 2*pi, T has no rotational symmetry) equal the goal.
  d_block  = max(block_pos_err / 20 px, angle_err / (pi/9))     [agent ignored]
Sensitivity variants: hypot instead of max; angle scale x0.5 / x2; agent-only; block-pos-only.
"""
from __future__ import annotations

import itertools

import numpy as np

POS_THR = 20.0
ANG_THR = np.pi / 9
TAU_PHYS = 0.115      # one rendered pixel (512/224 = 2.29 px) / 20 px; ~2.1 deg on the angle term
LAT_REL, LAT_ABS = 1e-6, 1e-6
MIN_UNTIED_PAIRS = 7  # of 28; fewer -> family has no meaningful physical variation


def angle_err(g, c, sym=2 * np.pi):
    d = abs(float(g[4]) - float(c[4])) % sym
    return min(d, sym - d)


def physical(goal, cur) -> dict:
    g, c = np.asarray(goal, float), np.asarray(cur, float)
    pos4 = float(np.linalg.norm(g[:4] - c[:4]))
    bpos = float(np.linalg.norm(g[2:4] - c[2:4]))
    apos = float(np.linalg.norm(g[:2] - c[:2]))
    ang = angle_err(g, c)
    return {
        'pos4_err': pos4, 'block_pos_err': bpos, 'agent_pos_err': apos, 'angle_err': ang,
        'success_native': bool(pos4 < POS_THR and ang < ANG_THR),
        'd_native': max(pos4 / POS_THR, ang / ANG_THR),
        'd_block': max(bpos / POS_THR, ang / ANG_THR),
        'sens_hypot': float(np.hypot(pos4 / POS_THR, ang / ANG_THR)),
        'sens_ang_x0.5': max(pos4 / POS_THR, ang / (0.5 * ANG_THR)),
        'sens_ang_x2': max(pos4 / POS_THR, ang / (2.0 * ANG_THR)),
        'sens_agent_only': apos / POS_THR,
        'sens_block_pos_only': bpos / POS_THR,
    }


AGENT_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)   # w=1 is d_native, w=0 is d_block


def d_weighted(goal, cur, w: float) -> float:
    """Agent-weight sensitivity family (secondary; added after calibration at the owner's request
    for a weighting sensitivity analysis): position term sqrt(w*dA^2 + dB^2) / 20 px, angle term as
    native, combined by max. w = 1 reproduces d_native exactly; w = 0 reproduces d_block."""
    g, c = np.asarray(goal, float), np.asarray(cur, float)
    dA = np.linalg.norm(g[:2] - c[:2])
    dB = np.linalg.norm(g[2:4] - c[2:4])
    return max(float(np.sqrt(w * dA ** 2 + dB ** 2)) / POS_THR, angle_err(g, c) / ANG_THR)


def lat_tied(a, b):
    return abs(a - b) <= LAT_REL * max(abs(a), abs(b)) + LAT_ABS


def agreement(phys, lat, tau=TAU_PHYS, phys_is_latent=False) -> dict:
    """Within-family pairwise agreement between a reference ordering `phys`
    (lower = better) and a model ordering `lat` (lower = better).

    Pairs with |d_i - d_j| < tau (physical tie) are dropped; if `phys_is_latent`
    the reference is itself a latent cost and ties use the latent rule.
    A latent tie on a retained pair scores 0.5.
    A = (concordant + 0.5 * latent_ties) / retained;  strict reversal rate = discordant / retained.
    """
    idx = [i for i in range(len(phys)) if np.isfinite(phys[i]) and np.isfinite(lat[i])]
    conc = disc = ltie = ptie = 0
    for i, j in itertools.combinations(idx, 2):
        dp = phys[i] - phys[j]
        if (lat_tied(phys[i], phys[j]) if phys_is_latent else abs(dp) < tau):
            ptie += 1
            continue
        if lat_tied(lat[i], lat[j]):
            ltie += 1
        elif np.sign(dp) == np.sign(lat[i] - lat[j]):
            conc += 1
        else:
            disc += 1
    n = conc + disc + ltie
    return {'n_valid': len(idx), 'pairs_total': len(idx) * (len(idx) - 1) // 2, 'ref_ties': ptie,
            'retained': n, 'concordant': conc, 'discordant': disc, 'latent_ties': ltie,
            'A': (conc + 0.5 * ltie) / n if n else float('nan'),
            'reversal_rate': disc / n if n else float('nan')}


def attribution(phys, enc, pred, tau=TAU_PHYS) -> dict:
    """Cross-tab over physically untied pairs (no additivity assumed):
    enc_ok   : encoded cost of the ACTUAL outcome orders the pair as physics does
    pred_ok  : predicted cost orders it as physics does
    Cells: both_ok, geometry_only (enc wrong, pred ok), prediction_only (enc ok, pred wrong),
    both_wrong. Latent ties are a separate cell."""
    cells = {'both_ok': 0, 'enc_wrong_pred_ok': 0, 'enc_ok_pred_wrong': 0, 'both_wrong': 0, 'any_latent_tie': 0}
    for i, j in itertools.combinations(range(len(phys)), 2):
        if not all(np.isfinite(x) for x in (phys[i], phys[j], enc[i], enc[j], pred[i], pred[j])):
            continue
        dp = phys[i] - phys[j]
        if abs(dp) < tau:
            continue
        if lat_tied(enc[i], enc[j]) or lat_tied(pred[i], pred[j]):
            cells['any_latent_tie'] += 1
            continue
        e = np.sign(dp) == np.sign(enc[i] - enc[j])
        p = np.sign(dp) == np.sign(pred[i] - pred[j])
        key = {(True, True): 'both_ok', (False, True): 'enc_wrong_pred_ok',
               (True, False): 'enc_ok_pred_wrong', (False, False): 'both_wrong'}[(bool(e), bool(p))]
        cells[key] += 1
    return cells


def regret(phys, lat) -> dict:
    idx = [i for i in range(len(phys)) if np.isfinite(phys[i]) and np.isfinite(lat[i])]
    best = min(phys[i] for i in idx)
    pick = min(idx, key=lambda i: lat[i])
    return {'pick': pick, 'regret': phys[pick] - best, 'picked_is_best_within_tau': phys[pick] - best < TAU_PHYS}


def bootstrap_mean(x, B=10000, seed=16999, alpha=0.05) -> dict:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(B, len(x)), replace=True).mean(1)
    lo, hi = np.quantile(bs, [alpha / 2, 1 - alpha / 2])
    return {'n': int(len(x)), 'mean': float(x.mean()), 'sd': float(x.std(ddof=1)) if len(x) > 1 else float('nan'),
            'ci_lo': float(lo), 'ci_hi': float(hi), 'B': B, 'seed': seed}
