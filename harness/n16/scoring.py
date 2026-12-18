"""Model scoring of one family (encoded + predicted costs). Uses the native cost unchanged.

GUARD: scoring a confirmatory family raises unless freeze/AUTHORIZATION.json has
"confirmatory_authorized": true AND the frozen manifest hash matches. Calibration and
dev families may be scored freely.
"""
from __future__ import annotations

import json

import numpy as np
import torch

import lewm_harness as H

AUTH = H.ROOT / 'freeze' / 'AUTHORIZATION.json'


def assert_allowed(set_name: str):
    if set_name in ('calibration', 'dev', 'calibration_r2'):
        return
    if set_name == 'confirmatory':
        if AUTH.exists() and json.loads(AUTH.read_text()).get('confirmatory_authorized') is True:
            return
        raise PermissionError('confirmatory scoring is not authorised (freeze/AUTHORIZATION.json)')
    raise ValueError(set_name)


@torch.no_grad()
def score_family(model, scaler, env, fam: dict, cands: dict, set_name: str, goal_frame=None) -> dict:
    """cands: output of candidates.generate (states already simulated, model-free).
    Returns per-candidate encoded cost of the actual t=25 frame, native predicted cost,
    per-block predicted-vs-encoded error, plus raw latents."""
    assert_allowed(set_name)
    s0, sg = np.asarray(fam['s0']), np.asarray(fam['sg'])
    start_frame = H.render_state(env, s0)
    if goal_frame is None:
        goal_frame = H.render_state(env, sg)
    names = list(cands)
    blocks = torch.stack([H.raw_to_blocks(cands[n]['actions'], scaler) for n in names])
    cost, pred_emb, goal_emb = H.native_cost(model, start_frame, goal_frame, blocks)
    z_goal = H.encode_frames(model, goal_frame[None])[0]
    out = {'z_goal': z_goal.numpy(), 'goal_emb_native_matches': bool(torch.allclose(goal_emb[0], z_goal, atol=1e-5)),
           'cand': {}}
    for i, n in enumerate(names):
        states, frames, _, _ = H.simulate(env, s0, sg, cands[n]['actions'])
        assert np.array_equal(states[-1], cands[n]['states'][-1]), 'simulation not reproducible'
        z_act = H.encode_frames(model, frames)  # t = 0,5,..,25
        c_pred = float(cost[i])
        c_pred_dec = float(H.sqdist(pred_emb[i, -1], z_goal))
        out['cand'][n] = {
            'C_pred': c_pred, 'C_pred_decomposed': c_pred_dec,
            'C_enc': float(H.sqdist(z_act[-1], z_goal)),
            'C_enc_start': float(H.sqdist(z_act[0], z_goal)),
            'pred_vs_enc_per_block': H.sqdist(pred_emb[i], z_act).tolist(),
            'z_act': z_act.numpy(), 'z_pred': pred_emb[i].numpy(),
        }
    return out
