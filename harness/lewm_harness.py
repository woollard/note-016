"""Note 16 feasibility harness: LeWorldModel (Push-T) + swm Push-T simulator.

Smoke/feasibility only. Measures, for one initial state, goal state and fixed
candidate action sequence, three separately observable quantities:

  physical  : env ground-truth task objective (swm PushT.eval_state)
  encoded   : native GoalMSE cost of z(actual future observation) vs z(goal)
  predicted : native GoalMSE cost of the predictor rollout vs z(goal)

The model is built by hand from the pinned stable-worldmodel source classes
(no hydra instantiate of downloaded config), weights loaded with
torch.load(weights_only=True) and strict=True.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import v2 as T
from transformers import ViTConfig, ViTModel

from stable_worldmodel.envs.pusht.env import PushT
from stable_worldmodel.planning.evaluator import ShootingCostEvaluator
from stable_worldmodel.planning.objective import GoalMSE
from stable_worldmodel.wm.lewm.lewm import LeWM
from stable_worldmodel.wm.lewm.module import MLP, Embedder, Predictor

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / 'checkpoints' / 'lewm-pusht'
LOWDIM = ROOT / 'data' / 'pusht_expert_train_lowdim.npz'

EXPECTED_WEIGHTS_SHA256 = (
    '48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607'
)
IMAGENET = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
ACTION_BLOCK = 5  # frameskip (config/eval/pusht.yaml plan_config.action_block)
HORIZON = 5  # blocks (plan_config.horizon) -> 25 env steps
IMG = 224


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------- model
def build_model(device: str = 'cpu') -> LeWM:
    cfg = json.loads((CKPT_DIR / 'config.json').read_text())
    w = CKPT_DIR / 'weights.pt'
    assert sha256(w) == EXPECTED_WEIGHTS_SHA256, 'weights hash mismatch'
    e = cfg['encoder']
    assert e['size'] == 'tiny'
    # Mirrors stable_pretraining.backbone.utils.vit_hf(size='tiny', ...)
    vit_cfg = ViTConfig(
        hidden_size=192,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=192 * 4,
        image_size=e['image_size'],
        patch_size=e['patch_size'],
    )
    encoder = ViTModel(vit_cfg, add_pooling_layer=False, use_mask_token=False)
    encoder.config.interpolate_pos_encoding = True
    strip = lambda d: {k: v for k, v in d.items() if k != '_target_'}
    predictor = Predictor(**strip(cfg['predictor']))
    act = Embedder(**strip(cfg['action_encoder']))

    def mlp(k):
        c = cfg[k]
        return MLP(
            input_dim=c['input_dim'],
            output_dim=c['output_dim'],
            hidden_dim=c['hidden_dim'],
            norm_fn=torch.nn.BatchNorm1d,
        )

    model = LeWM(
        encoder=encoder,
        predictor=predictor,
        action_encoder=act,
        projector=mlp('projector'),
        pred_proj=mlp('pred_proj'),
    )
    sd = torch.load(w, map_location='cpu', weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval().requires_grad_(False)
    return model.to(device)


def n_params(model) -> dict:
    out = {}
    for name in ['encoder', 'predictor', 'action_encoder', 'projector', 'pred_proj']:
        out[name] = sum(p.numel() for p in getattr(model, name).parameters())
    out['total'] = sum(out.values())
    return out


# ------------------------------------------------------------ preprocessing
class ActionScaler:
    """StandardScaler (ddof=0) fit on the full training action column, as in
    le-wm eval.py:71-82 / swm scripts/plan/eval_wm.py."""

    def __init__(self):
        a = np.load(LOWDIM)['action'].astype(np.float64)
        a = a[~np.isnan(a).any(axis=1)]
        self.mean = a.mean(0)
        self.std = a.std(0)

    def transform(self, x):
        return (np.asarray(x, np.float64) - self.mean) / self.std

    def inverse(self, x):
        return np.asarray(x, np.float64) * self.std + self.mean


_img_tf = T.Compose(
    [
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(**IMAGENET),
        T.Resize(size=IMG),
    ]
)


def img_to_tensor(rgb_hwc_uint8: np.ndarray) -> torch.Tensor:
    """(H,W,3) uint8 -> (3,224,224) float, as le-wm eval.py:17-26."""
    assert rgb_hwc_uint8.dtype == np.uint8 and rgb_hwc_uint8.shape[-1] == 3
    return _img_tf(torch.from_numpy(rgb_hwc_uint8).permute(2, 0, 1))


def raw_to_blocks(raw_actions: np.ndarray, scaler: ActionScaler) -> torch.Tensor:
    """(25,2) raw env actions -> (5,10) normalised action blocks (solver space).

    Inverse of policy.py:519-537: plan (H, 10) -> reshape (H*5, 2) ->
    inverse_transform per raw 2-d action."""
    raw = np.asarray(raw_actions, np.float64)
    assert raw.shape == (HORIZON * ACTION_BLOCK, 2)
    z = scaler.transform(raw)
    return torch.tensor(z.reshape(HORIZON, ACTION_BLOCK * 2), dtype=torch.float32)


# --------------------------------------------------------------------- sim
def make_env() -> PushT:
    return PushT(resolution=IMG, render_mode='rgb_array')


def reset_to(env: PushT, state, goal_state, seed: int = 0):
    """Fresh pymunk space, then set agent pos/vel, block pos/angle exactly."""
    # goal_state=state at reset so that placing the goal pose cannot impart a
    # collision impulse on the block (reset() places goal, steps physics, then
    # places state); the task goal is attached afterwards (no physics).
    s = np.asarray(state, np.float64)
    obs, info = env.reset(seed=seed, options={'state': s, 'goal_state': s})
    env._set_goal_state(np.asarray(goal_state, np.float64))
    info['block_speed_after_reset'] = float(np.hypot(*env.block.velocity))
    info['block_angvel_after_reset'] = float(env.block.angular_velocity)
    return obs, info


ARENA = (5.0, 506.0)  # wall segments, env.py:557-562


def inside_arena(state, margin: float = 15.0) -> bool:
    lo, hi = ARENA[0] + margin, ARENA[1] - margin
    return bool(np.all((state[:2] > lo) & (state[:2] < hi)))


def block_polygons(env: PushT, pose):
    """Shapely polygons of the T block placed at pose (x, y, angle)."""
    import pymunk
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    body = env._get_goal_pose_body(np.asarray(pose, np.float64))
    polys = []
    for shape in env.block.shapes:
        if isinstance(shape, pymunk.Poly):
            polys.append(Polygon([tuple(body.local_to_world(v)) for v in shape.get_vertices()]))
    return unary_union(polys)


def block_overlap(env: PushT, goal_state, cur_state) -> float:
    """Goal-block coverage (intersection / goal area): the original gym-pusht
    style overlap, computed against the TASK goal pose. NOT native to swm
    (swm success uses eval_state); reported as a secondary physical metric."""
    g = block_polygons(env, [goal_state[2], goal_state[3], goal_state[4]])
    c = block_polygons(env, [cur_state[2], cur_state[3], cur_state[4]])
    return float(g.intersection(c).area / g.area)


def render_state(env: PushT, state, seed: int = 0) -> np.ndarray:
    reset_to(env, state, state, seed=seed)
    return env.render()


def physical(env: PushT, goal_state, cur_state) -> dict:
    """Native swm criterion + its components (env.py:353-372)."""
    g = np.asarray(goal_state, np.float64)
    c = np.asarray(cur_state, np.float64)
    success, state_dist = env.eval_state(g, c)
    sym = 2 * np.pi  # T block
    da = np.abs(g[4] - c[4]) % sym
    da = min(da, sym - da)
    return {
        'success': bool(success),
        'state_dist': float(state_dist),  # native reward = -state_dist
        'pos4_err': float(np.linalg.norm(g[:4] - c[:4])),  # agent+block, native
        'block_pos_err': float(np.linalg.norm(g[2:4] - c[2:4])),
        'agent_pos_err': float(np.linalg.norm(g[:2] - c[:2])),
        'block_angle_err': float(da),
        # threshold-normalised distance (native success thresholds 20 px, pi/9)
        'd_native_norm': float(np.hypot(np.linalg.norm(g[:4] - c[:4]) / 20.0, da / (np.pi / 9))),
        'd_block_norm': float(np.hypot(np.linalg.norm(g[2:4] - c[2:4]) / 20.0, da / (np.pi / 9))),
        'block_overlap': block_overlap(env, g, c),
    }


def simulate(env: PushT, state, goal_state, raw_actions, seed: int = 0):
    """Execute 25 raw actions from state; return states/frames at block
    boundaries (t = 0, 5, ..., 25) and per-step timings."""
    reset_to(env, state, goal_state, seed=seed)
    frames = [env.render()]
    states = [env._get_obs().copy()]
    t_step, t_render = [], []
    for i, a in enumerate(raw_actions):
        t0 = time.perf_counter()
        obs, *_ = env.step(np.asarray(a, np.float64))
        t_step.append(time.perf_counter() - t0)
        if (i + 1) % ACTION_BLOCK == 0:
            t0 = time.perf_counter()
            frames.append(env.render())
            t_render.append(time.perf_counter() - t0)
            states.append(obs['state'].copy())
    return np.stack(states), np.stack(frames), t_step, t_render


# ------------------------------------------------------------------ latent
@torch.no_grad()
def encode_frames(model: LeWM, frames: np.ndarray) -> torch.Tensor:
    x = torch.stack([img_to_tensor(f) for f in frames])[None]  # (1,T,3,H,W)
    return model.encode({'pixels': x})['emb'][0]  # (T,192)


@torch.no_grad()
def native_cost(model: LeWM, start_frame, goal_frame, blocks: torch.Tensor):
    """Native planning cost via ShootingCostEvaluator + GoalMSE, exactly the
    path the CEM solver calls (cem.py:215). blocks: (S,5,10)."""
    S = blocks.shape[0]
    px = img_to_tensor(start_frame)[None, None, None].expand(1, S, 1, 3, IMG, IMG)
    gl = img_to_tensor(goal_frame)[None, None, None].expand(1, S, 1, 3, IMG, IMG)
    info = {'pixels': px.clone(), 'goal': gl.clone(), 'action': torch.zeros(1, S, 1, 10)}
    ev = ShootingCostEvaluator(model, GoalMSE())
    cost = ev.get_cost(info, blocks[None])
    return cost[0], info['predicted_emb'][0], info['goal_emb'][0]


def sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """GoalMSE with reduction='sum' == squared L2 over the 192 dims."""
    return (a - b).pow(2).sum(-1)
