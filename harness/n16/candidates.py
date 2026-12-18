"""Eight fixed, model-independent candidate action sequences per family.

Every candidate is a (25, 2) array of raw relative env actions (PD target =
agent_pos + 100 * a, env.py:318-336). Scripted candidates are produced by a
closed-loop controller that reads only simulator state, are recorded, and are
then re-executed open-loop; the open-loop replay must reproduce the closed-loop
trajectory byte-for-byte. The world model is never consulted.

  C1 expert     dataset actions r..r+24 (as recorded; exempt from |a|<=1, must be <= 2.1)
  C2 zero       25 zero actions (PD holds the agent)
  C3 agent_goal agent moves toward the goal agent position without touching the block;
                 if that position has < 25 px clearance from the (start-pose) block, the
                 target is moved radially outward from the block until clearance >= 25 px
  C4 agent_decoy agent moves to the reflection of the goal agent position through its
                 start position (same clearance rule), without touching the block
  C5 push_toward agent pushes the block along the start-block -> goal-block direction until
                 the block has travelled D = ||goal_block - start_block|| (then holds)
  C6 push_away   same controller and travel D, opposite direction
  C7 push_offset push along the C5 direction at a lateral offset, travel D (translation + rotation)
  C8 expert_rev  C1's actions in reverse time order (same action multiset)

Validity (all candidates): finite states; agent and block centres in [20, 491]
at every one of the 25 steps; scripted |a| <= 1; expert |a| <= 2.1.
Labels that define a candidate type are checked too (model-independent):
  C3/C4: block displacement <= 2 px and rotation <= 2 deg at every step;
  C5-C7: block moved >= 5 px or rotated >= 5 deg by t = 25.
Replacement: a scripted candidate that fails is regenerated with the next
controller variant in a fixed order; if all variants fail it is INVALID.
C1/C2/C8 have no variants.
"""
from __future__ import annotations

import numpy as np

import lewm_harness as H
from n16.states import angdiff

STEPS = 25
AMAX = 1.0
AMAX_EXPERT = 2.1
ARENA_LO, ARENA_HI = 20.0, 491.0
AGENT_ONLY_TOL_PX, AGENT_ONLY_TOL_DEG = 2.0, 2.0
PUSH_MIN_PX, PUSH_MIN_DEG = 5.0, 5.0
WAYPOINT_REACHED_PX = 8.0
RING_N = 12              # C3/C4: candidate waypoints on a ring around the block
PATH_CLEARANCE_PX = 20.0  # segment-to-block distance for agent centre (agent radius 15)
MAX_PATHS = 6            # shortest-first path variants tried
PUSH_VARIANTS = ((55.0, 0.4), (70.0, 0.4), (55.0, 0.25))  # (standoff R px, push speed |a|)
OFFSET_VARIANTS = (30.0, -30.0, 45.0, -45.0)        # C7 lateral offsets (px), standoff 55, speed 0.4
CLEARANCE_PX = 25.0
NAMES = ('C1_expert', 'C2_zero', 'C3_agent_goal', 'C4_agent_decoy',
         'C5_push_toward', 'C6_push_away', 'C7_push_offset', 'C8_expert_rev')


def _clip(v, amax=AMAX):
    n = float(np.linalg.norm(v))
    return v * (amax / n) if n > amax else v


def _goto(agent, target, amax=AMAX):
    return _clip((np.asarray(target) - agent) / 100.0, amax)


def _run_closed_loop(env, s0, goal, policy):
    H.reset_to(env, s0, goal)
    st = env._get_obs().copy()
    acts, states = [], [st]
    mem = {}
    for t in range(STEPS):
        a = np.asarray(policy(st, t, mem), np.float64)
        obs, *_ = env.step(a)
        acts.append(a)
        st = obs['state'].copy()
        states.append(st)
    return np.stack(acts), np.stack(states)


def replay(env, s0, goal, acts):
    H.reset_to(env, s0, goal)
    states = [env._get_obs().copy()]
    for a in acts:
        obs, *_ = env.step(np.asarray(a, np.float64))
        states.append(obs['state'].copy())
    return np.stack(states)


def _waypoint_policy(points):
    def pol(st, t, mem):
        i = mem.setdefault('i', 0)
        while i < len(points) - 1 and np.linalg.norm(st[:2] - points[i]) < WAYPOINT_REACHED_PX:
            i += 1
        mem['i'] = i
        return _goto(st[:2], points[i])
    return pol


def _push_policy(s0, u, R, speed, travel, lateral=0.0):
    u = u / (np.linalg.norm(u) + 1e-12)
    b0 = np.asarray(s0[2:4], np.float64)
    n = np.array([-u[1], u[0]])

    def pol(st, t, mem):
        agent, block = st[:2], st[2:4]
        if mem.get('done') or np.linalg.norm(block - b0) >= travel:
            mem['done'] = True
            return np.zeros(2)
        contact_pt = block + n * lateral
        P = contact_pt - u * R
        if not mem.get('pushing'):
            # approach: if in front of the block, go round via the side the agent is on
            rel = agent - block
            if np.dot(rel, u) > -R * 0.5 and not mem.get('side_done'):
                side = np.sign(np.dot(rel, n)) or 1.0
                W = block + n * side * (R + 30.0) - u * R * 0.5
                if np.linalg.norm(agent - W) < WAYPOINT_REACHED_PX:
                    mem['side_done'] = True
                return _goto(agent, W)
            if np.linalg.norm(agent - P) < WAYPOINT_REACHED_PX:
                mem['pushing'] = True
            else:
                return _goto(agent, P)
        # push: move along u, steering back onto the line through the contact point
        lat_err = np.dot(agent - contact_pt, n)
        return _clip(u * speed - n * (lat_err / 100.0), speed)
    return pol


def _check(states, acts, amax, kind, s0):
    if not np.all(np.isfinite(states)):
        return 'non-finite state'
    if np.any(np.linalg.norm(acts, axis=1) > amax + 1e-9):
        return '|a| over limit'
    pos = states[:, :4]
    if np.any(pos <= ARENA_LO) or np.any(pos >= ARENA_HI):
        return 'left arena margin'
    if kind == 'agent_only':
        mv = np.linalg.norm(states[:, 2:4] - s0[2:4], axis=1).max()
        rot = np.degrees(angdiff(states[:, 4], s0[4])).max()
        if mv > AGENT_ONLY_TOL_PX or rot > AGENT_ONLY_TOL_DEG:
            return 'touched block'
    if kind == 'push':
        mv = np.linalg.norm(states[-1, 2:4] - s0[2:4])
        rot = np.degrees(angdiff(states[-1, 4], s0[4]))
        if mv < PUSH_MIN_PX and rot < PUSH_MIN_DEG:
            return 'block not moved'
    return None


def _clear_target(env, s0, t):
    """Move t radially away from the start-pose block until clearance >= CLEARANCE_PX."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points
    poly = H.block_polygons(env, [s0[2], s0[3], s0[4]])
    t = np.asarray(t, np.float64)
    for _ in range(200):
        p = Point(float(t[0]), float(t[1]))
        if poly.distance(p) >= CLEARANCE_PX + 15.0 and not poly.contains(p):
            return np.clip(t, 40.0, 471.0)
        q = np.array(nearest_points(poly, p)[0].coords[0]) if not poly.contains(p) else np.asarray(s0[2:4])
        v = t - q
        nv = np.linalg.norm(v)
        v = v / nv if nv > 1e-9 else np.array([1.0, 0.0])
        t = t + 2.0 * v
    return np.clip(t, 40.0, 471.0)


def _decoy_target(s0, g_agent):
    p0 = s0[:2]
    t = p0 + (p0 - g_agent)
    if np.linalg.norm(t - g_agent) < 40.0:
        v = g_agent - p0
        t = p0 + np.array([-v[1], v[0]])
    return np.clip(t, 40.0, 471.0)


def generate(env, s0, goal, expert_actions) -> dict:
    """Returns {name: {'actions': (25,2), 'valid': bool, 'reason', 'variant', 'states': (26,7)}}."""
    s0 = np.asarray(s0, np.float64)
    goal = np.asarray(goal, np.float64)
    out = {}

    def fixed(name, acts, amax):
        acts = np.asarray(acts, np.float64)
        states = replay(env, s0, goal, acts)
        why = _check(states, acts, amax, None, s0)
        out[name] = {'actions': acts, 'states': states, 'valid': why is None, 'reason': why, 'variant': 0}

    def scripted(name, policies, kind):
        last = None
        for v, pol in enumerate(policies):
            acts, states = _run_closed_loop(env, s0, goal, pol)
            rep = replay(env, s0, goal, acts)
            if not np.array_equal(rep, states):
                last = 'open-loop replay differs'
                continue
            why = _check(states, acts, AMAX, kind, s0)
            if why is None:
                out[name] = {'actions': acts, 'states': states, 'valid': True, 'reason': None, 'variant': v}
                return
            last = why
        out[name] = {'actions': acts, 'states': states, 'valid': False, 'reason': last, 'variant': len(policies) - 1}

    exp = np.asarray(expert_actions, np.float64)
    fixed('C1_expert', exp, AMAX_EXPERT)
    fixed('C2_zero', np.zeros((STEPS, 2)), AMAX)

    def reach_policies(target):
        """Geometric (model-free) block-avoiding paths, shortest first: direct; one waypoint;
        two waypoints. Waypoints lie on a ring around the start-pose block; every segment
        must keep >= 20 px between the agent centre's path and the block (agent r = 15)."""
        from shapely.geometry import LineString
        poly = H.block_polygons(env, [s0[2], s0[3], s0[4]])
        p0 = np.asarray(s0[:2], np.float64)
        ring_r = float(np.sqrt(poly.area / np.pi)) + 70.0
        c = np.asarray(poly.centroid.coords[0])
        ring = [np.clip(c + ring_r * np.array([np.cos(a), np.sin(a)]), 40.0, 471.0)
                for a in np.linspace(0, 2 * np.pi, RING_N, endpoint=False)]

        def clear(a, b):
            return LineString([tuple(a), tuple(b)]).distance(poly) >= PATH_CLEARANCE_PX

        def length(pts):
            return sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip([p0] + pts[:-1], pts))
        paths = []
        if clear(p0, target):
            paths.append([target])
        for w in ring:
            if clear(p0, w) and clear(w, target):
                paths.append([w, target])
        for w1 in ring:
            for w2 in ring:
                if clear(p0, w1) and clear(w1, w2) and clear(w2, target):
                    paths.append([w1, w2, target])
        paths.sort(key=length)
        if not paths:   # start too close to the block: fall back to straight line (validity check decides)
            paths = [[target]]
        return [_waypoint_policy([np.asarray(p, np.float64) for p in pts]) for pts in paths[:MAX_PATHS]]

    scripted('C3_agent_goal', reach_policies(_clear_target(env, s0, goal[:2])), 'agent_only')
    scripted('C4_agent_decoy', reach_policies(_clear_target(env, s0, _decoy_target(s0, goal[:2]))), 'agent_only')
    u = goal[2:4] - s0[2:4]
    if np.linalg.norm(u) < 1e-6:
        u = np.array([1.0, 0.0])
    D = max(float(np.linalg.norm(goal[2:4] - s0[2:4])), PUSH_MIN_PX + 5.0)
    scripted('C5_push_toward', [_push_policy(s0, u, R, sp, D) for R, sp in PUSH_VARIANTS], 'push')
    scripted('C6_push_away', [_push_policy(s0, -u, R, sp, D) for R, sp in PUSH_VARIANTS], 'push')
    scripted('C7_push_offset', [_push_policy(s0, u, 55.0, 0.4, D, lat) for lat in OFFSET_VARIANTS], 'push')
    fixed('C8_expert_rev', exp[::-1].copy(), AMAX_EXPERT)
    assert tuple(out) == NAMES
    return out
