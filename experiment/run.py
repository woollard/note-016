"""Re-execute parts of the original experiment with the original harness, writing only under runs/ (NEW wrapper).

Needs the simulator/model environment (README.md, "Simulator and model setup"). Model subcommands also need
the checkpoint and low-dim file (experiment/setup_upstream.py). Every subcommand writes runs/<name>/ and an
execution.json, and compares what it produced with the frozen records; frozen files are never written.

  python experiment/run.py families                     # C: rebuild all family lists from the dataset; compare
  python experiment/run.py candidates [--families ...]  # C: regenerate candidates (simulator only); compare
  python experiment/run.py replay [--families ...]      # D: re-execute frozen candidates; byte-compare states
  python experiment/run.py smoke                        # E: score one confirmatory family (episode 8859); compare
  python experiment/run.py score --families ...         # E: score chosen confirmatory families; compare
  python experiment/run.py native-objective [--families ...]  # F: native planning cost vs decomposed cost
  python experiment/run.py calibration --confirm-calibration-rerun   # H: original calibration runner, all K1-K7
  python experiment/run.py full --confirm-full-rerun    # K: original confirmatory runner + frozen analysis

Families are named by dataset episode id (e.g. 8859). Model scoring uses the frozen dataset goal frame stored
in results/n16-v1/ep*.npz for the S8 variant, except `full`, which (like the original runner) reads the 96
goal frames from the Hugging Face dataset.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import common as Cm  # noqa: E402

EXAMPLE_EPISODE = 8859


def _env_info():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for m in ("numpy", "torch", "transformers", "pymunk", "stable_worldmodel"):
        try:
            import importlib.metadata as md
            info[m] = md.version({"stable_worldmodel": "stable-worldmodel"}.get(m, m))
        except Exception:
            info[m] = None
    return info


def _write(out: Path, name: str, result: dict, t0: float):
    result = {"workflow": name, "date": time.strftime("%Y-%m-%d"), "seconds": round(time.time() - t0, 1),
              "environment": _env_info(), **result}
    (out / "execution.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("environment", "families_detail")}, indent=1, default=float))
    return result


def _families(selection):
    fams = Cm.confirmatory_families()
    if not selection:
        return fams
    by = {f["episode"]: f for f in fams}
    bad = [e for e in selection if e not in by]
    if bad:
        sys.exit(f"not confirmatory episodes: {bad}; see freeze/confirmatory_final.json")
    return [by[e] for e in selection]


def cmd_families(a):
    import numpy as np
    import lewm_harness as H
    from n16 import states as S
    t0, out = time.time(), Cm.output_dir("families", fresh=True)
    env = H.make_env()
    env.reset(seed=0)
    sets = S.build_sets(np.load(H.LOWDIM), env)
    (out / "families.json").write_text(json.dumps(sets, indent=1))
    same_bytes = (out / "families.json").read_bytes() == (ROOT / "freeze/families.json").read_bytes()
    frozen = Cm.load_json(ROOT / "freeze/families.json")
    res = {"sizes": {k: len(v) for k, v in sets.items() if k != "meta"},
           "equal_to_frozen": json.loads(json.dumps(sets)) == frozen, "byte_identical_to_frozen": same_bytes}
    _write(out, "families", res, t0)
    return res["equal_to_frozen"]


def cmd_candidates(a):
    import numpy as np
    import lewm_harness as H
    from n16 import candidates as C
    t0, out = time.time(), Cm.output_dir("candidates", fresh=True)
    act = np.load(H.LOWDIM)["action"].astype(np.float64)
    env = H.make_env()
    env.reset(seed=0)
    detail, ok_all = [], True
    for f in _families(a.families):
        cands = C.generate(env, f["s0"], f["sg"], act[f["start_row"]:f["start_row"] + 25])
        z = np.load(ROOT / "freeze/candidates" / f"ep{f['episode']:05d}.npz")
        row = {"episode": f["episode"]}
        for i, n in enumerate(C.NAMES):
            same = (cands[n]["actions"].tobytes() == z[f"{n}__actions"].tobytes()
                    and cands[n]["states"].tobytes() == z[f"{n}__states"].tobytes()
                    and cands[n]["valid"] == bool(z["valid"][i]) and cands[n]["variant"] == int(z["variant"][i]))
            row[n] = same
            ok_all &= same
        detail.append(row)
        np.savez_compressed(out / f"ep{f['episode']:05d}.npz",
                            **{f"{n}__actions": c["actions"] for n, c in cands.items()},
                            **{f"{n}__states": c["states"] for n, c in cands.items()})
    res = {"families": len(detail), "candidates_compared": 8 * len(detail),
           "all_identical_to_frozen": ok_all, "families_detail": detail}
    _write(out, "candidates", res, t0)
    return ok_all


def cmd_replay(a):
    import numpy as np
    import lewm_harness as H
    from n16 import candidates as C
    from n16 import metrics as M
    t0, out = time.time(), Cm.output_dir("replay", fresh=True)
    env = H.make_env()
    env.reset(seed=0)
    n_same = n = 0
    succ_ok = True
    rows = []
    for f in _families(a.families):
        z = np.load(ROOT / "freeze/candidates" / f"ep{f['episode']:05d}.npz")
        states = {}
        for i, name in enumerate(C.NAMES):
            st = C.replay(env, f["s0"], f["sg"], z[f"{name}__actions"])
            states[f"{name}__states"] = st
            same = st.tobytes() == z[f"{name}__states"].tobytes()
            n += 1
            n_same += same
            ph = M.physical(f["sg"], st[-1])
            succ_ok &= (ph["d_native"] < 1) == ph["success_native"]
            rows.append({"episode": f["episode"], "candidate": name, "byte_identical": same,
                         "d_native": ph["d_native"], "success_native": ph["success_native"]})
        np.savez_compressed(out / f"ep{f['episode']:05d}.npz", **states)
    res = {"candidates_replayed": n, "byte_identical": n_same, "dnative_iff_success": succ_ok,
           "comparison": "terminal and intermediate states (26 x 7 float64) of every candidate vs freeze/candidates/ep*.npz"}
    (out / "replay.json").write_text(json.dumps(rows, indent=1))
    _write(out, "replay", res, t0)
    return n_same == n and succ_ok


def _score(families, out):
    """Score confirmatory families with the original record_family (harness/run_calibration.py), using the frozen
    candidates (as harness/run_confirmatory.py loads them) and the dataset goal frame stored in the frozen record.
    Compares the whole record and every stored array with the frozen ones."""
    import numpy as np
    import torch
    import lewm_harness as H
    from run_calibration import record_family
    from run_confirmatory import load_frozen
    torch.manual_seed(0)
    torch.set_num_threads(4)
    env = H.make_env()
    env.reset(seed=0)
    model, scaler = H.build_model("cpu"), H.ActionScaler()
    frozen = {r["episode"]: r for r in Cm.load_json(Cm.FROZEN_RECORDS / "families.json")}
    rows, all_equal = [], True
    for f in families:
        zo = np.load(Cm.FROZEN_RECORDS / f"ep{f['episode']:05d}.npz")
        rec = record_family(model, scaler, env, f, load_frozen(f["episode"]), "confirmatory", zo["ds_goal_frame"], out)
        rec = json.loads(json.dumps(rec, default=float))
        zn = np.load(out / f"ep{f['episode']:05d}.npz")
        row = {"episode": f["episode"],
               "record_equal_to_frozen": rec == frozen[f["episode"]],
               "arrays_bitwise_equal_to_frozen": set(zn.files) == set(zo.files) and all(zn[k].tobytes() == zo[k].tobytes() for k in zo.files),
               "resim_byte_identical": rec["resim_byte_identical"],
               "goal_emb_native_matches": rec["goal_emb_native_matches"],
               "cost_rel_err_max": rec["cost_rel_err_max"],
               "block_speed_after_reset": rec["block_speed_after_reset"]}
        all_equal &= row["record_equal_to_frozen"] and row["arrays_bitwise_equal_to_frozen"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "families.json").write_text(json.dumps([r["episode"] for r in rows]))
    return rows, all_equal


def cmd_score(a, name="score", families=None):
    t0, out = time.time(), Cm.output_dir(name, fresh=True)
    rows, ok = _score(families or _families(a.families), out)
    _write(out, name, {"families": len(rows), "all_equal_to_frozen": ok,
                       "goal_frame": "dataset goal frame as stored in the frozen record (results/n16-v1/ep*.npz)",
                       "families_detail": rows}, t0)
    return ok


def cmd_smoke(a):
    return cmd_score(a, "smoke", _families([EXAMPLE_EPISODE]))


def cmd_native(a):
    """Native planning objective (stable-worldmodel ShootingCostEvaluator + GoalMSE, unmodified; harness
    native_cost) against the separately computed ||z_pred[-1] - z_goal||^2, and the native goal embedding against
    a separate encoding of the goal frame, as recorded by the original integrity checks."""
    t0, out = time.time(), Cm.output_dir("native-objective", fresh=True)
    rows, _ = _score(_families(a.families), out)
    worst = max(r["cost_rel_err_max"] for r in rows)
    ok = worst <= 1e-5 and all(r["goal_emb_native_matches"] and r["resim_byte_identical"] for r in rows)
    res = {"families": len(rows), "worst_relative_difference": worst, "original_criterion": "relative error <= 1e-5 (K1)",
           "exactly_equal_everywhere": worst == 0.0,
           "goal_embedding_matches_everywhere": all(r["goal_emb_native_matches"] for r in rows),
           "families_detail": rows}
    _write(out, "native-objective", res, t0)
    return ok


def cmd_calibration(a):
    if not a.confirm_calibration_rerun:
        sys.exit("re-running calibration regenerates 128 candidates and scores them (about 1 min CPU plus 16 dataset "
                 "frames from Hugging Face); pass --confirm-calibration-rerun")
    import run_calibration
    t0 = time.time()
    out = Cm.output_dir("calibration", fresh=True)
    run_calibration.main("calibration", str(out.relative_to(ROOT)))
    new = Cm.load_json(out / "summary.json")
    old = Cm.load_json(ROOT / "calib/v1/summary.json")
    rec_new, rec_old = Cm.load_json(out / "families.json"), Cm.load_json(ROOT / "calib/v1/families.json")
    res = {"criteria_pass": new["criteria_pass"], "all_pass": new["all_pass"],
           "criteria_equal_to_frozen": new["criteria_pass"] == old["criteria_pass"],
           "records_equal_to_frozen": rec_new == rec_old,
           "families_json_byte_identical": (out / "families.json").read_bytes() == (ROOT / "calib/v1/families.json").read_bytes()}
    _write(out, "calibration", res, t0)
    return res["records_equal_to_frozen"]


def cmd_full(a):
    if not a.confirm_full_rerun:
        sys.exit("the full rerun replays and scores all 96 confirmatory families with the original runner (historically "
                 "about 4 min CPU on an Apple M2; it also reads 96 goal frames from Hugging Face); pass --confirm-full-rerun")
    import run_confirmatory
    import analyze
    t0 = time.time()
    out = Cm.output_dir("confirmatory-rerun", fresh=True)
    out.rmdir()  # the original runner creates the directory itself (exist_ok=False)
    run_confirmatory.main(str(out.relative_to(ROOT)))
    res_an = analyze.analyze(out)
    (out / "analysis.json").write_text(json.dumps(res_an, indent=1, default=float))
    rec_new, rec_old = Cm.load_json(out / "families.json"), Cm.load_json(Cm.FROZEN_RECORDS / "families.json")
    import numpy as np
    arrays_equal = True
    for r in rec_old:
        zn, zo = np.load(out / f"ep{r['episode']:05d}.npz"), np.load(Cm.FROZEN_RECORDS / f"ep{r['episode']:05d}.npz")
        arrays_equal &= set(zn.files) == set(zo.files) and all(zn[k].tobytes() == zo[k].tobytes() for k in zo.files)
    res = {"records_equal_to_frozen": rec_new == rec_old, "npz_arrays_bitwise_equal": arrays_equal,
           "families_json_byte_identical": (out / "families.json").read_bytes() == (Cm.FROZEN_RECORDS / "families.json").read_bytes(),
           "analysis_byte_identical": (out / "analysis.json").read_bytes() == Cm.FROZEN_ANALYSIS.read_bytes()}
    _write(out, "full", res, t0)
    return all(res.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("families", "candidates", "replay", "smoke", "score", "native-objective", "calibration", "full"):
        p = sub.add_parser(name)
        if name in ("candidates", "replay", "score", "native-objective"):
            p.add_argument("--families", type=int, nargs="*", help="dataset episode ids (default: all 96)")
        if name == "calibration":
            p.add_argument("--confirm-calibration-rerun", action="store_true")
        if name == "full":
            p.add_argument("--confirm-full-rerun", action="store_true")
    a = ap.parse_args()
    if a.cmd == "score" and not a.families:
        sys.exit("score: name families with --families (e.g. 8859 11507), or use `full`")
    sys.path.insert(0, str(ROOT / "harness"))
    fn = {"families": cmd_families, "candidates": cmd_candidates, "replay": cmd_replay, "smoke": cmd_smoke,
          "score": cmd_score, "native-objective": cmd_native, "calibration": cmd_calibration, "full": cmd_full}[a.cmd]
    ok = fn(a)
    print("ALL MATCH" if ok else "DIFFERENCES FOUND (see execution.json)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
