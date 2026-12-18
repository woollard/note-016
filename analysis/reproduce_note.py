"""Workflow A: reproduce every reported Note 16 value offline from the frozen records (NEW wrapper).

  python analysis/reproduce_note.py                 # writes runs/reproduce/, prints a report, exit 0 if all match
  python analysis/reproduce_note.py --records DIR   # analyse another record directory (e.g. runs/confirmatory-rerun)

Steps
 1. Runs the ORIGINAL frozen analysis (harness/analyze.py, unchanged) on results/n16-v1/ and compares the output
    with results/n16-v1-analysis/analysis.json byte for byte.
 2. Rebuilds results/summary_stats.json and results/figure-data/*.csv from that analysis and the records, and
    compares them byte for byte. The original step was part of the handoff builder (handoff/build_handoff.py at tag
    handoff-final-r2), which also wrote the manuscript package and is not published; the functions below repeat its
    figure-data and summary steps line for line.
 3. Compares the reproduced values with the values printed in the note (analysis/note16_reported.json) at the
    note's printed precision, and checks the reporting identities the note relies on.
Needs numpy only. No model, simulator, dataset or network.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as Cm  # noqa: E402

WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
CELLS = ("both_ok", "enc_wrong_pred_ok", "enc_ok_pred_wrong", "both_wrong")


def _csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def summary_stats(ana: dict) -> dict:
    """As handoff/build_handoff.py summary() at handoff-final-r2 (its title string is the working title it carried)."""
    s = {"note": 16, "title": "Knowing What Matters: Physical Task Progress in a Joint-Embedding Predictive World Model",
         "n_families": ana["n_families"], "n_included": ana["n_included"], "excluded_episodes": ana["excluded_episodes"],
         "primary_definition": "mean over families of within-family pairwise agreement A(d_native, C_pred), candidates C2-C8",
         "primary": ana["primary"], "all_minus_primary": ana["all_minus_primary"],
         "positive_control_C1": ana["positive_control_C1"], "S9_horizon_median": ana["S9_horizon_median"], "sets": {}}
    for t in ("noC1", "all", "noC1C8"):
        o = ana[t]
        s["sets"][t] = {k: o[k] for k in ("A", "S1", "S2", "rev", "regret", "S8", "w0.0", "w1_minus_w0", "S1_minus_A",
                                         "S2_minus_A", "regret_within_tau_frac", "pick_success_rate", "any_success_rate",
                                         "attribution_counts_pooled", "retained_pairs_total", "pairs_total")}
        s["sets"][t]["agent_weight_sweep"] = {str(w): o[f"w{w}"] for w in WEIGHTS}
        s["sets"][t]["attribution_family_mean"] = {k: o[f"att_{k}"] for k in CELLS}
        s["sets"][t]["sensitivity"] = {k: o[k] for k in ("sens_hypot", "sens_ang_x0.5", "sens_ang_x2", "sens_agent_only",
                                                         "sens_block_pos_only")}
    return s


def figure_data(ana: dict, rec: list, out: Path) -> dict:
    """As handoff/build_handoff.py figure_data() at handoff-final-r2."""
    per = ana["per_family"]
    med = float(np.median([p["noC1"]["A"] for p in per]))
    ex = min(per, key=lambda p: (abs(p["noC1"]["A"] - med), p["episode"]))  # pre-declared: closest to median, ties by id
    r = next(x for x in rec if x["episode"] == ex["episode"])
    v = r["valid"]
    rank = lambda vals, i: 1 + sum(x < vals[i] for x in vals)  # noqa: E731
    dn = [r["phys"][n]["d_native"] for n in v]
    ce = [r["C_enc"][n] for n in v]
    cp = [r["C_pred"][n] for n in v]
    _csv(out / "fig1_example_family.csv",
         ["episode", "candidate", "valid", "d_native", "success_native", "d_block", "C_enc", "C_pred",
          "rank_phys", "rank_C_enc", "rank_C_pred", "in_primary_set"],
         [[ex["episode"], n, True, r["phys"][n]["d_native"], r["phys"][n]["success_native"], r["phys"][n]["d_block"],
           r["C_enc"][n], r["C_pred"][n], rank(dn, i), rank(ce, i), rank(cp, i), n != "C1_expert"]
          for i, n in enumerate(v)] + [[ex["episode"], n, False, "", "", "", "", "", "", "", "", ""] for n in Cm.NAMES if n not in v])
    _csv(out / "fig2a_per_family_agreement.csv",
         ["episode", "A_primary_noC1", "S1_enc_vs_phys_noC1", "S2_pred_vs_enc_noC1", "A_all8", "A_noC1C8",
          "A_block_only_noC1", "retained_pairs_noC1", "K_valid"],
         [[p["episode"], p["noC1"]["A"], p["noC1"]["S1"], p["noC1"]["S2"], p["all"]["A"], p["noC1C8"]["A"],
           p["noC1"]["w0.0"], p["noC1"]["retained"], len(p["valid"])] for p in per])
    _csv(out / "fig2b_agent_weight_sweep.csv", ["candidate_set", "agent_weight_w", "A_mean", "ci_lo", "ci_hi"],
         [[t, w, ana[t][f"w{w}"]["mean"], ana[t][f"w{w}"]["ci_lo"], ana[t][f"w{w}"]["ci_hi"]]
          for t in ("noC1", "all", "noC1C8") for w in WEIGHTS])
    rows = [[t, lab, ana[t][k]["mean"], ana[t][k]["ci_lo"], ana[t][k]["ci_hi"]] for t in ("noC1", "all", "noC1C8")
            for k, lab in (("A", "phys_vs_pred"), ("S1", "phys_vs_enc"), ("S2", "enc_vs_pred"))]
    d = ana["all_minus_primary"]
    rows.append(["all_minus_noC1", "phys_vs_pred_paired_difference", d["mean"], d["ci_lo"], d["ci_hi"]])
    _csv(out / "fig2c_candidate_sets.csv", ["candidate_set", "comparison", "mean", "ci_lo", "ci_hi"], rows)
    _csv(out / "fig2_inset_attribution.csv", ["candidate_set", "cell", "family_mean_prop", "ci_lo", "ci_hi", "pooled_pair_count"],
         [[t, k, ana[t][f"att_{k}"]["mean"], ana[t][f"att_{k}"]["ci_lo"], ana[t][f"att_{k}"]["ci_hi"],
           ana[t]["attribution_counts_pooled"][k]] for t in ("noC1", "all", "noC1C8") for k in CELLS])
    pc = ana["positive_control_C1"]
    _csv(out / "positive_control_C1_ranks.csv", ["rank", "n_families_C_pred", "n_families_C_enc"],
         [[k, pc["rank_C_pred_counts"][str(k)], pc["rank_C_enc_counts"][str(k)]] for k in range(1, 9)])
    h, iq = ana["S9_horizon_median"], ana["S9_horizon_iqr"]
    _csv(out / "S9_horizon.csv", ["block", "env_step", "median_sq_err", "q25", "q75"],
         [[b, 5 * b, h[b], iq[0][b], iq[1][b]] for b in range(len(h))])
    rows = []
    for n in Cm.NAMES:  # descriptive tabulation, not a frozen endpoint
        vals = [x for x in rec if n in x["valid"]]
        rows.append([n, len(vals), sum(x["phys"][n]["success_native"] for x in vals),
                     float(np.median([x["phys"][n]["d_native"] for x in vals])),
                     float(np.median([x["phys"][n]["agent_pos_err"] for x in vals])),
                     float(np.median([x["phys"][n]["block_pos_err"] for x in vals]))])
    _csv(out / "descriptive_candidate_outcomes.csv",
         ["candidate", "n_valid", "n_native_success", "median_d_native", "median_agent_err_px", "median_block_err_px"], rows)
    return {"example_episode": ex["episode"], "median_primary_A": med, "example_A": ex["noC1"]["A"]}


def _get(ana, key):
    if key == "min_nonzero_weight":
        return min(ana["noC1"][f"w{w}"]["mean"] for w in WEIGHTS if w > 0)
    if key == "max_nonzero_weight":
        return max(ana["noC1"][f"w{w}"]["mean"] for w in WEIGHTS if w > 0)
    o = ana
    for part in key.split(".") if not key.startswith(("noC1.w", "all.w", "noC1C8.w")) else [key.split(".", 1)[0], key.split(".", 1)[1]]:
        o = o[part]
    return o


def compare_with_note(ana: dict, rec: list, fig: dict) -> list:
    rep = Cm.load_json(Path(__file__).resolve().parent / "note16_reported.json")
    rows = []
    for v in rep["values"]:
        got = _get(ana, v["key"])
        trip = [got["mean"], got["ci_lo"], got["ci_hi"]] if isinstance(got, dict) else [got]
        scale = 100.0 if v.get("percent") else 1.0
        rounded = [round(x * scale, v["decimals"]) for x in trip]
        printed = v["printed"] if isinstance(v["printed"], list) else [v["printed"]]
        rows.append({"name": v["name"], "reproduced": trip, "rounded": rounded, "printed": printed,
                     "match": len(rounded) == len(printed) and all(abs(a - b) < 1e-9 for a, b in zip(rounded, printed))})
    pc = ana["positive_control_C1"]
    n = ana["n_families"]
    counts = {"expert replay reaches the native goal": f"{round(pc['success_rate'] * pc['n'])}/{pc['n']}",
              "expert replay ranked first by encoded cost": f"{pc['rank_C_enc_counts']['1']}/{n}",
              "expert replay ranked first by predicted cost": f"{pc['rank_C_pred_counts']['1']}/{n}"}
    for c in rep["counts"]:
        rows.append({"name": c["name"], "reproduced": counts[c["name"]], "printed": c["printed"],
                     "match": counts[c["name"]] == c["printed"]})
    n_invalid = sum(len(r["invalid"]) for r in rec)
    for name, got, printed in (("confirmatory families", n, rep["n_confirmatory_families"]),
                               ("families excluded", len(ana["excluded_episodes"]), rep["n_excluded_families"]),
                               ("invalid candidates", n_invalid, rep["n_invalid_candidates"]),
                               ("example family (episode)", fig["example_episode"], rep["example_episode"]),
                               ("bootstrap resamples", ana["bootstrap"]["B"], rep["bootstrap_resamples"])):
        rows.append({"name": name, "reproduced": got, "printed": printed, "match": got == printed})
    return rows


def identities(ana: dict, rec: list) -> list:
    """Reporting identities checked, never assumed."""
    out = []
    lt = sum(r["agree"]["primary_dnative_vs_pred"]["latent_ties"] for r in rec)
    lt_all = sum(r["agree"][k]["latent_ties"] for r in rec for k in ("primary_dnative_vs_pred", "dnative_vs_enc", "enc_vs_pred"))
    for t in ("noC1", "all", "noC1C8"):
        d = abs(ana[t]["rev"]["mean"] - (1 - ana[t]["A"]["mean"]))
        out.append({"check": f"{t}: strict reversal rate equals 1 - A (holds only without latent ties)",
                    "latent_ties_all_candidates": lt_all, "abs_difference": d, "ok": d < 1e-12 if lt_all == 0 else None})
    w1 = ana["noC1"]["w1.0"]
    out.append({"check": "agent weight 1 reproduces the primary exactly (mean and CI)",
                "ok": all(w1[k] == ana["noC1"]["A"][k] for k in ("mean", "ci_lo", "ci_hi"))})
    cells = ana["noC1"]["attribution_counts_pooled"]
    out.append({"check": "attribution cells cover every retained pair without a latent tie (noC1)",
                "cells_total": sum(cells.values()), "retained_pairs_total": ana["noC1"]["retained_pairs_total"],
                "ok": sum(cells.values()) == ana["noC1"]["retained_pairs_total"] if lt == 0 else None})
    out.append({"check": "integrity: native cost equals decomposed cost exactly in every family",
                "max_relative_difference": max(r["cost_rel_err_max"] for r in rec),
                "ok": max(r["cost_rel_err_max"] for r in rec) == 0.0})
    out.append({"check": "integrity: re-simulation byte-identical, goal embedding matches, block at rest after reset",
                "ok": all(r["resim_byte_identical"] and r["goal_emb_native_matches"] and r["block_speed_after_reset"] == 0.0 for r in rec)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, default=Cm.FROZEN_RECORDS)
    ap.add_argument("--out", default="reproduce")
    a = ap.parse_args()
    analyze, = Cm.import_offline("analyze")
    out = Cm.output_dir(a.out, fresh=True)
    ana = analyze.analyze(a.records)
    (out / "analysis.json").write_text(json.dumps(ana, indent=1, default=float))  # as harness/analyze.py __main__ writes it
    ana = Cm.load_json(out / "analysis.json")
    rec = Cm.load_json(Path(a.records) / "families.json")
    (out / "summary_stats.json").write_text(json.dumps(summary_stats(ana), indent=1))
    fig = figure_data(ana, rec, out / "figure-data")

    byte = {"analysis.json": (out / "analysis.json").read_bytes() == Cm.FROZEN_ANALYSIS.read_bytes(),
            "summary_stats.json": (out / "summary_stats.json").read_bytes() == (Cm.ROOT / "results/summary_stats.json").read_bytes()}
    for f in sorted((Cm.ROOT / "results/figure-data").glob("*.csv")):
        byte[f"figure-data/{f.name}"] = (out / "figure-data" / f.name).read_bytes() == f.read_bytes()
    note = compare_with_note(ana, rec, fig)
    ids = identities(ana, rec)
    report = {"records": str(Path(a.records).resolve().relative_to(Cm.ROOT)) if Path(a.records).resolve().is_relative_to(Cm.ROOT) else str(a.records),
              "byte_identical_to_frozen": byte, "example_family": fig, "note_values": note, "identities": ids}
    report["all_match"] = all(byte.values()) and all(r["match"] for r in note) and all(i["ok"] is not False for i in ids)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")

    for k, v in byte.items():
        print(f"{'IDENTICAL' if v else 'DIFFERS  '}  {k}")
    for r in note:
        print(f"{'match' if r['match'] else 'DIFF '}  {r['name']}: {r.get('rounded', r['reproduced'])} (note: {r['printed']})")
    for i in ids:
        print(f"{ {True: 'ok   ', False: 'FAIL ', None: 'n/a  '}[i['ok']]}  {i['check']}")
    print(f"\nexample family: episode {fig['example_episode']} (A = {fig['example_A']:.4f}; median {fig['median_primary_A']:.4f})")
    print("ALL MATCH" if report["all_match"] else "DIFFERENCES FOUND", f"-> {out.relative_to(Cm.ROOT)}/report.json")
    sys.exit(0 if report["all_match"] else 1)


if __name__ == "__main__":
    main()
