"""List the candidate pairs whose physical and predicted orderings disagree, and where the disagreement arises
(NEW; numpy only). Uses the original attribution definition (harness/n16/metrics.py, imported offline).

  python examples/inspect_disagreement.py           # pooled cells over the primary set, then episode 8859 pairs
  python examples/inspect_disagreement.py 11507

Cells, for pairs that are not physical ties: both encoded and predicted cost order the pair as physics does;
the encoded cost is wrong but prediction corrects it; the encoded cost is right but prediction reverses it;
both are wrong. Equal pooled shares of the two middle cells do not mean prediction adds no disagreement: it
corrects some pairs and breaks others.
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import common as Cm  # noqa: E402


def main(ep: int):
    M, = Cm.import_offline("n16.metrics")
    rec = {r["episode"]: r for r in Cm.load_json(Cm.FROZEN_RECORDS / "families.json")}
    ana = Cm.load_json(Cm.FROZEN_ANALYSIS)
    print("pooled pair counts, primary set (C1 excluded):", ana["noC1"]["attribution_counts_pooled"])
    r = rec[ep]
    v = [c for c in r["valid"] if c != "C1_expert"]
    dn = {c: r["phys"][c]["d_native"] for c in v}
    print(f"\nepisode {ep}: pairs that are not physical ties (|d_native difference| >= {M.TAU_PHYS})")
    for a, b in itertools.combinations(v, 2):
        if abs(dn[a] - dn[b]) < M.TAU_PHYS:
            continue
        phys = dn[a] < dn[b]
        enc = r["C_enc"][a] < r["C_enc"][b]
        pred = r["C_pred"][a] < r["C_pred"][b]
        cell = {(True, True): "both agree", (False, True): "prediction corrects", (True, False): "prediction reverses",
                (False, False): "both disagree"}[(enc == phys, pred == phys)]
        print(f"  {Cm.SHORT[a]} vs {Cm.SHORT[b]}: physically closer {Cm.SHORT[a] if phys else Cm.SHORT[b]}; {cell}")
    print("\nper-family attribution recorded by the original run (all valid candidates, C1 included):", r["attribution"])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8859)
