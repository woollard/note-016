"""Print one confirmatory family: physical outcome, encoded and predicted cost, and the three rankings (NEW; numpy only).

  python examples/inspect_family.py            # episode 8859, the note's example family (pre-declared rule:
                                               # primary agreement closest to the median, ties by episode id)
  python examples/inspect_family.py 11507

Ranks are 1 = closest to the goal. Physical ties (|d_native difference| < 0.115) are not scored in agreement.
C1 (expert replay) is a positive control and is outside the primary candidate set.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import common as Cm  # noqa: E402


def main(ep: int):
    rec = {r["episode"]: r for r in Cm.load_json(Cm.FROZEN_RECORDS / "families.json")}
    if ep not in rec:
        sys.exit(f"{ep} is not a confirmatory episode")
    r = rec[ep]
    ana = Cm.load_json(Cm.FROZEN_ANALYSIS)
    per = next(p for p in ana["per_family"] if p["episode"] == ep)
    v = r["valid"]
    rank = lambda vals, x: 1 + sum(y < x for y in vals)  # noqa: E731  (ties share the best rank)
    dn = [r["phys"][c]["d_native"] for c in v]
    print(f"episode {ep}  start row {r['start_row']}  goal = dataset state 25 steps later")
    print(f"{'candidate':16s} {'d_native':>8s} {'goal?':>5s} {'C_enc':>9s} {'C_pred':>9s}  rank phys/enc/pred")
    for c in Cm.NAMES:
        if c not in v:
            print(f"{c:16s} invalid ({r['invalid'].get(c) or 'see freeze/confirmatory_final.json'}); not scored")
            continue
        p = r["phys"][c]
        print(f"{c:16s} {p['d_native']:8.3f} {('yes' if p['success_native'] else 'no'):>5s} {r['C_enc'][c]:9.2f} "
              f"{r['C_pred'][c]:9.2f}  {rank(dn, p['d_native'])}/{rank(list(r['C_enc'].values()), r['C_enc'][c])}/"
              f"{rank(list(r['C_pred'].values()), r['C_pred'][c])}")
    a = per["noC1"]
    print(f"\nprimary set (C1 excluded): agreement A = {a['A']:.3f} over {a['retained']} pairs that are not physical ties")
    print(f"  physical vs encoded S1 = {a['S1']:.3f}; encoded vs predicted S2 = {a['S2']:.3f}")
    print("ranking agreement is about ordering candidates, not about reaching the goal")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8859)
