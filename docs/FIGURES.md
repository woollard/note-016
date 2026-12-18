# Note 16 — Proposed Figures (3-page note; two figures)

## Figure 1 — Instrument and one family (schematic plus example)

**Panel (a), left.** One confirmatory family, chosen by a pre-declared rule: the family whose primary A_s is the median, with ties broken by episode id.
- Top row: the start frame, the goal frame, and the eight t = 25 outcome frames (thumbnails labelled C1–C8).
- Below each thumbnail:
  - a bar for d_native, with the native-success threshold at 1 drawn as a dashed line;
  - a bar for C_enc;
  - a bar for C_pred.

**Panel (b), right.** The same family as three rank strips:

| Strip | Ordering |
|---|---|
| Physical | rank of d_native |
| Encoded | rank of C_enc |
| Predicted | rank of C_pred |

Lines connect each candidate across the strips. Crossing lines are the disagreements; colour them by attribution cell.

**Caption:** defines the three quantities and the 25-step horizon.

## Figure 2 — Agreement decomposition across families

**Panel (a).** Per-family A_s (C1 excluded; Amendment 1), shown as a dot strip plus mean and 95% CI, for three comparisons:
- d_native vs C_pred (primary);
- d_native vs C_enc;
- C_enc vs C_pred.

Add a chance line at 0.5. If there is space, draw each family's three values as a thin grey connecting line, to show the pairing.

**Panel (b).** A(w) for the agent weight w ∈ {0, 0.25, 0.5, 1, 2, 4}:
- log-ish x axis;
- CI band;
- w = 1 marked "native", w = 0 marked "block only".

**Panel (c)** (small, or a column in (a)). The candidate-set hierarchy for the primary comparison:
- C1-excluded (primary);
- all 8 candidates (prominent);
- C1+C8-excluded;
- the paired difference.

Each with its CI.

**Positive-control annotation:** C1 native success rate and its first-rank frequency under C_enc and C_pred.

**Inset or small table:**
- attribution cells (family-averaged proportions);
- regret;
- native success rate of the model-preferred candidate.

## Not shown as figures (table rows in the text)

- the dataset-goal-frame variant;
- the horizon curve S9;
- the sensitivity rows.

Style: colour-blind-safe palette, consistent with Notes 13 and 14. No dollar amounts in the note.
