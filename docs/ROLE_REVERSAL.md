# Role-reversal / voice / negation / scope evaluation — EXPLORATORY, NOT HUMAN-VALIDATED, ITEMS NOT DISTRIBUTED

**The 480 constructed items used in the original study are not part of this repository**: their authorship and redistribution rights have not been confirmed, so they are excluded
from the public tree and from its Git history. Only aggregate metrics are kept, in `results/reference/role_reversal_exploratory_items_not_distributed.json`, as **reference numbers that cannot
be re-derived from this repository**. The code (`src/bilge_bench/roles.py`, `experiments/run_role_reversal.py`) works on *your own* items: a JSON Lines file (default `data/role_reversal/items.jsonl`, git-ignored)
with non-empty string fields `query`, `positive`, `negative`; `positive` should keep the participants' roles of `query` (e.g. a case-marked word-order scramble or an active/passive alternation) and `negative`
should reverse the roles or negate the predicate.

Original study (for context): 480 units = 240 minimal pairs × 2 directions in six families (accusative, dative and ablative role reversal, active/passive, negation, focus-particle scope), generated automatically from
hand-written templates before any model output was computed; **no native-speaker validation exists.** Some intended relations may be genuinely ambiguous in Turkish (free word order, pro-drop, focus particles), so scores
describe that constructed set and are **not** accuracy against human gold labels. A blinded annotation protocol was drafted but **not executed** — do not describe these numbers as validated.
Metrics: *pair accuracy* = score(query, positive) > score(query, negative) with cosine or with the NLI probe's P(entailment); *negatives predicted entailment* = share of negatives for
which the probe's arg-max is "entailment". For role-reversal families the negative is usually *neutral* rather than contradiction, so a high rate is not a validated false-entailment rate.
A companion constructed retrieval test (role-pair retrieval, "D2") is documented as reference numbers in `results/reference/role_pair_retrieval_D2.json` (its code is not part of this repository).
