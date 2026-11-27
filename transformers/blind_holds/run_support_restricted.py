"""Sensitivity analysis: clean-negative target heads with common support.

Same CLI, datasets, interventions and scoring as run_blind_holds.py.
Target selection differs: the lexicographically most-negative feasible
target set admitting a full disjoint exact-layer, negative-sign caliper
match on clean calibration. Outputs must have a SEPARATE --out directory.
No lesioned or held-out outcomes enter selection.
"""
from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import run_blind_holds as protocol


def support_restricted_groups(clean_mean, n_lesion=3, n_suppressors=2,
                              relative_caliper=.25, absolute_caliper=.02,
                              layer_seed=1729):
    """Select the strongest feasible target set and a minimum-distance disjoint match."""
    scores = np.asarray(clean_mean, dtype=float)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite layer-by-head array")
    heads = list(np.ndindex(scores.shape))
    positive = sorted((h for h in heads if scores[h]>0), key=lambda h:(-scores[h], h))
    if len(positive) < n_lesion:
        raise ValueError("Not enough strictly positive clean heads for the designated lesion")
    a = positive[:n_lesion]
    first = min(h[0] for h in a)
    negative = sorted((h for h in heads if h[0]>first and h not in a and scores[h]<0),
                      key=lambda h:(scores[h],h))
    negsets = {}
    for h in negative:
        negsets.setdefault(h[0],[]).append(h)
    radius = {h:max(absolute_caliper, relative_caliper*abs(scores[h])) for h in negative}
    possible = {h:[c for c in negsets[h[0]] if c!=h and abs(scores[c]-scores[h])<=radius[h]]
                for h in negative}
    rank = {h:i+1 for i,h in enumerate(negative)}

    def describe(h):
        return {"head":protocol.head_key(h), "layer": h[0], "index": h[1],
                "calibration_clean_direct_effect": float(scores[h])}

    matched = None
    eligible = [h for h in negative if possible[h]]
    for targets in itertools.combinations(eligible,n_suppressors):
        controls = sorted({c for h in targets for c in possible[h]}.difference(targets))
        if len(controls)<n_suppressors:
            continue
        cost = np.full((n_suppressors,len(controls)), float(n_suppressors+1))
        control_index = {c:i for i,c in enumerate(controls)}
        for i,h in enumerate(targets):
            for c in possible[h]:
                if c in control_index:
                    gap = abs(scores[c]-scores[h])
                    cost[i,control_index[c]] = gap/radius[h] if radius[h]>0 else 0.
        rows, cols = linear_sum_assignment(cost)
        if len(rows)==n_suppressors and all(cost[i,j]<=1 for i,j in zip(rows,cols)):
            paired = {targets[i]:controls[j] for i,j in zip(rows,cols)}
            matched = list(targets), [paired[h] for h in targets]
            break

    group = {"A": a}
    diagnostic = []
    if matched is not None:
        s, c = matched
        group.update(suppressor=s, strict_control=c)
        for target, control in zip(s,c):
            diagnostic.append({
                **describe(target),
                "negative_rank": rank[target],
                "magnitude_caliper": radius[target],
                "matched_control": {**describe(control), "negative_rank":rank[control]},
                "absolute_gap": float(abs(scores[target]-scores[control])),
                "negative_same_layer_caliper_candidates": [describe(other) for other in possible[target]],
            })
    return group, {
        "selection_protocol": "support-restricted sensitivity (lexicographic strongest fully matchable targets)",
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "A": [describe(h) for h in a],
        "groups": {k:[describe(h) for h in g] for k,g in group.items() if k!="A"},
        "fully_negative_eligible_count": len(negative),
        "individually_matchable_negative_count": len(eligible),
        "strict_common_support": matched is not None,
        "strict_matched_count": n_suppressors if matched is not None else 0,
        "heads": diagnostic,
    }


def main():
    protocol.select_groups = support_restricted_groups
    protocol.main()


if __name__ == "__main__":
    main()
