r"""Lesion-based degeneracy score, defined identically for transformers and circuits.

For a performance measure f (here the IOI logit difference) and two
structurally disjoint sets of elements A and B, let the lesion deficits be
Delta_X = f(intact) - f(X lesioned).  The lesion synergy

    D(A, B) = [Delta_{A u B} - Delta_A - Delta_B] / f(intact)

is positive when the joint lesion costs more than the two single lesions
combined: each set partly covers for the other's loss, which is the operational
signature of degeneracy in the multiple-lesion framework (Price & Friston, 2002;
Noppeney, Friston & Price, 2004).  D = 0 means the two sets contribute
additively; D < 0 means the deficits overlap or saturate.  Because D only needs
a lesion operator and a scalar performance measure, the same function applies
to the spiking cortical model (lesion = silencing a neuron cluster, f = readout
accuracy or trajectory error).

Comparing D with LayerNorm free versus clamped (``freeze="all"``) measures how
much of the degeneracy is expressed through normalization-mediated gain
changes rather than through dedicated backup pathways.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Sequence

import numpy as np
import torch

from .selfrepair import Head, ablated_logit_diff


def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


@torch.no_grad()
def lesion_synergy(model, ds, A: Sequence[Head], B: Sequence[Head], clean_ld: torch.Tensor,
                   corrupt_cache, clean_cache=None, method: str = "resample",
                   freeze: str | None = None, _cache: dict | None = None) -> dict:
    """Lesion synergy D(A, B) with per-prompt bootstrap CI."""
    def f(heads):
        key = (tuple(sorted(heads)), freeze, method)
        if _cache is not None and key in _cache:
            return _cache[key]
        val = ablated_logit_diff(model, ds, heads, corrupt_cache, clean_cache, method, freeze)
        if _cache is not None:
            _cache[key] = val
        return val

    A, B = list(A), list(B)
    if set(A) & set(B):
        raise ValueError("A and B must be disjoint")
    fA, fB, fAB = f(A), f(B), f(A + B)
    f0 = clean_ld.mean()
    if f0.abs() < 0.5:
        warnings.warn(f"intact performance f0={float(f0):.3f} is near zero; D is unstable")
    dA, dB, dAB = clean_ld - fA, clean_ld - fB, clean_ld - fAB
    per_prompt = ((dAB - dA - dB) / f0).cpu().numpy()
    lo, hi = bootstrap_ci(per_prompt)
    return dict(
        freeze=freeze or "none",
        f0=float(f0),
        retained_A=float(fA.mean() / f0),
        retained_B=float(fB.mean() / f0),
        retained_AB=float(fAB.mean() / f0),
        D=float(per_prompt.mean()),
        D_ci=(lo, hi),
        _per_prompt=per_prompt,  # for paired comparisons; drop before saving
    )


@torch.no_grad()
def pairwise_synergy(model, ds, heads: Sequence[Head], clean_ld, corrupt_cache,
                     clean_cache=None, method: str = "resample",
                     freeze: str | None = None) -> np.ndarray:
    """Matrix of D({i}, {j}) over single heads (diagonal = NaN)."""
    n = len(heads)
    M = np.full((n, n), np.nan)
    memo: dict = {}
    for i, j in itertools.combinations(range(n), 2):
        r = lesion_synergy(model, ds, [heads[i]], [heads[j]], clean_ld, corrupt_cache,
                           clean_cache, method, freeze, _cache=memo)
        M[i, j] = M[j, i] = r["D"]
    return M
