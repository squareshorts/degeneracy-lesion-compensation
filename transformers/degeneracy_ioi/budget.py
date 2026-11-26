r"""Interventional compensation budget for a group lesion.

Lesioning a set A lowers performance from f0 to f(A).  Without any downstream
response, the loss would equal A's direct-effect loss, giving the
no-compensation reference

    f_direct = f0 + sum_{h in A} dDE_h          (all downstream held at clean),

where dDE_h is the change in h's own direct effect at the clean LayerNorm scale
(under resample ablation h still writes the corrupt-prompt output).

Total compensation is C = f(A) - f_direct.  Each candidate mechanism X is then
removed by intervention while A stays lesioned:

    suppressors   hold the negative heads (e.g. 10.7, 11.10) at clean outputs
    backups       hold the backup heads at clean outputs
    layernorm     clamp every LayerNorm scale at its clean value

and its contribution is C_X = f(A) - f(A, X held).  Contributions are reported
in logits and as fractions of A's direct-effect loss f0 - f_direct, which stays
well defined when net compensation C is near zero (gains from one mechanism can
be cancelled by losses elsewhere downstream).  "other_downstream" is the part of
C left after the three mechanisms are held together.  Shares
need not sum to one because mechanisms interact; holding all three together,
and holding every downstream head and MLP (which must reproduce f_direct),
bound that interaction and verify the reference.
"""

from __future__ import annotations

import numpy as np
import torch

from .degeneracy import bootstrap_ci
from .selfrepair import (Head, ablation_hooks, freeze_ln_hooks, logit_diff_from_logits,
                         run_and_project)


def _hold_mlp_hooks(clean_cache, layers):
    hooks = []
    for l in layers:
        name = f"blocks.{l}.hook_mlp_out"
        val = clean_cache[name]
        hooks.append((name, lambda x, hook, val=val: val.clone()))
    return hooks


@torch.no_grad()
def _ld(model, ds, hooks):
    logits = model.run_with_hooks(ds.clean_tokens, fwd_hooks=hooks)
    return logit_diff_from_logits(logits, ds.end_pos, ds.io_tok, ds.s_tok)


def bootstrap_ratio_ci(num, den, n_boot=2000, alpha=0.05, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2))


@torch.no_grad()
def compensation_budget(model, ds, clean, corrupt_cache, A: list[Head],
                        suppressors: list[Head], backups: list[Head],
                        method: str = "resample") -> dict:
    cc = clean.cache
    lesion = ablation_hooks(A, corrupt_cache, method)
    hold = lambda heads: ablation_hooks(heads, cc, "resample") if heads else []  # noqa: E731
    first = min(l for l, _ in A)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    downstream = [(l, h) for l in range(first, L) for h in range(H) if (l, h) not in A]

    f0 = clean.logit_diff
    # Change in A's own direct effect under the lesion, at the clean LayerNorm scale.
    abl = run_and_project(model, ds.clean_tokens, ds.end_pos, ds.io_tok, ds.s_tok, lesion)
    dDE_A = sum((abl.proj_heads[:, l, h] - clean.proj_heads[:, l, h]) / clean.scale
                for l, h in A)
    f_direct = f0 + dDE_A  # A's direct effect changed, nothing downstream responds

    conds = {
        "lesion": lesion,
        "hold_suppressors": lesion + hold(suppressors),
        "hold_backups": lesion + hold(backups),
        "clamp_layernorm": lesion + freeze_ln_hooks(cc, "all"),
        "hold_all_three": lesion + hold(suppressors) + hold(backups) + freeze_ln_hooks(cc, "all"),
        "hold_all_downstream": (lesion + hold(downstream)
                                + _hold_mlp_hooks(cc, range(first, L))
                                + freeze_ln_hooks(cc, "all")),
    }
    f = {k: _ld(model, ds, v) for k, v in conds.items()}

    C = f["lesion"] - f_direct  # per-prompt total compensation
    loss = f0 - f_direct        # per-prompt direct-effect loss from lesioning A
    out = dict(
        A=A, suppressors=suppressors, backups=backups,
        f0=float(f0.mean()),
        f_direct=float(f_direct.mean()),
        f_lesion=float(f["lesion"].mean()),
        total_compensation=float(C.mean()),
        total_compensation_ci=bootstrap_ci(C.cpu().numpy()),
        direct_effect_loss=float(loss.mean()),
        net_compensation_over_loss=float(C.mean() / loss.mean()),
        net_compensation_over_loss_ci=bootstrap_ratio_ci(C.cpu().numpy(), loss.cpu().numpy()),
        check_hold_all_downstream_minus_direct=float((f["hold_all_downstream"] - f_direct).abs().max()),
        mechanisms={},
    )
    for k in ("hold_suppressors", "hold_backups", "clamp_layernorm", "hold_all_three"):
        Ck = (f["lesion"] - f[k]).cpu().numpy()
        out["mechanisms"][k] = dict(
            f=float(f[k].mean()),
            compensation_removed=float(Ck.mean()),
            share_of_total=float(Ck.mean() / C.mean().item()),
            share_ci=bootstrap_ratio_ci(Ck, C.cpu().numpy()),
            share_of_direct_loss=float(Ck.mean() / loss.mean().item()),
            share_of_direct_loss_ci=bootstrap_ratio_ci(Ck, loss.cpu().numpy()),
        )
    rest = (C - (f["lesion"] - f["hold_all_three"])).cpu().numpy()
    out["other_downstream"] = dict(
        logits=float(rest.mean()),
        share_of_direct_loss=float(rest.mean() / loss.mean().item()),
        share_of_direct_loss_ci=bootstrap_ratio_ci(rest, loss.cpu().numpy()),
    )
    return out
