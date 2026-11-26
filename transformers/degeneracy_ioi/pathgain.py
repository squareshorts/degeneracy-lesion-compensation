r"""Path gain from the lesioned heads A into the suppressor heads S (path patching).

The first-order theory predicts that suppressor release equals the gain of the
A -> S path: the change in S's direct effect when only S's inputs see A lesioned,
everything else clean, as a fraction of A's direct-effect loss L.  The ratio
-DE_S / DE_A from the intact run equals this gain only if S is driven by A alone.

For each suppressor head (l, h) the residual-stream input of that head alone
(query, key and value inputs) is shifted by A's change in output,
    delta = sum_{a in A, layer(a) < l} (z_a^lesioned - z_a^clean) W_O[a],
at every position.  Two controls:
    total  : shift by the full change of the residual stream at layer l in the
             lesioned run; must reproduce S's lesioned-run output exactly.
    none   : zero shift; must reproduce the clean run.
"""

from __future__ import annotations

import torch

from .selfrepair import ablation_hooks, answer_direction


def _head_out(model, z, l, h):
    return torch.einsum("bpe,em->bpm", z[:, :, h], model.W_O[l, h])


@torch.no_grad()
def _s_direct_effect(model, ds, z_by_layer, S, clean_scale, d):
    """Sum of S's direct effects at the clean final-LN scale (per prompt)."""
    idx = torch.arange(ds.end_pos.shape[0], device=ds.end_pos.device)
    tot = 0
    for l, h in S:
        o = _head_out(model, z_by_layer[l], l, h)[idx, ds.end_pos]
        o = o - o.mean(-1, keepdim=True)
        tot = tot + (o * d).sum(-1) / clean_scale
    return tot


@torch.no_grad()
def path_gain(model, ds, clean, corrupt_cache, A, S, method: str = "resample") -> dict:
    model.set_use_split_qkv_input(True)
    try:
        d, _ = answer_direction(model, ds.io_tok, ds.s_tok)
        cc = clean.cache
        sc = clean.scale
        L = sum((clean.head_direct_effect[:, l, h]) for l, h in A)  # clean DE of A

        # lesioned run: z of every layer and residual inputs
        names = {f"blocks.{l}.attn.hook_z" for l in range(model.cfg.n_layers)}
        names |= {f"blocks.{l}.hook_resid_pre" for l in range(model.cfg.n_layers)}
        with model.hooks(fwd_hooks=ablation_hooks(A, corrupt_cache, method)):
            _, les = model.run_with_cache(ds.clean_tokens, names_filter=lambda n: n in names)
        _, cl = model.run_with_cache(ds.clean_tokens, names_filter=lambda n: n in names)

        def run_patched(mode):
            z_new = {}
            for l, h in S:
                if mode == "path":
                    delta = 0
                    for la, ha in A:
                        if la < l:
                            delta = delta + _head_out(model, les[f"blocks.{la}.attn.hook_z"], la, ha) \
                                - _head_out(model, cl[f"blocks.{la}.attn.hook_z"], la, ha)
                    if isinstance(delta, int):
                        delta = torch.zeros_like(cl[f"blocks.{l}.hook_resid_pre"])
                elif mode == "total":
                    delta = les[f"blocks.{l}.hook_resid_pre"] - cl[f"blocks.{l}.hook_resid_pre"]
                else:
                    delta = torch.zeros_like(cl[f"blocks.{l}.hook_resid_pre"])

                def add(x, hook, h=h, delta=delta):
                    x[:, :, h] = x[:, :, h] + delta
                    return x
                hooks = [(f"blocks.{l}.hook_{q}_input", add) for q in ("q", "k", "v")]
                with model.hooks(fwd_hooks=hooks):
                    _, c2 = model.run_with_cache(
                        ds.clean_tokens, names_filter=lambda n, l=l: n == f"blocks.{l}.attn.hook_z")
                z_new.setdefault(l, cl[f"blocks.{l}.attn.hook_z"].clone())
                z_new[l][:, :, h] = c2[f"blocks.{l}.attn.hook_z"][:, :, h]
            return _s_direct_effect(model, ds, z_new, S, sc, d)

        de_clean = _s_direct_effect(model, ds, {l: cl[f"blocks.{l}.attn.hook_z"] for l, _ in S},
                                    S, sc, d)
        de_les = _s_direct_effect(model, ds, {l: les[f"blocks.{l}.attn.hook_z"] for l, _ in S},
                                  S, sc, d)
        de_path = run_patched("path")
        de_total = run_patched("total")
        de_none = run_patched("none")
        Lm = float(L.mean())
        return dict(
            direct_loss_clean_DE=Lm,
            ratio_minus_S_over_A=float(-de_clean.mean()) / Lm,
            path_gain_A_to_S=float((de_path - de_clean).mean()) / Lm,
            S_change_in_full_lesion=float((de_les - de_clean).mean()) / Lm,
            check_total_reproduces_lesion=float((de_total - de_les).abs().max()),
            check_none_reproduces_clean=float((de_none - de_clean).abs().max()),
        )
    finally:
        model.set_use_split_qkv_input(False)
