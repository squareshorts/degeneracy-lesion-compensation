r"""Direct-effect projections, ablation hooks, and an exact self-repair decomposition.

Notation (per prompt, at the final position).  The residual stream entering the
final LayerNorm is a sum of component outputs o_c (embeddings, every head, every
attention bias, every MLP).  The final LayerNorm centres and divides by a scale
s, so with d = w_ln * (W_U[:, IO] - W_U[:, S]) the logit difference is

    LD = (1/s) * sum_c  centre(o_c) . d  + const.                       (1)

Write r_c = centre(o_c) . d for the raw projection of component c.  Ablating
head h changes every downstream r_c and the scale s.  Subtracting (1) for the
clean run from (1) for the ablated run gives the exact identity

    dLD = sum_c (r_c^abl - r_c^clean) / s_clean          [component changes]
        + R^abl * (1/s_abl - 1/s_clean),                 [LayerNorm term]

with R^abl = sum_c r_c^abl.  The ablated head's own term is its change in
direct effect, dDE_h (Rushing & Nanda, 2024).  Self-repair is
SR = dLD - dDE_h, and the identity splits it into

    SR = downstream-attention term + MLP term + LayerNorm term.

The LayerNorm term is the normalization channel of compensation: when a
component that pushed LD up is removed, the residual norm usually drops, 1/s
grows, and every surviving contribution is amplified.  Freezing s at its clean
value (``freeze="final"``) removes that channel by intervention; freezing every
LayerNorm scale (``freeze="all"``) also removes normalization-mediated gain
changes inside the network.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

Head = tuple[int, int]


# --------------------------------------------------------------------------- #
# Hook-name helpers
# --------------------------------------------------------------------------- #
def _cache_names(model) -> set[str]:
    L = model.cfg.n_layers
    want = {"hook_embed", "hook_pos_embed", "ln_final.hook_scale"}
    for l in range(L):
        want |= {
            f"blocks.{l}.attn.hook_z",
            f"blocks.{l}.hook_mlp_out",
            f"blocks.{l}.ln1.hook_scale",
            f"blocks.{l}.ln2.hook_scale",
        }
    return want & set(model.hook_dict.keys())


def _check_supported(model) -> None:
    cfg = model.cfg
    if cfg.normalization_type not in ("LN", "LNPre"):
        raise NotImplementedError(
            f"normalization_type={cfg.normalization_type!r}: the centring step in "
            "the decomposition assumes LayerNorm (RMSNorm models need a variant)."
        )
    if cfg.attn_only:
        raise NotImplementedError("attn-only models have no MLP term; adapt _project")


# --------------------------------------------------------------------------- #
# Clean / ablated runs with projections
# --------------------------------------------------------------------------- #
def answer_direction(model, io_tok: torch.Tensor, s_tok: torch.Tensor):
    """Effective unembedding direction d (B, d_model) and constant offset (B,).

    Two answer formats are accepted.  IOI: io_tok and s_tok are (B,) token ids and the
    metric is logit(io) - logit(s).  Weighted token sets (e.g. greater-than): io_tok is
    (B, C) token ids and s_tok is (B, C) float weights; the metric is
    sum_c w_c logit(tok_c), still linear in the unembedding."""
    if io_tok.dim() == 2:
        W = model.W_U[:, io_tok]                                   # (d_model, B, C)
        w = s_tok.to(W.dtype)
        d = torch.einsum("mbc,bc->bm", W, w)
        const = (model.b_U[io_tok] * w).sum(-1)
    else:
        d = (model.W_U[:, io_tok] - model.W_U[:, s_tok]).T
        const = model.b_U[io_tok] - model.b_U[s_tok]
    ln = model.ln_final
    if hasattr(ln, "w"):  # unfolded LayerNorm: fold its affine part into d
        const = const + (ln.b[None, :] * d).sum(-1)
        d = d * ln.w[None, :]
    return d, const


@dataclass
class RunResult:
    logit_diff: torch.Tensor   # (B,) measured from logits
    scale: torch.Tensor        # (B,) final LayerNorm scale at the end position
    proj_heads: torch.Tensor   # (B, L, H) raw projections r_c (not divided by s)
    proj_mlp: torch.Tensor     # (B, L)
    proj_bias: torch.Tensor    # (B, L) attention output biases b_O
    proj_embed: torch.Tensor   # (B,) token + positional embedding
    const: torch.Tensor        # (B,)
    cache: object | None = None

    @property
    def raw_total(self) -> torch.Tensor:
        return (self.proj_heads.sum((1, 2)) + self.proj_mlp.sum(1)
                + self.proj_bias.sum(1) + self.proj_embed)

    @property
    def reconstructed(self) -> torch.Tensor:
        return self.raw_total / self.scale + self.const

    @property
    def head_direct_effect(self) -> torch.Tensor:
        """(B, L, H) direct effect of each head on LD at this run's own scale."""
        return self.proj_heads / self.scale[:, None, None]

    def reconstruction_error(self) -> float:
        return (self.logit_diff - self.reconstructed).abs().max().item()


def _end(x: torch.Tensor, end_pos: torch.Tensor) -> torch.Tensor:
    return x[torch.arange(x.shape[0], device=x.device), end_pos]


def logit_diff_from_logits(logits, end_pos, io_tok, s_tok) -> torch.Tensor:
    e = _end(logits, end_pos)
    if io_tok.dim() == 2:
        return (e.gather(1, io_tok) * s_tok.to(e.dtype)).sum(-1)
    idx = torch.arange(e.shape[0], device=e.device)
    return e[idx, io_tok] - e[idx, s_tok]


@torch.no_grad()
def run_and_project(model, tokens, end_pos, io_tok, s_tok,
                    fwd_hooks: Sequence = (), keep_cache: bool = False) -> RunResult:
    _check_supported(model)
    names = _cache_names(model)
    with model.hooks(fwd_hooks=list(fwd_hooks)):
        logits, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names)

    L = model.cfg.n_layers
    d, const = answer_direction(model, io_tok, s_tok)

    def proj(v):  # v: (B, ..., d_model) -> (B, ...)
        v = v - v.mean(-1, keepdim=True)
        return torch.einsum("b...m,bm->b...", v, d)

    z = torch.stack([_end(cache[f"blocks.{l}.attn.hook_z"], end_pos) for l in range(L)], 1)
    head_out = torch.einsum("blhe,lhem->blhm", z, model.W_O)
    mlp_out = torch.stack([_end(cache[f"blocks.{l}.hook_mlp_out"], end_pos) for l in range(L)], 1)
    B = tokens.shape[0]
    bias = model.b_O[None].expand(B, -1, -1)
    emb = _end(cache["hook_embed"], end_pos)
    if "hook_pos_embed" in cache.cache_dict:
        emb = emb + _end(cache["hook_pos_embed"], end_pos)

    return RunResult(
        logit_diff=logit_diff_from_logits(logits, end_pos, io_tok, s_tok),
        scale=_end(cache["ln_final.hook_scale"], end_pos)[:, 0],
        proj_heads=proj(head_out),
        proj_mlp=proj(mlp_out),
        proj_bias=proj(bias),
        proj_embed=proj(emb),
        const=const,
        cache=cache if keep_cache else None,
    )


# --------------------------------------------------------------------------- #
# Hooks
# --------------------------------------------------------------------------- #
def ablation_hooks(heads: Iterable[Head], corrupt_cache=None, method: str = "resample"):
    """Replace head outputs (hook_z) with corrupt-run values or zeros."""
    by_layer: dict[int, list[int]] = defaultdict(list)
    for l, h in heads:
        by_layer[int(l)].append(int(h))
    hooks = []
    for l, hs in by_layer.items():
        name = f"blocks.{l}.attn.hook_z"
        if method == "resample":
            if corrupt_cache is None:
                raise ValueError("resample ablation needs corrupt_cache")
            src = corrupt_cache[name]

            def hook(z, hook, hs=hs, src=src):
                z[:, :, hs] = src[:, :, hs]
                return z
        elif method == "zero":
            def hook(z, hook, hs=hs):
                z[:, :, hs] = 0.0
                return z
        else:
            raise ValueError(f"unknown ablation method {method!r}")
        hooks.append((name, hook))
    return hooks


def freeze_ln_hooks(clean_cache, scope: str | None):
    """Clamp LayerNorm scales to their clean-run values.

    scope: None/"none" (no clamp), "final" (final LayerNorm only), or "all"
    (final plus every ln1/ln2 inside the blocks).
    """
    if scope in (None, "none"):
        return []
    names = ["ln_final.hook_scale"]
    if scope == "all":
        names += [n for n in clean_cache.cache_dict
                  if n.startswith("blocks.") and n.endswith("hook_scale")]
    elif scope != "final":
        raise ValueError(f"unknown freeze scope {scope!r}")
    hooks = []
    for n in names:
        val = clean_cache[n]
        hooks.append((n, lambda x, hook, val=val: val.clone()))
    return hooks


@torch.no_grad()
def ablated_logit_diff(model, ds, heads: Iterable[Head], corrupt_cache, clean_cache=None,
                       method: str = "resample", freeze: str | None = None) -> torch.Tensor:
    hooks = ablation_hooks(heads, corrupt_cache, method) + freeze_ln_hooks(clean_cache, freeze)
    logits = model.run_with_hooks(ds.clean_tokens, fwd_hooks=hooks)
    return logit_diff_from_logits(logits, ds.end_pos, ds.io_tok, ds.s_tok)


# --------------------------------------------------------------------------- #
# Self-repair
# --------------------------------------------------------------------------- #
@torch.no_grad()
def prepare_runs(model, ds):
    """Clean run (with projections and full cache) and corrupt-run cache."""
    clean = run_and_project(model, ds.clean_tokens, ds.end_pos, ds.io_tok, ds.s_tok,
                            keep_cache=True)
    names = _cache_names(model)
    _, corrupt_cache = model.run_with_cache(ds.corrupt_tokens,
                                            names_filter=lambda n: n in names)
    return clean, corrupt_cache


def decompose(clean: RunResult, abl: RunResult, target: Head | None = None) -> dict:
    """Exact decomposition of dLD for an ablated run (per-prompt tensors)."""
    sc, sa = clean.scale, abl.scale
    d_heads = (abl.proj_heads - clean.proj_heads) / sc[:, None, None]
    d_mlp = (abl.proj_mlp - clean.proj_mlp) / sc[:, None]
    d_fixed = ((abl.proj_embed - clean.proj_embed)
               + (abl.proj_bias - clean.proj_bias).sum(1)) / sc
    ln_term = abl.raw_total * (1.0 / sa - 1.0 / sc)
    dLD = abl.logit_diff - clean.logit_diff
    dDE = d_heads[:, target[0], target[1]] if target is not None else torch.zeros_like(dLD)
    attn_term = d_heads.sum((1, 2)) - dDE
    mlp_term = d_mlp.sum(1)
    residual = dLD - (dDE + attn_term + mlp_term + ln_term + d_fixed)
    return dict(dLD=dLD, dDE=dDE, self_repair=dLD - dDE, attn=attn_term, mlp=mlp_term,
                layernorm=ln_term, fixed=d_fixed, residual=residual, d_heads=d_heads)


@torch.no_grad()
def head_self_repair(model, ds, clean: RunResult, corrupt_cache, head: Head,
                     method: str = "resample", frozen_controls: bool = True) -> dict:
    """Per-prompt self-repair of one head, its decomposition, and frozen-LN controls."""
    hooks = ablation_hooks([head], corrupt_cache, method)
    abl = run_and_project(model, ds.clean_tokens, ds.end_pos, ds.io_tok, ds.s_tok, hooks)
    out = decompose(clean, abl, head)
    out.pop("d_heads")
    if frozen_controls:
        for scope in ("final", "all"):
            ld = ablated_logit_diff(model, ds, [head], corrupt_cache, clean.cache,
                                    method, freeze=scope)
            out[f"self_repair_frozen_{scope}"] = (ld - clean.logit_diff) - out["dDE"]
    return out


@torch.no_grad()
def find_compensators(model, ds, clean: RunResult, corrupt_cache, ablated: Sequence[Head],
                      k: int = 8, method: str = "resample") -> list[tuple[Head, float]]:
    """Heads whose direct effect rises most when `ablated` is removed (backup candidates)."""
    hooks = ablation_hooks(ablated, corrupt_cache, method)
    abl = run_and_project(model, ds.clean_tokens, ds.end_pos, ds.io_tok, ds.s_tok, hooks)
    gain = (abl.head_direct_effect - clean.head_direct_effect).mean(0)  # (L, H)
    for l, h in ablated:
        gain[l, h] = float("-inf")
    flat = torch.topk(gain.flatten(), k)
    H = model.cfg.n_heads
    return [((int(i) // H, int(i) % H), float(v)) for v, i in zip(flat.values, flat.indices)]
