"""Run the Part B experiment: self-repair scan, normalization controls, lesion synergy.

Examples
--------
    python -m degeneracy_ioi.run_ioi --model gpt2 --n-prompts 200 --scan --out results/gpt2
    python -m degeneracy_ioi.run_ioi --toy --n-prompts 40 --out results/toy   # offline check

Outputs (in --out)
------------------
baseline.json             clean performance, reconstruction check, run settings
head_scan.csv             (--scan) per-head dDE, self-repair, its attn/MLP/LayerNorm split,
                          and self-repair with final / all LayerNorm scales frozen
fig_head_scan.png         heatmaps of clean direct effect, self-repair, LayerNorm share
compensators.json         heads whose direct effect rises when set A is ablated
compensation_budget.json  share of A's compensation removed by holding suppressors,
                          holding backups, clamping LayerNorm (interventions)
group_synergy.json        D(A, backups) and D(A, suppressors) with LayerNorm free,
                          final-frozen, all-frozen, plus paired differences
pairwise_synergy_*.csv    single-head D matrices over A u B (free / all-frozen)
fig_pairwise_synergy.png
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .budget import compensation_budget
from .pathgain import path_gain
from .degeneracy import bootstrap_ci, lesion_synergy, pairwise_synergy
from .ioi_data import TEMPLATE_SETS, make_ioi_dataset
from .selfrepair import find_compensators, head_self_repair, prepare_runs, logit_diff_from_logits

# GPT-2 small IOI circuit (Wang et al., 2023, "Interpretability in the Wild").
GPT2_NAME_MOVERS = [(9, 9), (9, 6), (10, 0)]
GPT2_BACKUP_NAME_MOVERS = [(10, 10), (10, 6), (10, 2), (10, 1), (11, 2), (9, 7), (9, 0), (11, 9)]
GPT2_NEGATIVE_NAME_MOVERS = [(10, 7), (11, 10)]


def parse_heads(s: str | None):
    if not s:
        return None
    return [tuple(int(v) for v in tok.split(".")) for tok in s.split(",")]


def pick_device(arg: str) -> str:
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(args, device):
    if args.toy:
        from .toy import make_toy_model
        return make_toy_model(seed=args.seed, device=device)
    from transformer_lens import HookedTransformer
    # Default from_pretrained folds LayerNorm weights and centres writing weights.
    if args.model_path:  # weights already on disk (Hugging Face folder with config.json)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        hf = AutoModelForCausalLM.from_pretrained(args.model_path)
        tok = AutoTokenizer.from_pretrained(args.model_path)
        return HookedTransformer.from_pretrained(args.model, hf_model=hf, tokenizer=tok,
                                                 device=device)
    return HookedTransformer.from_pretrained(args.model, device=device,
                                             dtype=getattr(torch, args.dtype))


def heatmaps(df, L, H, path):
    import matplotlib.pyplot as plt
    panels = [("clean_DE", "Clean direct effect"),
              ("self_repair", "Self-repair (logit diff)"),
              ("ln_share", "LayerNorm share of self-repair\n(heads with |ΔDE| > 0.1)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, (col, title) in zip(axes, panels):
        M = np.full((L, H), np.nan)
        for _, r in df.iterrows():
            M[int(r["layer"]), int(r["head"])] = r[col]
        v = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
        im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        ax.set(title=title, xlabel="head", ylabel="layer")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def pair_heatmaps(mats, labels, path):
    import matplotlib.pyplot as plt
    v = max(np.nanmax(np.abs(m)) for m in mats.values())
    fig, axes = plt.subplots(1, len(mats), figsize=(5.5 * len(mats), 4.6),
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (name, M) in zip(axes, mats.items()):
        im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_xticks(range(len(labels)), labels, rotation=90)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(f"Lesion synergy D (LayerNorm {name})")
    fig.colorbar(im, ax=list(axes), shrink=0.85)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--model-path", help="local Hugging Face folder for --model's weights")
    ap.add_argument("--toy", action="store_true", help="random toy model, no download")
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="ioi", choices=["ioi", "greater-than"])
    ap.add_argument("--templates", default="main", choices=sorted(TEMPLATE_SETS))
    ap.add_argument("--method", default="resample", choices=["resample", "zero"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results")
    ap.add_argument("--scan", action="store_true",
                    help="self-repair scan of every head (slow: ~20 min for GPT-2 on CPU)")
    ap.add_argument("--group-a", help="e.g. '9.9,9.6,10.0' (default: GPT-2 name movers)")
    ap.add_argument("--group-b", help="e.g. '10.10,10.6' (default: GPT-2 backup name movers)")
    ap.add_argument("--suppressors", help="e.g. '10.7,11.10' (default: GPT-2 negative name movers)")
    ap.add_argument("--suppressor-select", default="compensators",
                    choices=["compensators", "blind"],
                    help="blind: most negative clean direct effect, ignoring the lesion")
    ap.add_argument("--n-suppressors", type=int, default=5, help="group size for blind selection")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"],
                    help="weights precision; float16 halves memory for large models")
    ap.add_argument("--n-lesion", type=int, default=3,
                    help="automatic groups: lesion the top-k heads by clean direct effect")
    ap.add_argument("--path-gain", action="store_true",
                    help="measure the A->suppressor path gain by path patching")
    ap.add_argument("--no-pairwise", action="store_true", help="skip single-head synergy matrices")
    ap.add_argument("--auto-groups", action="store_true",
                    help="A = top-3 heads by clean direct effect, B = top compensators")
    args = ap.parse_args(argv)

    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    model = load_model(args, device)
    model.eval()
    L, H = model.cfg.n_layers, model.cfg.n_heads
    if args.task == "greater-than":
        from .greater_than import make_greater_than_dataset
        ds = make_greater_than_dataset(model, args.n_prompts, seed=args.seed).to(device)
    else:
        ds = make_ioi_dataset(model, args.n_prompts, seed=args.seed,
                              templates=TEMPLATE_SETS[args.templates]).to(device)
    clean, corrupt_cache = prepare_runs(model, ds)

    corrupt_logits = model(ds.corrupt_tokens)
    corrupt_ld = logit_diff_from_logits(corrupt_logits, ds.end_pos, ds.io_tok, ds.s_tok)
    baseline = dict(
        model="toy" if args.toy else args.model, n_prompts=len(ds), seed=args.seed,
        task=args.task, templates=args.templates, suppressor_select=args.suppressor_select,
        n_lesion=args.n_lesion, auto_groups=bool(args.auto_groups), dtype=args.dtype,
        method=args.method,
        clean_logit_diff=float(clean.logit_diff.mean()),
        clean_logit_diff_ci=bootstrap_ci(clean.logit_diff.cpu().numpy()),
        clean_accuracy=float((clean.logit_diff > 0).float().mean()),
        corrupt_logit_diff=float(corrupt_ld.mean()),
        reconstruction_max_abs_error=clean.reconstruction_error(),
        example_prompt=ds.prompts[0], example_corrupt=ds.corrupt_prompts[0],
    )
    json.dump(baseline, open(os.path.join(args.out, "baseline.json"), "w"), indent=2)
    print(json.dumps(baseline, indent=2))

    clean_DE = clean.head_direct_effect.mean(0).cpu()  # (L, H)

    # ---- 1. self-repair scan over all heads -------------------------------------
    if args.scan:
        rows = []
        for l in range(L):
            for h in range(H):
                r = head_self_repair(model, ds, clean, corrupt_cache, (l, h), args.method)
                m = {k: float(v.mean()) for k, v in r.items()}
                sr = r["self_repair"].cpu().numpy()
                lo, hi = bootstrap_ci(sr)
                rows.append(dict(
                    layer=l, head=h, clean_DE=float(clean_DE[l, h]),
                    dLD=m["dLD"], dDE=m["dDE"], self_repair=m["self_repair"],
                    self_repair_lo=lo, self_repair_hi=hi,
                    attn=m["attn"], mlp=m["mlp"], layernorm=m["layernorm"],
                    ln_share=(m["layernorm"] / m["self_repair"]
                              if abs(m["dDE"]) > 0.1 and abs(m["self_repair"]) > 0.05
                              else np.nan),
                    repair_frac=(-m["self_repair"] / m["dDE"]
                                 if abs(m["dDE"]) > 1e-3 else np.nan),
                    self_repair_frozen_final=m["self_repair_frozen_final"],
                    self_repair_frozen_all=m["self_repair_frozen_all"],
                    max_abs_residual=float(r["residual"].abs().max()),
                ))
            print(f"  layer {l} scanned ({time.time() - t0:.0f}s)")
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, "head_scan.csv"), index=False)
        heatmaps(df, L, H, os.path.join(args.out, "fig_head_scan.png"))
        top = df.reindex(df.dDE.sort_values().index).head(8)
        print(top[["layer", "head", "clean_DE", "dDE", "self_repair", "attn", "mlp",
                   "layernorm", "self_repair_frozen_final", "self_repair_frozen_all"]]
              .round(3).to_string(index=False))

    # ---- 2. groups A (primary) and B (backup) -----------------------------------
    A, B = parse_heads(args.group_a), parse_heads(args.group_b)
    auto = (args.auto_groups or args.toy or (args.model != "gpt2" and A is None)
            or args.task != "ioi")
    if A is None:
        if auto:
            order = torch.argsort(clean_DE.flatten(), descending=True)[: args.n_lesion]
            A = [(int(i) // H, int(i) % H) for i in order]
        else:
            A = GPT2_NAME_MOVERS
    comp = find_compensators(model, ds, clean, corrupt_cache, A, k=8, method=args.method)
    S = parse_heads(args.suppressors)
    if S is None and args.suppressor_select == "blind":
        # Blind control: the most negative clean direct effects among heads at or
        # after A's first layer, chosen without looking at the lesioned run.
        first = min(l for l, _ in A)
        cand = [(float(clean_DE[l, h]), (l, h)) for l in range(first, L) for h in range(H)
                if (l, h) not in A and clean_DE[l, h] < 0]
        S = [hd for _, hd in sorted(cand)[: args.n_suppressors]]
    elif S is None:
        S = ([hd for hd, g in comp if g > 0 and clean_DE[hd] < 0] if auto
             else GPT2_NEGATIVE_NAME_MOVERS)
    if B is None:
        B = ([hd for hd, g in comp if g > 0 and clean_DE[hd] >= 0][:6] if auto
             else GPT2_BACKUP_NAME_MOVERS)
    B = [b for b in B if b not in S]
    json.dump(dict(A=A, compensators=[dict(head=f"L{l}H{h}", DE_gain=g,
                                           clean_DE=float(clean_DE[l, h]))
                                      for (l, h), g in comp]),
              open(os.path.join(args.out, "compensators.json"), "w"), indent=2)
    print("A (lesioned):", A, "\nB (backups):", B, "\nS (suppressors):", S,
          "\ntop compensators when A ablated:",
          [(f"L{l}H{h}", round(g, 3)) for (l, h), g in comp])

    # ---- 3. interventional compensation budget -----------------------------------
    budget = compensation_budget(model, ds, clean, corrupt_cache, A, S, B, args.method)
    json.dump(budget, open(os.path.join(args.out, "compensation_budget.json"), "w"), indent=2)
    print(f"  f0={budget['f0']:.3f}  f(A lesioned)={budget['f_lesion']:.3f}  "
          f"no-compensation reference={budget['f_direct']:.3f}  "
          f"total compensation={budget['total_compensation']:.3f}  "
          f"(check {budget['check_hold_all_downstream_minus_direct']:.1e})")
    print(f"  direct-effect loss of A = {budget['direct_effect_loss']:.3f}; net compensation = "
          f"{100 * budget['net_compensation_over_loss']:.1f}% of it")
    for k, m in budget["mechanisms"].items():
        print(f"    {k:<17} removes {m['compensation_removed']:+.3f} = "
              f"{100 * m['share_of_direct_loss']:6.1f}% of loss "
              f"[{100 * m['share_of_direct_loss_ci'][0]:.1f}, "
              f"{100 * m['share_of_direct_loss_ci'][1]:.1f}]  "
              f"({100 * m['share_of_total']:.1f}% of net compensation)")
    o = budget["other_downstream"]
    print(f"    other downstream  {o['logits']:+.3f} = {100 * o['share_of_direct_loss']:6.1f}% of loss")

    if args.path_gain and S:
        pg = path_gain(model, ds, clean, corrupt_cache, A, S, args.method)
        pg["measured_release_share"] = budget["mechanisms"]["hold_suppressors"]["share_of_direct_loss"]
        json.dump(pg, open(os.path.join(args.out, "path_gain.json"), "w"), indent=2)
        print("  path gain A->S: " + ", ".join(f"{k}={v:.3g}" for k, v in pg.items()))

    # ---- 4. group lesion synergy under normalization controls --------------------
    groups = {"A_vs_backups": B, "A_vs_suppressors": S}
    synergy = {}
    for gname, G in groups.items():
        if not G:
            continue
        per = {}
        synergy[gname] = dict(A=A, B=G, results=[], paired_differences={})
        for freeze in (None, "final", "all"):
            r = lesion_synergy(model, ds, A, G, clean.logit_diff, corrupt_cache,
                               clean.cache, args.method, freeze)
            per[r["freeze"]] = r.pop("_per_prompt")
            synergy[gname]["results"].append(r)
            print(f"  D({gname}) LayerNorm {r['freeze']:>5}: {r['D']:+.3f} "
                  f"[{r['D_ci'][0]:+.3f}, {r['D_ci'][1]:+.3f}]  retained A={r['retained_A']:.2f} "
                  f"G={r['retained_B']:.2f} AG={r['retained_AB']:.2f}")
        for fz in ("final", "all"):
            diff = per["none"] - per[fz]
            lo, hi = bootstrap_ci(diff)
            synergy[gname]["paired_differences"][f"none_minus_{fz}"] = dict(
                mean=float(diff.mean()), ci=(lo, hi))
            print(f"    paired D(free) - D({fz}) = {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    json.dump(synergy, open(os.path.join(args.out, "group_synergy.json"), "w"), indent=2)

    if args.no_pairwise:
        print(f"done in {time.time() - t0:.0f}s -> {args.out}")
        return

    # ---- 5. pairwise single-head synergy ----------------------------------------
    heads = list(A) + [b for b in list(B) + list(S) if b not in A]
    labels = [f"L{l}H{h}" for l, h in heads]
    mats = {}
    for freeze in (None, "all"):
        M = pairwise_synergy(model, ds, heads, clean.logit_diff, corrupt_cache,
                             clean.cache, args.method, freeze)
        name = "free" if freeze is None else "frozen"
        mats[name] = M
        pd.DataFrame(M, index=labels, columns=labels).to_csv(
            os.path.join(args.out, f"pairwise_synergy_{name}.csv"))
    pair_heatmaps(mats, labels, os.path.join(args.out, "fig_pairwise_synergy.png"))
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
