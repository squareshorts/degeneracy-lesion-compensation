"""Run the lesion budget on every trained network and summarize.

    python -m cortex_ei.analyze_all --nets nets --out results
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .budget import analyze
from .model import EIRNN


def flatten(meta, r):
    row = dict(meta)
    row.update(k=r["k"], f0=r["f0"], f_lesion=r["f_lesion"], direct_loss=r["direct_loss"],
               net_compensation=r["net_compensation"],
               check_inputs=r["check_all_inputs_held"],
               check_attribution=r["check_attribution_closes"],
               participation_ratio=r["participation_ratio"],
               D=r["degeneracy"]["D"],
               retained_A=r["degeneracy"]["retained_A"],
               hold_inhibition_rateE=r["hold_inhibition"]["rate_E"],
               inh_input_change=r["inhibition_release"]["inh_input_to_E_change_frac"],
               **{f"bal_{k}": v for k, v in r["balance"].items()})
    for k, v in r["shares"].items():
        row[f"share_{k}"] = v["value"]
    for k, v in r["current_attribution"].items():
        if k != "note":
            row[f"attr_{k}"] = v
    row["attr_normalization"] = r["decomposition"]["normalization"]
    return row


def figure(df, path):
    import matplotlib.pyplot as plt
    main = df[df.k == 16]
    levels = sorted(main.dropout.unique())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)

    ax = axes[0]
    parts = [("attr_excitation", "excitation change"), ("attr_disinhibition", "disinhibition"),
             ("attr_normalization", "normalization")]
    x = np.arange(len(levels))
    w = 0.25
    for i, (c, lab) in enumerate(parts):
        m = [100 * main[main.dropout == L][c].mean() for L in levels]
        s = [100 * main[main.dropout == L][c].std() for L in levels]
        ax.bar(x + (i - 1) * w, m, w, yerr=s, capsize=2, label=lab)
    m = [100 * main[main.dropout == L].net_compensation.mean() for L in levels]
    ax.plot(x, m, "k_", ms=24, mew=2, label="net compensation")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [f"{L:.1f}" for L in levels])
    ax.set(xlabel="training dropout", ylabel="% of lesioned units' direct loss",
           title="Circuit-level attribution")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    parts = [("share_suppressors", "suppressors (DE<0)"), ("share_backups", "backups (DE>0)"),
             ("share_normalization", "normalization")]
    for i, (c, lab) in enumerate(parts):
        m = [100 * main[main.dropout == L][c].mean() for L in levels]
        s = [100 * main[main.dropout == L][c].std() for L in levels]
        ax.bar(x + (i - 1) * w, m, w, yerr=s, capsize=2, label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [f"{L:.1f}" for L in levels])
    ax.set(xlabel="training dropout", ylabel="% of direct loss (intervention)",
           title="Output-level classes (as in GPT-2)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    sc = ax.scatter(main.D, 100 * main.net_compensation, c=main.dropout, cmap="viridis", s=40)
    ax.set(xlabel="lesion synergy D (degeneracy)", ylabel="net compensation (%)",
           title="Lesion synergy and recovery (k = 16)")
    ax.axvline(0, color="k", lw=0.6)
    fig.colorbar(sc, ax=ax, label="training dropout")
    ax.axhline(0, color="k", lw=0.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", default="nets")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ks", default="8,16,32")
    args = ap.parse_args(argv)
    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    rows, full = [], {}
    for pt in sorted(glob.glob(os.path.join(args.nets, "*.pt"))):
        tag = os.path.basename(pt)[:-3]
        meta = json.load(open(pt[:-3] + ".json"))
        last = meta["log"][-1]
        net = EIRNN(seed=meta["seed"])
        net.load_state_dict(torch.load(pt))
        net.eval()
        for k in [int(v) for v in args.ks.split(",")]:
            r = analyze(net, k=k)
            full[f"{tag}_k{k}"] = r
            rows.append(flatten(dict(net=tag, seed=meta["seed"], dropout=meta["dropout"],
                                     test_mse=last["test_mse"]), r))
        print(f"{tag}: net comp {rows[-2]['net_compensation']:+.2f} (k=16)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    json.dump(full, open(os.path.join(args.out, "full.json"), "w"), indent=1)
    figure(df, os.path.join(args.out, "fig_partA_budget.png"))

    main16 = df[df.k == 16]
    cols = ["net_compensation", "attr_excitation", "attr_disinhibition", "attr_normalization",
            "share_suppressors", "share_backups", "share_normalization", "D",
            "participation_ratio", "f0", "bal_inh_over_exc_input", "bal_ei_input_corr"]
    agg = main16.groupby("dropout")[cols].agg(["mean", "std"]).round(3)
    agg.to_csv(os.path.join(args.out, "by_dropout_k16.csv"))
    print(agg.T.to_string())
    stats = {}
    for x in ("D", "participation_ratio", "dropout"):
        for y in ("net_compensation", "attr_disinhibition", "attr_excitation"):
            rho, p = spearmanr(main16[x], main16[y])
            stats[f"{x}_vs_{y}"] = dict(rho=float(rho), p=float(p))
    json.dump(stats, open(os.path.join(args.out, "correlations_k16.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))
    print("max check errors:", df.check_inputs.max(), df.check_attribution.max())


if __name__ == "__main__":
    main()
