"""Run the hierarchical lesion budget on every trained three-area network.

    python -m cortex_ei.analyze_hier_all --nets nets_hier --out results_hier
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

from .hier import HierEIRNN
from .hier_budget import analyze_hier


def figure(df, path):
    import matplotlib.pyplot as plt
    mid = df[df.lesion_area == 2]
    levels = sorted(mid.dropout.unique())
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), constrained_layout=True)

    ax = axes[0]
    groups = [("E", "excitation"), ("PV", "PV disinhibition"), ("SST", "SST disinhibition"),
              ("VIP", "VIP")]
    x = np.arange(len(levels))
    w = 0.2
    for i, (g, lab) in enumerate(groups):
        cols = [f"attr_{g}{a}" for a in (1, 2, 3)]
        m = [100 * mid[mid.dropout == L][cols].sum(axis=1).mean() for L in levels]
        s = [100 * mid[mid.dropout == L][cols].sum(axis=1).std() for L in levels]
        ax.bar(x + (i - 1.5) * w, m, w, yerr=s, capsize=2, label=lab)
    ax.plot(x, [100 * mid[mid.dropout == L].net_compensation.mean() for L in levels], "k_",
            ms=26, mew=2, label="net compensation")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [f"{L:.1f}" for L in levels])
    ax.set(xlabel="training dropout", ylabel="% of lesioned units' direct loss",
           title="Middle-area lesion: drive by presynaptic class")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for i, ar in enumerate((1, 2, 3)):
        cols = [f"attr_PV{ar}", f"attr_SST{ar}", f"attr_VIP{ar}"]
        m = [100 * mid[mid.dropout == L][cols].sum(axis=1).mean() for L in levels]
        s = [100 * mid[mid.dropout == L][cols].sum(axis=1).std() for L in levels]
        ax.bar(x + (i - 1) * 0.27, m, 0.27, yerr=s, capsize=2,
               label=["upstream area", "lesioned area", "downstream area"][i])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [f"{L:.1f}" for L in levels])
    ax.set(xlabel="training dropout", ylabel="disinhibition (% of direct loss)",
           title="Where the released inhibition sits")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    names = ["PV", "SST", "VIP", "allI"]
    for i, n in enumerate(names):
        m = [100 * mid[mid.dropout == L][f"clamp_{n}_retained"].mean() for L in levels]
        ax.plot(levels, m, "o-", label={"allI": "all interneurons"}.get(n, n))
    ax.plot(levels, [100 * mid[mid.dropout == L].retained.mean() for L in levels], "k--",
            label="lesion, nothing clamped")
    ax.set(xlabel="training dropout", ylabel="retained performance (%)",
           title="Interneurons held at pre-lesion rates")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", default="nets_hier")
    ap.add_argument("--out", default="results_hier")
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args(argv)
    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for pt in sorted(glob.glob(os.path.join(args.nets, "*.pt"))):
        meta = json.load(open(pt[:-3] + ".json"))
        net = HierEIRNN(seed=meta["seed"])
        net.load_state_dict(torch.load(pt))
        net.eval()
        for ar in range(3):
            r = analyze_hier(net, lesion_area=ar, k=args.k)
            r.update(net=os.path.basename(pt)[:-3], seed=meta["seed"], dropout=meta["dropout"],
                     test_mse=meta["log"][-1]["test_mse"])
            r["D_lo"], r["D_hi"] = r.pop("D_ci")
            r["net_compensation_lo"], r["net_compensation_hi"] = r.pop("net_compensation_ci")
            rows.append(r)
        print(f"{os.path.basename(pt)}: middle-area lesion net comp "
              f"{rows[-2]['net_compensation']:+.2f}, retained {rows[-2]['retained']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    figure(df, os.path.join(args.out, "fig_hier.png"))
    cols = ["net_compensation", "retained", "share_suppressors", "share_backups",
            "share_normalization", "readout_release_area3", "D", "clamp_PV_retained",
            "clamp_SST_retained", "clamp_VIP_retained", "clamp_allI_retained"]
    agg = df.groupby(["lesion_area", "dropout"])[cols].mean().round(3)
    agg.to_csv(os.path.join(args.out, "by_area_dropout.csv"))
    print(agg.to_string())
    mid = df[df.lesion_area == 2]
    rho = spearmanr(mid.D, mid.net_compensation)
    print("middle-area lesion: D vs net compensation", rho)
    print("max checks:", df.check_all_inputs_held.max(), df.check_attribution.max())


if __name__ == "__main__":
    main()
