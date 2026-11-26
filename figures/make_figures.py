"""Regenerate the five figures from the stored results.

    python figures/make_figures.py          (run from the repository root)

Writes figures/out/fig_theory.png, fig_transformers.png, fig_flat.png, fig_hier.png and
fig_summary.png.  Uses only the CSV/JSON files under results/, circuits/results/ and
theory/.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "circuits"))
OUT = os.path.join(ROOT, "figures", "out")
T = os.path.join(ROOT, "results", "transformers")
C = os.path.join(ROOT, "circuits", "results")
plt.rcParams.update({"font.size": 9})
SEED_MODELS = ("alias", "battlestar", "caprica", "darkmatter", "expanse",
               "arwen", "beren", "celebrimbor", "durin", "eowyn")


def transformer_series(path_list):
    df = pd.concat([pd.read_csv(os.path.join(T, p, "summary.csv")) for p in path_list],
                   ignore_index=True)
    df = df[df.f0 > 1].copy()
    df["k"] = df.condition.str.extract(r"_k(\d+)").astype(int)
    df["seed_model"] = df.condition.str.startswith(SEED_MODELS) | \
        df.condition.str.replace("gt_", "").str.startswith(SEED_MODELS)
    return df


def terms(d):
    Lf = d.direct_effect_loss / d.f0
    return pd.DataFrame({
        "release": d.share_hold_suppressors * Lf,
        "recruitment": d.share_hold_backups * Lf,
        "normalization": d.share_clamp_layernorm * Lf,
        "amplification": (d.net_compensation - d.share_hold_suppressors
                          - d.share_hold_backups - d.share_clamp_layernorm) * Lf,
        "direct loss": -Lf}), d.retained_after_A - 1


def variance_shares(Tm, y):
    return {c: float(np.cov(Tm[c], y)[0, 1] / y.var()) for c in Tm}


def fig_theory():
    mf = pd.DataFrame(json.load(open(os.path.join(ROOT, "theory", "meanfield_check.json"))))
    lr = pd.read_csv(os.path.join(C, "single_area_k16", "linear_response.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    ax = axes[0]
    for col, lab, mk in [("", "net compensation", "o"), ("_exc", "excitation", "s"),
                         ("_inh", "disinhibition", "^")]:
        ax.scatter(100 * mf["pred" + col], 100 * mf["sim" + col], marker=mk, s=28, label=lab)
    lim = [-600, 350]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel="mean-field prediction (% of direct loss)",
           ylabel="simulation (% of direct loss)", title="A  Random E/I networks (13 couplings)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    sc = ax.scatter(100 * lr.pred_survivor_change, 100 * lr.sim_survivor_change,
                    c=lr.dropout, cmap="viridis", s=36)
    r = pearsonr(lr.pred_survivor_change, lr.sim_survivor_change)[0]
    lim = [-90, 120]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel="first-order prediction (% of direct loss)",
           ylabel="simulated survivor response (%)",
           title=f"B  Trained E/I networks (n = 20, r = {r:.2f})")
    fig.colorbar(sc, ax=ax, label="training dropout")
    fig.savefig(os.path.join(OUT, "fig_theory.png"), dpi=220)
    plt.close(fig)


def fig_transformers():
    conds = [("GPT-2 small\nseed 0", "02_gpt2_ioi_budget"),
             ("seed 1", "03_ioi_replication/gpt2_seed1"),
             ("seed 2", "03_ioi_replication/gpt2_seed2"),
             ("held-out\ntemplates", "04_ioi_heldout_and_blind/gpt2_heldout"),
             ("blind\nselection", "04_ioi_heldout_and_blind/gpt2_blind"),
             ("GPT-2\nmedium", "04_ioi_heldout_and_blind/gpt2-medium_blind"),
             ("Pythia\n160M", "04_ioi_heldout_and_blind/pythia-160m_blind")]
    rows = []
    for lab, d in conds:
        b = json.load(open(os.path.join(T, d, "compensation_budget.json")))
        loss = b["f0"] - b["f_direct"]
        m = b["mechanisms"]
        r = dict(label=lab, net=b["total_compensation"] / loss)
        for k, key in [("release", "hold_suppressors"), ("recruitment", "hold_backups"),
                       ("normalization", "clamp_layernorm")]:
            r[k] = m[key]["compensation_removed"] / loss
            r[k + "_ci"] = m[key].get("share_of_direct_loss_ci") or (np.nan, np.nan)
        r["other"] = (b["total_compensation"] - m["hold_all_three"]["compensation_removed"]) / loss
        rows.append(r)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    ax = axes[0]
    x = np.arange(len(rows))
    w = 0.2
    for i, (k, col) in enumerate([("release", "#c0392b"), ("recruitment", "#2e86c1"),
                                  ("normalization", "#7f8c8d"), ("other", "#8e44ad")]):
        y = np.array([100 * r[k] for r in rows])
        err = None
        if k != "other":
            lo = np.array([100 * r[k + "_ci"][0] for r in rows])
            hi = np.array([100 * r[k + "_ci"][1] for r in rows])
            if not np.isnan(lo).all():
                err = np.vstack([np.where(np.isnan(lo), 0, y - lo), np.where(np.isnan(hi), 0, hi - y)])
        ax.bar(x + (i - 1.5) * w, y, w, yerr=err, capsize=1.5, color=col,
               label={"other": "amplification + interactions"}.get(k, k))
    ax.plot(x, [100 * r["net"] for r in rows], "k_", ms=18, mew=2, label="net compensation")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [r["label"] for r in rows])
    ax.set_ylabel("% of lesioned heads' direct loss")
    ax.set_title("A  IOI: compensation budget")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ioi = transformer_series(["06_ioi_model_series_batch1", "07_ioi_model_series_batch2"])
    gt = transformer_series(["08_greater_than"])
    for ax, d, title in [(axes[1], ioi[ioi.k == 3], "B  IOI, 18 models"),
                         (axes[2], gt, "C  Greater-than, 18 models")]:
        Tm, _ = terms(d)
        cols = list(Tm.columns)
        ax.boxplot([100 * Tm[c] for c in cols], widths=0.5, showfliers=False)
        rng = np.random.default_rng(0)
        for i, c in enumerate(cols):
            ax.scatter(np.full(len(Tm), i + 1) + rng.uniform(-0.15, 0.15, len(Tm)), 100 * Tm[c],
                       s=8, alpha=0.6, color="k")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(1, len(cols) + 1), cols, rotation=25)
        ax.set_ylabel("% of intact performance")
        ax.set_title(title)
    axes[2].sharey(axes[1])
    fig.savefig(os.path.join(OUT, "fig_transformers.png"), dpi=220)
    plt.close(fig)


def fig_circuits():
    from cortex_ei.analyze_all import figure as flat_figure
    from cortex_ei.analyze_hier_all import figure as hier_figure
    flat_figure(pd.read_csv(os.path.join(C, "single_area_k16", "summary.csv")),
                os.path.join(OUT, "fig_flat.png"))
    hier_figure(pd.read_csv(os.path.join(C, "three_area", "summary.csv")),
                os.path.join(OUT, "fig_hier.png"))


def summary_shares():
    out = {}
    ioi = transformer_series(["06_ioi_model_series_batch1", "07_ioi_model_series_batch2"])
    k3 = ioi[ioi.k == 3]
    gt = transformer_series(["08_greater_than"])
    for name, d in [("IOI, 18 transformers", k3), ("IOI, 10 GPT-2 seeds", k3[k3.seed_model]),
                    ("Greater-than, 18 transformers", gt)]:
        Tm, y = terms(d)
        v = variance_shares(Tm, y)
        out[name] = dict(positive=v["recruitment"] + v["amplification"], release=v["release"],
                         concentration=v["direct loss"], normalization=v["normalization"], n=len(d))
    for name, path, sel in [("Single-area circuits (20)", "single_area_lesion_sweep", ("k", 16)),
                            ("Three-area circuits (15)", "three_area", ("lesion_area", 2))]:
        d = pd.read_csv(os.path.join(C, path, "summary.csv"))
        d = d[d[sel[0]] == sel[1]]
        Lf = d.direct_loss / d.f0
        retained = d.retained if "retained" in d else d.f_lesion / d.f0
        Tm = pd.DataFrame({"release": d.share_suppressors * Lf, "positive": d.share_backups * Lf,
                           "normalization": d.share_normalization * Lf,
                           "interactions": (d.net_compensation - d.share_suppressors
                                            - d.share_backups - d.share_normalization) * Lf,
                           "concentration": -Lf})
        v = variance_shares(Tm, retained - 1)
        out[name] = dict(positive=v["positive"], release=v["release"],
                         concentration=v["concentration"], normalization=v["normalization"], n=len(d))
    return out


def fig_summary():
    S = summary_shares()
    json.dump(S, open(os.path.join(OUT, "variance_shares.json"), "w"), indent=1)
    names = list(S)
    fig, ax = plt.subplots(figsize=(9, 4.0), constrained_layout=True)
    x = np.arange(len(names))
    w = 0.2
    for i, (k, lab, col) in enumerate([("positive", "positive pathways (recruitment − amplification)", "#2e86c1"),
                                       ("release", "release", "#c0392b"),
                                       ("concentration", "concentration of function", "#f39c12"),
                                       ("normalization", "normalization", "#7f8c8d")]):
        ax.bar(x + (i - 1.5) * w, [100 * S[n][k] for n in names], w, label=lab, color=col)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [n.replace(", ", "\n") for n in names])
    ax.set_ylabel("% of between-network variance\nin retained performance")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(os.path.join(OUT, "fig_summary.png"), dpi=220)
    plt.close(fig)
    for n in names:
        print(f"{n:<32} positive {100 * S[n]['positive']:6.1f}%   release {100 * S[n]['release']:6.1f}%")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_theory()
    fig_transformers()
    fig_circuits()
    fig_summary()
    print("figures written to", OUT)
