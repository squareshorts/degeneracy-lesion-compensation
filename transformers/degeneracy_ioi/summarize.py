"""Collect per-condition results of a replication batch into one table and figure.

    python -m degeneracy_ioi.summarize <batch_dir>

Each subfolder of <batch_dir> holding baseline.json and compensation_budget.json is
one condition.  Writes <batch_dir>/summary.csv and <batch_dir>/fig_budget_shares.png.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd


def _load(p):
    with open(p) as f:
        return json.load(f)


def _heads(hs):
    return " ".join(f"L{l}H{h}" for l, h in hs)


def collect(batch_dir: str) -> pd.DataFrame:
    rows = []
    for name in sorted(os.listdir(batch_dir)):
        d = os.path.join(batch_dir, name)
        if not os.path.isfile(os.path.join(d, "compensation_budget.json")):
            continue
        base = _load(os.path.join(d, "baseline.json"))
        bud = _load(os.path.join(d, "compensation_budget.json"))
        syn = _load(os.path.join(d, "group_synergy.json"))
        row = dict(
            condition=name, model=base["model"], seed=base["seed"],
            templates=base.get("templates", "main"),
            suppressor_select=base.get("suppressor_select", "compensators"),
            n_lesion=len(bud["A"]),
            f0=base["clean_logit_diff"], accuracy=base["clean_accuracy"],
            A=_heads(bud["A"]), suppressors=_heads(bud["suppressors"]),
            backups=_heads(bud["backups"]),
            retained_after_A=bud["f_lesion"] / bud["f0"],
            compensation_over_f0=bud["total_compensation"] / bud["f0"],
            reference_check=bud["check_hold_all_downstream_minus_direct"],
        )
        # Shares are fractions of A's direct-effect loss (f0 - f_direct); this stays
        # defined when net compensation is near zero.  Older outputs lack the CIs.
        loss = bud["f0"] - bud["f_direct"]
        row["direct_effect_loss"] = loss
        row["net_compensation"] = bud["total_compensation"] / loss
        for k, m in bud["mechanisms"].items():
            row[f"share_{k}"] = m["compensation_removed"] / loss
            lo, hi = m.get("share_of_direct_loss_ci", (np.nan, np.nan))
            row[f"share_{k}_lo"], row[f"share_{k}_hi"] = lo, hi
        row["share_other_downstream"] = (
            bud["total_compensation"] - bud["mechanisms"]["hold_all_three"]["compensation_removed"]
        ) / loss
        g = syn.get("A_vs_backups")
        if g:
            r0 = next(r for r in g["results"] if r["freeze"] == "none")
            row["D_backups"] = r0["D"]
            pdiff = g["paired_differences"]["none_minus_all"]
            row["D_backups_drop_LNclamp"] = pdiff["mean"]
            row["D_backups_drop_lo"], row["D_backups_drop_hi"] = pdiff["ci"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, path: str) -> None:
    import matplotlib.pyplot as plt
    mechs = [("hold_suppressors", "suppressor release"),
             ("hold_backups", "backup recruitment"),
             ("clamp_layernorm", "normalization")]
    x = np.arange(len(df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(1.6 * len(df) + 3, 3.6), constrained_layout=True)
    for i, (k, lab) in enumerate(mechs):
        if f"share_{k}" not in df:
            continue
        y = 100 * df[f"share_{k}"].to_numpy()
        lo = 100 * df[f"share_{k}_lo"].to_numpy()
        hi = 100 * df[f"share_{k}_hi"].to_numpy()
        err = None if np.isnan(lo).all() else np.vstack([y - lo, hi - y])
        ax.bar(x + (i - 1) * w, y, w, label=lab, yerr=err, capsize=2)
    ax.plot(x, 100 * df["net_compensation"].to_numpy(), "k_", ms=22, mew=2,
            label="net compensation")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, df["condition"], rotation=20, ha="right")
    ax.set_ylabel("% of lesioned heads' direct-effect loss")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    batch_dir = (argv or sys.argv[1:])[0]
    df = collect(batch_dir)
    if df.empty:
        print("no completed conditions found")
        return
    df.to_csv(os.path.join(batch_dir, "summary.csv"), index=False)
    plot(df, os.path.join(batch_dir, "fig_budget_shares.png"))
    cols = ["condition", "f0", "accuracy", "retained_after_A", "direct_effect_loss",
            "net_compensation", "share_hold_suppressors", "share_hold_backups",
            "share_clamp_layernorm", "share_other_downstream", "D_backups",
            "D_backups_drop_LNclamp"]
    print(df[[c for c in cols if c in df]].round(3).to_string(index=False))
    print("\ngroups:")
    print(df[["condition", "suppressor_select", "A", "suppressors", "backups"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
