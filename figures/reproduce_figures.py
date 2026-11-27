"""Redraw the manuscript figures from degeneracy-lesion-compensation.zip after extraction.

python reproduce_figures.py /path/to/degeneracy-lesion-compensation
Requires numpy, pandas and matplotlib. The PDF files are written next to this script in figs/.
The printed correlations reproduce Table 1 and the dropout subgroup comparisons.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sibling = Path(__file__).resolve().parent
OUT = sibling / "figs"
WIDTH = 6.5  # manuscript text width, in inches
INK, MUTED, GRID = "#20262b", "#626b73", "#e1e5e8"
BLUE, ORANGE, GREEN, PURPLE = "#22638a", "#ad5226", "#26766a", "#755884"
MECH = ("hold_suppressors", "hold_backups", "clamp_layernorm")
DROPOUT_COLOR = {0.0: PURPLE, 0.1: BLUE, 0.2: GREEN, 0.3: ORANGE}
DROPOUT_MARKER = {0.0: "o", 0.1: "s", 0.2: "^", 0.3: "D"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK,
    "axes.edgecolor": "#68727a", "axes.linewidth": 0.65, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 10.2, "axes.titleweight": "bold",
    "xtick.labelsize": 8.1, "ytick.labelsize": 8.1,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .65,
    "ytick.major.width": .65, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 7.75, "pdf.fonttype": 42,
})


def decorate(ax, zero=True, xzero=False):
    ax.grid(axis="y", color=GRID, linewidth=.55)
    if zero:
        ax.axhline(0, color="#828c94", linewidth=.75, zorder=1)
    if xzero:
        ax.axvline(0, color="#828c94", linewidth=.75, zorder=1)


def legend_below(ax, ncol=2, **kwargs):
    return ax.legend(loc="upper center", bbox_to_anchor=(.5, -.235),
                     ncol=ncol, columnspacing=.85, handlelength=1.35,
                     handletextpad=.4, borderaxespad=0, **kwargs)


def dropout_points(ax, data, x, y):
    for value, group in data.groupby("dropout"):
        ax.scatter(group[x], group[y], marker=DROPOUT_MARKER[value],
                   color=DROPOUT_COLOR[value], label=f"{value:.1f}",
                   s=29, edgecolors="white", linewidths=.38, zorder=3)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)

def models(troot, batches):
    rows = []
    for batch in batches:
        for path in sorted(next(troot.glob(batch + "_*")).glob("*/compensation_budget.json")):
            b = read(path)
            if len(b["A"]) != 3 or b["f0"] <= 1:
                continue
            f0, fd = b["f0"], b["f_direct"]
            m = b["mechanisms"]
            s, p, n = [m[k]["compensation_removed"] / f0 for k in MECH]
            h = m["hold_all_three"]["compensation_removed"] / f0
            synergy = read(path.with_name("group_synergy.json")).get("A_vs_backups", {})
            free_run = next((run for run in synergy.get("results", []) if run["freeze"] == "none"), {})
            rows.append(dict(model=read(path.with_name("baseline.json"))["model"],
                             D=free_run.get("D", np.nan), net_compensation=b["total_compensation"]/(f0-fd),
                             retain=b["f_lesion"]/f0, loss=(fd-f0)/f0, suppressors=s, positive=p,
                             scale=n, other=b["total_compensation"]/f0-h, interaction=h-s-p-n))
    return pd.DataFrame(rows)

def circuits(d):
    return pd.DataFrame(dict(retain=d.f_lesion/d.f0, loss=-d.direct_loss/d.f0,
                  suppressors=d.share_suppressors*d.direct_loss/d.f0,
                  positive=d.share_backups*d.direct_loss/d.f0, scale=d.share_normalization*d.direct_loss/d.f0,
                  other=0., interaction=(d.net_compensation-d.share_suppressors-d.share_backups-
                                         d.share_normalization)*d.direct_loss/d.f0))

def fig_transformers(troot, ioi, gt):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    fig = plt.figure(figsize=(WIDTH, 5.65), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[.22, 1.16, 1], hspace=.08, wspace=.09)
    key_ax = fig.add_subplot(grid[0, :])
    key_ax.set_axis_off()
    key_ax.set_title("A   Indirect-object identification", pad=1)
    a = fig.add_subplot(grid[1, :])
    conditions = [
        ("05*/gpt2_seed0", "GPT-2 small\nseed 0"), ("05*/gpt2_seed1", "Seed 1"),
        ("03*/gpt2_seed2", "Seed 2"), ("04*/gpt2_heldout", "Held-out\ntemplates"),
        ("04*/gpt2_blind", "GPT-2 small\nblind"), ("04*/gpt2-medium_blind", "GPT-2 med.\nblind"),
        ("04*/pythia-160m_blind", "Pythia-160M\nblind"),
    ]
    data = [read(next(troot.glob(pattern)) / "compensation_budget.json") for pattern, _ in conditions]
    x = np.arange(len(conditions))
    styles = [
        (-.27, "hold_suppressors", ORANGE, "o", "Suppressor hold"),
        (-.09, "hold_backups", BLUE, "s", "Backup hold"),
        (.09, "clamp_layernorm", GREEN, "^", "LayerNorm clamp"),
        (.27, "hold_all_three", PURPLE, "D", "After joint hold"),
        (.0, None, INK, "_", "Net compensation"),
    ]
    handles = []
    for offset, key, color, marker, label in styles:
        for i, result in enumerate(data):
            loss = result["f0"] - result["f_direct"]
            if key is None:
                value = 100 * result["total_compensation"] / loss
            elif key == "hold_all_three":
                value = 100 * (result["total_compensation"]
                               - result["mechanisms"][key]["compensation_removed"]) / loss
            else:
                term = result["mechanisms"][key]
                value = 100 * term["compensation_removed"] / loss
                ci = term.get("share_of_direct_loss_ci")
                if ci:
                    a.vlines(x[i] + offset, 100*ci[0], 100*ci[1], color=color, lw=.95)
            a.plot(x[i]+offset, value, marker=marker, linestyle="none", color=color,
                   ms=9 if marker == "_" else 5.0, mew=1.4 if marker == "_" else 0,
                   zorder=5 if marker == "_" else 3)
        handles.append(Line2D([], [], marker=marker, linestyle="none", color=color,
                              markersize=7 if marker == "_" else 4.6,
                              markeredgewidth=1.35 if marker == "_" else 0, label=label))
    key_ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, -.075), ncol=5,
                  columnspacing=.85, handlelength=1.2, handletextpad=.35, borderaxespad=0)
    a.set(xticks=x, xticklabels=[c[1] for c in conditions], ylabel="Effect (% of direct loss)")
    a.margins(x=.065, y=.065)
    a.yaxis.set_major_locator(MultipleLocator(25))
    decorate(a)

    lower_axes, lower_data = [], []
    for j, (d, title) in enumerate([(ioi, "B   IOI across models"),
                                     (gt, "C   Greater-than")]):
        ax = fig.add_subplot(grid[2, j], sharey=lower_axes[0] if lower_axes else None)
        terms = pd.DataFrame({"Suppressor":d.suppressors, "Backup":d.positive, "Scale":d.scale,
                              "Remainder":d.other+d.interaction, "Direct loss":d.loss})
        lower_axes.append(ax)
        lower_data.append(terms.to_numpy() * 100)
        rng = np.random.default_rng(23)
        for i, (_, values) in enumerate(terms.items()):
            ax.scatter(i + rng.uniform(-.15,.15,len(values)), values*100, s=12, alpha=.65,
                       color=MUTED, edgecolors="none", zorder=3)
            ax.plot(i, values.mean()*100, "_", ms=13, mew=1.7, color=INK, zorder=4)
        ax.set_xticks(range(5), terms.columns, rotation=28, ha="right", rotation_mode="anchor")
        ax.set_title(title, pad=6)
        ax.margins(x=.08)
        decorate(ax)
        if j == 0:
            ax.set_ylabel("% of intact score")
            ax.yaxis.set_major_locator(MultipleLocator(50))
        else:
            ax.tick_params(labelleft=False)
    all_values = np.concatenate(lower_data)
    lower_axes[0].set_ylim(min(-150, np.min(all_values)-10), max(105,np.max(all_values)+10))
    save(fig,"fig_transformers")


def groupbars(ax, d, cols, labels, colors):
    levels = sorted(d.dropout.unique())
    x = np.arange(len(levels))
    w = .82/len(cols)
    for j, (col, label, color) in enumerate(zip(cols, labels, colors)):
        groups = d.groupby("dropout")[col]
        ax.bar(x+(j-(len(cols)-1)/2)*w, 100*groups.mean(), w*.91, color=color, label=label,
               yerr=100*groups.std(), capsize=2, error_kw={"lw":.72, "capthick":.72, "ecolor":INK})
    ax.set_xticks(x, [f"{v:.1f}" for v in levels])
    ax.set_xlabel("Training dropout")
    decorate(ax)
    return x


def fig_flat(d):
    fig, (a,b,c) = plt.subplots(1, 3, figsize=(WIDTH, 3.48), layout="constrained")
    fig.get_layout_engine().set(wspace=.10)
    cols = ["attr_excitation","attr_disinhibition","attr_threshold_residual","attr_normalization"]
    x = groupbars(a, d, cols, ["Excitatory","Inhibitory","Threshold","Scale"], [BLUE,ORANGE,PURPLE,GREEN])
    a.plot(x, 100*d.groupby("dropout").net_compensation.mean(), "_",
           ms=12, mew=1.55, color=INK, label="Net")
    a.set(title="A   Inputs to survivors",ylabel="% of direct loss")
    handles, labels = a.get_legend_handles_labels()
    legend_below(a, handles=handles[1:]+handles[:1], labels=labels[1:]+labels[:1])
    groupbars(b, d, ["share_suppressors","share_backups","share_normalization"],
              ["Negative","Nonnegative","Scale"], [ORANGE,BLUE,GREEN])
    b.set_title("B   Output holds")
    legend_below(b, ncol=2)
    dc = d.assign(net_pct=100*d.net_compensation)
    dropout_points(c, dc, "D", "net_pct")
    c.set(title="C   Joint lesions",xlabel="Lesion synergy",ylabel="Net compensation (%)",
          xticks=[-.1,0,.1,.2])
    decorate(c, xzero=True)
    legend_below(c, ncol=2, title="Training dropout", title_fontsize=7.65)
    save(fig,"fig_flat")


def fig_hier(d):
    d = d.copy()
    fig, (a,b,c) = plt.subplots(1, 3, figsize=(WIDTH, 3.54), layout="constrained")
    fig.get_layout_engine().set(wspace=.10)
    for cls in ["E","PV","SST","VIP"]:
        d[cls] = d[[f"attr_{cls}{i}" for i in (1,2,3)]].sum(axis=1)
    x = groupbars(a, d, ["E","PV","SST","VIP"], ["E","PV","SST","VIP"], [BLUE,ORANGE,GREEN,PURPLE])
    a.plot(x, 100*d.groupby("dropout").net_compensation.mean(), "_",
           ms=12, mew=1.55, color=INK, label="Net")
    a.set(title="A   Cell class",ylabel="% of direct loss")
    handles, labels = a.get_legend_handles_labels()
    legend_below(a, handles=handles[1:]+handles[:1], labels=labels[1:]+labels[:1])
    for i in (1,2,3):
        d[f"I{i}"] = d[[f"attr_{cls}{i}" for cls in ["PV","SST","VIP"]]].sum(axis=1)
    groupbars(b, d, ["I1","I2","I3"], ["Upstream","Lesioned","Downstream"], [BLUE,ORANGE,GREEN])
    b.set_title("B   Inhibitory input")
    legend_below(b, ncol=2)
    group = d.groupby("dropout").mean(numeric_only=True)
    for col, lab, color, marker, line, face, z in [
        ("retained","Free",INK,"o","--","white",5),
        ("clamp_PV_retained","PV",ORANGE,"s","-",ORANGE,3),
        ("clamp_SST_retained","SST",GREEN,"v","-",GREEN,3),
        ("clamp_VIP_retained","VIP",PURPLE,"^","-",PURPLE,4),
        ("clamp_allI_retained","All inhibitory",BLUE,"D","-",BLUE,3),
    ]:
        c.plot(group.index, 100*group[col], marker=marker, ms=4.9, lw=1, color=color,
               markerfacecolor=face, markeredgewidth=.9, label=lab, ls=line, zorder=z)
    c.set(title="C   Rate holds", xlabel="Training dropout", ylabel="Retained score (%)",
          xticks=group.index, ylim=(-6,110))
    c.set_xticklabels([f"{v:.1f}" for v in group.index])
    decorate(c)
    legend_below(c, ncol=2)
    save(fig,"fig_hier")


def fig_theory(root, sensitivity):
    from matplotlib.ticker import MultipleLocator

    mf = pd.read_json(root/"theory/meanfield_check.json")
    sens = pd.read_csv(sensitivity).rename(columns={"w_EE":"wEE","w_EI":"wEI"})
    mf = mf.merge(sens, on=["wEE","wEI"], validate="one_to_one", how="left")
    np.testing.assert_allclose(mf["pred"], mf["net_prediction"], atol=1e-12)
    np.testing.assert_allclose(mf["sim"], mf["original_net"], atol=1e-12)
    lr = pd.read_csv(root/"circuits/results/single_area_k16/linear_response.csv")

    fig, (a,b,c) = plt.subplots(1, 3, figsize=(WIDTH, 2.85), layout="constrained")
    fig.get_layout_engine().set(wspace=.09)
    for ax, bounds in [(a,(-600,335)), (c,(-95,120))]:
        ax.plot(bounds,bounds,ls="--",c="#838e95",lw=.9,zorder=1)
        ax.set(xlim=bounds,ylim=bounds)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color=GRID, linewidth=.55)

    for col, lab, color, marker in [("","Net",INK,"o"),("_exc","Excitatory",BLUE,"s"),("_inh","Inhibitory",ORANGE,"^")]:
        a.scatter(100*mf["pred"+col], 100*mf["sim"+col], label=lab,
                  s=26, color=color, marker=marker, edgecolors="white", linewidths=.32, zorder=3)
    a.set(xlabel="Predicted (%)", ylabel="Simulated (%)", title="A   Equal drive")
    a.set_xticks([-500,-250,0,250])
    a.set_yticks([-500,-250,0,250])
    legend_below(a, ncol=2)

    x = 100*mf["pred"]
    e1 = 100*(mf["sim"]-mf["pred"])
    e2 = 100*(mf["positive_net"]-mf["pred"])
    b.vlines(x, np.minimum(e1,e2), np.maximum(e1,e2), color="#77848e", linewidth=1.15, zorder=2)
    b.scatter(x, e1, s=31, marker="o", facecolors="white", edgecolors=BLUE,
              linewidths=1.03, label="Equal drive", zorder=3)
    b.scatter(x, e2, s=18, marker="D", facecolors=ORANGE, edgecolors="white",
              linewidths=.36, label="Positive point", zorder=4)
    b.set(xlabel="Predicted net (%)", ylabel="Net prediction error (pp)", title="B   Paired errors")
    b.set_box_aspect(1)
    b.set_ylim(-16.8,4.3)
    b.set_xticks([-300,-200,-100,0])
    b.yaxis.set_major_locator(MultipleLocator(5))
    decorate(b)
    legend_below(b,ncol=1)

    dropout_points(c,lr.assign(pred=100*lr.pred_survivor_change,sim=100*lr.sim_survivor_change),"pred","sim")
    c.set(xlabel="Predicted (%)", ylabel="Simulated (%)", title="C   Trained circuits")
    c.set_xticks([-75,-25,25,75])
    c.set_yticks([-75,-25,25,75])
    legend_below(c,ncol=2,title="Training dropout",title_fontsize=7.65)
    save(fig,"fig_theory")


def fig_summary(ioi,gt,flat,hier):
    panels=[("IOI\n18 models",ioi),("IOI, CRFM\n10 models",ioi[ioi.model.str.startswith("stanford")]),
            ("Greater-than\n18 models",gt),("One area\n20 circuits",circuits(flat)),("Three areas\n15 circuits",circuits(hier))]
    labels=["Direct loss","Suppressor / negative hold","Backup / nonnegative hold","Normalization clamp",
            "After all three holds","Interaction among holds"]
    cols=["loss","suppressors","positive","scale","other","interaction"]
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle
    data = np.column_stack([[100*d[k].cov(d.retain)/d.retain.var() for k in cols] for _,d in panels])
    cmap = LinearSegmentedColormap.from_list("signed", ["#9e442a","#f8f8f6","#195379"])
    norm = TwoSlopeNorm(vmin=-100,vcenter=0,vmax=100)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.93))
    fig.subplots_adjust(left=.32,right=.989,bottom=.16,top=.80)
    for i,j in np.ndindex(data.shape):
        value = float(data[i,j])
        label = f"{value:.1f}" if abs(value) >= .05 else "0.0"
        rgba = cmap(norm(value))
        rgb = [ch/12.92 if ch <= .04045 else ((ch+.055)/1.055)**2.4 for ch in rgba[:3]]
        luminance = .2126*rgb[0] + .7152*rgb[1] + .0722*rgb[2]
        color = INK if (luminance+.05)/.071 > 1.05/(luminance+.05) else "white"
        ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=rgba,edgecolor="white",linewidth=.75))
        ax.text(j,i,label.replace("-","−"),ha="center",va="center",color=color,fontsize=9.25)
    ax.set(xlim=(-.5,4.5),ylim=(5.5,-.5))
    ax.set_yticks(range(len(cols)),labels)
    ax.set_xticks(range(5),[k for k,_ in panels])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(2.5,color="white",lw=2.8)
    trans = ax.get_xaxis_transform()
    for x, label in [(1.0,"Language models"),(3.5,"Reaching circuits")]:
        ax.text(x,1.221,label,ha="center",va="bottom",fontweight="bold",fontsize=8.7,transform=trans)
    ax.plot([-.36,2.36],[1.181]*2, color="#8d979e",transform=trans,clip_on=False,lw=.55)
    ax.plot([2.64,4.36],[1.181]*2, color="#8d979e",transform=trans,clip_on=False,lw=.55)

    key = fig.add_axes([.485,.075,.35,.041])
    key.set(xlim=(-100,100),ylim=(0,1),yticks=[])
    bounds = np.linspace(-100,100,41)
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        key.add_patch(Rectangle((lo,0),hi-lo,1,color=cmap(norm((lo+hi)/2)),linewidth=0))
    key.set_xticks([-100,0,100],["−100%","0%","+100%"])
    key.tick_params(axis="x",which="both",length=0,pad=2,labelsize=7.65)
    for spine in key.spines.values():
        spine.set_visible(False)
    save(fig,"fig_summary")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root",type=Path)
    parser.add_argument("--mean-field-sensitivity", type=Path, default=None,
                        help="sensitivity CSV (default: bundled with script or under data_root/theory)")
    args=parser.parse_args()
    root=args.data_root
    sensitivity=args.mean_field_sensitivity
    if sensitivity is None:
        sensitivity = next((path for path in [sibling/"mean_field_sensitivity.csv",
                                              root/"theory/mean_field_sensitivity.csv"] if path.is_file()), None)
    if sensitivity is None:
        parser.error("provide the positive-drive CSV via --mean-field-sensitivity")
    troot=root/"results/transformers"
    croot=root/"circuits/results"
    ioi=models(troot,["06","07"])
    gt=models(troot,["08"])
    flat=pd.read_csv(croot/"single_area_lesion_sweep/summary.csv").query("k == 16")
    hier=pd.read_csv(croot/"three_area/summary.csv").query("lesion_area == 2")
    crfm = ioi[ioi.model.str.startswith("stanford")]
    for name, group in [("IOI", ioi), ("CRFM", crfm), ("Greater-than", gt), ("One area", flat),
                        ("Three areas", hier), ("One area, dropout", flat[flat.dropout > 0]),
                        ("Three areas, dropout", hier[hier.dropout > 0])]:
        eligible = group.dropna(subset=["D"])
        outcome = (eligible["retain"] if "retain" in eligible else eligible.f_lesion/eligible.f0)
        d_rank = eligible.D.rank()
        print(f"{name}: {len(eligible)}/{len(group)}, "
              f"rho(D,c)={d_rank.corr(eligible.net_compensation.rank()):.3f}, "
              f"rho(D,y)={d_rank.corr(outcome.rank()):.3f}")
    OUT.mkdir(exist_ok=True)
    fig_transformers(troot,ioi,gt)
    fig_flat(flat)
    fig_hier(hier)
    fig_summary(ioi,gt,flat,hier)
    fig_theory(root,sensitivity)

if __name__=="__main__":
    main()