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

OUT = Path(__file__).resolve().parent / "figs"
BLUE, ORANGE, GREEN, GREY, PURPLE = "#245984", "#AD542C", "#237568", "#63676D", "#795885"
MECH = ("hold_suppressors", "hold_backups", "clamp_layernorm")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold",
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.axisbelow": True})

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.06)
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
    fig = plt.figure(figsize=(7.4, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 1])
    a = fig.add_subplot(grid[0, :])
    conditions = [("05*/gpt2_seed0", "GPT-2 small\nseed 0"), ("05*/gpt2_seed1", "Seed 1"), ("03*/gpt2_seed2", "Seed 2"),
                  ("04*/gpt2_heldout", "Held-out\ntemplates"), ("04*/gpt2_blind", "GPT-2 small\nblind"),
                  ("04*/gpt2-medium_blind", "GPT-2 med.\nblind"), ("04*/pythia-160m_blind", "Pythia-160M\nblind")]
    x = np.arange(len(conditions))
    for off, key, color, mark, name in zip([-.18, 0, .18], MECH, [ORANGE, BLUE, GREEN], ["o","s","^"],
                                           ["Suppressor hold","Backup hold","LayerNorm clamp"]):
        for i,(pattern, _) in enumerate(conditions):
            b = read(next(troot.glob(pattern)) / "compensation_budget.json")
            m = b["mechanisms"][key]
            v = 100*m["compensation_removed"]/(b["f0"]-b["f_direct"])
            ci = m.get("share_of_direct_loss_ci")
            if ci:
                a.vlines(x[i]+off,100*ci[0],100*ci[1], color=color,lw=1)
            a.plot(x[i]+off,v,mark,color=color,ms=6,label=name if i == 0 else None)
    for i, (pattern, _) in enumerate(conditions):
        result = read(next(troot.glob(pattern)) / "compensation_budget.json")
        loss = result["f0"] - result["f_direct"]
        net = result["total_compensation"]
        joint = result["mechanisms"]["hold_all_three"]["compensation_removed"]
        a.plot(i+.28, 100*(net-joint)/loss, "D", color=PURPLE, ms=4,
               label="After joint hold" if i == 0 else None)
        a.plot(i, 100*net/loss, "_", color="black", ms=12, mew=1.6,
               label="Net" if i == 0 else None)
    a.axhline(0, color=".65", lw=.65)
    a.set(xticks=x, xticklabels=[c[1] for c in conditions], ylabel="Effect (% of direct loss)")
    a.set_title("A   Indirect-object identification",pad=23)
    a.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=5,fontsize=7.5)
    a.grid(axis="y",alpha=.19)
    for j,(d,title) in enumerate([(ioi,"B   Indirect object"),(gt,"C   Greater-than")]):
        a=fig.add_subplot(grid[1,j])
        terms=pd.DataFrame({"Supp.":d.suppressors,"Backup":d.positive,"Scale":d.scale,
                            "Remainder":d.other+d.interaction,"Loss":d.loss})
        rng=np.random.default_rng(23)
        for i,(_,v) in enumerate(terms.items()):
            a.scatter(i+rng.uniform(-.13,.13,len(v)),v*100,s=9,alpha=.55,color=GREY,linewidths=0)
            a.plot(i,v.mean()*100,"_",ms=18,mew=2,color=BLUE)
        a.axhline(0,color="0.55",lw=.65)
        a.set_xticks(range(5),terms.columns,rotation=25,ha="right")
        a.set_ylim(-150,110)
        a.set_title(title)
        if j==0:
            a.set_ylabel("% of intact score")
        a.grid(axis="y",alpha=.18)
    save(fig,"fig_transformers")

def groupbars(ax,d,cols,labels,colors):
    levels=sorted(d.dropout.unique())
    x=np.arange(len(levels))
    w=.79/len(cols)
    for j,(col,label,color) in enumerate(zip(cols,labels,colors)):
        groups=d.groupby("dropout")[col]
        ax.bar(x+(j-(len(cols)-1)/2)*w,100*groups.mean(),w*.88,color=color,label=label,
               yerr=100*groups.std(),capsize=2,error_kw={"lw":.8})
    ax.set_xticks(x,[f"{v:.1f}" for v in levels])
    ax.set_xlabel("Training dropout")
    ax.axhline(0,color="0.35",lw=.7)
    ax.grid(axis="y",alpha=.16)
    return x

def fig_flat(d):
    fig,axes=plt.subplots(1,3,figsize=(8.6,3.15),layout="constrained")
    a,b,c=axes
    cols=["attr_excitation","attr_disinhibition","attr_threshold_residual","attr_normalization"]
    x=groupbars(a,d,cols,["Excitatory","Inhibitory","Threshold","Scale"],[BLUE,ORANGE,PURPLE,GREEN])
    a.plot(x,100*d.groupby("dropout").net_compensation.mean(),"_",ms=15,mew=1.8,color="black",label="Net")
    a.set(title="A   Input to survivors",ylabel="% of direct loss")
    a.legend(fontsize=7,ncol=2,loc="lower right")
    groupbars(b,d,["share_suppressors","share_backups","share_normalization"],["Negative","Nonnegative","Scale"],
              [ORANGE,BLUE,GREEN])
    b.set_title("B   Output interventions")
    b.legend(fontsize=7)
    for p,g in d.groupby("dropout"):
        c.scatter(g.D,g.net_compensation*100,label=f"{p:.1f}",s=24,color=plt.cm.viridis(.1+2.65*p))
    c.axhline(0,color="0.55",lw=.6)
    c.axvline(0,color="0.55",lw=.6)
    c.set(title="C   Joint lesions",xlabel="Lesion synergy",ylabel="Net compensation (%)")
    c.legend(title="Dropout",fontsize=7,title_fontsize=7,ncol=2)
    save(fig,"fig_flat")

def fig_hier(d):
    d=d.copy()
    fig,axes=plt.subplots(1,3,figsize=(8.65,3.3),layout="constrained")
    a,b,c=axes
    for cls in ["E","PV","SST","VIP"]:
        d[cls]=d[[f"attr_{cls}{i}" for i in (1,2,3)]].sum(axis=1)
    x=groupbars(a,d,["E","PV","SST","VIP"],["E","PV","SST","VIP"],[BLUE,ORANGE,GREEN,PURPLE])
    a.plot(x,100*d.groupby("dropout").net_compensation.mean(),"_",ms=15,mew=1.8,color="black",label="Net")
    a.set(title="A   Presynaptic input",ylabel="% of direct loss")
    a.legend(fontsize=7,ncol=2)
    for i in (1,2,3):
        d[f"I{i}"]=d[[f"attr_{cls}{i}" for cls in ["PV","SST","VIP"]]].sum(axis=1)
    groupbars(b,d,["I1","I2","I3"],["Upstream","Lesioned","Downstream"],[BLUE,ORANGE,GREEN])
    b.set_title("B   Inhibitory input")
    b.legend(fontsize=7)
    group=d.groupby("dropout").mean(numeric_only=True)
    for col,lab,color,m in [("retained","Free","black","o"),("clamp_PV_retained","PV",ORANGE,"s"),
                        ("clamp_SST_retained","SST",GREEN,"v"),("clamp_VIP_retained","VIP",PURPLE,"^"),
                        ("clamp_allI_retained","All inhibitory",BLUE,"D")]:
        c.plot(group.index,100*group[col],marker=m,ms=4,lw=1,color=color,label=lab,ls="--" if lab=="Free" else "-")
    c.set(title="C   Holding interneurons",xlabel="Training dropout",ylabel="Retained score (%)",
          xticks=group.index,ylim=(-4,108))
    c.legend(fontsize=7,ncol=2,loc="center right")
    c.grid(axis="y",alpha=.18)
    save(fig,"fig_hier")

def fig_theory(root):
    mf=pd.read_json(root/"theory/meanfield_check.json")
    lr=pd.read_csv(root/"circuits/results/single_area_k16/linear_response.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(7.3,3.4),layout="constrained")
    for col,lab,color,m in [("","Net","black","o"),("_exc","Excitatory",BLUE,"s"),("_inh","Inhibitory",ORANGE,"^")]:
        a.scatter(100*mf["pred"+col],100*mf["sim"+col],label=lab,s=24,c=color,marker=m)
    for ax,lim in [(a,(-595,310)),(b,(-95,120))]:
        ax.plot(lim,lim,ls="--",c=".6",lw=.8)
        ax.set(xlim=lim,ylim=lim,xlabel="Predicted (% of direct loss)")
    a.set(ylabel="Simulated (% of direct loss)",title="A   Linear random networks")
    a.legend(fontsize=8)
    for p,g in lr.groupby("dropout"):
        b.scatter(100*g.pred_survivor_change,100*g.sim_survivor_change,s=25,label=f"{p:.1f}",color=plt.cm.viridis(.1+2.65*p))
    b.set(title="B   Trained single-area circuits")
    b.legend(fontsize=7,title="Dropout",title_fontsize=7,ncol=2)
    save(fig,"fig_theory")

def fig_summary(ioi,gt,flat,hier):
    panels=[("IOI\n18 models",ioi),("IOI, CRFM\n10 models",ioi[ioi.model.str.startswith("stanford")]),
            ("Greater-than\n18 models",gt),("One area\n20 circuits",circuits(flat)),("Three areas\n15 circuits",circuits(hier))]
    labels=["Direct loss","Suppressor / negative hold","Backup / nonnegative hold","Normalization clamp",
            "After all three holds","Interaction among holds"]
    cols=["loss","suppressors","positive","scale","other","interaction"]
    from matplotlib.colors import TwoSlopeNorm
    data=np.column_stack([[100*d[k].cov(d.retain)/d.retain.var() for k in cols] for _,d in panels])
    fig,ax=plt.subplots(figsize=(7.5,3.4),layout="constrained")
    ax.imshow(data,cmap="RdBu",norm=TwoSlopeNorm(vmin=-100,vcenter=0,vmax=100),aspect="auto")
    for i,j in np.ndindex(data.shape):
        v=data[i,j]
        label=f"{v:.1f}" if abs(v)>=.05 else "0.0"
        ax.text(j,i,label.replace("-","−"),ha="center",va="center",color=("white" if abs(v)>53 else "#202020"),fontsize=10)
    ax.set_yticks(range(len(cols)),labels)
    ax.set_xticks(range(5),[k for k,_ in panels])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(2.5,color="white",lw=3)
    save(fig,"fig_summary")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root",type=Path)
    root=parser.parse_args().data_root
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
    fig_theory(root)

if __name__=="__main__":
    main()
