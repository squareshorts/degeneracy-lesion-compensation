"""Check prompt-level outcomes and produce compact summaries of the strict-layer rerun."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

MODELS=("gpt2","gpt2-medium","pythia-160m")
TASKS=("ioi","greater-than")
def load(path):
    j=json.loads((path/"summary.json").read_text())
    with (path/"heldout_prompt_effects.csv").open() as inp:
        rows=list(csv.DictReader(inp))
    e=j["heldout"]; select=j["selection"]; first=select["earliest_lesioned_layer"]
    assert len(rows)==j["design"]["eval_n"]==e["n_eval"]
    assert min(h["layer"] for h in select["A"])==first
    assert all(x["layer"]>first for g in select["groups"].values() for x in g)
    assert j["exact_reference_validation_pass"]
    def arr(k): return np.array([float(r[k]) for r in rows])
    a,b,d=map(arr,("score_clean","score_lesion","score_direct_reference"))
    np.testing.assert_allclose((a-d).mean(),e["direct_loss_mean"],atol=2e-6)
    np.testing.assert_allclose((b-d).mean(),e["net_compensation"]["score_units"],atol=2e-6)
    np.testing.assert_allclose(np.abs(arr("full_hold_residual")).max(),e["exact_direct_reference_max_abs_error"])
    out={"model":j["design"]["model"],"task":j["design"]["task"],"n":len(rows),
         "direct_loss_pct_intact":100*(a-d).mean()/a.mean(),
         "total_deficit_pct_intact":100*(a-b).mean()/a.mean(),
         "intact_score":a.mean(),"lesioned_score":b.mean(),
         "calibration_intact_score":select["calibration_mean_clean_score"],
         "opposition_pct_calibration_intact":-select["most_negative_eligible_calibration_clean_DE_percent_intact"],
         "full_reference_max_abs_error":e["exact_direct_reference_max_abs_error"],
         "strict_matches":select["strict_matched_count"],
         "heads":" ".join(g["head"] for g in select["groups"].get("suppressor",[])),
         "first_lesioned_layer":first}
    stats=e["hold_effects"].copy()
    for key,vals in stats.items():
        v=arr("effect_"+key)
        np.testing.assert_allclose(v.mean(),vals["score_units"])
        np.testing.assert_allclose(100*v.mean()/a.mean(), vals["percent_intact_score"])
    stats["paired_s_minus_match"]=e["paired_suppressor_minus_strict_control"]
    stats["paired_five_minus_two"]=e.get("paired_fixed_five_minus_two")
    for key,vals in stats.items():
        if vals is None: continue
        if key=="paired_s_minus_match":
            v=arr("effect_suppressor")-arr("effect_strict_control")
            np.testing.assert_allclose(v.mean(),vals["score_units"])
        if key=="paired_five_minus_two":
            v=arr("effect_fixed_five")-arr("effect_suppressor")
            np.testing.assert_allclose(v.mean(),vals["score_units"])
        out[key+"_logits"]=vals["score_units"]
        out[key+"_pct_intact"]=vals["percent_intact_score"]
        out[key+"_pct_intact_ci_low"],out[key+"_pct_intact_ci_high"]=vals["percent_intact_score_95_ci"]
        if "fraction_of_direct_loss" in vals:
            out[key+"_pct_direct"]=100*vals["fraction_of_direct_loss"]
            out[key+"_pct_direct_ci_low"],out[key+"_pct_direct_ci_high"]=[100*x for x in vals["fraction_of_direct_loss_95_ci"]]
    return out, a, arr("effect_suppressor") if "effect_suppressor" in rows[0] else None

def save(path,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as out:
        wr=csv.DictWriter(out,fieldnames=columns);wr.writeheader();wr.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path); p.add_argument("--out",type=Path,required=True)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    comparative=[]
    for group in ("primary","support_restricted"):
        summary=[]
        for model in MODELS:
            for task in TASKS:
                out,a,e=load(args.results/group/model/task)
                out["analysis"]=group
                summary.append(out)
                if group=="primary":
                    if task=="ioi": first=(a,e)
                    else:
                        rng=np.random.default_rng(551623)
                        v=[]
                        for intc,sup in (first,(a,e)):
                            ix=rng.integers(0,len(intc),(10000,len(intc)))
                            v.append(100*sup[ix].mean(1)/intc[ix].mean(1))
                        lo,hi=np.quantile(v[0]-v[1],[.025,.975])
                        comparative.append({"model":model,"ioi_minus_year_pp_intact":next(x["suppressor_pct_intact"] for x in summary if x["model"]==model and x["task"]=="ioi")-out["suppressor_pct_intact"],"bootstrap95_lo":lo,"bootstrap95_hi":hi})
        save(args.out/(group+".csv"),summary)
    save(args.out/"task_contrast.csv",comparative)
    medium=[]
    for domain in ("main","heldout"):
        out,*_=load(args.results/"medium_factorial"/domain)
        out["domain"]=domain
        medium.append(out)
    save(args.out/"medium_fixed_groups.csv",medium)

if __name__=="__main__": main()
