"""Re-evaluate both hold protocols and medium fixed-group factorial with strict later-layer eligibility."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import run_blind_holds as p
from run_support_restricted import support_restricted_groups

FIVE_MEDIUM = [(22,14),(23,3),(22,5),(17,12),(23,0)]


def clean_profile(model, ds, batch_size, device):
    from degeneracy_ioi.selfrepair import run_and_project
    head_sum = 0.0
    score_sum = 0.0
    for i in range(0,len(ds),batch_size):
        d=p.subset_ds(ds,i,i+batch_size,device)
        z=run_and_project(model,d.clean_tokens,d.end_pos,d.io_tok,d.s_tok)
        head_sum += z.head_direct_effect.detach().cpu().double().numpy().sum(axis=0)
        score_sum += z.logit_diff.detach().cpu().double().numpy().sum()
    return head_sum / len(ds), float(score_sum / len(ds))


def csv_rows(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def prompt_rows(ds):
    return [dict(prompt_id=i,prompt=x,corrupt_prompt=y) for i,(x,y) in
            enumerate(zip(ds.prompts,ds.corrupt_prompts))]


def group_summary(groups,candidate):
    return [p.head_key(h) for h in groups[candidate]]


def output_summary(rows, opts, matching, out, designs):
    data=p.summarize(rows)
    clean=np.array([row['score_clean'] for row in rows],float)
    rng=np.random.default_rng(data['bootstrap_seed'])
    idx=rng.integers(0,len(rows),(data['n_boot'],len(rows)))
    denom=clean[idx].mean(1)
    intact_mean=clean.mean()
    data["clean_score_95_ci"]=np.quantile(denom,[.025,.975]).tolist()
    valid=float(np.quantile(denom,.025))>0
    if valid:
        selector=denom>0
        for k,item in data["hold_effects"].items():
            v=np.array([row[f"effect_{k}"] for row in rows],float)
            item["percent_intact_score"]=float(100*v.mean()/intact_mean)
            item["percent_intact_score_95_ci"]=np.quantile(
                (100*v[idx].mean(1)/denom)[selector],[.025,.975]).tolist()
        paired=data["paired_suppressor_minus_strict_control"]
        if paired is not None:
            v=np.array([r['effect_suppressor'] - r['effect_strict_control'] for r in rows],float)
            paired["percent_intact_score"]=float(100*v.mean()/intact_mean)
            paired["percent_intact_score_95_ci"]=np.quantile(
                (100*v[idx].mean(1)/denom)[selector],[.025,.975]).tolist()
        if rows and "effect_fixed_five" in rows[0] and "effect_suppressor" in rows[0]:
            v=np.array([r['effect_fixed_five']-r['effect_suppressor'] for r in rows],float)
            delta=v[idx].mean(1)
            loss=np.array([r['direct_loss'] for r in rows],float)
            loss_den=loss[idx].mean(1)
            positive=loss_den>0
            extra={
                'score_units': float(v.mean()),'score_units_95_ci':np.quantile(delta,[.025,.975]).tolist(),
                'percent_intact_score': float(100*v.mean()/intact_mean),
                'percent_intact_score_95_ci':np.quantile((100*delta/denom)[selector],[.025,.975]).tolist()
            }
            if data['direct_loss_ratio_reported']:
                extra.update(fraction_of_direct_loss=float(v.mean()/loss.mean()),
                             fraction_of_direct_loss_95_ci=np.quantile(
                                 (delta/loss_den)[positive],[.025,.975]).tolist())
            data['paired_fixed_five_minus_two']=extra
    for target in matching.get("heads",[]):
        h=target["head"]
        if h in data["heldout_direct_effect_means_for_fixed_heads"] and intact_mean>0:
            target["evaluation_clean_DE_percent_intact"]=100*data["heldout_direct_effect_means_for_fixed_heads"][h]/intact_mean
    valid_err=data["exact_direct_reference_max_abs_error"]<1e-3
    report={"design":designs,"selection":matching,"heldout":data,
            "exact_reference_validation_pass":valid_err,"exact_reference_tolerance":1e-3}
    out.mkdir(parents=True,exist_ok=True)
    csv_rows(out/"heldout_prompt_effects.csv",rows)
    p.write_json(out/"summary.json",report)
    print("wrote",out,"numeric validation",valid_err,flush=True)
    if not valid_err:
        raise RuntimeError("Exact reference tolerance exceeded")


def proj_rows(rows,names):
    result=[]
    for row in rows:
        keep={k:v for k,v in row.items() if not k.startswith(
            ("effect_","score_primary_","score_support_","score_medium_"))}
        for old,new in names.items():
            if f"effect_{old}" in row:
                keep[f"effect_{new}"]=row[f"effect_{old}"]
                keep[f"score_{new}_held"]=row[f"score_{old}_held"]
        result.append(keep)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--model-path',type=Path,required=True)
    ap.add_argument('--task',choices=['ioi','greater-than','both'],default='both')
    ap.add_argument('--n',type=int,default=200)
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--torch-threads',type=int,default=3)
    args=ap.parse_args()
    sys.path.insert(0,str(args.repo.resolve()/'transformers'))
    import torch
    from degeneracy_ioi.run_ioi import load_model
    torch.set_num_threads(args.torch_threads)
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    model=load_model(SimpleNamespace(toy=False,model=args.model,
                     model_path=str(args.model_path),dtype='float32'), 'cpu')
    model.eval()
    task_list=['ioi','greater-than'] if args.task=='both' else [args.task]
    for task in task_list:
        cal,domain=p.dataset(model,task,args.n,0,'cal','heldout')
        scores,cal_intact=clean_profile(model,cal,args.batch_size,'cpu')
        pri,pri_meta=p.select_groups(scores)
        sup,sup_meta=support_restricted_groups(scores)
        assert pri["A"]==sup["A"]
        all_groups={'A':pri['A']}
        names_pri={}; names_sup={}
        def register(groups,prefix):
            names={}
            for k,g in groups.items():
                if k=='A':
                    continue
                alias=next((existing for existing,heads in all_groups.items()
                            if existing!='A' and set(g)==set(heads)),None)
                if alias is None:
                    alias=f"{prefix}_{k}"
                    all_groups[alias]=g
                names[alias]=k
            return names
        names_pri=register(pri,"primary")
        names_sup=register(sup,"support")
        if args.model=='gpt2-medium' and task=='ioi':
            first=min(h[0] for h in pri["A"])
            assert all(h[0]>first and scores[h]<0 and h not in pri["A"] for h in FIVE_MEDIUM)
            all_groups["medium_fixed_five"]=FIVE_MEDIUM
        else:
            first=min(h[0] for h in pri["A"])
        assert all(h[0]>first for k,g in all_groups.items() if k!="A" for h in g)
        cal_meta={"calibration_mean_clean_score":cal_intact,"earliest_lesioned_layer":first,
                  "eligibility":"surviving heads with layer > earliest lesioned layer",
                  "most_negative_eligible_head":pri_meta['groups']['suppressor'][0]['head'],
                  "most_negative_eligible_calibration_clean_direct_effect":pri_meta['groups']['suppressor'][0]['calibration_clean_direct_effect'],
                  "most_negative_eligible_calibration_clean_DE_percent_intact":
                  (100*pri_meta['groups']['suppressor'][0]['calibration_clean_direct_effect']/cal_intact
                   if cal_intact>0 else None)}
        stage=args.out/'calibration'/args.model/task
        stage.mkdir(parents=True,exist_ok=True)
        design={"task":task,"model":args.model,"checkpoint_revision":args.model_path.name,
                "device":"cpu","dtype":"float32","cal_n":args.n,"eval_n":args.n,
                "cal_seed":0,"eval_seed":1,"calibration_domain":domain,"n_lesion":3,"n_suppressors":2,
                "relative_caliper":.25,"absolute_caliper":.02,"batch_size":args.batch_size,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        for variant,match in [('primary',pri_meta),('support_restricted',sup_meta)]:
            match.update(cal_meta)
            p.write_json(stage/f"{variant}_selection.json",{"design":design,"selection":match})
        csv_rows(stage/"calibration_heads.csv",[dict(head=p.head_key(h),layer=h[0],index=h[1],
                clean_direct_effect_mean=float(scores[h])) for h in np.ndindex(scores.shape)])
        csv_rows(stage/"calibration_prompts.csv",prompt_rows(cal))
        print(args.model,task,"fixed groups",{k:[p.head_key(a) for a in v] for k,v in all_groups.items()},flush=True)
        eva,test_domain=p.dataset(model,task,args.n,1,'eval','heldout')
        assert not(set(cal.prompts)&set(eva.prompts))
        rows=p.evaluate(model,eva,all_groups,args.batch_size,'cpu')
        held_design={**design,"evaluation_domain":test_domain,"unique_prompt_overlap":0}
        output_summary(proj_rows(rows,names_pri),args,copy.deepcopy(pri_meta),
                       args.out/'primary'/args.model/task,held_design)
        output_summary(proj_rows(rows,names_sup),args,copy.deepcopy(sup_meta),
                       args.out/'support_restricted'/args.model/task,held_design)
        if "medium_fixed_five" in all_groups:
            two_alias=next(k for k,v in names_pri.items() if v=="suppressor")
            compare={two_alias:"suppressor","medium_fixed_five":"fixed_five"}
            group_meta=copy.deepcopy(pri_meta)
            group_meta["groups"]["fixed_five"]=[{"head":p.head_key(h),
               "layer":h[0],"index":h[1],"calibration_clean_direct_effect":float(scores[h])}
                for h in FIVE_MEDIUM]
            output_summary(proj_rows(rows,compare),args,copy.deepcopy(group_meta),
                           args.out/'medium_factorial'/'heldout',held_design)
            main_alias={k:all_groups[k] for k in tuple(compare)+('A',)}
            main_rows=p.evaluate(model,cal,main_alias,args.batch_size,'cpu')
            output_summary(proj_rows(main_rows,compare),args,copy.deepcopy(group_meta),
                           args.out/'medium_factorial'/'main',
                           {**design,"eval_seed":0,"evaluation_domain":"main (calibration reused; descriptive reconstruction)",
                            "unique_prompt_overlap":len(set(cal.prompts))})


if __name__=='__main__':
    main()
