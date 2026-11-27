"""Clean-calibrated, held-out transformer head holds.

Select groups before any outcome intervention. Run from any working directory:
python run_blind_holds.py --repo REPO --model gpt2 --out OUTPUT --task both
Defaults fix clean calibration seed 0, held-out seed 1, A=3 and S=2.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment


def head_key(head):
    return f"L{head[0]}H{head[1]}"


def select_groups(clean_mean, n_lesion=3, n_suppressors=2, relative_caliper=.25,
                  absolute_caliper=.02, layer_seed=1729):
    """Selections depend only on prompt-averaged clean direct effects."""
    scores = np.asarray(clean_mean, dtype=np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected a finite layer-by-head array of clean direct effects")
    heads = list(np.ndindex(scores.shape))
    positive = sorted((h for h in heads if scores[h] > 0), key=lambda h: (-scores[h], h))
    if len(positive) < n_lesion:
        raise ValueError("Not enough strictly positive clean direct effects for the specified lesion")
    a = positive[:n_lesion]
    first = min(l for l, _ in a)
    eligible = [h for h in heads if h not in a and h[0] > first]
    negative = sorted((h for h in eligible if scores[h] < 0), key=lambda h: (scores[h], h))
    if len(negative) < n_suppressors:
        raise ValueError("Not enough strictly negative eligible clean direct effects for the specified hold")
    s = negative[:n_suppressors]
    candidates = [h for h in eligible if h not in s]

    # Layer-only control is fixed by layer and seed, deliberately independent of effect sign.
    rng = random.Random(layer_seed)
    layer_available = candidates.copy()
    layer_map = {}
    for h in s:
        at_layer = [c for c in layer_available if c[0] == h[0]]
        if at_layer:
            c = rng.choice(at_layer)
            layer_map[h] = c
            layer_available.remove(c)

    # Maximize matching cardinality first, then minimize standardized absolute difference.
    # Dummy columns guarantee each target has a feasible row in empty/sparse support cases.
    n = len(s)
    miss = float(n + 1)
    cost = np.full((n, len(candidates) + n), 2 * miss, dtype=float)
    possible = {}
    nearest = {}
    for i, h in enumerate(s):
        caliper = max(absolute_caliper, relative_caliper * abs(scores[h]))
        cost[i, len(candidates):] = miss
        sign_match = [c for c in candidates if c[0] == h[0] and scores[c] < 0]
        nearest[h] = min(sign_match, key=lambda c: (abs(scores[c]-scores[h]), c), default=None)
        possible[h] = []
        for j, c in enumerate(candidates):
            if c in sign_match:
                gap = abs(scores[c] - scores[h])
                if gap <= caliper:
                    cost[i, j] = gap / caliper if caliper > 0 else 0
                    possible[h].append(c)
    row, col = linear_sum_assignment(cost)
    strict_map = {s[i]: candidates[j] for i, j in zip(row, col) if j < len(candidates) and cost[i, j] <= 1}

    def describe(h):
        return {"head": head_key(h), "layer": h[0], "index": h[1],
                "calibration_clean_direct_effect": float(scores[h])}

    diagnostic = []
    for h in s:
        nearest_head = nearest[h]
        diagnostic.append({
            **describe(h),
            "magnitude_caliper": max(absolute_caliper, relative_caliper * abs(scores[h])),
            "negative_same_layer_caliper_candidates": [describe(c) for c in possible[h]],
            "nearest_negative_same_layer": (None if nearest_head is None else {
                **describe(nearest_head), "absolute_gap": float(abs(scores[nearest_head]-scores[h]))
            }),
            "matched_control": describe(strict_map[h]) if h in strict_map else None,
            "layer_only_control": describe(layer_map[h]) if h in layer_map else None,
        })
    groups = {"A": a, "suppressor": s}
    if len(layer_map) == n:
        groups["layer_control"] = [layer_map[h] for h in s]
    if len(strict_map) == n:
        groups["strict_control"] = [strict_map[h] for h in s]
    report = {
        "A": [describe(h) for h in a],
        "groups": {k: [describe(h) for h in g] for k, g in groups.items() if k != "A"},
        "strict_common_support": len(strict_map) == n,
        "strict_matched_count": len(strict_map),
        "layer_control_seed": layer_seed,
        "layer_control_matched_count": len(layer_map),
        "heads": diagnostic,
    }
    return groups, report


def subset_ds(ds, first, stop, device):
    d = copy.copy(ds)
    for name in ("clean_tokens", "corrupt_tokens", "end_pos", "io_tok", "s_tok"):
        setattr(d, name, getattr(ds, name)[first:stop].to(device))
    for name in ("prompts", "corrupt_prompts", "template_id", "order"):
        setattr(d, name, getattr(ds, name)[first:stop])
    return d


def dataset(model, task, n, seed, split, eval_domain):
    from degeneracy_ioi.ioi_data import TEMPLATE_SETS, make_ioi_dataset
    if task == "ioi":
        key = "heldout" if split == "eval" and eval_domain == "heldout" else "main"
        return make_ioi_dataset(model, n, seed=seed, templates=TEMPLATE_SETS[key]), key
    from degeneracy_ioi import greater_than
    original = greater_than.NOUNS
    # Reuse the repository's tokenization, sampling and paired year-01 corruption.
    # Scope the noun vocabulary change to construction of this one dataset.
    offset = int(split == "eval" and eval_domain == "heldout")
    greater_than.NOUNS = original[offset::2]
    try:
        return greater_than.make_greater_than_dataset(model, n, seed=seed), greater_than.NOUNS.copy()
    finally:
        greater_than.NOUNS = original


def calibration_scores(model, ds, batch_size, device):
    from degeneracy_ioi.selfrepair import run_and_project
    total = None
    for i in range(0, len(ds), batch_size):
        d = subset_ds(ds, i, i+batch_size, device)
        f = run_and_project(model, d.clean_tokens, d.end_pos, d.io_tok, d.s_tok)
        values = f.head_direct_effect.detach().cpu().double().numpy().sum(axis=0)
        total = values if total is None else total + values
    return total / len(ds)


def evaluate(model, ds, groups, batch_size, device):
    import torch
    from degeneracy_ioi.budget import _hold_mlp_hooks, _ld
    from degeneracy_ioi.selfrepair import ablation_hooks, freeze_ln_hooks, prepare_runs, run_and_project
    A = groups["A"]
    first = min(l for l, _ in A)
    others = [(l, h) for l in range(first, model.cfg.n_layers) for h in range(model.cfg.n_heads)
              if (l, h) not in A]
    rows = []
    selected = sorted({h for group in groups.values() for h in group})
    for i in range(0, len(ds), batch_size):
        d = subset_ds(ds, i, i+batch_size, device)
        clean, corrupt = prepare_runs(model, d)
        les = ablation_hooks(A, corrupt, "resample")
        ablated = run_and_project(model, d.clean_tokens, d.end_pos, d.io_tok, d.s_tok, les)
        # Exact own-direct-effect denominator at the intact scale, including replacement writes.
        own_change = sum((ablated.proj_heads[:, l, h] - clean.proj_heads[:, l, h]) / clean.scale
                         for l, h in A)
        f_direct = clean.logit_diff + own_change
        validation = _ld(model, d, les + ablation_hooks(others, clean.cache, "resample")
                         + _hold_mlp_hooks(clean.cache, range(first, model.cfg.n_layers))
                         + freeze_ln_hooks(clean.cache, "all"))
        num = {"score_clean": clean.logit_diff, "score_lesion": ablated.logit_diff,
               "score_direct_reference": f_direct, "direct_loss": -own_change,
               "net_compensation": ablated.logit_diff - f_direct,
               "full_hold_residual": validation - f_direct}
        num.update({f"direct_clean_{head_key(h)}": clean.head_direct_effect[:, h[0], h[1]]
                    for h in selected})
        for name, g in groups.items():
            if name != "A":
                held = _ld(model, d, les + ablation_hooks(g, clean.cache, "resample"))
                num[f"score_{name}_held"] = held
                num[f"effect_{name}"] = ablated.logit_diff - held
        keys, values = zip(*num.items())
        stacked = torch.stack(values, dim=-1).detach().cpu().double().numpy()
        rows.extend(dict(prompt_id=i+j, prompt=d.prompts[j], corrupt_prompt=d.corrupt_prompts[j],
                         **dict(zip(keys, row.tolist()))) for j, row in enumerate(stacked))
    return rows


def summarize(rows, n_boot=4000, bootstrap_seed=12347):
    """Paired prompt bootstrap. Target/control effects always share the same lesion and prompts."""
    if len(rows) < 2:
        raise ValueError("At least two held-out prompts are needed")
    arr = {name: np.asarray([row[name] for row in rows], dtype=float)
           for name in rows[0] if name not in {"prompt_id", "prompt", "corrupt_prompt"}}
    if not all(np.isfinite(v).all() for v in arr.values()):
        raise ValueError("Nonfinite output; no inferential summaries")
    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(0, len(rows), (n_boot, len(rows)))
    loss = arr["direct_loss"]
    den = loss[idx].mean(axis=1)
    # Do not publish ratios when the sign of the distribution is unstable.
    denominator_positive = bool(loss.mean() > 0 and np.quantile(den, .025) > 0)
    def ci(x):
        return np.quantile(x, [.025, .975]).tolist()
    def estimate(v):
        vm = v[idx].mean(axis=1)
        ans = {"score_units": float(v.mean()), "score_units_95_ci": ci(vm)}
        if denominator_positive:
            good = den > 0
            ans.update(fraction_of_direct_loss=float(v.mean() / loss.mean()),
                       fraction_of_direct_loss_95_ci=ci(vm[good]/den[good]))
        return ans
    out = {"n_eval": len(rows), "n_boot": n_boot, "bootstrap_seed": bootstrap_seed,
           "clean_score_mean": float(arr["score_clean"].mean()),
           "lesioned_score_mean": float(arr["score_lesion"].mean()),
           "direct_reference_score_mean": float(arr["score_direct_reference"].mean()),
           "direct_loss_mean": float(loss.mean()), "direct_loss_95_ci": ci(den),
           "direct_loss_ratio_reported": denominator_positive,
           "ratio_excluded_nonpositive_bootstraps": int(np.sum(den <= 0)),
           "exact_direct_reference_max_abs_error": float(np.abs(arr["full_hold_residual"]).max()),
           "net_compensation": estimate(arr["net_compensation"]),
           "heldout_direct_effect_means_for_fixed_heads": {
               k.removeprefix("direct_clean_"): float(v.mean()) for k, v in arr.items()
               if k.startswith("direct_clean_")},
           "hold_effects": {k.removeprefix("effect_"): estimate(v) for k, v in arr.items()
                            if k.startswith("effect_")}}
    if "effect_strict_control" in arr:
        out["paired_suppressor_minus_strict_control"] = estimate(
            arr["effect_suppressor"] - arr["effect_strict_control"])
    else:
        out["paired_suppressor_minus_strict_control"] = None
    return out


def write_json(path, output):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--model-path", help="Local Hugging Face snapshot; otherwise load by model name")
    ap.add_argument("--task", choices=["ioi", "greater-than", "both"], default="both")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    ap.add_argument("--cal-n", type=int, default=120)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--cal-seed", type=int, default=0)
    ap.add_argument("--eval-seed", type=int, default=1)
    ap.add_argument("--eval-domain", choices=["heldout", "same"], default="heldout")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-lesion", type=int, default=3)
    ap.add_argument("--n-suppressors", type=int, default=2)
    ap.add_argument("--relative-caliper", type=float, default=.25)
    ap.add_argument("--absolute-caliper", type=float, default=.02)
    ap.add_argument("--layer-seed", type=int, default=1729)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--torch-threads", type=int, default=None)
    ap.add_argument("--toy", action="store_true", help="Random toy model for IOI smoke testing only")
    args = ap.parse_args()
    if (min(args.cal_n,args.batch_size,args.n_lesion,args.n_suppressors) < 1
            or args.eval_n < 2 or args.n_boot < 20 or args.cal_seed == args.eval_seed
            or min(args.relative_caliper,args.absolute_caliper) < 0):
        ap.error("Require positive sample/group sizes, ≥2 eval prompts, ≥20 bootstrap draws, "
                 "distinct seeds and nonnegative matching calipers")
    if args.toy and args.task != "ioi":
        ap.error("Toy tokenizer is suitable only for IOI")
    sys.path.insert(0, str(args.repo.resolve() / "transformers"))
    import torch
    from degeneracy_ioi.run_ioi import load_model, pick_device
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.cal_seed)
    torch.set_grad_enabled(False)
    device = pick_device(args.device)
    model = load_model(SimpleNamespace(toy=args.toy, seed=args.cal_seed, model_path=args.model_path,
                                       model=args.model, dtype=args.dtype), device)
    model.eval()
    for task in (["ioi", "greater-than"] if args.task == "both" else [args.task]):
        out = args.out / task
        out.mkdir(parents=True, exist_ok=True)
        base = {"task": task, "model": "toy" if args.toy else args.model,
                "model_source": args.model_path or args.model, "device": device,
                "dtype": args.dtype, "torch": torch.__version__, "cal_n": args.cal_n,
                "eval_n": args.eval_n, "cal_seed": args.cal_seed, "eval_seed": args.eval_seed,
                "eval_domain": args.eval_domain, "n_lesion": args.n_lesion,
                "n_suppressors": args.n_suppressors, "relative_caliper": args.relative_caliper,
                "absolute_caliper": args.absolute_caliper, "batch_size": args.batch_size}
        cal, cal_domain = dataset(model, task, args.cal_n, args.cal_seed, "cal", args.eval_domain)
        scores = calibration_scores(model, cal, args.batch_size, device)
        groups, matching = select_groups(scores, args.n_lesion, args.n_suppressors,
                                        args.relative_caliper, args.absolute_caliper, args.layer_seed)
        # Persist every fixed group before constructing or running a held-out prompt.
        write_json(out / "selection.json", {"design": base, "calibration_domain": cal_domain,
                                           "selection": matching})
        with (out / "calibration_heads.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["head", "layer", "index", "clean_direct_effect_mean"])
            writer.writerows([head_key(h), *h, scores[h]] for h in np.ndindex(scores.shape))
        eva, test_domain = dataset(model, task, args.eval_n, args.eval_seed, "eval", args.eval_domain)
        duplicate = len(set(cal.prompts) & set(eva.prompts))
        if args.eval_domain == "heldout" and duplicate:
            raise ValueError(f"Held-out design has {duplicate} shared prompt strings")
        for d, label in [(cal, "calibration"), (eva, "evaluation")]:
            with (out / f"{label}_prompts.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["prompt_id", "prompt", "corrupt_prompt"])
                writer.writerows((i, p, q) for i, (p, q) in enumerate(zip(d.prompts, d.corrupt_prompts)))
        print(task, "selected", {k:[head_key(h) for h in v] for k,v in groups.items()},
              "strict common support", matching["strict_common_support"], flush=True)
        rows = evaluate(model, eva, groups, args.batch_size, device)
        with (out / "heldout_prompt_effects.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        result = summarize(rows, args.n_boot)
        tolerance = {"float32": 1e-3, "float16": .05, "bfloat16": .2}[args.dtype]
        ok = result["exact_direct_reference_max_abs_error"] < tolerance
        design = {**base, "calibration_domain": cal_domain, "evaluation_domain": test_domain,
                  "unique_prompt_overlap": duplicate,
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        rec = {"design": design, "selection": matching, "heldout": result,
               "exact_reference_validation_pass": ok, "exact_reference_tolerance": tolerance}
        write_json(out / "summary.json", rec)
        print(task, "wrote", out, "direct reference verified:", ok, flush=True)
        if not ok:
            raise RuntimeError(f"Exact direct reference failed its tolerance for {task}; outputs retained for audit")


if __name__ == "__main__":
    main()
