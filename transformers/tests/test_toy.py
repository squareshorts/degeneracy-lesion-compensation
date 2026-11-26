"""Offline checks on a random toy transformer: run with `pytest -q` or `python tests/test_toy.py`."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from degeneracy_ioi import (ablation_hooks, decompose, freeze_ln_hooks, head_self_repair,  # noqa: E402
                            lesion_synergy, make_ioi_dataset, prepare_runs, run_and_project)
from degeneracy_ioi.toy import make_toy_model  # noqa: E402

torch.set_grad_enabled(False)
MODEL = make_toy_model(seed=1)
DS = make_ioi_dataset(MODEL, 30, seed=1)
CLEAN, CORRUPT = prepare_runs(MODEL, DS)


def test_logit_diff_reconstruction_is_exact():
    assert CLEAN.reconstruction_error() < 1e-4


def test_self_repair_decomposition_closes():
    for head in [(0, 1), (1, 3), (2, 0)]:
        r = head_self_repair(MODEL, DS, CLEAN, CORRUPT, head)
        assert r["residual"].abs().max() < 1e-4
        assert torch.allclose(r["self_repair"], r["attn"] + r["mlp"] + r["layernorm"] + r["fixed"],
                              atol=1e-4)
        assert r["fixed"].abs().max() < 1e-5  # embeddings and biases are upstream / constant


def test_frozen_final_layernorm_removes_ln_term():
    hooks = ablation_hooks([(1, 2)], CORRUPT) + freeze_ln_hooks(CLEAN.cache, "final")
    abl = run_and_project(MODEL, DS.clean_tokens, DS.end_pos, DS.io_tok, DS.s_tok, hooks)
    d = decompose(CLEAN, abl, (1, 2))
    assert d["layernorm"].abs().max() < 1e-5
    assert d["residual"].abs().max() < 1e-4


def test_resampling_from_clean_is_a_no_op():
    names = [f"blocks.{l}.attn.hook_z" for l in range(MODEL.cfg.n_layers)]
    _, same = MODEL.run_with_cache(DS.clean_tokens, names_filter=lambda n: n in names)
    r = head_self_repair(MODEL, DS, CLEAN, same, (1, 1), frozen_controls=False)
    assert r["dLD"].abs().max() < 1e-4


def test_synergy_symmetry_and_empty_set():
    r1 = lesion_synergy(MODEL, DS, [(1, 0)], [(2, 1)], CLEAN.logit_diff, CORRUPT)
    r2 = lesion_synergy(MODEL, DS, [(2, 1)], [(1, 0)], CLEAN.logit_diff, CORRUPT)
    assert abs(r1["D"] - r2["D"]) < 1e-5
    r0 = lesion_synergy(MODEL, DS, [(1, 0)], [], CLEAN.logit_diff, CORRUPT)
    assert abs(r0["D"]) < 1e-5


def test_budget_reference_is_reproduced_by_holding_everything_downstream():
    from degeneracy_ioi.budget import compensation_budget
    b = compensation_budget(MODEL, DS, CLEAN, CORRUPT, A=[(1, 0), (1, 2)],
                            suppressors=[(2, 1)], backups=[(2, 3)])
    assert b["check_hold_all_downstream_minus_direct"] < 1e-4
    assert abs(b["f_lesion"] - b["f_direct"] - b["total_compensation"]) < 1e-5


def test_path_patching_controls():
    from degeneracy_ioi.pathgain import path_gain
    r = path_gain(MODEL, DS, CLEAN, CORRUPT, A=[(0, 1), (1, 2)], S=[(2, 1), (2, 3)])
    assert r["check_none_reproduces_clean"] < 1e-5
    assert r["check_total_reproduces_lesion"] < 1e-4


def test_greater_than_metric_and_budget():
    from degeneracy_ioi.greater_than import make_greater_than_dataset
    from degeneracy_ioi.budget import compensation_budget
    gt = make_greater_than_dataset(MODEL, 40, seed=0)
    assert gt.io_tok.shape == gt.s_tok.shape and gt.io_tok.dim() == 2
    assert torch.allclose(gt.s_tok.sum(1), torch.zeros(len(gt)), atol=1e-5)  # +/- weights balance
    clean, corrupt = prepare_runs(MODEL, gt)
    assert clean.reconstruction_error() < 1e-4
    b = compensation_budget(MODEL, gt, clean, corrupt, A=[(1, 0), (1, 2)],
                            suppressors=[(2, 1)], backups=[(2, 3)])
    assert b["check_hold_all_downstream_minus_direct"] < 1e-4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
