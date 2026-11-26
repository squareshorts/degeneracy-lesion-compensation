"""Lesion budget for the three-area circuit, by cell class and by area.

Lesion: the k excitatory units of one area with the largest mean direct effect.
Measured, as fractions of the lesioned units' direct loss L:
  * output-level interventions (same as GPT-2): hold surviving E units with negative /
    positive clean direct effect, clamp normalization; holding all reproduces f_direct;
  * exact readout decomposition of the lesioned run by area and sign of clean DE
    (release = negative-DE units writing less against the answer);
  * exact circuit-level attribution: each surviving readout unit's change split by the
    presynaptic group (class x area) whose rate change drove it, plus threshold residual;
  * clamp tests: PV, SST, VIP or all interneurons held at clean rates during the lesion.
"""

from __future__ import annotations

import numpy as np
import torch

from .budget import NOISE_SEED, bootstrap_ci, bootstrap_ratio_ci, direct_effects
from .hier import CLASSES, N_AREAS
from .task import EVAL, performance, test_set


@torch.no_grad()
def group_attribution(net, clean, les, d, inA):
    nE, a = net.n_exc, net.alpha
    W = net.W()
    dr = les["r"] - clean["r"]
    B, T, N = dr.shape
    groups = [(c, ar) for c in range(4) for ar in range(N_AREAS)]
    gmask = {g: ((net.cls == g[0]) & (net.area == g[1])) for g in groups}
    dx = {g: torch.zeros(B, N) for g in groups}
    hist = {g: [] for g in groups}
    for t in range(T):
        for g in groups:
            hist[g].append(dx[g])
            m = gmask[g]
            dx[g] = (1 - a) * dx[g] + a * dr[:, t][:, m] @ W[:, m].T
    rc, rl = clean["r"][:, -EVAL:, :nE], les["r"][:, -EVAL:, :nE]
    surv = ~inA[:nE]
    active = (rc > 0) & (rl > 0) & surv
    w = (d @ net.w_out)[:, None, :] / clean["s"][:, -EVAL:, None]
    out, tot = {}, 0
    for g in groups:
        x = torch.stack(hist[g], 1)[:, -EVAL:, :nE]
        v = (w * x * active).sum(-1).mean(1)
        out[f"{CLASSES[g[0]]}{g[1] + 1}"] = v
        tot = tot + v
    total_surv = (w * (rl - rc) * surv).sum(-1).mean(1)
    out["threshold"] = total_surv - tot
    return out


@torch.no_grad()
def analyze_hier(net, lesion_area: int = 1, k: int = 8) -> dict:
    u, _, d = test_set()
    nE, N = net.n_exc, net.N
    run = lambda **kw: net(u, noise_seed=NOISE_SEED, **kw)  # noqa: E731
    clean = run()
    f0 = performance(clean["y"], d)
    DE = direct_effects(net, clean, d)                                # (B, nE)
    areaE = net.area[:nE]
    score = DE.mean(0).clone()
    score[areaE != lesion_area] = -np.inf
    A = torch.argsort(score, descending=True)[:k]
    inA = torch.zeros(N, dtype=torch.bool)
    inA[A] = True
    les = run(lesion=A)
    fA = performance(les["y"], d)
    L = DE[:, A].sum(1)
    f_direct = f0 - L
    C = fA - f_direct
    Lm = float(L.mean())
    B_ = u.shape[0]

    def hold_E(sel):
        m = torch.zeros(B_, N, dtype=torch.bool)
        m[:, :nE] = sel & ~inA[:nE][None, :]
        return m

    def hold_cls(c):
        m = torch.zeros(B_, N, dtype=torch.bool)
        m[:, net.cls == c] = True
        return m

    neg = DE < 0
    res = dict(lesion_area=lesion_area + 1, k=k, f0=float(f0.mean()), f_lesion=float(fA.mean()),
               direct_loss=Lm, retained=float(fA.mean() / f0.mean()),
               net_compensation=float(C.mean()) / Lm,
               net_compensation_ci=bootstrap_ratio_ci(C.numpy(), L.numpy()))
    conds = dict(suppressors=dict(hold=hold_E(neg)), backups=dict(hold=hold_E(~neg)),
                 normalization=dict(clamp_s=True))
    for name, kw in conds.items():
        o = run(lesion=A, ref=clean, **kw)
        Ck = (fA - performance(o["y"], d)).numpy()
        res[f"share_{name}"] = float(Ck.mean()) / Lm
    o = run(lesion=A, ref=clean, hold=hold_E(neg | ~neg), clamp_s=True)
    res["check_all_inputs_held"] = float((performance(o["y"], d) - f_direct).abs().max())

    # exact readout decomposition by area and sign of clean DE
    rE_c, rE_l = clean["r"][:, -EVAL:, :nE], les["r"][:, -EVAL:, :nE]
    s_c, s_l = clean["s"][:, -EVAL:], les["s"][:, -EVAL:]
    c = d @ net.w_out
    dE = ((rE_l - rE_c) * c[:, None, :] / s_c[:, :, None]).mean(1)
    keep = ~inA[:nE]
    for ar in range(N_AREAS):
        inar = (areaE == ar)[None, :] & keep[None, :]
        res[f"readout_release_area{ar + 1}"] = float((dE * (neg & inar)).sum(1).mean()) / Lm
        res[f"readout_positive_area{ar + 1}"] = float((dE * (~neg & inar)).sum(1).mean()) / Lm
    res["readout_normalization"] = float(
        ((rE_l * c[:, None, :]).sum(-1) * (1 / s_l - 1 / s_c)).mean(1).mean()) / Lm

    # circuit-level attribution by presynaptic class x area
    att = group_attribution(net, clean, les, d, inA)
    for key, v in att.items():
        res[f"attr_{key}"] = float(v.mean()) / Lm
    res["check_attribution"] = abs(res["net_compensation"] - (
        sum(res[f"attr_{k_}"] for k_ in att) + res["readout_normalization"]))

    # clamp tests: interneuron class held at clean rates during the lesion
    for ci, name in [(1, "PV"), (2, "SST"), (3, "VIP")]:
        o = run(lesion=A, ref=clean, hold=hold_cls(ci))
        res[f"clamp_{name}_retained"] = float(performance(o["y"], d).mean() / f0.mean())
        res[f"clamp_{name}_rateE"] = float(o["r"][:, -EVAL:, :nE].mean())
    m = torch.zeros(B_, N, dtype=torch.bool)
    m[:, nE:] = True
    o = run(lesion=A, ref=clean, hold=m)
    res["clamp_allI_retained"] = float(performance(o["y"], d).mean() / f0.mean())
    res["clamp_allI_rateE"] = float(o["r"][:, -EVAL:, :nE].mean())
    res["rateE_clean"] = float(clean["r"][:, -EVAL:, :nE].mean())

    # degeneracy: lesion synergy with the 16 strongest positive compensators
    gain = (direct_effects(net, les, d) - DE).mean(0)
    gain[A] = -np.inf
    cand = [int(i) for i in torch.argsort(gain, descending=True) if DE[:, i].mean() > 0][:16]
    Bk = torch.tensor(cand, dtype=torch.long)
    fB = performance(run(lesion=Bk)["y"], d)
    fAB = performance(run(lesion=torch.cat([A, Bk]))["y"], d)
    Dpp = ((f0 - fAB) - (f0 - fA) - (f0 - fB)) / f0.mean()
    res["D"] = float(Dpp.mean())
    res["D_ci"] = bootstrap_ci(Dpp.numpy())
    # mean rates by class and area (clean)
    for ci in range(4):
        for ar in range(N_AREAS):
            mm = (net.cls == ci) & (net.area == ar)
            res[f"rate_{CLASSES[ci]}{ar + 1}"] = float(clean["r"][:, -EVAL:, mm].mean())
    return res
