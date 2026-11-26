r"""Linear-response theory of lesion compensation in the E/I network.

Near the operating point of the hold period, active units are linear: r = D x with
D = diag(1[x > 0]), and the fixed point satisfies x = W r + h.  Silencing the set A
changes surviving rates by

    dr_s = (I - D_s W_ss)^{-1} D_s W_sA (-r_A)                         (1)

and the readout (at clean normalization) by  sum_s c_s dr_s / s_clean.  Expanding the
resolvent as a sum over paths, every path from A to the readout ends on a surviving
excitatory unit; its sign is (sign of the coupling from A along the path) x (sign of
the unit's readout weight).  Paths through inhibitory units carry one minus sign per
inhibitory step, which is why withdrawn inhibition counts as compensation.

The resolvent splits exactly into the excitatory-input and inhibitory-input parts by
writing dx_s = W_sE dr_E + W_sI dr_I + W_sA(-r_A) and evaluating each term with the
dr from (1).  This module computes the prediction, compares it with simulation, and
summarizes the loop gains that decide whether a lesion is amplified.
"""

from __future__ import annotations

import numpy as np
import torch

from .task import EVAL, performance, test_set
from .budget import NOISE_SEED, direct_effects


@torch.no_grad()
def predict(net, k: int = 16) -> dict:
    u, target, d = test_set()
    nE, N = net.n_exc, net.N
    W = net.W().double()
    clean = net(u, noise_seed=NOISE_SEED)
    f0 = performance(clean["y"], d)
    DE = direct_effects(net, clean, d)
    A = torch.argsort(DE.mean(0), descending=True)[:k]
    surv = torch.ones(N, dtype=torch.bool)
    surv[A] = False
    s_idx = torch.nonzero(surv).squeeze(1)
    les = net(u, noise_seed=NOISE_SEED, lesion=A)
    fA = performance(les["y"], d)
    loss = DE[:, A].sum(1)

    # operating point: hold window, averaged over time (trial-specific)
    rc = clean["r"][:, -EVAL:].double()                     # (B, E, N)
    act = (rc > 0).double().mean(1)                         # fraction of window active
    c = (d.double() @ net.w_out.double())                   # (B, nE)
    s = clean["s"][:, -EVAL:].double().mean(1)              # (B,)
    rA = rc[:, :, A].mean(1)                                # (B, k)

    pred, pred_E, pred_I, loop = [], [], [], []
    Wss, WsA = W[s_idx][:, s_idx], W[s_idx][:, A]
    isE = (s_idx < nE)
    for b in range(u.shape[0]):
        Dm = torch.diag(act[b, s_idx])
        M = torch.eye(len(s_idx), dtype=torch.float64) - Dm @ Wss
        drive = Dm @ (WsA @ (-rA[b]))
        dr = torch.linalg.solve(M, drive)                   # (S,)
        w_read = torch.zeros(len(s_idx), dtype=torch.float64)
        w_read[isE] = c[b, s_idx[isE]] / s[b]
        pred.append(float(w_read @ dr))
        # split the input change to each unit into excitatory and inhibitory sources
        dxE = Wss[:, isE] @ dr[isE] + WsA @ (-rA[b])        # A is excitatory
        dxI = Wss[:, ~isE] @ dr[~isE]
        pred_E.append(float(w_read @ (Dm @ dxE)))
        pred_I.append(float(w_read @ (Dm @ dxI)))
        ev = torch.linalg.eigvals(Dm @ Wss).real.max()
        loop.append(float(ev))
    pred = np.array(pred)
    sim_comp = (fA - (f0 - loss)).numpy()                   # simulated net compensation
    L = loss.numpy().mean()
    # normalization contributes separately in simulation; compare survivor part only
    sim_surv = ((les["r"][:, -EVAL:, :nE] - clean["r"][:, -EVAL:, :nE])
                * (c.float()[:, None, :] / clean["s"][:, -EVAL:, None]))
    sim_surv[:, :, A] = 0
    sim_surv = sim_surv.sum(-1).mean(1).numpy()
    return dict(
        k=k,
        direct_loss=float(L),
        sim_net_compensation=float(sim_comp.mean() / L),
        sim_survivor_change=float(sim_surv.mean() / L),
        pred_survivor_change=float(pred.mean() / L),
        pred_excitation=float(np.mean(pred_E) / L),
        pred_disinhibition=float(np.mean(pred_I) / L),
        max_loop_eigenvalue=float(np.mean(loop)),
    )


@torch.no_grad()
def predict_dynamic(net, k: int = 16) -> dict:
    """Time-resolved first-order prediction: propagate dx through the clean run's active
    set, dx_{t+1} = (1-a) dx_t + a W (D_t dx_t on survivors  -  r_A,t on A).
    Exact except for units crossing threshold.  Also returns coupling strengths."""
    u, target, d = test_set()
    nE, N, a = net.n_exc, net.N, net.alpha
    W = net.W()
    clean = net(u, noise_seed=NOISE_SEED)
    f0 = performance(clean["y"], d)
    DE = direct_effects(net, clean, d)
    A = torch.argsort(DE.mean(0), descending=True)[:k]
    surv = torch.ones(N, dtype=torch.bool)
    surv[A] = False
    les = net(u, noise_seed=NOISE_SEED, lesion=A)
    fA = performance(les["y"], d)
    loss = DE[:, A].sum(1)
    r, B, T = clean["r"], u.shape[0], u.shape[1]
    dx = torch.zeros(B, N)
    drs = []
    for t in range(T):
        Dt = (r[:, t] > 0).float()
        dr = Dt * dx * surv
        dr[:, A] = -r[:, t, A]
        drs.append(dr)
        dx = (1 - a) * dx + a * dr @ W.T
    dr = torch.stack(drs, 1)[:, -EVAL:, :nE]
    c = d @ net.w_out
    w = c[:, None, :] / clean["s"][:, -EVAL:, None]
    pred_surv = (w * dr * surv[:nE]).sum(-1).mean(1)
    sim_surv = (w * (les["r"][:, -EVAL:, :nE] - r[:, -EVAL:, :nE]) * surv[:nE]).sum(-1).mean(1)
    L = loss.mean()
    # Coupling of the lesioned units into the rest of the circuit, and readout redundancy:
    # how well surviving excitatory readout weights can replace the lesioned ones.
    Wn = W.abs()
    WE_out = net.w_out.detach()
    wa = WE_out[:, A]
    ws = WE_out[:, surv[:nE]]
    sol = torch.linalg.lstsq(ws, wa).solution
    redundancy = 1 - float((ws @ sol - wa).norm() ** 2 / wa.norm() ** 2)
    return dict(
        k=k, direct_loss=float(L),
        sim_net_compensation=float((fA - (f0 - loss)).mean() / L),
        sim_survivor_change=float(sim_surv.mean() / L),
        pred_survivor_change=float(pred_surv.mean() / L),
        coupling_A_to_E=float(Wn[:nE][surv[:nE]][:, A].sum(1).mean()),
        coupling_A_to_I=float(Wn[nE:][:, A].sum(1).mean()),
        coupling_I_to_E=float(Wn[:nE][:, nE:].sum(1).mean()),
        readout_redundancy=redundancy,
    )


@torch.no_grad()
def path_gains(net, k: int = 16) -> dict:
    """One-step gains of the two paths from the lesioned set A to the readout, from the
    connectivity and the clean operating point (hold window):
        amplification  delta = c_s^T D_s W_sA r_A / L            (A -> E survivors)
        release        gamma = -c_s^T D_s W_sI G W_IA r_A / L     (A -> I -> E survivors)
    with G = (I - D_I W_II)^{-1} D_I the inhibitory population's own loop.  At first
    order, net compensation from one step is gamma - delta; the full response sums the
    same loop repeatedly (resolvent)."""
    u, _, d = test_set()
    nE, N = net.n_exc, net.N
    W = net.W().double()
    clean = net(u, noise_seed=NOISE_SEED)
    DE = direct_effects(net, clean, d)
    A = torch.argsort(DE.mean(0), descending=True)[:k]
    surv = torch.ones(nE, dtype=torch.bool)
    surv[A] = False
    sE = torch.nonzero(surv).squeeze(1)
    I = torch.arange(nE, N)
    r = clean["r"][:, -EVAL:].double()
    act = (r > 0).double().mean(1)
    rA = r[:, :, A].mean(1)
    c = d.double() @ net.w_out.double()
    s = clean["s"][:, -EVAL:].double().mean(1)
    L = DE[:, A].sum(1).double()
    g_list, d_list = [], []
    for b in range(u.shape[0]):
        DI = torch.diag(act[b, I])
        G = torch.linalg.solve(torch.eye(len(I), dtype=torch.float64) - DI @ W[I][:, I], DI)
        wread = c[b, sE] / s[b] * act[b, sE]
        amp = wread @ (W[sE][:, A] @ rA[b])
        rel = -(wread @ (W[sE][:, I] @ (G @ (W[I][:, A] @ rA[b]))))
        d_list.append(float(amp))
        g_list.append(float(rel))
    Lm = float(L.mean())  # ratio of means: per-trial L can be near zero
    return dict(release_gain=float(np.mean(g_list)) / Lm,
                amplification_gain=float(np.mean(d_list)) / Lm)
