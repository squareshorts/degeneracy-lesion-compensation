r"""Lesion compensation budget for the E/I network, matched to the transformer analysis.

Performance f (per trial) is linear in excitatory rates at fixed normalization:
    f = mean_{t in EVAL} [ sum_i c_i r_{i,t} / s_t ] + d . b_out,     c_i = d . W_out[:, i].
The direct effect of unit i is DE_i = mean_t c_i r_{i,t} / s_t.

Lesion A = the k excitatory units with the largest mean DE (silenced throughout).
No-compensation reference: f_direct = f0 - sum_{i in A} DE_i (everything else
held at its clean trajectory).  Total compensation C = f(A) - f_direct.

Each mechanism is removed by intervention with A still lesioned; its contribution
is f(A) - f(A, mechanism held), reported as a fraction of the direct loss
f0 - f_direct, exactly as in the GPT-2 analysis:
    inhibition      : every inhibitory unit held at its clean rates (no release of
                      inhibition; the biological mechanism)
    suppressors     : excitatory units with negative clean DE on that trial held
    backups         : excitatory units with positive clean DE on that trial held
    normalization   : readout normalization signal s clamped at clean values
Holding suppressors + backups + normalization holds every input to the readout and
must reproduce f_direct exactly (check).  Suppressors and backups are the
output-level classes used for the transformer (sign of clean direct effect);
inhibition is the circuit-level cause.
"""

from __future__ import annotations

import numpy as np
import torch

from .task import EVAL, performance, test_set

NOISE_SEED = 12345


def bootstrap_ratio_ci(num, den, n_boot=2000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def bootstrap_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


@torch.no_grad()
def direct_effects(net, out, d):
    """(B, n_exc) direct effect of each excitatory unit, at that run's own s."""
    rE = out["r"][:, -EVAL:, : net.n_exc]
    s = out["s"][:, -EVAL:]
    c = d @ net.w_out  # (B, n_exc)
    return (rE * c[:, None, :] / s[:, :, None]).mean(1)


@torch.no_grad()
def balance_stats(net, out):
    """Mean E and I rates and E/I input balance onto excitatory units."""
    W = net.W()
    nE = net.n_exc
    r = out["r"]
    exc_in = r[..., :nE] @ W[:nE, :nE].T            # (B,T,nE) >= 0
    inh_in = r[..., nE:] @ W[:nE, nE:].T            # (B,T,nE) <= 0
    ratio = (-inh_in.mean() / exc_in.mean()).item()
    # temporal correlation of E and I input per unit (tracking of excitation by inhibition)
    e = exc_in - exc_in.mean(1, keepdim=True)
    i = -inh_in - (-inh_in).mean(1, keepdim=True)
    corr = (e * i).sum(1) / (e.norm(dim=1) * i.norm(dim=1) + 1e-9)
    return dict(rate_E=float(r[..., :nE].mean()), rate_I=float(r[..., nE:].mean()),
                inh_over_exc_input=ratio, ei_input_corr=float(corr.mean()))


@torch.no_grad()
def current_attribution(net, clean, les, d, inA) -> dict:
    """Exact split of the readout change into excitatory, inhibitory and threshold parts.

    Pre-activations obey dx_{t+1} = (1-alpha) dx_t + alpha W dr_t (inputs and noise are
    identical in both runs), so dx = dx_E + dx_I with each part filtered from the E or
    I columns of W.  For a surviving excitatory unit active in both runs dr = dx; the
    rest (units crossing threshold) is the residual.  Values are in units of f.
    """
    nE, a = net.n_exc, net.alpha
    W = net.W()
    dr = les["r"] - clean["r"]                       # (B, T, N)
    B, T, N = dr.shape
    dxE = torch.zeros(B, N)
    dxI = torch.zeros(B, N)
    xE_hist, xI_hist = [], []
    for t in range(T):
        xE_hist.append(dxE)
        xI_hist.append(dxI)
        dxE = (1 - a) * dxE + a * dr[:, t, :nE] @ W[:, :nE].T
        dxI = (1 - a) * dxI + a * dr[:, t, nE:] @ W[:, nE:].T
    dxE = torch.stack(xE_hist, 1)[:, -EVAL:, :nE]
    dxI = torch.stack(xI_hist, 1)[:, -EVAL:, :nE]
    rc, rl = clean["r"][:, -EVAL:, :nE], les["r"][:, -EVAL:, :nE]
    surv = ~inA[:nE]
    active = (rc > 0) & (rl > 0) & surv
    w = (d @ net.w_out)[:, None, :] / clean["s"][:, -EVAL:, None]   # c_i / s_clean
    exc = (w * dxE * active).sum(-1).mean(1)
    inh = (w * dxI * active).sum(-1).mean(1)
    total_surv = (w * (rl - rc) * surv).sum(-1).mean(1)
    return dict(excitation=float(exc.mean()), disinhibition=float(inh.mean()),
                threshold_residual=float((total_surv - exc - inh).mean()),
                note="fractions of direct loss; disinhibition > 0 means reduced inhibition "
                     "raised the readout")


@torch.no_grad()
def analyze(net, k: int = 16, n_backup: int = 16) -> dict:
    u, target, d = test_set()
    B = u.shape[0]
    nE, N = net.n_exc, net.N
    run = lambda **kw: net(u, noise_seed=NOISE_SEED, **kw)  # noqa: E731

    clean = run()
    f0 = performance(clean["y"], d)
    DE = direct_effects(net, clean, d)                      # (B, nE)
    A = torch.argsort(DE.mean(0), descending=True)[:k]
    inA = torch.zeros(N, dtype=torch.bool)
    inA[A] = True

    les = run(lesion=A)
    fA = performance(les["y"], d)
    f_direct = f0 - DE[:, A].sum(1)
    loss = f0 - f_direct
    C = fA - f_direct

    def mask(sel_E=None, inh=False):
        m = torch.zeros(B, N, dtype=torch.bool)
        if sel_E is not None:
            m[:, :nE] = sel_E & ~inA[:nE][None, :]
        if inh:
            m[:, nE:] = True
        return m

    neg = DE < 0
    pos = ~neg
    conds = dict(
        suppressors=dict(hold=mask(neg)),
        backups=dict(hold=mask(pos)),
        normalization=dict(clamp_s=True),
        all_readout_inputs=dict(hold=mask(neg | pos), clamp_s=True),
    )
    f = {}
    for name, kw in conds.items():
        o = run(lesion=A, ref=clean, **kw)
        f[name] = performance(o["y"], d)

    out = dict(
        k=k, f0=float(f0.mean()), f_lesion=float(fA.mean()), f_direct=float(f_direct.mean()),
        direct_loss=float(loss.mean()),
        net_compensation=float(C.mean() / loss.mean()),
        net_compensation_ci=bootstrap_ratio_ci(C.numpy(), loss.numpy()),
        check_all_inputs_held=float((f["all_readout_inputs"] - f_direct).abs().max()),
        shares={},
    )
    for name in ("suppressors", "backups", "normalization"):
        Ck = (fA - f[name]).numpy()
        out["shares"][name] = dict(value=float(Ck.mean() / loss.mean()),
                                   ci=bootstrap_ratio_ci(Ck, loss.numpy()))

    # Exact (non-interventional) decomposition of the lesioned run, for comparison
    rE_c, rE_l = clean["r"][:, -EVAL:, :nE], les["r"][:, -EVAL:, :nE]
    s_c, s_l = clean["s"][:, -EVAL:], les["s"][:, -EVAL:]
    c = d @ net.w_out
    dE = ((rE_l - rE_c) * c[:, None, :] / s_c[:, :, None]).mean(1)  # (B, nE) at clean scale
    norm_term = ((rE_l * c[:, None, :]).sum(-1) * (1 / s_l - 1 / s_c)).mean(1)
    keepE = ~inA[:nE]
    out["decomposition"] = dict(
        suppressors=float((dE * (neg & keepE)).sum(1).mean() / loss.mean()),
        backups=float((dE * (pos & keepE)).sum(1).mean() / loss.mean()),
        normalization=float(norm_term.mean() / loss.mean()),
    )

    # Circuit-level attribution: split each surviving unit's change into the part driven
    # by changed excitatory input and the part driven by changed inhibitory input.
    out["current_attribution"] = current_attribution(net, clean, les, d, inA)
    out["current_attribution"] = {k: v / float(loss.mean()) if k != "note" else v
                                  for k, v in out["current_attribution"].items()}
    ca = out["current_attribution"]
    out["check_attribution_closes"] = abs(
        out["net_compensation"] - (ca["excitation"] + ca["disinhibition"]
                                   + ca["threshold_residual"]
                                   + out["decomposition"]["normalization"]))

    # Holding inhibition at its clean rates during the lesion (collapse test)
    o = run(lesion=A, ref=clean, hold=mask(inh=True))
    out["hold_inhibition"] = dict(f=float(performance(o["y"], d).mean()),
                                  rate_E=float(o["r"][:, -EVAL:, :nE].mean()),
                                  rate_E_clean=float(clean["r"][:, -EVAL:, :nE].mean()))

    # Inhibition is released: change in inhibitory rates and in inhibitory input to E
    W = net.W()
    inh_c = (clean["r"][..., nE:] @ W[:nE, nE:].T)[:, -EVAL:].mean()
    inh_l = (les["r"][..., nE:] @ W[:nE, nE:].T)[:, -EVAL:].mean()
    out["inhibition_release"] = dict(
        rate_I_change=float((les["r"][..., nE:] - clean["r"][..., nE:])[:, -EVAL:].mean()),
        inh_input_to_E_change_frac=float((inh_l - inh_c) / inh_c),  # negative = less inhibition
    )

    # Degeneracy: lesion synergy of A with its top compensating excitatory units
    gain = (direct_effects(net, les, d) - DE).mean(0)
    gain[A] = -np.inf
    cand = torch.argsort(gain, descending=True)
    Bk = [int(i) for i in cand if DE[:, i].mean() > 0][:n_backup]
    Bk = torch.tensor(Bk, dtype=torch.long)
    fB = performance(run(lesion=Bk)["y"], d)
    fAB = performance(run(lesion=torch.cat([A, Bk]))["y"], d)
    Dpp = ((f0 - fAB) - (f0 - fA) - (f0 - fB)) / f0.mean()
    out["degeneracy"] = dict(D=float(Dpp.mean()), D_ci=bootstrap_ci(Dpp.numpy()),
                             retained_A=float(fA.mean() / f0.mean()),
                             retained_B=float(fB.mean() / f0.mean()),
                             retained_AB=float(fAB.mean() / f0.mean()))
    # Distributedness of the readout: participation ratio of mean |DE| over E units
    a = DE.abs().mean(0)
    out["participation_ratio"] = float(a.sum() ** 2 / (a ** 2).sum() / nE)
    out["balance"] = balance_stats(net, clean)
    out["lesioned_units"] = [int(i) for i in A]
    return out
