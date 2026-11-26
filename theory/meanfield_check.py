"""Check the mean-field lesion formula on random linear E/I networks.

Populations: E (N_E units, a fraction q lesioned) and I (N_I units). Mean coupling
(summed over presynaptic population): w_EE, w_EI, w_IE, w_II >= 0 (signs applied).
Linear steady state r = W r + h.  Readout = mean surviving + lesioned E rate (uniform).
Mean-field prediction for net compensation as a fraction of the lesioned units'
direct loss:
    c = -(1-q) J / (1 - (1-q) J),     J = w_EE - g,   g = w_EI w_IE / (1 + w_II)
and its split into excitation  -(1-q) w_EE / (1 - (1-q) J)
               and disinhibition  (1-q) g / (1 - (1-q) J).
"""
import numpy as np, json

rng = np.random.default_rng(0)
NE, NI, q = 800, 200, 0.1

def simulate(wEE, wEI, wIE, wII, p=0.2):
    N = NE + NI
    M = (rng.random((N, N)) < p).astype(float)
    W = np.zeros((N, N))
    W[:NE, :NE] = M[:NE, :NE] * wEE / (p * NE)
    W[:NE, NE:] = -M[:NE, NE:] * wEI / (p * NI)
    W[NE:, :NE] = M[NE:, :NE] * wIE / (p * NE)
    W[NE:, NE:] = -M[NE:, NE:] * wII / (p * NI)
    np.fill_diagonal(W, 0)
    h = np.ones(N)
    r0 = np.linalg.solve(np.eye(N) - W, h)
    A = rng.choice(NE, int(q * NE), replace=False)
    keep = np.setdiff1d(np.arange(N), A)
    Wk = W[np.ix_(keep, keep)]
    r1 = np.zeros(N)
    r1[keep] = np.linalg.solve(np.eye(len(keep)) - Wk, h[keep])
    loss = r0[A].sum()                       # readout weight 1 per E unit
    survE = np.setdiff1d(np.arange(NE), A)
    dsurv = (r1[survE] - r0[survE]).sum()
    # exact split of survivors' change into E-input and I-input parts
    dr = r1 - r0
    dxE = W[np.ix_(survE, np.arange(NE))] @ dr[:NE]
    dxI = W[np.ix_(survE, np.arange(NE, N))] @ dr[NE:]
    return dsurv / loss, dxE.sum() / loss, dxI.sum() / loss

rows = []
for wEE in [0.5, 1.0, 1.5, 2.0]:
    for wEI in [0.5, 1.0, 2.0, 4.0]:
        wIE, wII = 1.0, 0.5
        g = wEI * wIE / (1 + wII)
        J = wEE - g
        if (1 - q) * J >= 0.9:           # unstable / near-unstable: skip
            continue
        den = 1 - (1 - q) * J
        pred = -(1 - q) * J / den
        pe, pi = -(1 - q) * wEE / den, (1 - q) * g / den
        sim, se, si = simulate(wEE, wEI, wIE, wII)
        rows.append(dict(wEE=wEE, wEI=wEI, J=J, pred=pred, sim=sim,
                         pred_exc=pe, sim_exc=se, pred_inh=pi, sim_inh=si))
for r in rows:
    print({k: round(v, 3) for k, v in r.items()})
err = max(abs(r["pred"] - r["sim"]) for r in rows)
print("max |pred - sim| =", round(err, 4))
json.dump(rows, open("meanfield_check.json", "w"), indent=1)
