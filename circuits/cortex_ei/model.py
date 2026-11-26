"""Excitatory/inhibitory rate network with a divisively normalized readout.

Dynamics (Euler step dt/tau = alpha):
    x_{t+1} = (1 - alpha) x_t + alpha (W r_t + W_in u_t + b + noise),   r = relu(x)
W obeys Dale's law: columns of excitatory units are >= 0, of inhibitory units <= 0,
no autapses.  The readout sees excitatory rates only and divides them by a pooled
activity signal, the analogue of PV-mediated divisive normalization (and of
LayerNorm in a transformer):
    y_t = W_out r_E,t / s_t + b_out,    s_t = sigma + mean_E(r_t).

Interventions are applied inside the loop, every time step:
    lesion  : rates of the given units forced to 0 (silencing)
    hold    : rates of the given units replaced by their values in a reference run
              (boolean mask, per trial and unit)
    clamp_s : normalization signal replaced by its reference value
"""

from __future__ import annotations

import math

import torch
from torch import nn


class EIRNN(nn.Module):
    def __init__(self, n_in: int = 5, n_exc: int = 160, n_inh: int = 40, n_out: int = 2,
                 alpha: float = 0.2, noise: float = 0.05, sigma: float = 0.5,
                 g: float = 1.0, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        N = n_exc + n_inh
        self.n_exc, self.n_inh, self.N = n_exc, n_inh, N
        self.alpha, self.noise, self.sigma = alpha, noise, sigma

        sign = torch.ones(N)
        sign[n_exc:] = -1.0
        self.register_buffer("sign", sign)
        mask = 1.0 - torch.eye(N)
        self.register_buffer("mask", mask)

        # Balanced initialization: total inhibitory weight matches total excitatory.
        w = torch.rand(N, N, generator=gen) * g / math.sqrt(N)
        w[:, n_exc:] *= n_exc / n_inh
        self.w_rec = nn.Parameter(w)
        self.w_in = nn.Parameter(torch.rand(N, n_in, generator=gen) / math.sqrt(n_in))
        self.b = nn.Parameter(torch.full((N,), 0.1))
        self.w_out = nn.Parameter(torch.randn(n_out, n_exc, generator=gen) / math.sqrt(n_exc))
        self.b_out = nn.Parameter(torch.zeros(n_out))

    def W(self) -> torch.Tensor:
        return torch.abs(self.w_rec) * self.mask * self.sign[None, :]

    def W_in(self) -> torch.Tensor:
        return torch.abs(self.w_in)  # inputs arrive from excitatory afferents

    def forward(self, u: torch.Tensor, lesion=None, hold=None, ref=None, clamp_s: bool = False,
                drop_mask=None, noise_seed: int | None = None) -> dict:
        """u: (B, T, n_in).  Returns rates r (B,T,N), output y (B,T,n_out), s (B,T).

        lesion    : LongTensor of unit indices silenced throughout
        hold      : BoolTensor (B, N); held units follow ref["r"]
        ref       : reference run (dict from an earlier forward)
        clamp_s   : use ref["s"] as the normalization signal
        drop_mask : (B, N) multiplicative unit mask (training-time dropout)
        noise_seed: fixed seed so that paired runs share the same noise
        """
        B, T, _ = u.shape
        W, W_in = self.W(), self.W_in()
        gen = None
        if noise_seed is not None:
            gen = torch.Generator(device=u.device).manual_seed(noise_seed)
        x = torch.zeros(B, self.N, device=u.device)
        rs, ys, ss = [], [], []
        for t in range(T):
            r = torch.relu(x)
            if drop_mask is not None:
                r = r * drop_mask
            if lesion is not None and len(lesion):
                r = r.clone()
                r[:, lesion] = 0.0
            if hold is not None:
                r = torch.where(hold, ref["r"][:, t], r)
            rE = r[:, : self.n_exc]
            s = ref["s"][:, t] if clamp_s else self.sigma + rE.mean(1)
            y = rE @ self.w_out.T / s[:, None] + self.b_out
            rs.append(r)
            ys.append(y)
            ss.append(s)
            eps = torch.randn(B, self.N, generator=gen, device=u.device) if gen is not None \
                else torch.randn(B, self.N, device=u.device)
            x = (1 - self.alpha) * x + self.alpha * (r @ W.T + u[:, t] @ W_in.T + self.b
                                                     + self.noise * eps)
        return dict(r=torch.stack(rs, 1), y=torch.stack(ys, 1), s=torch.stack(ss, 1))
