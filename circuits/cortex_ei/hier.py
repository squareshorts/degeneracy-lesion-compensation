"""Three-area cortical circuit with PV, SST and VIP interneurons.

Unit order: all excitatory units first (area 1, 2, 3), then PV, SST and VIP units of
each area, so that the readout (excitatory units of every area, divided by pooled
excitatory activity) and the existing training and analysis code apply unchanged.

Allowed connections (presynaptic -> postsynaptic), following the cortical motif of
Pfeffer et al. (2013) locally and feedforward/feedback rules between areas:
  local     E -> E, PV, SST, VIP;  PV -> E, PV;  SST -> E, PV, VIP;  VIP -> SST
  forward   E(n) -> E(n+1), PV(n+1)                (feedforward excitation and inhibition)
  feedback  E(n+1) -> E(n), VIP(n)                 (top-down, onto VIP cells)
Interneurons project only within their own area.  Task inputs reach area 1 (E and PV).
Signs follow Dale's law; training changes only the strengths of allowed connections.
"""

from __future__ import annotations

import math

import torch

from .model import EIRNN

N_AREAS = 3
COUNTS = dict(E=80, PV=8, SST=6, VIP=6)
CLASSES = ["E", "PV", "SST", "VIP"]

LOCAL = {("E", "E"), ("E", "PV"), ("E", "SST"), ("E", "VIP"),
         ("PV", "E"), ("PV", "PV"),
         ("SST", "E"), ("SST", "PV"), ("SST", "VIP"),
         ("VIP", "SST")}
FORWARD = {("E", "E"), ("E", "PV")}
FEEDBACK = {("E", "E"), ("E", "VIP")}


def layout():
    """Lists of (class, area) per unit, in model order."""
    units = [("E", a) for a in range(N_AREAS) for _ in range(COUNTS["E"])]
    for c in ["PV", "SST", "VIP"]:
        units += [(c, a) for a in range(N_AREAS) for _ in range(COUNTS[c])]
    return units


class HierEIRNN(EIRNN):
    def __init__(self, n_in: int = 5, n_out: int = 2, alpha: float = 0.2, noise: float = 0.05,
                 sigma: float = 0.5, g: float = 1.0, seed: int = 0, inh_ratio: float = 1.3, exc_total: float = 2.0):
        units = layout()
        n_exc = sum(1 for c, _ in units if c == "E")
        n_inh = len(units) - n_exc
        super().__init__(n_in=n_in, n_exc=n_exc, n_inh=n_inh, n_out=n_out, alpha=alpha,
                         noise=noise, sigma=sigma, g=g, seed=seed)
        N = len(units)
        cls = torch.tensor([CLASSES.index(c) for c, _ in units])
        area = torch.tensor([a for _, a in units])
        self.register_buffer("cls", cls)
        self.register_buffer("area", area)
        mask = torch.zeros(N, N)
        for post in range(N):
            cpo, apo = units[post]
            for pre in range(N):
                if pre == post:
                    continue
                cpr, apr = units[pre]
                if apr == apo and (cpr, cpo) in LOCAL:
                    mask[post, pre] = 1.0
                elif apr == apo - 1 and (cpr, cpo) in FORWARD:
                    mask[post, pre] = 1.0
                elif apr == apo + 1 and (cpr, cpo) in FEEDBACK:
                    mask[post, pre] = 0.5          # weaker top-down initialization
        self.mask.copy_(mask)
        # initialization: every unit receives total excitatory weight exc_total and total
        # inhibitory weight inh_ratio * exc_total (training then sets the balance)
        gen = torch.Generator().manual_seed(seed)
        w = torch.rand(N, N, generator=gen) + 0.1
        isE = cls == 0
        m = mask > 0
        exc_tot = (w * m * isE[None, :]).sum(1, keepdim=True).clamp(min=1e-6)
        inh_tot = (w * m * (~isE)[None, :]).sum(1, keepdim=True).clamp(min=1e-6)
        scale = torch.where(isE[None, :], exc_total / exc_tot, inh_ratio * exc_total / inh_tot)
        self.w_rec.data.copy_(w * scale)
        in_mask = ((area == 0) & ((cls == 0) | (cls == 1))).float()[:, None]
        self.register_buffer("in_mask", in_mask)

    def W(self) -> torch.Tensor:
        return torch.abs(self.w_rec) * self.mask * self.sign[None, :]

    def W_in(self) -> torch.Tensor:
        return torch.abs(self.w_in) * self.in_mask
