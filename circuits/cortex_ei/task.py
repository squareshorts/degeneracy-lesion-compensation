"""Delayed center-out reaching.

Timeline (T = 60 steps of 10 ms, tau = 50 ms):
    cue    steps 5-15   target direction shown (rectified cos/sin on 4 channels)
    delay  steps 15-25  hold at the center
    go     steps 25-30  go pulse on channel 5
    reach  steps 30-50  smooth (minimum-jerk) movement to the unit-distance target
    hold   steps 50-60  hold at the target

Performance f for one trial is the output's projection on the target direction,
averaged over the last EVAL steps: f ~ 1 for a correct reach, 0 for no movement.
"""

from __future__ import annotations

import math

import torch

T = 60
CUE = (5, 15)
GO = (25, 30)
REACH = (30, 50)
EVAL = 6  # last steps used for performance


def make_trials(angles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """angles (B,) -> inputs u (B,T,5), target trajectories (B,T,2), directions d (B,2)."""
    B = angles.shape[0]
    d = torch.stack([torch.cos(angles), torch.sin(angles)], 1)
    u = torch.zeros(B, T, 5)
    cue = torch.cat([d.clamp(min=0), (-d).clamp(min=0)], 1)  # 4 rectified channels
    u[:, CUE[0]:CUE[1], :4] = cue[:, None, :]
    u[:, GO[0]:GO[1], 4] = 1.0
    tt = torch.arange(T, dtype=torch.float32)
    phase = ((tt - REACH[0]) / (REACH[1] - REACH[0])).clamp(0, 1)
    s = 10 * phase**3 - 15 * phase**4 + 6 * phase**5  # minimum-jerk profile
    target = s[None, :, None] * d[:, None, :]
    return u, target, d


def train_batch(B: int, gen: torch.Generator | None = None):
    return make_trials(2 * math.pi * torch.rand(B, generator=gen))


def test_set(n_dirs: int = 8, reps: int = 25):
    angles = torch.arange(n_dirs).repeat_interleave(reps) * 2 * math.pi / n_dirs
    return make_trials(angles.float())


def performance(y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """(B,) projection of the end-of-movement output on the target direction."""
    return (y[:, -EVAL:] * d[:, None, :]).sum(-1).mean(1)
