"""Train one E/I network on center-out reaching.

    python -m cortex_ei.train --seed 0 --dropout 0.2 --out nets/

Dropout silences a random fraction of excitatory units for a whole trial (a
transient lesion), which pressures the network to spread the computation over
more units: the manipulation used to vary structural degeneracy.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .model import EIRNN
from .task import performance, test_set, train_batch


def train(seed: int, dropout: float, iters: int = 3000, arch: str = "flat", batch: int = 128, lr: float = 1e-3,
          rate_reg: float = 1e-3, log_every: int = 500):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    if arch == "hier":
        from .hier import HierEIRNN
        net = HierEIRNN(seed=seed)
    else:
        net = EIRNN(seed=seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    log = []
    t0 = time.time()
    for it in range(1, iters + 1):
        u, target, d = train_batch(batch, gen)
        drop = None
        if dropout > 0:
            keep = (torch.rand(batch, net.N, generator=gen) > dropout).float()
            keep[:, net.n_exc:] = 1.0  # drop excitatory units only
            drop = keep  # plain silencing, no rescaling
        out = net(u, drop_mask=drop)
        loss = ((out["y"] - target) ** 2).mean() + rate_reg * (out["r"] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if it % log_every == 0 or it == iters:
            with torch.no_grad():
                u, target, d = test_set()
                o = net(u, noise_seed=0)
                mse = float(((o["y"] - target) ** 2).mean())
                f = float(performance(o["y"], d).mean())
            log.append(dict(iter=it, loss=float(loss), test_mse=mse, test_f=f,
                            seconds=time.time() - t0))
            print(f"seed {seed} drop {dropout:.2f} it {it} loss {float(loss):.4f} "
                  f"test mse {mse:.4f} f {f:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return net, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--out", default="nets")
    ap.add_argument("--arch", default="flat", choices=["flat", "hier"])
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    net, log = train(args.seed, args.dropout, args.iters, args.arch)
    tag = f"drop{int(round(100 * args.dropout)):02d}_seed{args.seed}"
    torch.save(net.state_dict(), os.path.join(args.out, f"{tag}.pt"))
    json.dump(dict(seed=args.seed, dropout=args.dropout, arch=args.arch, log=log),
              open(os.path.join(args.out, f"{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
