"""Reproduce the original and positive-operating-point mean-field checks.

Run with the path to the extracted degeneracy-lesion-compensation project.
Only NumPy is needed. Each sampled matrix and lesion is used for both drives.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def response(weights, intact, drive, lesion, n_exc):
    n = len(intact)
    keep = np.setdiff1d(np.arange(n), lesion)
    exc_keep = np.setdiff1d(np.arange(n_exc), lesion)
    after = np.zeros(n)
    after[keep] = np.linalg.solve(np.eye(len(keep)) - weights[np.ix_(keep, keep)], drive[keep])
    change = after - intact
    loss = intact[lesion].sum()
    excitation = (weights[exc_keep, :n_exc] @ change[:n_exc]).sum()
    inhibition = (weights[exc_keep, n_exc:] @ change[n_exc:]).sum()
    return loss, after[keep].min(), change[exc_keep].sum()/loss, excitation/loss, inhibition/loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    root = parser.parse_args().data_root
    original = json.loads((root / "theory/meanfield_check.json").read_text())
    n_exc, n_inh, density = 800, 200, .2
    n = n_exc + n_inh
    rng = np.random.default_rng(0)
    out = csv.writer(sys.stdout)
    out.writerow(["w_EE","w_EI","net_prediction","original_direct_loss","original_net",
                  "positive_min_survivor","positive_net","positive_exc","positive_inh"])
    for row in original:
        connected = rng.random((n, n)) < density
        weights = np.empty((n, n))
        weights[:n_exc,:n_exc] = row["wEE"] / (density*n_exc)
        weights[:n_exc,n_exc:] = -row["wEI"] / (density*n_inh)
        weights[n_exc:,:n_exc] = 1 / (density*n_exc)
        weights[n_exc:,n_exc:] = -.5 / (density*n_inh)
        weights *= connected
        np.fill_diagonal(weights, 0)
        lesion = rng.choice(n_exc, 80, replace=False)
        system = np.eye(n) - weights
        unit_drive = np.ones(n)
        base = response(weights, np.linalg.solve(system, unit_drive), unit_drive, lesion, n_exc)
        np.testing.assert_allclose(base[2:], [row["sim"], row["sim_exc"], row["sim_inh"]], atol=1e-10)
        intact = np.ones(n)
        check = response(weights, intact, system @ intact, lesion, n_exc)
        assert check[1] > 0
        out.writerow([row["wEE"],row["wEI"],row["pred"],base[0],base[2],*check[1:]])


if __name__ == "__main__":
    main()
