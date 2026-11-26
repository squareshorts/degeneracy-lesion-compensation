#!/usr/bin/env python3
"""Replication batch for the Part B compensation budget.

Save this file in Downloads next to run_from_downloads.py and the newest
degeneracy_ioi zip, then run it with the same Python as before:

    & "$env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe" "$HOME\\Downloads\\run_replication.py"

Conditions (about 20-30 min on a laptop CPU; GPT-2 medium and Pythia-160m are
downloaded on first use, ~1.8 GB together):
  gpt2_seed1, gpt2_seed2   new names/places/objects, same templates
  gpt2_heldout             six sentence templates never used before
  gpt2-medium              larger model, groups found automatically
  pythia-160m              different model family, groups found automatically

A failed condition is logged and the batch continues.  The batch writes
Downloads/degeneracy_replication_<time>.zip (summary table, figure, every
condition's outputs and the log).  Upload that zip.

Options: --only NAME[,NAME] to run a subset, --n-prompts N (default 200),
--toy (random toy model in place of every model, for a quick check).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep Downloads free of __pycache__
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from run_from_downloads import deps_ok, install, locate_package, run_logged, versions
except ImportError:
    sys.exit("Put run_from_downloads.py in the same folder as this script.")

CONDITIONS = [
    dict(name="gpt2_seed1", model="gpt2", seed=1, templates="main"),
    dict(name="gpt2_seed2", model="gpt2", seed=2, templates="main"),
    dict(name="gpt2_heldout", model="gpt2", seed=0, templates="heldout"),
    dict(name="gpt2-medium", model="gpt2-medium", seed=0, templates="main"),
    dict(name="pythia-160m", model="pythia-160m", seed=0, templates="main"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args()

    downloads, proj = locate_package()
    if not (proj / "degeneracy_ioi" / "summarize.py").exists():
        sys.exit("This batch needs the newest degeneracy_ioi zip; save it in Downloads.")
    if not deps_ok():
        if args.no_install:
            sys.exit("Dependencies missing.")
        install(proj)

    conds = CONDITIONS
    if args.only:
        keep = set(args.only.split(","))
        conds = [c for c in conds if c["name"] in keep]

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    batch = downloads / f"degeneracy_replication_{stamp}"
    batch.mkdir(parents=True, exist_ok=True)
    (batch / "environment.json").write_text(json.dumps(versions(), indent=2))

    status = {}
    with open(batch / "run_log.txt", "w") as log:
        rc = run_logged([sys.executable, "tests/test_toy.py"], proj, log)
        if rc != 0:
            print("[run] offline checks FAILED; stopping")
            status["checks"] = rc
        else:
            for c in conds:
                out = batch / c["name"]
                cmd = [sys.executable, "-m", "degeneracy_ioi.run_ioi",
                       "--n-prompts", str(args.n_prompts), "--seed", str(c["seed"]),
                       "--templates", c["templates"], "--no-pairwise", "--out", str(out)]
                cmd += ["--toy"] if args.toy else ["--model", c["model"]]
                print(f"\n===== {c['name']} =====")
                log.write(f"\n===== {c['name']} =====\n")
                status[c["name"]] = run_logged(cmd, proj, log)
            run_logged([sys.executable, "-m", "degeneracy_ioi.summarize", str(batch)], proj, log)
        log.write("\nexit codes: " + json.dumps(status) + "\n")

    (batch / "status.json").write_text(json.dumps(status, indent=2))
    archive = shutil.make_archive(str(batch), "zip", root_dir=batch.parent, base_dir=batch.name)
    failed = [k for k, v in status.items() if v != 0]
    note = "all conditions finished" if not failed else f"failed: {', '.join(failed)} (see log)"
    print(f"\n[done] {note}. Upload this file:\n       {archive}")


if __name__ == "__main__":
    main()
