#!/usr/bin/env python3
"""Two checks on the replication: held-out templates and blind suppressor selection.

Save in Downloads next to run_from_downloads.py and the newest degeneracy_ioi.zip,
then run with the same Python as before:

    & "$env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe" "$HOME\\Downloads\\run_checks.py"

Conditions (~15 min on a laptop CPU, models already downloaded):
  gpt2_heldout           GPT-2 small on six sentence templates never used before
  gpt2_blind             suppressors = most negative clean direct effect, chosen
  gpt2-medium_blind      without looking at the lesioned run (control for the
  pythia-160m_blind      selection bias of picking them from top compensators)

Writes Downloads/degeneracy_checks_<time>.zip.  Upload that zip.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from run_from_downloads import deps_ok, install, locate_package, run_logged, versions
except ImportError:
    sys.exit("Put run_from_downloads.py in the same folder as this script.")

CONDITIONS = [
    dict(name="gpt2_heldout", args=["--model", "gpt2", "--templates", "heldout"]),
    dict(name="gpt2_blind", args=["--model", "gpt2", "--suppressor-select", "blind"]),
    dict(name="gpt2-medium_blind", args=["--model", "gpt2-medium", "--suppressor-select", "blind"]),
    dict(name="pythia-160m_blind", args=["--model", "pythia-160m", "--suppressor-select", "blind"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args()

    downloads, proj = locate_package()
    if "suppressor-select" not in (proj / "degeneracy_ioi" / "run_ioi.py").read_text():
        sys.exit("The degeneracy_ioi zip in Downloads is outdated. Save the newest one "
                 "(sent with this script) in Downloads and run again.")
    if not deps_ok():
        install(proj)

    conds = CONDITIONS
    if args.only:
        keep = set(args.only.split(","))
        conds = [c for c in conds if c["name"] in keep]

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    batch = downloads / f"degeneracy_checks_{stamp}"
    batch.mkdir(parents=True, exist_ok=True)
    (batch / "environment.json").write_text(json.dumps(versions(), indent=2))

    status = {}
    with open(batch / "run_log.txt", "w") as log:
        rc = run_logged([sys.executable, "tests/test_toy.py"], proj, log)
        if rc != 0:
            status["checks"] = rc
        else:
            for c in conds:
                cmd = [sys.executable, "-m", "degeneracy_ioi.run_ioi",
                       "--n-prompts", str(args.n_prompts), "--no-pairwise",
                       "--out", str(batch / c["name"])] + c["args"]
                if args.toy:
                    i = cmd.index("--model")
                    cmd[i:i + 2] = ["--toy"]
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
