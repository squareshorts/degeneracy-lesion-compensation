#!/usr/bin/env python3
"""Theory test: does suppressor release equal the path gain from the lesioned heads into the suppressors?

Save in Downloads next to run_from_downloads.py and the newest degeneracy_ioi.zip,
then run with the same Python as before:

    & "$env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe" "$HOME\\Downloads\\run_theory.py"

Conditions (~25 min on a laptop CPU, models already downloaded): GPT-2 small
(seeds 0 and 1, published groups; blind suppressors), GPT-2 medium and
Pythia-160m (automatic and blind suppressors).  Each runs the compensation
budget plus path patching of the lesioned heads into the suppressor heads.

Writes Downloads/degeneracy_theory_<time>.zip.  Upload that zip.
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
    dict(name="gpt2_seed0", args=["--model", "gpt2", "--seed", "0"]),
    dict(name="gpt2_seed1", args=["--model", "gpt2", "--seed", "1"]),
    dict(name="gpt2_blind", args=["--model", "gpt2", "--suppressor-select", "blind"]),
    dict(name="gpt2-medium", args=["--model", "gpt2-medium"]),
    dict(name="gpt2-medium_blind", args=["--model", "gpt2-medium", "--suppressor-select", "blind"]),
    dict(name="pythia-160m", args=["--model", "pythia-160m"]),
    dict(name="pythia-160m_blind", args=["--model", "pythia-160m", "--suppressor-select", "blind"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args()

    downloads, proj = locate_package()
    if "path-gain" not in (proj / "degeneracy_ioi" / "run_ioi.py").read_text():
        sys.exit("The degeneracy_ioi zip in Downloads is outdated. Save the newest one "
                 "(sent with this script) in Downloads and run again.")
    if not deps_ok():
        install(proj)

    conds = CONDITIONS
    if args.only:
        keep = set(args.only.split(","))
        conds = [c for c in conds if c["name"] in keep]

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    batch = downloads / f"degeneracy_theory_{stamp}"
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
                       "--n-prompts", str(args.n_prompts), "--no-pairwise", "--path-gain",
                       "--out", str(batch / c["name"])] + c["args"]
                if args.toy:
                    i = cmd.index("--model")
                    cmd[i:i + 2] = ["--toy"]
                print(f"\n===== {c['name']} =====")
                log.write(f"\n===== {c['name']} =====\n")
                status[c["name"]] = run_logged(cmd, proj, log)
            lines = ["condition  ratio(-S/A)  path_gain  S_change_full  measured_release"]
            for c in conds:
                f = batch / c["name"] / "path_gain.json"
                if f.exists():
                    g = json.loads(f.read_text())
                    lines.append(f"{c['name']:<18} {g['ratio_minus_S_over_A']:8.3f} "
                                 f"{g['path_gain_A_to_S']:10.3f} {g['S_change_in_full_lesion']:12.3f} "
                                 f"{g['measured_release_share']:14.3f}")
            print("\n".join(lines))
            log.write("\n".join(lines) + "\n")
        log.write("\nexit codes: " + json.dumps(status) + "\n")

    (batch / "status.json").write_text(json.dumps(status, indent=2))
    archive = shutil.make_archive(str(batch), "zip", root_dir=batch.parent, base_dir=batch.name)
    failed = [k for k, v in status.items() if v != 0]
    note = "all conditions finished" if not failed else f"failed: {', '.join(failed)} (see log)"
    print(f"\n[done] {note}. Upload this file:\n       {archive}")


if __name__ == "__main__":
    main()
