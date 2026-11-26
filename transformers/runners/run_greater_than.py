#!/usr/bin/env python3
"""Second task (greater-than) across 18 models, on your own GPU.

Save in Downloads next to run_from_downloads.py and the newest degeneracy_ioi.zip,
then run with the same Python as before:

    & "$env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe" "$HOME\\Downloads\\run_greater_than.py"

Runs the greater-than task ("The war lasted from the year 1732 to the year 17")
with automatic groups (top-3 heads lesioned) on GPT-2 small/medium/large, the ten
Stanford CRFM GPT-2 seeds, GPT-Neo-125M and four Pythia models.  Models whose tokenizer
does not split years as century + two digits stop at once and are skipped.  About
15-20 min on an RTX 4070.  Finished models are skipped on a re-run.

Writes Downloads/degeneracy_greater_than_results.zip.  Upload that zip.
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

MODELS = ["gpt2", "gpt2-medium", "gpt2-large",
          "stanford-crfm/alias-gpt2-small-x21", "stanford-crfm/battlestar-gpt2-small-x49",
          "stanford-crfm/caprica-gpt2-small-x81", "stanford-crfm/darkmatter-gpt2-small-x343",
          "stanford-crfm/expanse-gpt2-small-x777",
          "stanford-crfm/arwen-gpt2-medium-x21", "stanford-crfm/beren-gpt2-medium-x49",
          "stanford-crfm/celebrimbor-gpt2-medium-x81", "stanford-crfm/durin-gpt2-medium-x343",
          "stanford-crfm/eowyn-gpt2-medium-x777", "EleutherAI/gpt-neo-125M",
          "pythia-160m", "pythia-410m"]
CONDITIONS = [dict(name="gt_" + m.split("/")[-1] + "_k3", large=False,
                   args=["--model", m, "--task", "greater-than", "--auto-groups", "--n-lesion", "3"])
              for m in MODELS]
CONDITIONS += [dict(name=f"gt_{m}_k3_fp16", large=True,
                    args=["--model", m, "--task", "greater-than", "--auto-groups", "--n-lesion", "3",
                          "--dtype", "float16"])
               for m in ["pythia-1b", "pythia-1.4b"]]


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

    import importlib
    torch = importlib.import_module("torch")
    gpu = torch.cuda.is_available()
    print(f"[setup] GPU: {torch.cuda.get_device_name(0) if gpu else 'none (CPU-only PyTorch)'}")
    conds = CONDITIONS if gpu else [c for c in CONDITIONS if not c["large"]]
    if not gpu:
        print("[setup] no GPU: skipping the large models; the rest runs on CPU (slow)")
    if args.only:
        keep = set(args.only.split(","))
        conds = [c for c in conds if c["name"] in keep]

    batch = downloads / f"degeneracy_greater_than_results"
    batch.mkdir(parents=True, exist_ok=True)
    (batch / "environment.json").write_text(json.dumps(versions(), indent=2))

    sfile = batch / "status.json"
    status = json.loads(sfile.read_text()) if sfile.exists() else {}
    with open(batch / "run_log.txt", "a") as log:
        rc = run_logged([sys.executable, "tests/test_toy.py"], proj, log)
        if rc != 0:
            status["checks"] = rc
        else:
            for c in conds:
                if status.get(c["name"]) == 0 and (batch / c["name"] / "compensation_budget.json").exists():
                    print(f"skip {c['name']} (done)")
                    continue
                cmd = [sys.executable, "-m", "degeneracy_ioi.run_ioi",
                       "--n-prompts", str(args.n_prompts), "--no-pairwise",
                       "--out", str(batch / c["name"])] + c["args"]
                if args.toy:
                    i = cmd.index("--model")
                    cmd[i:i + 2] = ["--toy"]
                print(f"\n===== {c['name']} =====")
                log.write(f"\n===== {c['name']} =====\n")
                status[c["name"]] = run_logged(cmd, proj, log)
                sfile.write_text(json.dumps(status, indent=2))
            run_logged([sys.executable, "-m", "degeneracy_ioi.summarize", str(batch)], proj, log)
        log.write("\nexit codes: " + json.dumps(status) + "\n")

    (batch / "status.json").write_text(json.dumps(status, indent=2))
    archive = shutil.make_archive(str(batch), "zip", root_dir=batch.parent, base_dir=batch.name)
    failed = [k for k, v in status.items() if v != 0]
    note = "all conditions finished" if not failed else f"failed: {', '.join(failed)} (see log)"
    print(f"\n[done] {note}. Upload this file:\n       {archive}")


if __name__ == "__main__":
    main()
