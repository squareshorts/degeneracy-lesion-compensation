#!/usr/bin/env python3
"""Run the Part B degeneracy experiment from your Downloads folder.

Put this file and degeneracy_ioi.zip in your Downloads folder, then run

    python ~/Downloads/run_from_downloads.py            (macOS / Linux)
    python %USERPROFILE%\\Downloads\\run_from_downloads.py  (Windows)

The script
  1. finds the newest degeneracy_ioi*.zip (or an unpacked degeneracy_ioi folder)
     next to itself or in ~/Downloads and unpacks it there;
  2. installs missing Python packages from requirements.txt (skip: --no-install);
  3. runs the offline checks, then the GPT-2 experiment.  GPT-2 weights download
     automatically; if you saved them yourself in Downloads/gpt2 (a folder with
     config.json), they are used instead;
  4. writes Downloads/degeneracy_results_<model>_<time>.zip with every output,
     the full log and the software versions.  Upload that zip.

Options: --n-prompts N (default 200), --model NAME (default gpt2), --no-install,
--toy (random toy model, for a quick check that everything runs).
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def downloads_candidates() -> list[Path]:
    here = Path(__file__).resolve().parent
    cands = [here, Path.home() / "Downloads"]
    try:  # Linux desktops can relocate Downloads
        out = subprocess.run(["xdg-user-dir", "DOWNLOAD"], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            cands.append(Path(out.stdout.strip()))
    except FileNotFoundError:
        pass
    seen, uniq = set(), []
    for c in cands:
        if c.exists() and c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def locate_package() -> tuple[Path, Path]:
    """Return (downloads_dir, project_dir) with project_dir containing degeneracy_ioi/."""
    for d in downloads_candidates():
        zips = sorted(glob.glob(str(d / "degeneracy_ioi*.zip")), key=os.path.getmtime)
        if zips:
            z = Path(zips[-1])
            print(f"[setup] unpacking {z.name} in {d}")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(d)
            proj = d / "degeneracy_ioi"
            if (proj / "degeneracy_ioi" / "run_ioi.py").exists():
                return d, proj
        proj = d / "degeneracy_ioi"
        if (proj / "degeneracy_ioi" / "run_ioi.py").exists():
            print(f"[setup] using unpacked folder {proj}")
            return d, proj
    sys.exit("Could not find degeneracy_ioi.zip in Downloads. Save it next to this script.")


def deps_ok() -> bool:
    try:
        for m in ("torch", "numpy", "pandas", "matplotlib", "transformers"):
            importlib.import_module(m)
        from importlib.metadata import version
        major = int(version("transformer_lens").split(".")[0])
        if major >= 4:
            print(f"[setup] transformer_lens {version('transformer_lens')} lacks HookedTransformer")
            return False
        importlib.import_module("transformer_lens")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[setup] missing dependency: {e}")
        return False


def install(proj: Path) -> None:
    req = proj / "requirements.txt"
    print(f"[setup] pip install -r {req}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req)])
    importlib.invalidate_caches()


def run_logged(cmd, cwd: Path, log) -> int:
    print("[run] " + " ".join(cmd))
    log.write("\n$ " + " ".join(cmd) + "\n")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=env)
    for line in p.stdout:
        sys.stdout.write(line)
        log.write(line)
        log.flush()
    return p.wait()


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    info = dict(python=sys.version, platform=platform.platform())
    for pkg in ("torch", "transformer_lens", "transformers", "numpy", "pandas"):
        try:
            info[pkg] = version(pkg)
        except PackageNotFoundError:
            info[pkg] = None
    try:
        import torch
        info["cuda"] = torch.cuda.is_available()
        info["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args()

    downloads, proj = locate_package()
    if not deps_ok():
        if args.no_install:
            sys.exit("Dependencies missing; run without --no-install or install requirements.txt.")
        install(proj)

    tag = "toy" if args.toy else args.model.replace("/", "_")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    out = downloads / f"degeneracy_results_{tag}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(versions(), indent=2))

    with open(out / "run_log.txt", "w") as log:
        rc = run_logged([sys.executable, "tests/test_toy.py"], proj, log)
        if rc != 0:
            print("[run] offline checks FAILED; the log is still zipped for upload")
        else:
            cmd = [sys.executable, "-m", "degeneracy_ioi.run_ioi",
                   "--n-prompts", str(args.n_prompts), "--out", str(out)]
            if args.toy:
                cmd.append("--toy")
            else:
                cmd += ["--model", args.model]
                local = downloads / args.model.split("/")[-1]
                if (local / "config.json").exists():
                    print(f"[setup] using local weights in {local}")
                    cmd += ["--model-path", str(local)]
            rc = run_logged(cmd, proj, log)
        log.write(f"\nexit code: {rc}\n")

    archive = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    status = "finished" if rc == 0 else f"stopped with an error (exit {rc})"
    print(f"\n[done] {status}. Upload this file:\n       {archive}")


if __name__ == "__main__":
    main()
