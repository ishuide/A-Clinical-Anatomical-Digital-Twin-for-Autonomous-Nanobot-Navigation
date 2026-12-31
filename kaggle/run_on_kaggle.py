"""
Kaggle runner for long Cardio-Env jobs (CPU session, no GPU needed).

The repository snapshot is attached as a private Kaggle dataset. This script finds it under
/kaggle/input, copies it to /kaggle/working/repo, installs it, runs one job and copies the
reports, caches and checkpoints to /kaggle/working/out (the kernel's downloadable output).

Usage inside a kernel: set JOB below (or env CARDIO_JOB) to "cohort", "train" or "complete_heart".
"complete_heart" needs a snapshot that holds the real meshes, not Git LFS pointers (build it from the
working tree, not `git archive`): it verifies exported_assets/complete_heart/ and simulates both trees.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

JOB = os.environ.get("CARDIO_JOB", "cohort")
WORK = Path("/kaggle/working")
REPO = WORK / "repo"
OUT = WORK / "out"


def sh(cmd: list[str], log_name: str) -> None:
    """Run a command in the repo, tee its output to a log in OUT, fail loudly."""
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n=== {' '.join(cmd)}", flush=True)
    with open(OUT / log_name, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = proc.wait()
    print(f"=== exit {code} after {(time.time() - t0) / 60:.1f} min", flush=True)
    if code != 0:
        raise SystemExit(code)


def locate_repo() -> None:
    if REPO.exists():
        return
    found = [Path(p).parent for p in glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)]
    if found:
        shutil.copytree(found[0], REPO)
        return
    archives = glob.glob("/kaggle/input/**/repo.tar.gz", recursive=True)
    if not archives:
        raise SystemExit("repository snapshot not found under /kaggle/input")
    with tarfile.open(archives[0]) as tf:
        tf.extractall(REPO)


def collect() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for pattern in ("results/*.md", "results/animations/complete_heart_runs.json",
                    "checkpoints/ppo_inv_multi_residual_gnn.pt"):
        for p in REPO.glob(pattern):
            dst = OUT / p.relative_to(REPO)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
    cache = REPO / "results" / ".vmr_cohort_cache"
    if cache.exists():
        shutil.copytree(cache, OUT / "results" / ".vmr_cohort_cache", dirs_exist_ok=True)


def main() -> None:
    print(f"job={JOB} cpus={os.cpu_count()}", flush=True)
    locate_repo()
    py = sys.executable
    sh([py, "-m", "pip", "install", "-q", "-e", ".", "torch-geometric"], "install.log")
    try:
        if JOB == "cohort":
            sh(
                [
                    py,
                    "-c",
                    "import sys; sys.path.insert(0, 'scripts'); import benchmark_vmr_cohort as b; "
                    f"b.run_benchmark(max_workers={os.cpu_count() or 4})",
                ],
                "cohort.log",
            )
            collect()
            sh([py, "scripts/benchmark_patient_tree.py"], "patient_0066.log")
        elif JOB == "train":
            sh(
                [py, "scripts/train_invariant_multi_anatomy.py", "--tune-workers", str(os.cpu_count() or 4),
                 "--max-wall-s", str(5 * 3600)],
                "train.log",
            )
        elif JOB == "complete_heart":
            stl = REPO / "exported_assets" / "complete_heart" / "complete_left_lumen.stl"
            if stl.read_bytes()[:40].startswith(b"version https://git-lfs"):
                raise SystemExit("snapshot holds Git LFS pointers, not meshes: rebuild it from the working tree")
            sh([py, "scripts/simulate_complete_heart.py"], "complete_heart.log")
        else:
            raise SystemExit(f"unknown job {JOB!r}")
    finally:
        collect()


if __name__ == "__main__":
    main()
