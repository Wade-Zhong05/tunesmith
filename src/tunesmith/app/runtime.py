"""Select a working CUDA runtime for the app, with a CPU fallback.

AI attribution: OpenAI Codex, 2026-12-04. See ATTRIBUTION.md.
"""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ..paths import ROOT


CUDA_PROBE = """import sys, torch
if not torch.cuda.is_available():
    sys.exit(1)
x = torch.ones(1, device='cuda')
x.add_(1)
torch.cuda.synchronize()
"""


def _cuda_works(command: list[str], timeout: int = 30) -> bool:
    try:
        result = subprocess.run([*command, "-c", CUDA_PROBE], cwd=ROOT,
                                capture_output=True, timeout=timeout)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _nvidia_present() -> bool:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return False
    try:
        result = subprocess.run([executable, "-L"], capture_output=True, timeout=10)
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def select_runtime() -> tuple[str, list[str] | None]:
    """Return the device and an optional command for another Python environment.

    Check a tiny CUDA operation in a subprocess to catch driver/kernel errors without
    loading the CPU build of torch into a parent waiting for the GPU app.
    """
    try:
        cpu_build = importlib.metadata.version("torch").endswith("+cpu")
    except importlib.metadata.PackageNotFoundError:
        cpu_build = False
    if not cpu_build and _cuda_works([sys.executable]):
        print("Using the GPU in the current Python environment.", flush=True)
        return "cuda", None

    pixi = shutil.which("pixi")
    cuda_dir = ROOT / ".pixi" / "envs" / "cuda"
    in_cuda = (os.environ.get("PIXI_ENVIRONMENT_NAME") == "cuda"
               or cuda_dir in Path(sys.executable).resolve().parents)
    cuda_python = cuda_dir / ("python.exe" if sys.platform == "win32" else "bin/python")
    if pixi and sys.platform in ("win32", "linux"):
        if not in_cuda and (cuda_python.is_file() or _nvidia_present()):
            print("Checking the GPU environment (the first setup can take a few minutes)...", flush=True)
            command = [pixi, "run", "--locked", "-e", "cuda", "python"]
            if _cuda_works(command, timeout=600):
                print("GPU check passed. Starting the app with CUDA.", flush=True)
                return "cuda", command
            print("GPU setup or check did not succeed. Falling back to CPU.", flush=True)
        if in_cuda:
            print("CUDA is unavailable. Starting in the CPU environment.", flush=True)
            return "cpu", [pixi, "run", "--locked", "-e", "default", "python"]

    print("Starting the app on CPU.", flush=True)
    return "cpu", None
