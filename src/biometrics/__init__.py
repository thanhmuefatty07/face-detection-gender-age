"""
SOTA Facial Biometrics Toolkit: Decoupled Detection, Geometric Alignment, and Continuous LDL
"""

from __future__ import annotations

import os as _os
import subprocess as _subprocess
import sys as _sys

__version__ = "2.0.0"

_PREIMPORT_THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_WAIT_POLICY",
    "KMP_BLOCKTIME",
)


def _bootstrap_package_thread_env() -> None:
    """
    Pure-stdlib pre-import bootstrap executed as soon as ANY `src.biometrics.*` module
    is imported so native BLAS/OpenMP/Accelerate thread pools initialize with Apple Silicon
    Performance-core counts before `cv2`, `numpy`, or `torch` load.
    Short-circuits with zero subprocesses when env vars are already populated (e.g. `run.command`).
    """
    _os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
    _os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")
    if all(_os.environ.get(k, "").strip() for k in _PREIMPORT_THREAD_KEYS):
        return

    threads: int | None = None
    if _sys.platform == "darwin":
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                res = _subprocess.run(
                    ["sysctl", "-n", key],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                val = res.stdout.strip()
                if res.returncode == 0 and val.isdigit() and int(val) > 0:
                    threads = int(val)
                    break
            except Exception:
                continue
    if threads is None:
        threads = max(1, int(_os.cpu_count() or 4))

    t_str = str(threads)
    defaults = {
        "OMP_NUM_THREADS": t_str,
        "VECLIB_MAXIMUM_THREADS": t_str,
        "OPENBLAS_NUM_THREADS": t_str,
        "MKL_NUM_THREADS": t_str,
        "NUMEXPR_NUM_THREADS": t_str,
        "OMP_WAIT_POLICY": "PASSIVE",
        "KMP_BLOCKTIME": "0",
    }
    for k, v in defaults.items():
        if not _os.environ.get(k, "").strip():
            _os.environ[k] = v


_bootstrap_package_thread_env()
