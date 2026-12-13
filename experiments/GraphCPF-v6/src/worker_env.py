"""Isolate Python worker startup from test-runner dependencies."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

THREAD_ENV = dict(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                  CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_DEVICE_ORDER="PCI_BUS_ID")
RUNNER_ENV = ("PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS")


def worker_environment(**overrides):
    env = {**os.environ, **THREAD_ENV, "PYTHONNOUSERSITE": "1", **overrides}
    for key in RUNNER_ENV:
        env.pop(key, None)
    return env


@contextmanager
def spawn_environment():
    """Clean the environment and sys.path that multiprocessing copies at submit."""
    keys = (*RUNNER_ENV, "CUDA_VISIBLE_DEVICES", "PYTHONNOUSERSITE")
    saved = {key: os.environ[key] for key in keys if key in os.environ}
    original_path = sys.path[:]
    custom = saved.get("PYTHONPATH")
    try:
        if custom:
            directories = {Path(entry).resolve() for entry in custom.split(os.pathsep)}
            sys.path[:] = [entry for entry in original_path if Path(entry).resolve() not in directories]
        for key in RUNNER_ENV:
            os.environ.pop(key, None)
        os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
        yield
    finally:
        sys.path[:] = original_path
        for key in keys:
            if key in saved:
                os.environ[key] = saved[key]
            else:
                os.environ.pop(key, None)
