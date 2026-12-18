"""Use deterministic CPU kernels for the full synthetic acceptance set."""

from runtime13 import environment


def pytest_sessionstart(session):
    environment()
