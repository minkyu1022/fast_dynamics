"""Shared pytest fixtures for fast_dynamics."""

from __future__ import annotations

import os

import pytest
import torch


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _uma_available() -> bool:
    """Return True when UMA checkpoints should be downloadable.

    Gated behind ``FAST_DYNAMICS_UMA_TESTS=1`` so CI without HF credentials
    skips cleanly.
    """
    return os.environ.get("FAST_DYNAMICS_UMA_TESTS", "0") == "1" and _cuda_available()


@pytest.fixture(scope="session")
def device() -> torch.device:
    return torch.device("cuda" if _cuda_available() else "cpu")


@pytest.fixture(scope="session")
def uma_wrapper():
    """Load a real UMA-S checkpoint once per test session.

    Skips unless ``FAST_DYNAMICS_UMA_TESTS=1`` and CUDA is available.
    """
    if not _uma_available():
        pytest.skip("UMA tests disabled. Set FAST_DYNAMICS_UMA_TESTS=1 on a CUDA box.")
    from fast_dynamics import UMAWrapper

    return UMAWrapper.from_checkpoint("uma-s-1p1", task_name="oc20", device=torch.device("cuda"))


def pytest_collection_modifyitems(config, items):
    """Auto-skip GPU / UMA tests when the environment does not support them."""
    skip_gpu = pytest.mark.skip(reason="No CUDA device available")
    skip_uma = pytest.mark.skip(reason="UMA checkpoint tests disabled")
    for item in items:
        if "gpu" in item.keywords and not _cuda_available():
            item.add_marker(skip_gpu)
        if "uma" in item.keywords and not _uma_available():
            item.add_marker(skip_uma)
