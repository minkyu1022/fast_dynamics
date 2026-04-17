"""fast-dynamics: GPU-native batched dynamics for Meta UMA via NVIDIA ALCHEMI toolkit."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("fast-dynamics")
except PackageNotFoundError:
    __version__ = "0.1.0"


def __getattr__(name: str):
    if name == "UMAWrapper":
        from fast_dynamics.models.uma import UMAWrapper

        return UMAWrapper
    if name == "batch_to_atomic_data":
        from fast_dynamics.data.bridge import batch_to_atomic_data

        return batch_to_atomic_data
    if name == "prepare_batch_for_dynamics":
        from fast_dynamics.data.bridge import prepare_batch_for_dynamics

        return prepare_batch_for_dynamics
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "UMAWrapper",
    "batch_to_atomic_data",
    "prepare_batch_for_dynamics",
    "__version__",
]
