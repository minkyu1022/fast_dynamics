"""Model wrappers bridging fairchem-core models into the nvalchemi runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fast_dynamics.models.uma import UMAWrapper


def __getattr__(name: str):
    if name == "UMAWrapper":
        from fast_dynamics.models.uma import UMAWrapper

        return UMAWrapper
    raise AttributeError(f"module 'fast_dynamics.models' has no attribute {name!r}")


__all__ = ["UMAWrapper"]
