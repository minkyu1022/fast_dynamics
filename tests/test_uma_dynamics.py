"""Tests for UMAWrapper + nvalchemi dynamics integration."""

from __future__ import annotations

import pytest
import torch

from fast_dynamics import prepare_batch_for_dynamics

pytestmark = [pytest.mark.uma, pytest.mark.gpu, pytest.mark.slow]


def _rattled_pt_batch(device: torch.device, rattle: float = 0.05):
    from ase.build import bulk
    from nvalchemi.data import AtomicData, Batch

    atoms = bulk("Pt", cubic=True).repeat((2, 2, 2))
    atoms.rattle(stdev=rattle, seed=0)
    a = AtomicData(
        positions=torch.as_tensor(atoms.positions, dtype=torch.float32, device=device),
        atomic_numbers=torch.as_tensor(atoms.numbers, dtype=torch.long, device=device),
        cell=torch.as_tensor(atoms.cell[:], dtype=torch.float32, device=device).unsqueeze(0),
        pbc=torch.as_tensor(atoms.pbc, dtype=torch.bool, device=device).reshape(1, 3),
    )
    return Batch.from_data_list([a])


def _fmax(batch) -> float:
    return batch.forces.norm(dim=-1).max().item()


def test_fire_relaxation_reduces_fmax(uma_wrapper, device):
    """FIRE must lower the max force on a rattled Pt bulk."""
    from nvalchemi.dynamics import FIRE

    batch = _rattled_pt_batch(device, rattle=0.05)
    prepare_batch_for_dynamics(batch)

    # Bootstrap forces so we have an initial fmax to compare against.
    uma_wrapper(batch)  # pre-populate via a dry forward (still need copy-back via compute)
    # One compute() through FIRE to actually populate batch.forces in-place.
    fire = FIRE(uma_wrapper, dt=0.01, n_steps=1)
    fire.step(batch)
    fmax_initial = _fmax(batch)

    fire2 = FIRE(uma_wrapper, dt=0.01, n_steps=40)
    fire2.run(batch)
    fmax_final = _fmax(batch)

    assert torch.isfinite(batch.energy).all()
    assert torch.isfinite(batch.forces).all()
    assert fmax_final < fmax_initial, (
        f"FIRE did not reduce fmax: initial={fmax_initial:.3f}, final={fmax_final:.3f}"
    )


def test_fire_converges_small_rattle(uma_wrapper, device):
    """A lightly rattled Pt bulk should reach a low fmax after FIRE."""
    from nvalchemi.dynamics import FIRE

    batch = _rattled_pt_batch(device, rattle=0.01)
    prepare_batch_for_dynamics(batch)

    fire = FIRE(uma_wrapper, dt=0.02, n_steps=60)
    fire.run(batch)

    assert torch.isfinite(batch.positions).all()
    assert torch.isfinite(batch.forces).all()
    # Stricter threshold than the noisy path — still generous to keep flake-free.
    assert _fmax(batch) < 1.5


def test_nvt_langevin_runs(uma_wrapper, device):
    """NVT Langevin must complete without NaN/Inf and respect position shape."""
    from nvalchemi.dynamics import NVTLangevin

    batch = _rattled_pt_batch(device, rattle=0.01)
    prepare_batch_for_dynamics(batch)
    batch.velocities = 1e-4 * torch.randn_like(batch.velocities)

    nvt = NVTLangevin(
        uma_wrapper,
        dt=0.5,
        temperature=300.0,
        friction=0.01,
        n_steps=5,
    )
    nvt.run(batch)

    assert torch.isfinite(batch.positions).all()
    assert torch.isfinite(batch.forces).all()
    assert torch.isfinite(batch.energy).all()
    assert batch.positions.shape[1] == 3
