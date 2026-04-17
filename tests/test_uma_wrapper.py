"""Tests for the UMAWrapper."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.uma, pytest.mark.gpu]


def _pt_bulk_atoms(rattle: float = 0.02):
    """Build a properly-shaped Pt FCC supercell via ase."""
    from ase.build import bulk

    atoms = bulk("Pt", cubic=True).repeat((2, 2, 2))
    if rattle > 0:
        atoms.rattle(stdev=rattle, seed=0)
    return atoms


def _atoms_to_batch(atoms, device: torch.device):
    from nvalchemi.data import AtomicData, Batch

    a = AtomicData(
        positions=torch.as_tensor(atoms.positions, dtype=torch.float32, device=device),
        atomic_numbers=torch.as_tensor(atoms.numbers, dtype=torch.long, device=device),
        cell=torch.as_tensor(atoms.cell[:], dtype=torch.float32, device=device).unsqueeze(0),
        pbc=torch.as_tensor(atoms.pbc, dtype=torch.bool, device=device).reshape(1, 3),
    )
    return Batch.from_data_list([a])


def test_wrapper_forward_returns_energy_and_forces(uma_wrapper, device):
    batch = _atoms_to_batch(_pt_bulk_atoms(), device)
    out = uma_wrapper(batch)
    assert out["energy"].shape == (1, 1)
    assert out["forces"].shape == (batch.positions.shape[0], 3)
    assert torch.isfinite(out["energy"]).all()
    assert torch.isfinite(out["forces"]).all()


def test_wrapper_matches_fairchem_calculator(uma_wrapper, device):
    """Numerical parity vs FAIRChemCalculator for a single system."""
    from fairchem.core import FAIRChemCalculator

    atoms = _pt_bulk_atoms()
    batch = _atoms_to_batch(atoms, device)

    out = uma_wrapper(batch)
    e_ours = out["energy"].squeeze().item()
    f_ours = out["forces"].detach().cpu()

    calc = FAIRChemCalculator(uma_wrapper.predict_unit, task_name="oc20")
    atoms.calc = calc
    e_ref = atoms.get_potential_energy()
    f_ref = torch.as_tensor(atoms.get_forces(), dtype=torch.float32)

    assert abs(e_ours - e_ref) < 5e-3, f"ΔE={abs(e_ours - e_ref):.4e}"
    assert torch.max(torch.abs(f_ours - f_ref)).item() < 5e-3


def test_wrapper_batched_forward_shapes(uma_wrapper, device):
    from ase.build import bulk
    from nvalchemi.data import AtomicData, Batch

    systems = []
    for sym in ["Pt", "Cu", "Fe", "Al"]:
        atoms = bulk(sym, cubic=True).repeat((2, 2, 2))
        atoms.rattle(stdev=0.02, seed=0)
        systems.append(
            AtomicData(
                positions=torch.as_tensor(atoms.positions, dtype=torch.float32, device=device),
                atomic_numbers=torch.as_tensor(atoms.numbers, dtype=torch.long, device=device),
                cell=torch.as_tensor(atoms.cell[:], dtype=torch.float32, device=device).unsqueeze(
                    0
                ),
                pbc=torch.as_tensor(atoms.pbc, dtype=torch.bool, device=device).reshape(1, 3),
            )
        )

    batch = Batch.from_data_list(systems)
    out = uma_wrapper(batch)
    total_atoms = sum(len(s.positions) for s in systems)
    assert out["energy"].shape == (4, 1)
    assert out["forces"].shape == (total_atoms, 3)


def test_wrapper_rejects_unknown_task():
    from fast_dynamics import UMAWrapper

    class _DummyPU:
        dataset_to_tasks = {"oc20": []}
        inference_settings = None
        model = None
        device = torch.device("cpu")

    with pytest.raises(ValueError, match="Unknown UMA task"):
        UMAWrapper(_DummyPU(), task_name="bogus")
