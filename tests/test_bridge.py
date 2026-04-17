"""Tests for fast_dynamics.data.bridge — Batch <-> AtomicData conversion."""

from __future__ import annotations

import pytest
import torch

from fast_dynamics.data.bridge import (
    atomic_data_to_batch,
    batch_to_atomic_data,
    prepare_batch_for_dynamics,
)


def _make_small_batch(device: torch.device, n_systems: int = 2):
    from nvalchemi.data import AtomicData, Batch

    atoms = []
    for _ in range(n_systems):
        a = AtomicData(
            positions=torch.randn(4, 3, device=device),
            atomic_numbers=torch.tensor([6, 6, 1, 1], device=device),
            cell=torch.eye(3, device=device).unsqueeze(0),
            pbc=torch.tensor([[True, True, True]], device=device),
        )
        atoms.append(a)
    return Batch.from_data_list(atoms)


def test_batch_to_atomic_data_shapes():
    device = torch.device("cpu")
    batch = _make_small_batch(device, n_systems=3)
    data = batch_to_atomic_data(batch, task_name="oc20")

    assert data.pos.shape == (12, 3)
    assert data.atomic_numbers.shape == (12,)
    assert data.cell.shape == (3, 3, 3)
    assert data.pbc.shape == (3, 3)
    assert data.natoms.tolist() == [4, 4, 4]
    assert data.batch.shape == (12,)
    assert data.charge.shape == (3,)
    assert data.spin.shape == (3,)
    assert data.sid == ["", "", ""]
    assert data.dataset == ["oc20"] * 3


def test_batch_to_atomic_data_empty_edges_when_not_requested():
    device = torch.device("cpu")
    batch = _make_small_batch(device)
    data = batch_to_atomic_data(batch, task_name="oc20", include_edges=False)
    assert data.edge_index.shape == (2, 0)
    assert data.cell_offsets.shape == (0, 3)
    assert data.nedges.tolist() == [0, 0]


def test_batch_to_atomic_data_rejects_empty():
    from nvalchemi.data import AtomicData, Batch

    empty = AtomicData(
        positions=torch.zeros(0, 3),
        atomic_numbers=torch.zeros(0, dtype=torch.long),
        cell=torch.eye(3).unsqueeze(0),
        pbc=torch.tensor([[True, True, True]]),
    )
    batch = Batch.from_data_list([empty])
    with pytest.raises(ValueError, match="empty Batch"):
        batch_to_atomic_data(batch, task_name="oc20")


def test_task_name_propagates_through_dataset_field():
    batch = _make_small_batch(torch.device("cpu"), n_systems=1)
    for task in ("oc20", "omat", "omol", "odac", "omc"):
        data = batch_to_atomic_data(batch, task_name=task)
        assert data.dataset == [task]


def test_prepare_batch_allocates_missing_outputs():
    device = torch.device("cpu")
    batch = _make_small_batch(device, n_systems=2)
    assert getattr(batch, "forces", None) is None
    assert getattr(batch, "energy", None) is None
    assert getattr(batch, "stress", None) is None

    prepare_batch_for_dynamics(batch)
    assert batch.forces.shape == (8, 3)
    assert batch.energy.shape == (2, 1)
    assert batch.stress.shape == (2, 3, 3)
    assert torch.all(batch.forces == 0.0)


def test_prepare_batch_is_idempotent():
    device = torch.device("cpu")
    batch = _make_small_batch(device, n_systems=1)
    prepare_batch_for_dynamics(batch)
    batch.forces.fill_(7.0)
    prepare_batch_for_dynamics(batch)
    # Second call must not overwrite existing tensors.
    assert torch.all(batch.forces == 7.0)


def test_prepare_batch_respects_subset():
    device = torch.device("cpu")
    batch = _make_small_batch(device, n_systems=1)
    prepare_batch_for_dynamics(batch, outputs=("forces",))
    assert batch.forces.shape == (4, 3)
    assert getattr(batch, "energy", None) is None
    assert getattr(batch, "stress", None) is None


def test_prepare_batch_rejects_unknown_key():
    device = torch.device("cpu")
    batch = _make_small_batch(device, n_systems=1)
    with pytest.raises(ValueError, match="Unknown output key"):
        prepare_batch_for_dynamics(batch, outputs=("not-a-real-key",))


def test_atomic_data_round_trip_preserves_positions():
    batch = _make_small_batch(torch.device("cpu"), n_systems=1)
    data = batch_to_atomic_data(batch, task_name="oc20")
    example = data.get_example(0) if hasattr(data, "get_example") else data
    reconstructed = atomic_data_to_batch(example)
    torch.testing.assert_close(reconstructed.positions, batch.positions)
    torch.testing.assert_close(
        reconstructed.atomic_numbers, batch.atomic_numbers.to(reconstructed.atomic_numbers.dtype)
    )
