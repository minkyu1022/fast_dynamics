"""Tensor-level conversion between nvalchemi Batch and fairchem AtomicData.

The conversion is vectorised (no per-graph Python loop, no ASE round-trip) and
keeps tensors on their original device. When the UMA model builds its own
neighbor graph internally (``external_graph_gen=False``), the produced
``AtomicData`` has empty edge tensors; the model will populate them on GPU.

Field mapping (nvalchemi -> fairchem)
-------------------------------------
positions        -> pos            (N, 3)  float
atomic_numbers   -> atomic_numbers (N,)    long
cell             -> cell           (B,3,3) float  (identity when absent)
pbc              -> pbc            (B, 3)  bool   (False when absent)
batch_ptr        -> natoms         (B,)    long
batch_idx        -> batch          (N,)    long
charge           -> charge         (B,)    long   (zeros when absent)
spin             -> spin           (B,)    long   (zeros when absent)
neighbor_list.T  -> edge_index     (2, E)  long   (empty when absent)
shifts           -> cell_offsets   (E, 3)  float  (empty when absent)

Extras filled with defaults
---------------------------
fixed  = zeros(N,)    long    — no frozen atoms
tags   = zeros(N,)    long    — subsurface/adsorbate/surface tags
sid    = [""] * B     str     — system identifier
dataset = [task_name] * B     — UMA task routing
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from fairchem.core.datasets.atomic_data import AtomicData as FCAtomicData
    from nvalchemi.data import Batch as NVBatch


_DEFAULT_DTYPE = torch.float32


def _optional_system_field(
    batch: NVBatch,
    name: str,
    n_systems: int,
    device: torch.device,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Read a per-system tensor from a nvalchemi Batch, or return zeros."""
    value = getattr(batch, name, None)
    if value is None:
        return torch.zeros(n_systems, dtype=dtype, device=device)
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    tensor = tensor.to(device=device)
    if tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    if tensor.shape[0] != n_systems:
        raise ValueError(
            f"Batch.{name} has shape {tuple(tensor.shape)}, expected first dim {n_systems}"
        )
    return tensor


def _natoms_from_batch(batch: NVBatch) -> torch.Tensor:
    """Derive per-system atom counts from ``Batch.batch_ptr``.

    ``batch_ptr`` is ``(B+1,)`` cumulative offsets; ``diff`` gives ``(B,)`` sizes.
    """
    ptr = batch.batch_ptr
    return torch.diff(ptr.long())


def batch_to_atomic_data(
    batch: NVBatch,
    task_name: str,
    *,
    target_dtype: torch.dtype = _DEFAULT_DTYPE,
    include_edges: bool = False,
) -> FCAtomicData:
    """Convert a nvalchemi :class:`Batch` to a fairchem :class:`AtomicData` batch.

    Parameters
    ----------
    batch:
        nvalchemi :class:`Batch` with ``positions``, ``atomic_numbers`` and
        (optionally) ``cell``, ``pbc``, ``charge``, ``spin``, ``neighbor_list``
        and ``neighbor_list_shifts``.
    task_name:
        UMA task name applied to every system in the batch (``"oc20"``,
        ``"omat"``, ``"omol"``, ``"odac"``, ``"omc"``). Required — UMA routes
        each system to a task-specific output head using this key.
    target_dtype:
        Dtype for floating-point tensors (positions, cell, offsets).
        Defaults to ``torch.float32``.
    include_edges:
        When ``True`` copy ``neighbor_list`` and ``neighbor_list_shifts`` from
        the batch into ``edge_index`` / ``cell_offsets``. Use this only when
        the UMA predictor was constructed with ``external_graph_gen=True``.
        Default ``False`` — UMA will build the graph internally on GPU.

    Returns
    -------
    AtomicData
        A fairchem AtomicData ready for ``MLIPPredictUnit.predict``.

    Raises
    ------
    ValueError
        If the batch has zero atoms, or an optional per-system tensor has
        the wrong shape.
    """
    # Local imports keep fairchem out of the import path for nvalchemi-only callers.
    from fairchem.core.datasets.atomic_data import AtomicData as FCAtomicData

    if batch.num_nodes == 0:
        raise ValueError("Cannot convert an empty Batch (num_nodes == 0).")

    device = batch.positions.device
    n_systems = batch.num_graphs

    positions = batch.positions.to(target_dtype)
    atomic_numbers = batch.atomic_numbers.long()
    natoms = _natoms_from_batch(batch)
    batch_indices = batch.batch_idx.long()

    cell_raw = getattr(batch, "cell", None)
    if cell_raw is None:
        cell = (
            torch.eye(3, dtype=target_dtype, device=device)
            .unsqueeze(0)
            .expand(n_systems, -1, -1)
            .contiguous()
        )
    else:
        cell = cell_raw.to(device=device, dtype=target_dtype)

    pbc_raw = getattr(batch, "pbc", None)
    if pbc_raw is None:
        pbc = torch.zeros(n_systems, 3, dtype=torch.bool, device=device)
    else:
        pbc = pbc_raw.to(device=device, dtype=torch.bool)

    charge = _optional_system_field(batch, "charge", n_systems, device, torch.long)
    spin = _optional_system_field(batch, "spin", n_systems, device, torch.long)

    if include_edges and getattr(batch, "neighbor_list", None) is not None:
        # nvalchemi COO is (E, 2); fairchem wants (2, E).
        edge_index = batch.neighbor_list.long().t().contiguous()
        shifts = getattr(batch, "neighbor_list_shifts", None)
        if shifts is None:
            cell_offsets = torch.zeros(edge_index.shape[1], 3, dtype=target_dtype, device=device)
        else:
            cell_offsets = shifts.to(device=device, dtype=target_dtype)
        # nedges per system: count edges whose sender lives in each system.
        senders = edge_index[0]
        sender_sys = batch_indices[senders]
        nedges = torch.bincount(sender_sys, minlength=n_systems).long()
    else:
        edge_index = torch.empty(2, 0, dtype=torch.long, device=device)
        cell_offsets = torch.empty(0, 3, dtype=target_dtype, device=device)
        nedges = torch.zeros(n_systems, dtype=torch.long, device=device)

    fixed = torch.zeros_like(atomic_numbers, dtype=torch.long)
    tags = torch.zeros_like(atomic_numbers, dtype=torch.long)

    batched_dict = {
        "pos": positions,
        "atomic_numbers": atomic_numbers,
        "cell": cell,
        "pbc": pbc,
        "natoms": natoms,
        "edge_index": edge_index,
        "cell_offsets": cell_offsets,
        "nedges": nedges,
        "charge": charge,
        "spin": spin,
        "fixed": fixed,
        "tags": tags,
        "batch": batch_indices,
        "sid": [""] * n_systems,
        "dataset": [task_name] * n_systems,
    }

    atomic_data_batch = FCAtomicData.from_dict(batched_dict)

    natoms_list = natoms.tolist()
    n_atoms_cumsum = torch.cumsum(natoms, dim=0).tolist()
    slices: dict[str, list[int]] = {}
    cumsum: dict[str, list[int]] = {}
    cat_dims: dict[str, int] = {}
    for key, value in batched_dict.items():
        if key == "batch" or not isinstance(value, torch.Tensor):
            continue
        cat_dims[key] = atomic_data_batch.__cat_dim__(key, value) or 0
        is_edge_key = "index" in key or key == "cell_offsets"
        if is_edge_key:
            slices[key] = [0] * (n_systems + 1)
            cumsum[key] = [0] + n_atoms_cumsum
        elif key in ("cell", "pbc", "charge", "spin", "natoms", "nedges"):
            slices[key] = list(range(n_systems + 1))
            cumsum[key] = [0] * (n_systems + 1)
        else:
            slices[key] = [0] + n_atoms_cumsum
            cumsum[key] = [0] * (n_systems + 1)

    atomic_data_batch.assign_batch_stats(slices, cumsum, cat_dims, natoms_list)
    return atomic_data_batch.contiguous()


def prepare_batch_for_dynamics(
    batch: NVBatch,
    *,
    outputs: tuple[str, ...] = ("forces", "energy", "stress"),
    dtype: torch.dtype = _DEFAULT_DTYPE,
) -> NVBatch:
    """Pre-allocate output tensors on a nvalchemi :class:`Batch`.

    nvalchemi's :meth:`BaseDynamics.compute` writes model outputs in-place via
    ``target = getattr(batch, key, None); target.copy_(value)`` — it silently
    skips outputs when the target attribute is absent. FIRE's ``pre_update``
    then reads ``batch.forces`` unconditionally (no None-guard), so the batch
    must carry zero-initialised output tensors *before* the first dynamics
    step.

    This helper allocates whichever of ``forces`` / ``energy`` / ``stress``
    the dynamics require, at the correct shape and device, if they are not
    already present.

    Parameters
    ----------
    batch:
        nvalchemi :class:`Batch` to mutate in place.
    outputs:
        Output keys to ensure exist on the batch.  Defaults to the FIRE /
        Langevin set ``("forces", "energy", "stress")``.
    dtype:
        Floating-point dtype for new tensors. Defaults to ``torch.float32``.

    Returns
    -------
    Batch
        The same batch, with missing output tensors filled with zeros.
    """
    n_atoms = batch.num_nodes
    n_systems = batch.num_graphs
    device = batch.device

    shapes = {
        "forces": (n_atoms, 3),
        "energy": (n_systems, 1),
        "stress": (n_systems, 3, 3),
    }
    for key in outputs:
        if getattr(batch, key, None) is None:
            if key not in shapes:
                raise ValueError(f"Unknown output key {key!r}; expected one of {sorted(shapes)}.")
            setattr(batch, key, torch.zeros(shapes[key], dtype=dtype, device=device))

    if getattr(batch, "velocities", None) is None:
        batch.velocities = torch.zeros((n_atoms, 3), dtype=dtype, device=device)

    return batch


def atomic_data_to_batch(data: FCAtomicData) -> NVBatch:
    """Convert a single-system fairchem :class:`AtomicData` into a nvalchemi :class:`Batch`.

    Convenience helper for round-trip testing and ingestion of fairchem-produced
    examples. For multi-system conversion call this per-example after
    ``data.get_example(i)``.

    Parameters
    ----------
    data:
        fairchem ``AtomicData``.

    Returns
    -------
    Batch
        nvalchemi :class:`Batch` of a single graph containing positions, atomic
        numbers, cell and pbc (the minimum fields required by most wrappers).
    """
    from nvalchemi.data import AtomicData as NVAtomicData
    from nvalchemi.data import Batch as NVBatch

    fields: dict[str, torch.Tensor] = {
        "positions": data.pos.clone(),
        "atomic_numbers": data.atomic_numbers.clone(),
    }
    if data.cell is not None and data.cell.numel() > 0:
        fields["cell"] = data.cell.reshape(-1, 3, 3).clone()
    if data.pbc is not None and data.pbc.numel() > 0:
        fields["pbc"] = data.pbc.reshape(-1, 3).clone()

    atom = NVAtomicData(**fields)
    return NVBatch.from_data_list([atom])
