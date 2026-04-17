"""Batched FIRE relaxation of four transition-metal bulks with UMA-S.

Demonstrates the core ``fast_dynamics`` value proposition: a single UMA
forward evaluates all four systems at once, driven by nvalchemi's batched
FIRE optimiser — no ASE per-step round-trip.

Run::

    python examples/oc20_batch_relax.py
"""

from __future__ import annotations

import time

import torch
from ase.build import bulk
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import FIRE

from fast_dynamics import UMAWrapper, prepare_batch_for_dynamics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UMAWrapper.from_checkpoint("uma-s-1p1", task_name="oc20", device=device)

    systems = []
    for sym in ["Pt", "Cu", "Fe", "Al"]:
        atoms = bulk(sym, cubic=True).repeat((2, 2, 2))
        atoms.rattle(stdev=0.05, seed=0)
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
    prepare_batch_for_dynamics(batch)

    fire = FIRE(model, dt=0.02, n_steps=80)
    t0 = time.perf_counter()
    fire.run(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Slice forces and energy per system via batch_ptr.
    ptr = batch.batch_ptr.long().tolist()
    forces = batch.forces
    energies = batch.energy.squeeze(-1).tolist()
    for i, sym in enumerate(["Pt", "Cu", "Fe", "Al"]):
        start, end = ptr[i], ptr[i + 1]
        fmax_i = forces[start:end].norm(dim=-1).max().item()
        print(f"{sym}: E={energies[i]:.4f} eV,  fmax={fmax_i:.4f} eV/Å")
    print(
        f"\n80 batched FIRE steps on 4 systems took {elapsed:.2f} s ({elapsed / 80 * 1000:.1f} ms/step)"
    )


if __name__ == "__main__":
    main()
