"""Minimal UMA inference through fast_dynamics.

Loads a pretrained UMA-S checkpoint, builds a single Pt bulk system as a
nvalchemi ``Batch``, and runs a forward pass. Prints energy, max force
component, and stress.

Run::

    python examples/basic_inference.py
"""

from __future__ import annotations

import torch
from ase.build import bulk
from nvalchemi.data import AtomicData, Batch

from fast_dynamics import UMAWrapper


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UMAWrapper.from_checkpoint("uma-s-1p1", task_name="oc20", device=device)

    atoms = bulk("Pt", cubic=True).repeat((2, 2, 2))
    atoms.rattle(stdev=0.02, seed=0)

    a = AtomicData(
        positions=torch.as_tensor(atoms.positions, dtype=torch.float32, device=device),
        atomic_numbers=torch.as_tensor(atoms.numbers, dtype=torch.long, device=device),
        cell=torch.as_tensor(atoms.cell[:], dtype=torch.float32, device=device).unsqueeze(0),
        pbc=torch.as_tensor(atoms.pbc, dtype=torch.bool, device=device).reshape(1, 3),
    )
    batch = Batch.from_data_list([a])
    out = model(batch)

    e = out["energy"].squeeze().item()
    fmax = out["forces"].norm(dim=-1).max().item()
    print(f"Pt FCC 2x2x2 (rattled): E={e:.4f} eV, fmax={fmax:.4f} eV/Å")

    if "stress" in out and out["stress"] is not None:
        print(f"stress[0] = {out['stress'][0].detach().cpu().numpy()}")


if __name__ == "__main__":
    main()
