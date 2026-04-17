# fast-dynamics

GPU-native batched molecular dynamics for Meta's [UMA](https://huggingface.co/facebook/UMA)
foundation models, driven by the [NVIDIA ALCHEMI toolkit](https://github.com/NVIDIA/nvalchemi-toolkit).

`fast-dynamics` is a thin integration layer that wraps any
[fairchem-core](https://github.com/facebookresearch/fairchem) `MLIPPredictUnit`
(UMA, eSEN, ...) as a `nvalchemi.models.base.BaseModelMixin`. You get
`UMA`-quality potentials with `nvalchemi`'s batched integrators, hooks, and
multi-stage pipelines, with no ASE round-trip per MD step.

## Why?

- **fairchem-core** ships inference-ready foundation models and the
  `FAIRChemCalculator` ASE adapter, but ASE drives one system at a time.
- **nvalchemi-toolkit** ships a GPU-resident batched dynamics runtime with
  hooks, samplers, and pipeline fusion, but does not ship a UMA wrapper.

`fast-dynamics` is the missing wrapper (~250 LOC) plus tensor-level data
marshalling, so you can drive UMA through `nvalchemi.dynamics.FIRE`,
`NVTLangevin`, `FusedStage`, and `DistributedPipeline` at batch scale.

## Install

```bash
pip install fast-dynamics
# or from source:
git clone https://github.com/minkyu1022/fast-dynamics
cd fast-dynamics
pip install -e .
```

You need access to UMA checkpoints on Hugging Face (`facebook/UMA` is gated;
accept the terms on the Hub first, then `hf auth login`).

## Quick start

```python
import torch
from fast_dynamics import UMAWrapper
from nvalchemi.data import AtomicData, Batch

device = torch.device("cuda")
model = UMAWrapper.from_checkpoint("uma-s-1p1", task_name="oc20", device=device)

a = AtomicData(
    positions=torch.randn(8, 3, device=device),
    atomic_numbers=torch.tensor([78, 78, 78, 78, 6, 6, 8, 8], device=device),
    cell=(3.9 * torch.eye(3, device=device)).unsqueeze(0),
    pbc=torch.tensor([[True, True, True]], device=device),
)
batch = Batch.from_data_list([a, a])
outputs = model(batch)
print(outputs["energy"].shape, outputs["forces"].shape)  # (2, 1), (16, 3)
```

### Batched FIRE relaxation

```python
from fast_dynamics import UMAWrapper, prepare_batch_for_dynamics
from nvalchemi.dynamics import FIRE

model = UMAWrapper.from_checkpoint("uma-s-1p1", task_name="oc20", device="cuda")
prepare_batch_for_dynamics(batch)  # allocate forces/energy/stress
fire = FIRE(model, dt=0.02, n_steps=80)
fire.run(batch)
```

`prepare_batch_for_dynamics` pre-allocates the output tensors FIRE /
NVTLangevin read before the first `compute()`. Skipping it raises
`AttributeError: 'Batch' has no attribute 'forces'` on the first step.

See `examples/` for batched FIRE relaxation and NVT Langevin MD.

## Design

| Responsibility                                   | Component                               |
|--------------------------------------------------|------------------------------------------|
| UMA model + inference                            | `fairchem.core.units.mlip_unit`          |
| Pretrained checkpoint download                   | `fairchem.core.calculate.pretrained_mlip`|
| Batched graph / hooks / integrators              | `nvalchemi.data`, `nvalchemi.dynamics`   |
| `Batch` ↔ `AtomicData` tensor conversion         | `fast_dynamics.data.bridge`              |
| `MLIPPredictUnit` ↔ `BaseModelMixin` adapter     | `fast_dynamics.models.uma`               |

The wrapper:

- Sets `autograd_outputs=frozenset()` — UMA has direct force/stress heads.
- Declares `{"forces", "stress"}` in `direct_derivative_keys()` so pipeline
  composition keeps them.
- Builds the UMA neighbour graph internally (`external_graph_gen=False`) by
  default, avoiding a per-step ASE/pymatgen round-trip. Pass
  `include_edges=True` only if you configured the predictor for external
  graphs.
- Forwards `charge` / `spin` per system from `Batch.charge` / `Batch.spin`
  when present (required for `task_name="omol"`).

## Status

Public beta. APIs may change before 1.0.

## License

Apache-2.0. fairchem-core is MIT; nvalchemi-toolkit is Apache-2.0.
