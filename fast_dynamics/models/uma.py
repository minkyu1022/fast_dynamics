"""UMA (Meta FAIR) model wrapper for the NVIDIA ALCHEMI runtime.

Wraps a :class:`fairchem.core.units.mlip_unit.MLIPPredictUnit` as a
:class:`nvalchemi.models.base.BaseModelMixin` so that UMA foundation models can
be driven by nvalchemi's batched integrators, hooks and pipelines.

Design
------
* **Direct force / stress heads.** UMA predicts energy, forces and stress via
  separate output heads, not via autograd on positions. The wrapper therefore
  sets ``autograd_outputs=frozenset()`` and declares ``{"forces", "stress"}``
  in :meth:`direct_derivative_keys` so pipeline composition does not strip
  them.
* **No nvalchemi neighbour hook by default.** The predictor is constructed
  with ``external_graph_gen=False`` (the library default) and builds the
  neighbour list itself inside the backbone. This keeps all graph work on GPU
  and lets us avoid an ASE round-trip per step. If you explicitly construct the
  predictor with ``external_graph_gen=True`` pass ``include_edges=True`` to
  :func:`fast_dynamics.data.batch_to_atomic_data`.
* **Per-system metadata.** UMA requires ``charge``, ``spin`` and a
  ``task_name`` per system. ``task_name`` is fixed at wrapper construction
  (one wrapper per task); ``charge`` / ``spin`` are read from the batch when
  present, otherwise default to zero.

Usage
-----
Load a pretrained UMA checkpoint and run it against a nvalchemi batch::

    import torch
    from fast_dynamics import UMAWrapper
    from nvalchemi.data import AtomicData, Batch

    model = UMAWrapper.from_checkpoint("uma-s-1p1", task_name="oc20",
                                       device=torch.device("cuda"))

    a = AtomicData(
        positions=torch.randn(4, 3, device="cuda"),
        atomic_numbers=torch.tensor([6, 6, 1, 1], device="cuda"),
        cell=torch.eye(3, device="cuda").unsqueeze(0),
        pbc=torch.tensor([[True, True, True]], device="cuda"),
    )
    batch = Batch.from_data_list([a])
    outputs = model(batch)
    print(outputs["energy"].shape, outputs["forces"].shape)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn

from fast_dynamics.data.bridge import batch_to_atomic_data

if TYPE_CHECKING:
    from fairchem.core.units.mlip_unit import MLIPPredictUnit
    from nvalchemi.data import AtomicData, Batch

__all__ = ["UMAWrapper"]


def _import_nvalchemi_mixin():
    from nvalchemi.models.base import (
        BaseModelMixin,
        ModelConfig,
        NeighborConfig,
        NeighborListFormat,
    )

    return BaseModelMixin, ModelConfig, NeighborConfig, NeighborListFormat


_BaseModelMixin, _ModelConfig, _NeighborConfig, _NeighborListFormat = _import_nvalchemi_mixin()


class UMAWrapper(nn.Module, _BaseModelMixin):
    """Wrap a fairchem :class:`MLIPPredictUnit` as a nvalchemi-compatible model.

    Parameters
    ----------
    predict_unit:
        A constructed fairchem ``MLIPPredictUnit``.
    task_name:
        UMA task routing key — one of ``"oc20"``, ``"omat"``, ``"omol"``,
        ``"odac"``, ``"omc"``.
    include_edges:
        When ``True`` forward ``neighbor_list`` / ``neighbor_list_shifts`` from
        each :class:`Batch` into the fairchem ``AtomicData``. Only valid when
        the predictor was built with ``external_graph_gen=True``. Defaults to
        ``False`` so UMA can build the graph internally on GPU.

    Attributes
    ----------
    predict_unit:
        The underlying fairchem predictor.
    task_name:
        Active UMA task.
    model_config:
        nvalchemi :class:`ModelConfig` describing declared capabilities and
        runtime flags (see :mod:`nvalchemi.models.base`).
    """

    _VALID_TASKS = frozenset({"oc20", "omat", "omol", "odac", "omc"})

    def __init__(
        self,
        predict_unit: MLIPPredictUnit,
        task_name: str,
        *,
        include_edges: bool = False,
    ) -> None:
        super().__init__()

        if task_name not in self._VALID_TASKS:
            raise ValueError(
                f"Unknown UMA task {task_name!r}. Expected one of {sorted(self._VALID_TASKS)}."
            )
        dataset_tasks = getattr(predict_unit, "dataset_to_tasks", {})
        if dataset_tasks and task_name not in dataset_tasks:
            raise ValueError(
                f"Predictor does not support task {task_name!r}. "
                f"Available tasks: {sorted(dataset_tasks.keys())}"
            )

        self.predict_unit = predict_unit
        self.task_name = task_name
        self.include_edges = bool(include_edges)

        implemented = self._implemented_properties()
        outputs = frozenset(implemented)
        neighbor_cfg = _NeighborConfig(
            cutoff=self._backbone_cutoff(default=6.0),
            format=_NeighborListFormat.COO,
            half_list=False,
        )

        self.model_config = _ModelConfig(
            outputs=outputs,
            active_outputs={"energy", "forces"} & outputs,
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            required_inputs=frozenset(),
            optional_inputs=frozenset({"cell", "pbc", "charge", "spin"}),
            supports_pbc=True,
            needs_pbc=False,
            neighbor_config=neighbor_cfg,
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _implemented_properties(self) -> set[str]:
        """Derive supported output keys from the predictor's task spec."""
        dataset_tasks = getattr(self.predict_unit, "dataset_to_tasks", None)
        if not dataset_tasks or self.task_name not in dataset_tasks:
            return {"energy", "forces", "stress"}
        tasks = dataset_tasks[self.task_name]
        return {task.property for task in tasks}

    def _backbone_cutoff(self, default: float = 6.0) -> float:
        """Best-effort read of the backbone cutoff; fall back to ``default``."""
        model = getattr(self.predict_unit, "model", None)
        for attr in ("cutoff", "max_radius", "max_cutoff"):
            value = getattr(model, attr, None)
            if value is None and model is not None:
                value = getattr(getattr(model, "module", None), attr, None)
            if value is not None:
                return float(value.item() if isinstance(value, torch.Tensor) else value)
        return float(default)

    # ------------------------------------------------------------------
    # BaseModelMixin required interface
    # ------------------------------------------------------------------

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        """UMAWrapper does not expose intermediate embeddings.

        Raising here rather than returning an empty dict signals to nvalchemi
        hooks that embedding extraction is unavailable without reaching into
        the UMA backbone.
        """
        raise NotImplementedError(
            "UMAWrapper does not expose embeddings via MLIPPredictUnit.predict; "
            "call the UMA backbone directly if you need node/graph features."
        )

    def compute_embeddings(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> AtomicData | Batch:  # pragma: no cover - trivial
        raise NotImplementedError(
            "UMAWrapper.compute_embeddings is not supported. Use the UMA "
            "backbone directly or file a request with task-specific intermediate heads."
        )

    def direct_derivative_keys(self) -> set[str]:
        """UMA exposes direct force and stress heads (not autograd)."""
        return {"forces", "stress"} & set(self.model_config.outputs)

    # ------------------------------------------------------------------
    # Input / output adaptation
    # ------------------------------------------------------------------

    def adapt_input(self, data: AtomicData | Batch, **kwargs: Any) -> dict[str, Any]:
        """Prepare a fairchem ``AtomicData`` from a nvalchemi :class:`Batch`.

        The resulting dict is consumed by :meth:`forward`; it is **not** the
        same shape as the input dicts expected by :class:`~nvalchemi.models.mace.MACEWrapper`
        because UMA is driven through :class:`MLIPPredictUnit.predict`, which
        takes a complete :class:`AtomicData` batch rather than an unpacked dict.
        """
        from nvalchemi.data import AtomicData as NVAtomicData
        from nvalchemi.data import Batch as NVBatch

        if isinstance(data, NVAtomicData):
            data = NVBatch.from_data_list([data])

        target_dtype = self._inference_dtype()
        atomic_data = batch_to_atomic_data(
            data,
            task_name=self.task_name,
            target_dtype=target_dtype,
            include_edges=self.include_edges,
        )
        return {"atomic_data": atomic_data, "source_batch": data}

    def adapt_output(
        self, raw_output: dict[str, torch.Tensor], data: AtomicData | Batch
    ) -> dict[str, torch.Tensor | None]:
        """Normalise UMA prediction shapes to nvalchemi conventions.

        * ``energy``: ``(B,)`` -> ``(B, 1)``
        * ``forces``: ``(N, 3)`` unchanged
        * ``stress``: ``(B, 9)`` or flat ``(9B,)`` -> ``(B, 3, 3)``
        """
        n_systems = data.num_graphs

        normalised: dict[str, torch.Tensor] = {}
        for key, value in raw_output.items():
            if value is None:
                continue
            if key == "energy":
                if value.ndim == 1:
                    value = value.unsqueeze(-1)
                normalised["energy"] = value
            elif key == "forces":
                normalised["forces"] = value
            elif key == "stress":
                normalised["stress"] = value.reshape(n_systems, 3, 3).contiguous()
            else:
                normalised[key] = value
        return super().adapt_output(normalised, data)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, data: AtomicData | Batch, **kwargs: Any):
        """Run the UMA predictor and map outputs back to nvalchemi ordering."""
        model_inputs = self.adapt_input(data, **kwargs)
        atomic_data = model_inputs["atomic_data"]
        source_batch = model_inputs["source_batch"]

        undo_element_references = bool(kwargs.get("undo_element_references", True))
        with torch.no_grad():
            raw_output = self.predict_unit.predict(
                atomic_data, undo_element_references=undo_element_references
            )
        return self.adapt_output(raw_output, source_batch)

    # ------------------------------------------------------------------
    # Runtime info
    # ------------------------------------------------------------------

    @property
    def device(self) -> torch.device:
        """Device the underlying predictor lives on."""
        pred = self.predict_unit
        dev = getattr(pred, "device", None)
        if dev is not None:
            return dev if isinstance(dev, torch.device) else torch.device(str(dev))
        # Fallback: inspect underlying model parameters.
        model = getattr(pred, "model", None)
        if model is not None:
            try:
                return next(model.parameters()).device
            except (StopIteration, AttributeError):
                pass
        return torch.device("cpu")

    def _inference_dtype(self) -> torch.dtype:
        """Dtype fairchem expects on input tensors."""
        settings = getattr(self.predict_unit, "inference_settings", None)
        dtype = getattr(settings, "base_precision_dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
        return torch.float32

    # ------------------------------------------------------------------
    # Checkpoint loading
    # ------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        name_or_path: str | Path,
        task_name: str,
        *,
        device: torch.device | str | None = None,
        inference_settings: Any = "default",
        overrides: dict | None = None,
        cache_dir: str | None = None,
        include_edges: bool = False,
    ) -> UMAWrapper:
        """Instantiate a :class:`UMAWrapper` from a model name or checkpoint path.

        Parameters
        ----------
        name_or_path:
            A registered UMA name (``"uma-s-1p1"``, ``"uma-m-1p1"``, ...) or
            a local path to an inference checkpoint.
        task_name:
            UMA task head to route every system to (``"oc20"`` etc).
        device:
            Target torch device. Defaults to ``"cuda"`` when available else
            ``"cpu"``.
        inference_settings:
            Forwarded to fairchem. ``"default"`` is the general-purpose config;
            ``"turbo"`` fixes composition for speed. May also be a full
            ``InferenceSettings`` instance.
        overrides:
            Optional dict forwarded to the fairchem loader for fine-grained
            inference settings overrides.
        cache_dir:
            Hugging Face cache directory for downloads. Defaults to fairchem's
            internal cache.
        include_edges:
            See :class:`UMAWrapper`. Only set ``True`` when the resulting
            predictor uses ``external_graph_gen=True``.

        Returns
        -------
        UMAWrapper
        """
        from fairchem.core import pretrained_mlip
        from fairchem.core._config import CACHE_DIR
        from fairchem.core.units.mlip_unit import load_predict_unit

        resolved_cache = cache_dir or CACHE_DIR
        if device is None:
            device_str: Literal["cuda", "cpu"] = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device_str = torch.device(device).type  # type: ignore[assignment]

        name = str(name_or_path)
        if name in pretrained_mlip.available_models:
            predict_unit = pretrained_mlip.get_predict_unit(
                name,
                inference_settings=inference_settings,
                overrides=overrides,
                device=device_str,
                cache_dir=resolved_cache,
            )
        elif os.path.isfile(name):
            predict_unit = load_predict_unit(
                name,
                inference_settings=inference_settings,
                overrides=overrides,
                device=device_str,
            )
        else:
            raise ValueError(
                f"{name!r} is neither a registered UMA model "
                f"({sorted(pretrained_mlip.available_models)}) nor a local checkpoint path."
            )

        return cls(predict_unit, task_name=task_name, include_edges=include_edges)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:  # type: ignore[override]
        base = super().extra_repr()
        return f"task_name={self.task_name!r}\n{base}" if base else f"task_name={self.task_name!r}"
