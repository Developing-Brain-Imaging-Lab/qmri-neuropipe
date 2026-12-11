"""Typed, dictionary-compatible state passed between pipeline workflow steps."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_KNOWN_CONTEXT_KEYS = frozenset(
    {
        "subject",
        "session",
        "study_name",
        "current_image",
        "current_mask",
        "dwi_files",
        "t1w_files",
        "t2w_files",
        "relax_files",
        "t1w_file",
        "topup_groups",
        "topup_base",
        "topup_map",
        "acqp",
        "index",
        "preprocessed_dwis",
        "preprocessed_masks",
        "preprocessed_t1w",
        "preprocessed_t2w",
        "preprocessed_t2w_coreg",
        "preprocessed_t1w_brain",
        "preprocessed_t2w_brain",
        "processed_spgr",
        "processed_ssfp",
        "relax_reference",
        "spgr_ref",
        "brain_mask",
        "structural_mask",
        "b1_map",
        "fitted_maps",
        "modeling_results",
        "model_fits",
        "models_fitted",
        "normalized_results",
        "normalized_results_by_model",
        "template_transform",
        "template_transform_type",
        "spatial_transform",
        "normalization_transform_manifest",
        "gnl_map",
        "gnl_maps",
        "gnl_map_by_image",
        "gnl_transform_map",
        "outlier_stats",
        "super_synth_outputs",
        "super_synth_volumes",
        "super_synth_volumes_csv",
        "super_synth_volumes_tsv",
        "freesurfer_dir",
        "analysis_cfg",
        "analysis_modality",
        "spgr_exclude_indices",
        "ssfp_exclude_indices",
        "segmentation",
        "segmentations",
        "segmentation_stats",
        "roi_stats",
        "roi_stats_files",
        "roi_stats_combined_csv",
        "roi_stats_combined_tsv",
        "qc_metrics",
        "qc_registry",
        "qc_report",
        "processing_steps",
        "processing_steps_detail",
        "preprocessing_steps",
        "preprocessing_skipped",
        "anat_preprocessing_skipped",
        "errors",
        "reference_image",
    }
)


class _ExtraContextView(MutableMapping[str, Any]):
    """Live mapping view over keys not declared on PipelineContext."""

    def __init__(self, context: PipelineContext) -> None:
        self._context = context

    def __getitem__(self, key: str) -> Any:
        if key in _KNOWN_CONTEXT_KEYS:
            raise KeyError(key)
        return self._context[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if key in _KNOWN_CONTEXT_KEYS:
            raise KeyError(
                f"{key!r} is a typed context field; assign it on the context"
            )
        self._context[key] = value

    def __delitem__(self, key: str) -> None:
        if key in _KNOWN_CONTEXT_KEYS:
            raise KeyError(key)
        del self._context[key]

    def __iter__(self) -> Iterator[str]:
        return (key for key in self._context if key not in _KNOWN_CONTEXT_KEYS)

    def __len__(self) -> int:
        return sum(key not in _KNOWN_CONTEXT_KEYS for key in self._context)


@dataclass(init=False, repr=False, eq=False)
class PipelineContext(dict[str, Any]):
    """Pipeline state with typed common fields and full ``dict`` compatibility."""

    subject: str | None
    session: str | None
    study_name: str | None
    current_image: Any
    current_mask: Any
    dwi_files: list[Any] | None
    t1w_files: list[Any] | None
    t2w_files: list[Any] | None
    relax_files: list[Any] | None
    t1w_file: Any
    topup_groups: list[Any] | None
    topup_base: Any
    topup_map: Any
    acqp: Any
    index: Any
    preprocessed_dwis: list[Any] | None
    preprocessed_masks: list[Any] | None
    preprocessed_t1w: Any
    preprocessed_t2w: Any
    preprocessed_t2w_coreg: Any
    preprocessed_t1w_brain: Any
    preprocessed_t2w_brain: Any
    processed_spgr: list[Any] | None
    processed_ssfp: list[Any] | None
    relax_reference: Any
    spgr_ref: Any
    brain_mask: Any
    structural_mask: Any
    b1_map: Any
    fitted_maps: dict[str, Any] | None
    modeling_results: dict[str, dict[str, Path]] | None
    model_fits: dict[str, Any] | None
    models_fitted: list[str] | None
    normalized_results: dict[str, Any] | None
    normalized_results_by_model: dict[str, Any] | None
    template_transform: Any
    template_transform_type: str | None
    spatial_transform: Any
    normalization_transform_manifest: Any
    gnl_map: Any
    gnl_maps: list[Any] | None
    gnl_map_by_image: dict[Any, Any] | None
    gnl_transform_map: dict[Any, Any] | None
    outlier_stats: dict[str, Any] | None
    super_synth_outputs: dict[str, Any] | None
    super_synth_volumes: dict[str, Any] | None
    super_synth_volumes_csv: Path | None
    freesurfer_dir: Path | None
    analysis_cfg: dict[str, Any] | None
    analysis_modality: str | None
    spgr_exclude_indices: set[int] | None
    ssfp_exclude_indices: set[int] | None
    segmentation: Any
    segmentations: dict[str, Any] | None
    segmentation_stats: list[Any] | None
    roi_stats: dict[str, Any] | None
    roi_stats_files: dict[str, Path] | None
    roi_stats_combined_csv: Path | None
    roi_stats_combined_tsv: Path | None
    qc_metrics: dict[str, Any] | None
    qc_registry: dict[str, Any] | None
    qc_report: Path | None
    processing_steps: list[str] | None
    processing_steps_detail: list[Any] | None
    preprocessing_steps: list[str] | None
    preprocessing_skipped: bool | None
    anat_preprocessing_skipped: bool | None
    errors: list[str] | None
    reference_image: Any
    extra: MutableMapping[str, Any]

    def __init__(
        self,
        initial: Mapping[str, Any] | None = None,
        **values: Any,
    ) -> None:
        dict.__init__(self)
        if initial is not None:
            dict.update(self, initial)
        if values:
            dict.update(self, values)

    def __getattribute__(self, name: str) -> Any:
        if name in _KNOWN_CONTEXT_KEYS:
            return dict.get(self, name)
        return dict.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _KNOWN_CONTEXT_KEYS:
            dict.__setitem__(self, name, value)
            return
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in _KNOWN_CONTEXT_KEYS:
            try:
                dict.__delitem__(self, name)
            except KeyError as exc:
                raise AttributeError(name) from exc
            return
        object.__delattr__(self, name)

    @property
    def extra(self) -> MutableMapping[str, Any]:
        return _ExtraContextView(self)

    @classmethod
    def ensure(
        cls,
        context: Mapping[str, Any] | None = None,
        **values: Any,
    ) -> PipelineContext:
        """Return an existing typed context or wrap a plain mapping."""
        if isinstance(context, cls):
            if values:
                context.update(values)
            return context
        return cls(context, **values)

    def copy(self) -> PipelineContext:
        return PipelineContext(self)

    def to_dict(self) -> dict[str, Any]:
        return dict(self)
