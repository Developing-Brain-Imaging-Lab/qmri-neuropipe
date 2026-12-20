"""
PyAFQ Interface Wrapper.

This module provides a wrapper around the pyAFQ API for automated fiber quantification.
It supports both adult (default) and pediatric (BabyAFQ) profiles.
"""

from __future__ import annotations

import inspect
import logging
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Pipeline names for PyAFQ's tracking_params["directions"].
_DIRECTIONS = {
    "probabilistic": "prob",
    "prob": "prob",
    "deterministic": "det",
    "det": "det",
}
_PEDIATRIC_PROFILES = {"baby", "pediatric", "infant"}


def build_afq_kwargs(
    brain_mask: Path | str | None = None,
    profile: str = "default",
    tractography_method: str = "probabilistic",
    segmentation_params: dict[str, Any] | None = None,
    cleaning_params: dict[str, Any] | None = None,
    n_cpus: int = 1,
    **kwargs,
) -> dict[str, Any]:
    """Translate pipeline options into ParticipantAFQ keyword arguments.

    Anything in ``kwargs`` is passed to PyAFQ unchanged and wins over the values
    derived here (for example an explicit ``tracking_params`` or ``bundle_info``).
    """
    afq_kwargs = dict(kwargs)

    method = str(tractography_method or "probabilistic").strip().lower()
    if method not in _DIRECTIONS:
        raise ValueError(
            f"Unsupported PyAFQ tractography_method {tractography_method!r}; "
            "use 'probabilistic' or 'deterministic'."
        )
    tracking = dict(afq_kwargs.pop("tracking_params", None) or {})
    tracking.setdefault("directions", _DIRECTIONS[method])
    afq_kwargs["tracking_params"] = tracking

    segmentation = dict(segmentation_params or {})
    if cleaning_params:
        # PyAFQ takes cleaning settings inside segmentation_params.
        segmentation["cleaning_params"] = {**cleaning_params, **segmentation.get("cleaning_params", {})}
    if segmentation:
        afq_kwargs["segmentation_params"] = segmentation

    if brain_mask and "brain_mask_definition" not in afq_kwargs:
        import AFQ.definitions.image as afq_image

        afq_kwargs["brain_mask_definition"] = afq_image.ImageFile(path=str(brain_mask))

    if str(profile or "default").strip().lower() in _PEDIATRIC_PROFILES:
        if "bundle_info" not in afq_kwargs:
            import AFQ.api.bundle_dict as afq_bundles

            afq_kwargs["bundle_info"] = afq_bundles.baby_bd()
        afq_kwargs.setdefault("reg_template_spec", "pediatric")

    if n_cpus and int(n_cpus) > 0:
        afq_kwargs.setdefault("numba_n_threads", int(n_cpus))
    return afq_kwargs


def run_afq(
    dwi_file: Path | str,
    bval_file: Path | str,
    bvec_file: Path | str,
    output_dir: Path | str,
    brain_mask: Path | str | None = None,
    profile: str = "default",  # 'default' or 'baby'
    tractography_method: str = "probabilistic",
    segmentation_params: dict[str, Any] | None = None,
    cleaning_params: dict[str, Any] | None = None,
    overwrite: bool = False,
    n_cpus: int = 1,
    t1_file: Path | str | None = None,
    exports: list[str] | tuple[str, ...] = ("bundles",),
    **kwargs
) -> Path:
    """
    Run PyAFQ (Participant API).

    Args:
        dwi_file, bval_file, bvec_file: Input paths.
        output_dir: Output directory.
        brain_mask: Optional brain mask (DWI space).
        profile: 'default', or 'baby'/'pediatric'/'infant' for BabyAFQ
            (pediatric bundle definitions and template).
        tractography_method: 'probabilistic' or 'deterministic'.
        segmentation_params: PyAFQ segmentation_params.
        cleaning_params: PyAFQ cleaning parameters (put inside segmentation_params).
        overwrite: Delete earlier PyAFQ outputs in ``output_dir`` first.
        n_cpus: Threads for PyAFQ's numba-parallel steps.
        t1_file: T1w image aligned to the DWI (not resampled). Required by pyAFQ 3.
        exports: PyAFQ outputs to export, e.g. ("bundles", "profiles").
        **kwargs: Passed to ParticipantAFQ unchanged.

    Returns:
        Path to AFQ output structure.
    """
    try:
        from AFQ.api.participant import ParticipantAFQ
    except ImportError as err:
        raise ImportError("pyAFQ is not installed. Install qmri-neuropipe with the pyafq extra.") from err

    output_dir = Path(output_dir)
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    afq_kwargs = build_afq_kwargs(
        brain_mask=brain_mask,
        profile=profile,
        tractography_method=tractography_method,
        segmentation_params=segmentation_params,
        cleaning_params=cleaning_params,
        n_cpus=n_cpus,
        **kwargs,
    )

    inputs = dict(dwi_data_file=str(dwi_file), bval_file=str(bval_file), bvec_file=str(bvec_file))
    if "t1_file" in inspect.signature(ParticipantAFQ.__init__).parameters:
        if not t1_file:
            raise ValueError(
                "pyAFQ 3 needs a T1w image aligned to the DWI. Run coregistration, "
                "or set tractography.pyafq.options.t1_file."
            )
        inputs["t1_file"] = str(t1_file)

    logger.info(f"Initializing PyAFQ (Profile={profile}, tracking={afq_kwargs['tracking_params']})...")
    myafq = ParticipantAFQ(output_dir=str(output_dir), **inputs, **afq_kwargs)

    for name in exports or ("bundles",):
        logger.info(f"Running PyAFQ export: {name}...")
        myafq.export(name)

    return output_dir
