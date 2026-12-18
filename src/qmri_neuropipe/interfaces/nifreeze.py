"""NiFreeze (formerly *eddymotion*) head-motion and eddy-current estimation.

Targets the NiFreeze 0.2 Python API (``pip install 'qmri-neuropipe[nifreeze]'``,
Python >= 3.12). NiFreeze traverses the diffusion series with a
leave-one-volume-out (LOVO) loop: a diffusion model is fit to every other
volume, the held-out volume is predicted, and ANTs registers the observed
volume to the prediction.

NiFreeze removes *b=0* volumes from the series it estimates and replaces them
with one *b=0* reference. This module keeps the acquired series intact: the
*b=0* volumes are realigned to the reference with a separate b0-to-b0 pass, and
the caller reassembles the corrected volumes in acquisition order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_SERIES = (0, 2)
"""NiFreeze release series this adapter is written and tested against."""

NIFREEZE_LOWB_THRESHOLD = 50.0
"""NiFreeze treats every volume at or below this b-value as *b=0* (fixed in 0.2)."""

REGISTRATION_CONFIGS = {
    "rigid": "dwi-to-dwi_level0",
    "affine": "dwi-to-dwi_level1",
}
"""NiFreeze ANTs presets for DWI-to-prediction registration."""

B0_TO_B0_CONFIG = "b0-to-b0_level0"
DWI_TO_B0_CONFIG = "dwi-to-b0_level0"

MODEL_ALIASES = {
    "b0": "trivial",
    "shore": "shoreline",
    "3dshore": "shoreline",
    "gpr": "gp",
    "gaussianprocess": "gp",
}
KNOWN_MODELS = {
    "trivial", "avg", "avgdwi", "dti", "dki", "gqi", "gqi-krr", "gp", "gp-loo", "shoreline",
}


@dataclass(frozen=True)
class RealignmentResult:
    """Motion affines and resampled volumes for one realignment pass.

    ``affines`` map reference-space RAS coordinates to the acquired (moved)
    volume, as NiFreeze stores them; ``volumes`` are volume-first.
    """

    affines: np.ndarray
    volumes: np.ndarray


def nifreeze_version() -> str | None:
    """Installed NiFreeze version, or ``None``."""
    try:
        return metadata.version("nifreeze")
    except metadata.PackageNotFoundError:
        return None


def require_nifreeze() -> str:
    """Import-check NiFreeze and return its version.

    Raises :class:`ImportError` when NiFreeze is missing or older than 0.2.
    Warns when the installed series differs from the tested one.
    """
    version = nifreeze_version()
    if version is None:
        raise ImportError(
            "NiFreeze is not installed. Install it with "
            "`pip install 'qmri-neuropipe[nifreeze]'` (requires Python >= 3.12)."
        )
    try:
        import nifreeze.estimator  # noqa: F401
    except ImportError as err:
        raise ImportError(f"NiFreeze {version} is installed but cannot be imported: {err}") from err
    series = _series(version)
    if series < SUPPORTED_SERIES:
        raise ImportError(f"NiFreeze {version} is too old; version 0.2 or newer is required.")
    if series != SUPPORTED_SERIES:
        logger.warning(
            "NiFreeze %s is installed; qmri-neuropipe is tested with the %d.%d series.",
            version, *SUPPORTED_SERIES,
        )
    return version


def _series(version: str) -> tuple[int, int]:
    parts = []
    for token in version.split(".")[:2]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    return parts[0], parts[1]


def normalize_model_name(name: str) -> str:
    """Canonical NiFreeze model name (accepts the documented aliases)."""
    key = str(name).strip().lower()
    key = MODEL_ALIASES.get(key, key)
    if key not in KNOWN_MODELS:
        raise ValueError(
            f"Unknown NiFreeze model {name!r}; choose from {sorted(KNOWN_MODELS)} "
            f"(aliases: {sorted(MODEL_ALIASES)})"
        )
    return key


def shelling_scheme(bvals: np.ndarray, shell_tolerance: float = 100.0) -> str:
    """Label diffusion-weighted b-values as single-shell, multi-shell or DSI."""
    values = np.asarray(bvals, dtype=float)
    values = values[values > NIFREEZE_LOWB_THRESHOLD]
    shells = np.unique(np.round(values / shell_tolerance))
    if shells.size <= 1:
        return "single-shell"
    if shells.size <= 6:
        return "multi-shell"
    return "DSI"


def auto_model(bvals: np.ndarray) -> str:
    """Default NiFreeze model for an acquisition scheme."""
    scheme = shelling_scheme(bvals)
    if scheme == "single-shell":
        return "dti"
    if scheme == "multi-shell":
        return "dki"
    return "gqi"


def realign_b0_volumes(
    volumes: np.ndarray,
    reference: np.ndarray,
    affine: np.ndarray,
    *,
    header: nib.Nifti1Header | None = None,
    mask: np.ndarray | None = None,
    nthreads: int = 1,
    seed: int | None = None,
    order: int = 3,
    debug_dir: Path | None = None,
) -> RealignmentResult:
    """Rigidly register each *b=0* volume to ``reference`` (b0-to-b0 preset)."""
    require_nifreeze()
    from nifreeze.data.base import BaseDataset
    from nifreeze.estimator import Estimator
    from nifreeze.model.base import TrivialModel

    volumes = np.asarray(volumes, dtype=np.float32)
    if volumes.shape[0] == 0:
        return RealignmentResult(np.zeros((0, 4, 4)), volumes)
    dataset = BaseDataset(
        dataobj=volumes,
        affine=np.asarray(affine, dtype=float),
        brainmask=mask,
        datahdr=header,
    )
    model = TrivialModel(dataset, predicted=np.asarray(reference, dtype=np.float32))
    Estimator(model, strategy="linear", ants_config=B0_TO_B0_CONFIG).run(
        dataset,
        omp_nthreads=nthreads,
        n_jobs=1,
        seed=seed,
        instant_update=False,
        debug_dir=debug_dir,
    )
    return _result(dataset, order)


def realign_dwi_volumes(
    volumes: np.ndarray,
    bvecs: np.ndarray,
    bvals: np.ndarray,
    bzero: np.ndarray | None,
    affine: np.ndarray,
    *,
    models: list[str],
    model_options: dict[str, dict] | None = None,
    header: nib.Nifti1Header | None = None,
    mask: np.ndarray | None = None,
    b0_init: bool = True,
    transform: str = "affine",
    strategy: str = "random",
    nthreads: int = 1,
    n_jobs: int | None = None,
    seed: int | None = None,
    order: int = 3,
    debug_dir: Path | None = None,
) -> RealignmentResult:
    """Estimate motion/eddy affines of diffusion-weighted volumes with NiFreeze.

    Parameters
    ----------
    volumes : (N, X, Y, Z) array
        Diffusion-weighted volumes only (b > 50).
    bvecs, bvals : (N, 3), (N,) arrays
        Their gradient table (FSL b-vectors, as read from the ``.bvec`` file).
    bzero : (X, Y, Z) array or None
        The *b=0* reference (ideally the median of realigned *b=0* volumes).
    models : list of str
        NiFreeze model chain, run in order; each stage starts from the
        estimates of the previous one.
    b0_init : bool
        Prepend a DWI-to-*b=0* rigid stage (the *b=0* map as the target).
    transform : ``"affine"`` or ``"rigid"``
        Registration preset of the model stages. ``affine`` also absorbs the
        linear (first-order) eddy-current distortions.
    """
    require_nifreeze()
    from nifreeze.data.dmri.base import DWI
    from nifreeze.estimator import Estimator

    from .shoreline import ShoreLineModel

    transform_key = str(transform).lower()
    if transform_key not in REGISTRATION_CONFIGS:
        raise ValueError(f"NiFreeze transform must be one of {sorted(REGISTRATION_CONFIGS)}")
    bvals = np.asarray(bvals, dtype=float).reshape(-1)
    if np.any(bvals <= NIFREEZE_LOWB_THRESHOLD):
        raise ValueError(
            f"Diffusion-weighted volumes passed to NiFreeze must have b > {NIFREEZE_LOWB_THRESHOLD:g}"
        )
    gradients = np.column_stack((np.asarray(bvecs, dtype=float), bvals))
    dataset = DWI(
        dataobj=np.asarray(volumes, dtype=np.float32),
        affine=np.asarray(affine, dtype=float),
        brainmask=mask,
        datahdr=header,
        gradients=gradients,
        bzero=None if bzero is None else np.asarray(bzero, dtype=np.float32),
    )

    options = {normalize_model_name(k): dict(v or {}) for k, v in (model_options or {}).items()}
    estimator = None
    if b0_init and dataset.bzero is not None:
        estimator = Estimator("trivial", strategy=strategy, ants_config=DWI_TO_B0_CONFIG)
    for name in models:
        key = normalize_model_name(name)
        if key == "trivial" and dataset.bzero is None:
            raise ValueError("The 'b0' (trivial) NiFreeze model needs b=0 volumes")
        model_kwargs = options.get(key, {})
        model = ShoreLineModel(dataset, **model_kwargs) if key == "shoreline" else key
        estimator = Estimator(
            model,
            strategy=strategy,
            prev=estimator,
            model_kwargs=None if key == "shoreline" else model_kwargs,
            ants_config=DWI_TO_B0_CONFIG if key == "trivial" else REGISTRATION_CONFIGS[transform_key],
        )
    if estimator is None:
        raise ValueError("At least one NiFreeze model is required")
    estimator.run(
        dataset,
        omp_nthreads=nthreads,
        n_jobs=n_jobs,
        seed=seed,
        debug_dir=debug_dir,
    )
    return _result(dataset, order)


def _result(dataset, order: int) -> RealignmentResult:
    count = len(dataset)
    affines = (
        np.repeat(np.eye(4)[None], count, axis=0)
        if dataset.motion_affines is None
        else np.asarray(dataset.motion_affines, dtype=float)
    )
    from nifreeze.data.base import to_nifti

    image = to_nifti(dataset, None, order=order)
    volumes = np.moveaxis(np.asarray(image.dataobj, dtype=np.float32), -1, 0)
    return RealignmentResult(affines=affines, volumes=volumes)


__all__ = [
    "B0_TO_B0_CONFIG",
    "DWI_TO_B0_CONFIG",
    "NIFREEZE_LOWB_THRESHOLD",
    "REGISTRATION_CONFIGS",
    "RealignmentResult",
    "auto_model",
    "normalize_model_name",
    "nifreeze_version",
    "realign_b0_volumes",
    "realign_dwi_volumes",
    "require_nifreeze",
    "shelling_scheme",
]
