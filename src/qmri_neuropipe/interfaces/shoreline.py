"""SHORELine signal prediction for NiFreeze.

SHORELine (Cieslak et al., 2021, *Nature Methods* 18:775) predicts each
held-out diffusion volume from the others with a 3D-SHORE fit
(Ozarslan et al., 2013) and registers the observed volume to the prediction.
NiFreeze supplies the leave-one-volume-out loop and the ANTs registration;
this module supplies the 3D-SHORE predictor as a NiFreeze model.

The fit is the regularized least-squares solution used by DIPY's
``ShoreModel`` (Laplacian and radial-norm penalties). Because the design
matrix is shared by every voxel, the held-out prediction is one weight
vector applied to the data, which keeps a full LOVO pass cheap.
"""

from __future__ import annotations

import warnings

import numpy as np

try:  # NiFreeze is optional (pip install qmri-neuropipe[nifreeze])
    from nifreeze.model.base import BaseModel as _NiFreezeBaseModel

    _HAVE_NIFREEZE = True
except ImportError:  # pragma: no cover - exercised only without nifreeze
    _NiFreezeBaseModel = object
    _HAVE_NIFREEZE = False

DEFAULT_RADIAL_ORDER = 6
DEFAULT_ZETA = 700.0
DEFAULT_LAMBDA_N = 1e-8
DEFAULT_LAMBDA_L = 1e-8
DEFAULT_TAU = 1.0 / (4 * np.pi**2)


def shore_coefficient_count(radial_order: int) -> int:
    """Number of 3D-SHORE basis functions for an even ``radial_order``."""
    half = radial_order // 2
    return (half + 1) * (half + 2) * (2 * radial_order + 3) // 6


def fit_radial_order(requested: int, n_samples: int) -> int:
    """Largest even order <= ``requested`` with no more coefficients than samples."""
    order = int(requested) - int(requested) % 2
    while order > 2 and shore_coefficient_count(order) > n_samples:
        order -= 2
    return max(order, 2)


def shore_prediction_weights(
    fit_gradients: np.ndarray,
    target_gradient: np.ndarray,
    *,
    radial_order: int = DEFAULT_RADIAL_ORDER,
    zeta: float = DEFAULT_ZETA,
    lambda_n: float = DEFAULT_LAMBDA_N,
    lambda_l: float = DEFAULT_LAMBDA_L,
    tau: float = DEFAULT_TAU,
) -> np.ndarray:
    """Weights that map the fitted samples to the predicted target sample.

    Parameters
    ----------
    fit_gradients : (M, 4) array
        Unit b-vectors and b-values of the samples the model is fit to
        (b=0 rows allowed and recommended).
    target_gradient : (4,) array
        The b-vector and b-value of the volume to predict.

    Returns
    -------
    (M,) array ``w`` such that ``prediction = w @ samples``.
    """
    from dipy.core.gradients import gradient_table_from_bvals_bvecs
    from dipy.reconst.shore import l_shore, n_shore, shore_matrix

    fit_gradients = np.asarray(fit_gradients, dtype=float)
    target = np.asarray(target_gradient, dtype=float).reshape(1, 4)
    fit_gtab = gradient_table_from_bvals_bvecs(fit_gradients[:, 3], fit_gradients[:, :3])
    target_gtab = gradient_table_from_bvals_bvecs(target[:, 3], target[:, :3])
    with warnings.catch_warnings():
        # DIPY's SHORE basis uses the legacy descoteaux07 SH basis on purpose
        # (same as dipy.reconst.shore.ShoreModel); silence its notice.
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        design = shore_matrix(radial_order, zeta, fit_gtab, tau=tau)
        target_row = shore_matrix(radial_order, zeta, target_gtab, tau=tau)
    penalty = lambda_n * n_shore(radial_order) + lambda_l * l_shore(radial_order)
    pseudo_inverse = np.linalg.solve(design.T @ design + penalty, design.T)
    return np.asarray(target_row @ pseudo_inverse, dtype=float).reshape(-1)


class ShoreLineModel(_NiFreezeBaseModel):
    """NiFreeze model: 3D-SHORE leave-one-volume-out prediction (SHORELine).

    The *b=0* reference of the dataset (``dataset.bzero``) is included in every
    fit as one sample at b=0, which anchors the SHORE signal scale.
    """

    __slots__ = ("_radial_order", "_zeta", "_lambda_n", "_lambda_l", "_tau", "_mask")

    def __init__(
        self,
        dataset,
        radial_order: int = DEFAULT_RADIAL_ORDER,
        zeta: float = DEFAULT_ZETA,
        lambda_n: float = DEFAULT_LAMBDA_N,
        lambda_l: float = DEFAULT_LAMBDA_L,
        tau: float = DEFAULT_TAU,
        **kwargs,
    ):
        if not _HAVE_NIFREEZE:
            raise ImportError("SHORELine requires NiFreeze: pip install 'qmri-neuropipe[nifreeze]'")
        super().__init__(dataset, **kwargs)
        n_samples = len(dataset) - 1 + int(dataset.bzero is not None)
        self._radial_order = fit_radial_order(radial_order, n_samples)
        self._zeta = float(zeta)
        self._lambda_n = float(lambda_n)
        self._lambda_l = float(lambda_l)
        self._tau = float(tau)
        self._mask = self._prediction_mask(dataset)

    @property
    def radial_order(self) -> int:
        return self._radial_order

    @staticmethod
    def _prediction_mask(dataset) -> np.ndarray:
        if dataset.brainmask is not None:
            return np.asarray(dataset.brainmask, dtype=bool)
        if dataset.bzero is not None:
            return np.asarray(dataset.bzero) > 0
        return np.ones(dataset.shape3d, dtype=bool)

    def fit_predict(self, index: int | None = None, **kwargs) -> np.ndarray | None:
        """Predict volume ``index`` from every other volume (and the b=0 map)."""
        if index is None:
            # Single-fit mode has no held-out volume to predict.
            return None
        dataset = self._dataset
        gradients = np.asarray(dataset.gradients, dtype=float)
        keep = np.ones(len(gradients), dtype=bool)
        keep[index] = False
        fit_gradients = gradients[keep]
        if dataset.bzero is not None:
            fit_gradients = np.vstack([fit_gradients, [0.0, 0.0, 0.0, 0.0]])
        weights = shore_prediction_weights(
            fit_gradients,
            gradients[index],
            radial_order=self._radial_order,
            zeta=self._zeta,
            lambda_n=self._lambda_n,
            lambda_l=self._lambda_l,
            tau=self._tau,
        )

        mask = self._mask
        predicted = np.zeros(int(mask.sum()), dtype=np.float64)
        kept = np.flatnonzero(keep)
        for weight, volume_index in zip(weights[: kept.size], kept, strict=True):
            predicted += weight * np.asarray(dataset.dataobj[volume_index])[mask]
        if dataset.bzero is not None:
            predicted += weights[-1] * np.asarray(dataset.bzero)[mask]

        output = np.zeros(dataset.shape3d, dtype=np.float32)
        output[mask] = np.clip(predicted, 0.0, None)
        return output


__all__ = [
    "ShoreLineModel",
    "fit_radial_order",
    "shore_coefficient_count",
    "shore_prediction_weights",
]
