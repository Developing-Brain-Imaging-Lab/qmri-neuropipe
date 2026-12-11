"""Tensor and timing helpers: b-tensor timing files and tensor/eigenvector reorientation to world space."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


def _load_timings(Delta_file: Path | None, delta_file: Path | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Helper to load diffusion timing files."""
    import numpy as np
    big_delta = None
    small_delta = None
    if Delta_file and Delta_file.exists():
         big_delta = np.loadtxt(str(Delta_file))
    if delta_file and delta_file.exists():
         small_delta = np.loadtxt(str(delta_file))
    return big_delta, small_delta


def _affine_direction_basis(affine: np.ndarray) -> np.ndarray:
    """Return direction cosines that map voxel axes into world axes."""
    linear = np.asarray(affine, dtype=float)[:3, :3]
    scales = np.linalg.norm(linear, axis=0)
    scales[scales == 0] = 1.0
    return linear / scales


def _reorient_tensor_matrices_to_world(tensor_matrices: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Map voxel-basis tensor matrices into the image world basis."""
    basis = _affine_direction_basis(affine)
    return np.einsum("ia,...ab,jb->...ij", basis, tensor_matrices, basis)


def _reorient_eigenvectors_to_world(evecs: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Map voxel-basis eigenvectors into the image world basis."""
    basis = _affine_direction_basis(affine)
    world = np.einsum("ij,...kj->...ki", basis, evecs)
    norms = np.linalg.norm(world, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return world / norms


def _tensor_matrices_to_fsl_components(tensor_matrices: np.ndarray) -> np.ndarray:
    """Serialize tensors as FSL-order components."""
    out = np.empty(tensor_matrices.shape[:-2] + (6,), dtype=np.float32)
    out[..., 0] = tensor_matrices[..., 0, 0]
    out[..., 1] = tensor_matrices[..., 0, 1]
    out[..., 2] = tensor_matrices[..., 0, 2]
    out[..., 3] = tensor_matrices[..., 1, 1]
    out[..., 4] = tensor_matrices[..., 1, 2]
    out[..., 5] = tensor_matrices[..., 2, 2]
    return out


def _tensor_matrices_to_mrtrix_components(tensor_matrices: np.ndarray) -> np.ndarray:
    """Serialize tensors as MRtrix-order components."""
    out = np.empty(tensor_matrices.shape[:-2] + (6,), dtype=np.float32)
    out[..., 0] = tensor_matrices[..., 0, 0]
    out[..., 1] = tensor_matrices[..., 1, 1]
    out[..., 2] = tensor_matrices[..., 2, 2]
    out[..., 3] = tensor_matrices[..., 0, 1]
    out[..., 4] = tensor_matrices[..., 0, 2]
    out[..., 5] = tensor_matrices[..., 1, 2]
    return out
