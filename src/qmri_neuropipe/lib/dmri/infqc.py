"""Volume-wise diffusion QC using the published infQC model."""
from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
import numpy as np

from ...core import BaseProcessingStep, ValidationError
from ...core.utils import get_nifti_stem
from .outliers import OutlierRemovalStep

_INPUT_SHAPE = (128, 128, 70, 1)


def prepare_volume(volume: np.ndarray) -> np.ndarray:
    """Normalize a volume and center crop/pad on its native voxel axes."""
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError("infQC requires a finite 3D diffusion volume")
    source, destination = [], []
    for size, target in zip(volume.shape, _INPUT_SHAPE[:3]):
        length = min(size, target)
        start = (size - length) // 2
        offset = (target - length) // 2
        source.append(slice(start, start + length))
        destination.append(slice(offset, offset + length))
    data = np.asarray(volume[tuple(source)], dtype=np.float32)
    result = np.zeros(_INPUT_SHAPE, dtype=np.float32)
    low, high = data.min(), data.max()
    if high > low:
        result[tuple(destination) + (0,)] = (data - low) / (high - low)
    return result


def score_volumes(image: Path, model: Path, batch_size: int = 1) -> np.ndarray:
    """Run a binary infQC SavedModel on each volume in acquisition order."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("infQC requires TensorFlow in the pipeline environment") from exc

    dwi = nib.load(image)
    if dwi.ndim != 4 or not dwi.shape[3]:
        raise ValueError(f"infQC requires a nonempty 4D DWI: {image}")

    # The released Keras 2 checkpoints contain optimizer slots that fail to
    # deserialize in modern eager TensorFlow. Restore the serving graph instead.
    options = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
    scores = []
    with tf.compat.v1.Session(graph=tf.Graph(), config=options) as session:
        graph = tf.compat.v1.saved_model.loader.load(session, ["serve"], str(model))
        signature = graph.signature_def["serving_default"]
        if len(signature.inputs) != 1 or len(signature.outputs) != 1:
            raise ValueError("infQC requires one input tensor and one score output")
        input_name = next(iter(signature.inputs.values())).name
        output_name = next(iter(signature.outputs.values())).name
        shape = session.graph.get_tensor_by_name(input_name).shape.as_list()
        if shape != [None, *_INPUT_SHAPE]:
            raise ValueError(f"Unexpected infQC model input shape: {shape}")
        for start in range(0, dwi.shape[3], batch_size):
            stop = min(start + batch_size, dwi.shape[3])
            batch = np.stack([
                prepare_volume(dwi.dataobj[..., index]) for index in range(start, stop)
            ])
            predictions = np.asarray(session.run(output_name, {input_name: batch}))
            if predictions.shape not in {(stop - start,), (stop - start, 1)}:
                raise ValueError("infQC must return one artifact score per volume")
            scores.extend(predictions.ravel())
    result = np.asarray(scores)
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError("infQC returned invalid artifact scores")
    return result


class InfQCStep(BaseProcessingStep):
    """Score native DWI volumes and optionally exclude flagged volumes."""

    def __init__(self, config, logger, provenance, *, model_path, threshold=0.5,
                 batch_size=1, remove=False):
        super().__init__(config, logger, provenance)
        self.model_path = Path(model_path).expanduser() if model_path else None
        if self.model_path is None or not (self.model_path / "saved_model.pb").is_file():
            raise ValidationError("Set outliers.model_path to an infQC SavedModel directory.")
        self.threshold = float(threshold)
        if not 0 <= self.threshold <= 1:
            raise ValidationError("infQC threshold must be between 0 and 1.")
        if type(batch_size) is not int or batch_size < 1:
            raise ValidationError("infQC batch_size must be a positive integer.")
        if not isinstance(remove, bool):
            raise ValidationError("infQC remove must be true or false.")
        self.batch_size = batch_size
        self.remove = remove

    def run(self, context: dict, output_dir: Path, **kwargs) -> dict:
        dwi = context["current_image"]
        scores = score_volumes(dwi.img, self.model_path, self.batch_size)
        bvals = np.loadtxt(dwi.bval, ndmin=1).ravel()
        if len(scores) != len(bvals):
            raise ValidationError(f"infQC score count differs from b-value count for {dwi.img}")
        flagged = scores > self.threshold
        output = Path(self.config.output_dir) / f"sub-{context['subject']}"
        if context.get("session"):
            output /= f"ses-{context['session']}"
        output = output / "dwi" / "qc" / f"{get_nifti_stem(dwi.img)}_infqc.tsv"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["volume_index", "b_value", "artifact_score", "flagged", "threshold", "model"])
            for index, (bval, score, flag) in enumerate(zip(bvals, scores, flagged)):
                writer.writerow([index, bval, float(score), int(flag), self.threshold, self.model_path])
        self.logger.info("infQC flagged %d/%d volumes. Scores: %s", flagged.sum(), len(scores), output)
        if not self.remove or not flagged.any():
            return context
        if not np.any((bvals < 50) & ~flagged):
            raise ValidationError(f"infQC exclusion would leave no b=0 volumes in {dwi.img}. Review {output}.")
        output_dir = self.get_step_output_dir(output_dir)
        # The existing remover handles synchronized gradient and timing sidecars. Disable
        # its timestamp-only reuse since the model or threshold can change.
        removal = OutlierRemovalStep(
            self.config, self.logger, self.provenance,
            manual_indices=np.flatnonzero(flagged).tolist(),
        )
        result = removal.run(context, output_dir, force=True)
        cleaned = result["current_image"]
        if cleaned.img == dwi.img or not cleaned.bval or not cleaned.bvec:
            raise RuntimeError(f"infQC could not save a complete filtered DWI for {dwi.img}")
        for name in ("Delta", "delta"):
            if getattr(dwi, name) and not getattr(cleaned, name):
                raise RuntimeError(f"infQC could not save filtered {name} timings for {dwi.img}")
        return result
