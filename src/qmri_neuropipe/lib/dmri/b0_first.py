"""Move the best b=0 volume to the front of the diffusion series.

FSL Eddy aligns every volume to volume 0, and TOPUP's field is defined in the
space of its first input volume. Both therefore depend on whichever b=0 happened
to be acquired first. With ``reference_selection.reorder: true`` this step runs
before merging and distortion correction, picks the most reproducible b=0 with
:func:`~.b0_reference.select_best_b0_pair`, and makes it volume 0, so TOPUP and
motion/eddy-current correction share one good reference.

The image, b-values, b-vectors and diffusion timings are reordered together;
the other volumes keep their acquisition order. When several files are about to
be merged, the b=0s of every file acquired like the first one (same grid, phase
encoding and readout) compete, and the file holding the winner is merged first.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ...core import BaseProcessingStep, ProcessingError, ValidationError
from ...core.types import DWIFile
from ...core.utils import get_nifti_stem
from ...io.bids import _load_json_field, build_bids_name
from ...io.dmri.bids import (
    DIFFUSION_TIMING_JSON_KEYS,
    infer_fsl_phase_encoding_direction,
)
from .b0_reference import b0_candidate_indices, load_bvals, select_best_b0_pair
from .outliers import manual_outlier_indices
from .topup_inputs import B0_THRESHOLD

VOLUME_ORDER_KEY = "B0FirstVolumeOrder"
"""JSON sidecar field: input volume index (0-based) of each output volume."""


@dataclass(frozen=True)
class _Candidate:
    file_index: int
    volume: int
    bval: float


def move_to_front(count: int, index: int) -> list[int]:
    """Volume order that puts ``index`` first and keeps the rest in sequence."""
    if not 0 <= index < count:
        raise ValidationError(f"Volume {index} is outside a series of {count} volumes")
    return [index, *(i for i in range(count) if i != index)]


def _volume_count(image: nib.Nifti1Image) -> int:
    return int(image.shape[3]) if image.ndim > 3 else 1


def _signature(path: Path | None) -> list | None:
    if not path or not Path(path).is_file():
        return None
    stat = Path(path).stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def _same_acquisition(first: DWIFile, other: DWIFile) -> bool:
    """Whether two files share grid, phase encoding and readout time."""
    a, b = nib.load(str(first.img)), nib.load(str(other.img))
    return (
        a.shape[:3] == b.shape[:3]
        and np.allclose(a.affine, b.affine, rtol=1e-5, atol=1e-5)
        and infer_fsl_phase_encoding_direction(first) == infer_fsl_phase_encoding_direction(other)
        and all(
            _load_json_field(first.json, key) == _load_json_field(other.json, key)
            for key in ("TotalReadoutTime", "EffectiveEchoSpacing")
        )
    )


def _reorder_image(source: Path, order: Sequence[int], destination: Path) -> None:
    image = nib.load(str(source))
    unscaled = image.dataobj.slope == 1 and image.dataobj.inter == 0
    header = image.header.copy()
    if unscaled:
        data = np.asanyarray(image.dataobj)
    else:  # scaled integers: store the real values instead of re-quantizing them
        data = image.get_fdata(dtype=np.float32, caching="unchanged")
        header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(data[..., list(order)], image.affine, header), str(destination))


def _reorder_vector(source: Path, order: Sequence[int], destination: Path) -> Path:
    """Reorder a one-value-per-volume file; a single value applies to all volumes."""
    values = np.loadtxt(source).reshape(-1)
    if values.size == 1:
        values = np.repeat(values, len(order))
    if values.size != len(order):
        raise ValidationError(f"{source} has {values.size} values for {len(order)} volumes")
    np.savetxt(destination, values[list(order)][None, :], fmt="%.9g")
    return destination


def _reorder_bvec(source: Path, order: Sequence[int], destination: Path) -> Path:
    vectors = np.loadtxt(source, ndmin=2)
    if vectors.shape[0] != 3:
        vectors = vectors.T
    if vectors.shape != (3, len(order)):
        raise ValidationError(f"{source} does not hold {len(order)} b-vectors")
    np.savetxt(destination, vectors[:, list(order)], fmt="%.9g")
    return destination


def _reorder_json(source: Path | None, order: Sequence[int], destination: Path) -> Path:
    payload: dict[str, Any] = {}
    if source and Path(source).is_file():
        payload = json.loads(Path(source).read_text())
    for key in DIFFUSION_TIMING_JSON_KEYS:
        value = payload.get(key)
        if isinstance(value, list) and len(value) == len(order):
            payload[key] = [value[i] for i in order]
    payload[VOLUME_ORDER_KEY] = list(order)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    return destination


class OptimalB0FirstStep(BaseProcessingStep):
    """Make the best b=0 volume 0 of the diffusion series.

    Context outputs:
        ``dwi_files``: same files in the same positions, the winner rewritten.
        ``b0_first``: one selection record per series (tells later steps that
            volume 0 is the reference).
        ``b0_first_lead``: image that :class:`~.merge.MergeStep` puts first.
        ``dwi_volume_order``: ``{image: input volume index of each volume}``.
    """

    def __init__(
        self,
        config,
        logger: logging.Logger | None = None,
        provenance=None,
        *,
        threshold: float = 50.0,
        local_radius: int = 3,
        pool: bool = False,
        manual_outliers: dict | None = None,
    ):
        """
        Args:
            threshold: b-value at or below which a volume counts as b=0.
            local_radius: Neighbourhood radius of the similarity score.
            pool: The files are merged next, so choose one b=0 for all of them.
            manual_outliers: ``manual_indices``/``volumes_file`` of volumes that
                are removed later and must not become the reference.
        """
        super().__init__(config, logger, provenance)
        self.threshold = float(threshold)
        self.local_radius = int(local_radius)
        self.pool = pool
        self.manual_outliers = dict(manual_outliers or {})

    def run(self, first_arg, output_dir: Path, **kwargs) -> dict[str, Any]:
        context, _ = self.unpack_input(first_arg)
        if context is None:
            raise ProcessingError("OptimalB0FirstStep must run in pipeline context mode.")
        dwi_files: list[DWIFile] = list(context.get("dwi_files") or [])
        if not dwi_files:
            return context

        step_dir = self.get_step_output_dir(output_dir)
        force = bool(kwargs.get("force", False))
        pooled = self.pool and len(dwi_files) > 1
        series = [dwi_files] if pooled else [[dwi] for dwi in dwi_files]

        result: list[DWIFile] = []
        records = []
        orders: dict[str, list[int]] = {}
        for files in series:
            record = self._select(files, step_dir, force)
            files = list(files)
            lead = record["file_index"]
            order = record["volume_order"]
            if record["volume_index"] != 0:
                files[lead] = self._reorder(files[lead], order, step_dir, record["reused"])
            orders[str(files[lead].img)] = order
            records.append(record)
            result.extend(files)
            if pooled:
                context["b0_first_lead"] = str(files[lead].img)

        context["dwi_files"] = result
        context["b0_first"] = records
        context["dwi_volume_order"] = orders
        return context

    def _excluded(self, files: list[DWIFile], count: int) -> set[int]:
        """Manually listed outliers, numbered across the files in input order."""
        if not self.manual_outliers:
            return set()
        entities = {
            key: value
            for key, value in files[0].entities.items()
            if all(dwi.entities.get(key) == value for dwi in files)
        }
        indices = manual_outlier_indices(
            self.manual_outliers.get("manual_indices"),
            self.manual_outliers.get("volumes_file"),
            entities,
            files[0].img.name,
            self.logger,
        )
        return {index for index in indices if 0 <= index < count}

    def _candidates(self, files: list[DWIFile]) -> tuple[list[_Candidate], list[int]]:
        """b=0 candidates, and the volume count of every file."""
        counts = []
        volumes: list[_Candidate] = []
        for file_index, dwi in enumerate(files):
            if not dwi.bval or not Path(dwi.bval).is_file():
                raise ValidationError(f"Best-b0 reordering needs a b-value file for {dwi.img}")
            bvals = load_bvals(Path(dwi.bval))
            count = _volume_count(nib.load(str(dwi.img)))
            if bvals.size != count:
                raise ValidationError(f"{dwi.img} has {count} volumes but {bvals.size} b-values")
            counts.append(count)
            if file_index == 0 or _same_acquisition(files[0], dwi):
                volumes.extend(_Candidate(file_index, i, float(b)) for i, b in enumerate(bvals))

        excluded = self._excluded(files, sum(counts))
        offsets = np.cumsum([0, *counts])
        volumes = [v for v in volumes if int(offsets[v.file_index]) + v.volume not in excluded]
        if not volumes:
            raise ValidationError("Every volume is listed as a manual outlier")
        chosen = b0_candidate_indices([v.bval for v in volumes], self.threshold)
        return [volumes[i] for i in chosen], counts

    def _select(self, files: list[DWIFile], step_dir: Path, force: bool) -> dict[str, Any]:
        """Choose the b=0 of one series, reusing an up-to-date earlier choice."""
        candidates, counts = self._candidates(files)
        request = {
            "algorithm": "TORTOISE-like aligned maximum local squared correlation pair",
            "b0_threshold": self.threshold,
            "local_radius": self.local_radius,
            "inputs": [
                [_signature(getattr(dwi, field)) for field in ("img", "bval", "bvec", "json", "Delta", "delta")]
                for dwi in files
            ],
            "candidates": [[c.file_index, c.volume] for c in candidates],
        }
        record_path = step_dir / f"{get_nifti_stem(files[0].img)}_b0first.json"
        if not force and record_path.is_file():
            try:
                saved = json.loads(record_path.read_text())
            except ValueError:
                saved = {}
            if saved.get("request") == request:
                self.logger.info("Reusing best b0: volume %d of %s", saved["volume_index"], saved["image"])
                return {**saved, "reused": True}

        stack = np.stack([self._read_volume(files, c) for c in candidates], axis=-1)
        best, paired, score, _ = select_best_b0_pair(
            stack, range(len(candidates)), local_radius=self.local_radius
        )
        winner, partner = candidates[best], candidates[paired]
        if winner.bval >= B0_THRESHOLD:
            self.logger.warning(
                "The best b0 has b=%g; TOPUP only uses volumes below b=%g, so it will "
                "start from a different volume.", winner.bval, B0_THRESHOLD,
            )
        record = {
            "request": request,
            "image": str(files[winner.file_index].img),
            "file_index": winner.file_index,
            "volume_index": winner.volume,
            "paired_image": str(files[partner.file_index].img),
            "paired_volume_index": partner.volume,
            "score": score,
            "volume_order": move_to_front(counts[winner.file_index], winner.volume),
        }
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        self.logger.info(
            "Best b0: volume %d of %s (score %.4f, %d candidates). It becomes volume 0.",
            winner.volume, Path(record["image"]).name, score, len(candidates),
        )
        return {**record, "reused": False}

    @staticmethod
    def _read_volume(files: list[DWIFile], candidate: _Candidate) -> np.ndarray:
        image = nib.load(str(files[candidate.file_index].img))
        data = image.dataobj[..., candidate.volume] if image.ndim > 3 else image.dataobj
        return np.asarray(data, dtype=np.float32)

    @staticmethod
    def _reorder(dwi: DWIFile, order: list[int], step_dir: Path, reuse: bool) -> DWIFile:
        image = step_dir / build_bids_name({**dwi.entities, "desc": "b0first"})
        base = image.with_suffix("").with_suffix("")
        result = replace(
            dwi,
            img=image,
            json=base.with_suffix(".json"),
            bval=base.with_suffix(".bval"),
            bvec=base.with_suffix(".bvec") if dwi.bvec else None,
            Delta=base.with_suffix(".bigdelta") if dwi.Delta else None,
            delta=base.with_suffix(".delta") if dwi.delta else None,
        )
        outputs: Iterable[Path | None] = (
            result.img, result.json, result.bval, result.bvec, result.Delta, result.delta,
        )
        if reuse and all(path.is_file() and path.stat().st_size for path in outputs if path):
            return result

        _reorder_image(dwi.img, order, image)
        _reorder_vector(dwi.bval, order, result.bval)
        if dwi.bvec:
            _reorder_bvec(dwi.bvec, order, result.bvec)
        for field in ("Delta", "delta"):
            if getattr(dwi, field):
                _reorder_vector(getattr(dwi, field), order, getattr(result, field))
        _reorder_json(dwi.json, order, result.json)
        return result


__all__ = ["OptimalB0FirstStep", "VOLUME_ORDER_KEY", "move_to_front"]
