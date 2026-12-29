"""Choose the T2w image that guides T2w-based EPI distortion correction.

Shared by the TORTOISEV4 step and ``T2wDistortionCorrectionStep`` so both read
the same ``t2w_fallback`` options and pick the same image.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...core import ProcessingError, ValidationError
from ...interfaces import freesurfer
from ..anat.super_synth import ensure_supersynth_outputs_for_image

_SYNTHESIS_INPUTS = {
    "t1w": ("t1w_files",),
    "t2w": ("t2w_files",),
    "other": ("anatomical_files",),
    "anatomical": ("anatomical_files",),
    "auto": ("t1w_files", "anatomical_files", "t2w_files"),
}


def first_context_path(context: dict | None, key: str) -> Path | None:
    """Path of the first image in a context file list."""
    values = (context or {}).get(key) or []
    if not values:
        return None
    return Path(getattr(values[0], "img", values[0]))


def synthesize_t2w(
    context: dict | None,
    fallback: Any,
    output_dir: Path,
    config: Any,
    logger: logging.Logger,
    *,
    force: bool = False,
    run_supersynth: Callable[..., dict[str, Path]] = ensure_supersynth_outputs_for_image,
) -> Path | None:
    """Make a T2w with SuperSynth, or return ``None`` when disabled or impossible."""
    if fallback is False or (isinstance(fallback, dict) and not fallback.get("enabled", True)):
        return None
    options = dict(fallback) if isinstance(fallback, dict) else {}
    keys = _SYNTHESIS_INPUTS.get(
        str(options.get("anatomical_input", "auto")).lower(), _SYNTHESIS_INPUTS["auto"]
    )
    source = next((path for key in keys if (path := first_context_path(context, key))), None)
    if source is None:
        return None

    synth_dir = output_dir / "supersynth_t2w"
    synth_dir.mkdir(parents=True, exist_ok=True)
    outputs = run_supersynth(
        source,
        synth_dir,
        config,
        logger,
        mode=options.get("mode"),
        device=options.get("device"),
        sharpen_synths=options.get("sharpen_synths"),
        force=force,
    )
    synth_t2w = outputs.get("synth_t2w")
    if not synth_t2w:
        raise ProcessingError(f"mri_super_synth did not create a synthesized T2w from {source}")
    synth_t2w = Path(synth_t2w)
    if synth_t2w.suffix.lower() == ".mgz":
        converted = synth_dir / "desc-supersynth_T2w.nii.gz"
        freesurfer.mri_convert(in_file=synth_t2w, out_file=converted)
        synth_t2w = converted
    return synth_t2w


def select_t2w_reference(
    context: dict | None,
    fallback: Any,
    synthesize: Callable[[], Path | None],
    *,
    label: str,
) -> tuple[Path | None, str | None]:
    """Return the T2w path and its origin, ``acquired`` or ``mri_super_synth``.

    ``fallback`` is a ``t2w_fallback`` option block. ``label`` names the caller
    in error messages.
    """
    options = dict(fallback) if isinstance(fallback, dict) else {}
    source = str(options.get("source", "auto")).strip().lower()
    if source not in {"auto", "acquired", "synthesized"}:
        raise ValidationError(f"{label} t2w_fallback.source must be auto, acquired, or synthesized")

    acquired = first_context_path(context, "t2w_files")
    if source in {"auto", "acquired"} and acquired:
        return acquired, "acquired"
    if source == "acquired":
        return None, None
    if source == "synthesized" and (fallback is False or not options.get("enabled", True)):
        raise ValidationError(
            f"{label} t2w_fallback.source=synthesized requires t2w_fallback.enabled=true"
        )
    synthesized = synthesize()
    return synthesized, "mri_super_synth" if synthesized else None
