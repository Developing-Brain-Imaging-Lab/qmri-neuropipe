"""Choose the structural image that guides EPI distortion correction.

The ``t2w_fallback`` functions are shared by the TORTOISEV4 step and
``T2wDistortionCorrectionStep``, so both pick the same T2w.
``find_structural_reference`` serves ``distcorr.registration.reference_image``.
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


_ACQUIRED_PREFERENCE = ("t2w", "t1w", "flair")
"""Order in which ``reference_image: acquired`` looks for an image."""


def find_structural_reference(context: dict | None, name: str) -> tuple[Path, str]:
    """Return the image a ``reference_image`` setting names, and its contrast.

    ``name`` is a BIDS suffix (``T1w``, ``T2w``, ``FLAIR``, ``PDw``, ...) or a
    NIfTI path, which may contain ``{subject}`` and ``{session}``. ``acquired``
    takes the subject's T2w, else the T1w, else the FLAIR. The contrast of a
    path is ``file``.
    """
    context = context or {}
    name = str(name).strip()
    if "/" in name or name.lower().endswith((".nii", ".nii.gz")):
        for key in ("subject", "session"):
            if "{" + key + "}" in name:
                if not context.get(key):
                    raise ValidationError(f"distcorr.registration.reference_image: no {key} to fill in {name}")
                name = name.replace("{" + key + "}", str(context[key]))
        path = Path(name).expanduser()
        if not path.is_file():
            raise ValidationError(f"distcorr.registration.reference_image not found: {path}")
        return path, "file"

    images = {"t1w": list(context.get("t1w_files") or []), "t2w": list(context.get("t2w_files") or [])}
    labels = {"t1w": "T1w", "t2w": "T2w"}
    for image in context.get("anatomical_files") or []:
        suffix = str(getattr(image, "entities", {}).get("suffix") or "")
        if suffix and suffix.lower() not in {"t1w", "t2w"}:
            images.setdefault(suffix.lower(), []).append(image)
            labels[suffix.lower()] = suffix
    key = name.lower()
    if key == "acquired":
        key = next((option for option in _ACQUIRED_PREFERENCE if images.get(option)), key)
    found = images.get(key)
    if not found:
        available = ", ".join(labels[key] for key, values in images.items() if values) or "none"
        raise ValidationError(
            f"distcorr.registration.reference_image: {'T2w, T1w or FLAIR' if key == 'acquired' else name} "
            "was not found for this subject "
            f"(structural images found: {available})"
        )
    return Path(getattr(found[0], "img", found[0])), labels[key]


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
