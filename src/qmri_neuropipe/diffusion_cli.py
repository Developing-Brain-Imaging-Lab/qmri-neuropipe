"""Standalone diffusion preprocessing using the workflow's processing steps."""

from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer

from .core.config import PipelineConfig
from .core.context import PipelineContext
from .core.exceptions import PipelineError
from .core.types import DWIFile
from .core.utils import get_nifti_stem, publish_file
from .io.bids import extract_bids_entities


app = typer.Typer(help="Run an individual diffusion preprocessing step.", no_args_is_help=True)

Input = Annotated[Path, typer.Option("--input", "-i", exists=True, dir_okay=False, help="Input DWI NIfTI.")]
Output = Annotated[Path, typer.Option("--output-dir", "-o", file_okay=False, help="Output root for this step.")]
Bval = Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="Defaults to the input's .bval sidecar.")]
Bvec = Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="Defaults to the input's .bvec sidecar.")]
Sidecar = Annotated[Optional[Path], typer.Option("--json", exists=True, dir_okay=False, help="Defaults to the input's .json sidecar.")]
Mask = Annotated[Optional[Path], typer.Option("--mask", "-m", exists=True, dir_okay=False)]
Threads = Annotated[int, typer.Option("--nthreads", "-n", min=1)]


class DenoisingMethod(str, Enum):
    mrtrix = "mrtrix"
    mppca = "mppca"
    patch2self = "patch2self"
    ants = "ants"
    nlmeans = "nlmeans"
    wavelets = "wavelets"
    gaussian = "gaussian"


class EddyMethod(str, Enum):
    eddy = "eddy"
    eddy_correct = "eddy-correct"
    two_pass = "two-pass"


class GibbsMethod(str, Enum):
    mrtrix = "mrtrix"
    dipy = "dipy"


def _input_dwi(image: Path, bval: Optional[Path], bvec: Optional[Path], sidecar: Optional[Path]) -> DWIFile:
    stem = get_nifti_stem(image)
    gradients = {}
    for kind, override in (("bval", bval), ("bvec", bvec)):
        path = override or image.with_name(f"{stem}.{kind}")
        if not path.is_file():
            raise typer.BadParameter(f"Could not find {path}. Supply --{kind}.")
        gradients[kind] = path
    sidecar = sidecar or image.with_name(f"{stem}.json")
    entities = extract_bids_entities(image)
    entities["suffix"] = "dwi"
    # Keep a filename label when no BIDS subject identifies the input.
    if not entities.get("sub") and not entities.get("acq"):
        label = "".join(character for character in stem if character.isascii() and character.isalnum())
        entities["acq"] = label
    return DWIFile(img=image, entities=entities, json=sidecar if sidecar.is_file() else None, **gradients)


def _run_step(step, dwi: DWIFile, output_dir: Path, **kwargs) -> None:
    try:
        context = step(PipelineContext(current_image=dwi), output_dir=output_dir, **kwargs)
        output = context["current_image"]
        stem = get_nifti_stem(output.img)
        for extension, source in (("bval", output.bval), ("bvec", output.bvec)):
            if source is None or not source.is_file():
                raise PipelineError(f"Missing {extension} file for {output.img}.")
            destination = output.img.with_name(f"{stem}.{extension}")
            if not destination.is_file() or destination.read_bytes() != source.read_bytes():
                publish_file(source, destination)
    except (PipelineError, OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(str(output.img))


@app.command()
def denoise(
    input: Input,
    output_dir: Output,
    bval: Bval = None,
    bvec: Bvec = None,
    sidecar: Sidecar = None,
    mask: Mask = None,
    method: DenoisingMethod = DenoisingMethod.mrtrix,
    nthreads: Threads = 1,
    patch_radius: Annotated[int, typer.Option(min=0)] = 2,
    preserve_outside_mask: bool = False,
    force: Annotated[bool, typer.Option(help="Recompute even if the output already exists.")] = False,
):
    """Denoise a single DWI series and preserve its gradient table."""
    from .lib.common.denoise import DenoisingStep

    dwi = _input_dwi(input, bval, bvec, sidecar)
    config = PipelineConfig(output_dir=output_dir, n_cpus=nthreads)
    step = DenoisingStep(config, method=method.value, patch_radius=patch_radius,
                         preserve_outside_mask=preserve_outside_mask)
    _run_step(step, dwi, output_dir, mask=mask, force=force)


@app.command()
def degibbs(
    input: Input,
    output_dir: Output,
    bval: Bval = None,
    bvec: Bvec = None,
    sidecar: Sidecar = None,
    method: GibbsMethod = GibbsMethod.mrtrix,
    nthreads: Threads = 1,
    force: Annotated[bool, typer.Option(help="Recompute even if the output already exists.")] = False,
):
    """Remove Gibbs ringing from one DWI series and preserve its gradients."""
    from .lib.common.gibbs import GibbsUnringingStep

    dwi = _input_dwi(input, bval, bvec, sidecar)
    config = PipelineConfig(output_dir=output_dir, n_cpus=nthreads)
    try:
        step = GibbsUnringingStep(config, method=method.value)
    except PipelineError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    _run_step(step, dwi, output_dir, force=force)


@app.command()
def topup(
    inputs: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False, help="DWI or EPI NIfTIs, in acquisition order.")],
    output_prefix: Annotated[Path, typer.Option("--output-prefix", "-o", help="Prefix to pass to eddy --topup-base.")],
    config: Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="Custom FSL TOPUP configuration file.")] = None,
    nthreads: Threads = 1,
    force: Annotated[bool, typer.Option(help="Recompute even if the output already exists.")] = False,
):
    """Estimate a susceptibility field from b=0 images with different phase encoding."""
    from .interfaces import fsl

    if len(inputs) < 2:
        raise typer.BadParameter("Supply at least two input images.")
    series = []
    for image in inputs:
        stem = get_nifti_stem(image)
        entities = extract_bids_entities(image)
        sidecar = image.with_name(f"{stem}.json")
        bval = image.with_name(f"{stem}.bval")
        if not sidecar.is_file():
            raise typer.BadParameter(f"Could not find acquisition metadata at {sidecar}.")
        if not bval.is_file() and entities.get("suffix") != "epi":
            raise typer.BadParameter(f"Could not find {bval}. Dedicated b=0 fieldmaps may use the _epi suffix.")
        series.append(DWIFile(entities, image, json=sidecar, bval=bval if bval.is_file() else None))

    try:
        prefix = fsl.topup(series, output_prefix, config=config, field_output=True, nthreads=nthreads, force=force)
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(str(prefix))


@app.command()
def eddy(
    input: Input,
    output_dir: Output,
    bval: Bval = None,
    bvec: Bvec = None,
    sidecar: Sidecar = None,
    mask: Mask = None,
    method: EddyMethod = EddyMethod.eddy,
    nthreads: Threads = 1,
    acqp: Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="FSL acquisition parameters. Supply with --index.")] = None,
    index: Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="FSL volume-to-acquisition index. Supply with --acqp.")] = None,
    topup_base: Annotated[Optional[str], typer.Option(help="Prefix of an existing TOPUP result.")] = None,
    cuda: Annotated[bool, typer.Option(help="Use FSL CUDA eddy when available.")] = False,
    force: Annotated[bool, typer.Option(help="Recompute even if the output already exists.")] = False,
):
    """Correct motion and eddy currents in a single DWI series."""
    from .lib.dmri.eddy import EddyCorrectionStep

    if (acqp is None) != (index is None):
        raise typer.BadParameter("Supply --acqp and --index together.")
    dwi = _input_dwi(input, bval, bvec, sidecar)
    config = PipelineConfig(output_dir=output_dir, n_cpus=nthreads, use_gpu=cuda)
    step = EddyCorrectionStep(config, method=method.value)
    _run_step(step, dwi, output_dir, mask=mask, acqp=acqp, index=index, topup_base=topup_base, force=force)
