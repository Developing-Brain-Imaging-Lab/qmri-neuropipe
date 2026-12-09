"""Standalone qMRI fits for prepared image stacks."""

from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer

from .interfaces import relaxometry


app = typer.Typer()

_SPGR = Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Prepared SPGR NIfTI stack.")]
_SSFP = Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Prepared bSSFP NIfTI stack.")]
_IRSPGR = Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Aligned IR-SPGR NIfTI stack.")]
_Params = Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Fitter acquisition parameters JSON.")]
_Output = Annotated[Path, typer.Option("--output-dir", "-o", file_okay=False, help="Output directory for maps.")]
_T1 = Annotated[Path, typer.Option(exists=True, dir_okay=False, help="T1 map on the input grid.")]
_B1 = Annotated[Path, typer.Option(exists=True, dir_okay=False, help="B1 flip-angle scale map on the input grid.")]
_OptionalB1 = Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="B1 flip-angle scale map.")]
_F0 = Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="Off-resonance map in Hz.")]
_Mask = Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="Mask on the input grid.")]
_Basename = Annotated[Optional[str], typer.Option(help="Output filename prefix. Defaults to the model name.")]
_Algorithm = Annotated[str, typer.Option(help="Optimizer supported by the installed fitter.")]
_Threads = Annotated[int, typer.Option("--nthreads", "-n", min=1, help="Worker threads.")]


class FitDevice(str, Enum):
    CPU = "cpu"
    AUTO = "auto"
    CUDA = "cuda"
    METAL = "metal"


_Device = Annotated[Optional[FitDevice], typer.Option(help="Execution device. Defaults to CPU.")]


class PoolModel(str, Enum):
    TWO = "2pool"
    THREE = "3pool"


def _fit(fitter, basename, device, **kwargs):
    if device is not None:
        kwargs["extra_options"] = {**kwargs.get("extra_options", {}), "device": device.value}
    if basename is not None:
        if Path(basename).name != basename or not basename.rstrip("_") or basename in {".", ".."}:
            raise typer.BadParameter("Enter a filename prefix without directories.", param_hint="--basename")
        kwargs["out_base"] = basename.rstrip("_")
    try:
        outputs = fitter(**kwargs)
        paths = [path for path in outputs.values() if path.is_file()]
        if not paths:
            raise RuntimeError("The fitter returned without producing any expected maps.")
    except Exception as exc:
        typer.echo(f"{fitter.__name__}: {exc}", err=True)
        raise typer.Exit(1) from exc
    for path in paths:
        typer.echo(path)


@app.command("despot1")
def despot1(
    spgr: _SPGR, params: _Params, output_dir: _Output, b1: _OptionalB1 = None,
    mask: _Mask = None, basename: _Basename = None, algo: _Algorithm = "CERES",
    nthreads: _Threads = 1, device: _Device = None,
):
    """Fit T1 from a prepared SPGR stack."""
    _fit(relaxometry.fit_despot1, basename, device, spgr_file=spgr, params_file=params,
         out_dir=output_dir, b1_file=b1, mask_file=mask, algo=algo, nthreads=nthreads)


@app.command("despot1-hifi")
def despot1_hifi(
    spgr: _SPGR, irspgr: _IRSPGR, params: _Params, output_dir: _Output,
    mask: _Mask = None, basename: _Basename = None, algo: _Algorithm = "CERES",
    nthreads: _Threads = 1, device: _Device = None,
    b1_smoothing_fwhm: Annotated[float, typer.Option(min=0, help="Smooth fitted B1 (mm FWHM) and refit T1.")] = 0,
):
    """Fit T1 and B1 jointly from prepared SPGR and IR-SPGR stacks."""
    _fit(relaxometry.fit_despot1_hifi, basename, device, spgr_file=spgr, irspgr_file=irspgr,
         params_file=params, out_dir=output_dir, mask_file=mask, algo=algo,
         nthreads=nthreads, b1_smoothing_fwhm=b1_smoothing_fwhm)


@app.command("despot2")
def despot2(
    ssfp: _SSFP, t1: _T1, b1: _B1, params: _Params, output_dir: _Output,
    f0: _F0 = None, mask: _Mask = None, basename: _Basename = None,
    algo: _Algorithm = "CERES", nthreads: _Threads = 1, device: _Device = None,
):
    """Fit T2 from prepared bSSFP, T1, and B1 images."""
    _fit(relaxometry.fit_despot2, basename, device, ssfp_file=ssfp, t1_file=t1, b1_file=b1,
         params_file=params, out_dir=output_dir, f0_file=f0, mask_file=mask,
         algo=algo, nthreads=nthreads)


@app.command("despot2-fm")
@app.command("despot2fm", hidden=True)
def despot2_fm(
    ssfp: _SSFP, t1: _T1, b1: _B1, params: _Params, output_dir: _Output,
    f0: _F0 = None, mask: _Mask = None, basename: _Basename = None,
    algo: _Algorithm = "SRC", nthreads: _Threads = 1, device: _Device = None,
):
    """Fit T2 and off-resonance from phase-cycled bSSFP."""
    _fit(relaxometry.fit_despot2_fm, basename, device, ssfp_file=ssfp, t1_file=t1, b1_file=b1,
         params_file=params, out_dir=output_dir, f0_file=f0, mask_file=mask,
         algo=algo, nthreads=nthreads)


@app.command("jsr")
def jsr(
    spgr: _SPGR, ssfp: _SSFP, params: _Params, output_dir: _Output,
    b1: _OptionalB1 = None, f0: _F0 = None, mask: _Mask = None,
    basename: _Basename = None, algo: _Algorithm = "CERES", nthreads: _Threads = 1, device: _Device = None,
    save_rates: Annotated[bool, typer.Option(help="Also write R1 and R2 maps.")] = False,
):
    """Fit single-pool joint system relaxometry from prepared SPGR and bSSFP."""
    _fit(relaxometry.fit_jsr, basename, device, spgr_file=spgr, ssfp_file=ssfp, params_file=params,
         out_dir=output_dir, b1_file=b1, f0_file=f0, mask_file=mask, algo=algo,
         nthreads=nthreads, extra_options={"save-rates": save_rates})


@app.command("mcdespot")
def mcdespot(
    spgr: _SPGR, ssfp: _SSFP, b1: _B1, params: _Params, output_dir: _Output,
    f0: _F0 = None, mask: _Mask = None, basename: _Basename = None,
    algo: _Algorithm = "SRC", nthreads: _Threads = 1, device: _Device = None,
    model: Annotated[PoolModel, typer.Option(help="Compartment model.")] = PoolModel.TWO,
    cuda: Annotated[bool, typer.Option("--cuda", help="Use an installed CUDA fitter.")] = False,
    n_gpus: Annotated[Optional[int], typer.Option("--n-gpus", min=1, help="Number of GPUs for a CUDA fit.")] = None,
    t1: Annotated[Optional[Path], typer.Option(exists=True, dir_okay=False, help="T1 map for the legacy standalone CPU fitter.")] = None,
):
    """Fit two- or three-pool mcDESPOT from prepared SPGR and bSSFP."""
    if n_gpus is not None and not (cuda or device == FitDevice.CUDA):
        raise typer.BadParameter("Requires --device cuda or --cuda.", param_hint="--n-gpus")
    options = {"model": model.value}
    if n_gpus is not None:
        options["ngpu"] = n_gpus
    _fit(relaxometry.fit_mcdespot, basename, device, spgr_file=spgr, ssfp_file=ssfp, t1_file=t1,
         b1_file=b1, params_file=params, out_dir=output_dir, f0_file=f0, mask_file=mask,
         algo=algo, nthreads=nthreads, cuda=cuda, extra_options=options)
