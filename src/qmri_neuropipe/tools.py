"""
CLI Tools for direct function access (e.g. Model Fitting).

This module exposes internal library functions as standalone CLI commands.
"""

import json
import logging
import typer
from pathlib import Path
from typing import Optional, List
from qmri_neuropipe import configure_runtime_warnings
from qmri_neuropipe.core.ui import console
from qmri_neuropipe.core.threads import BLAS_THREAD_VARS, EXTRA_MATH_THREAD_VARS, ITK_THREAD_VARS, set_thread_env

configure_runtime_warnings()

app = typer.Typer(help="Standalone tools for modeling and processing.")

def _setup_threading(nthreads: int):
    """Result threading environment variables."""
    set_thread_env(nthreads, BLAS_THREAD_VARS + EXTRA_MATH_THREAD_VARS + ITK_THREAD_VARS)


def _parse_metric_list(metrics: List[str]) -> List[str]:
    """Support both multiple --metrics flags and comma-separated strings."""
    final = []
    for m in metrics:
        if "," in m:
            final.extend([x.strip() for x in m.split(",") if x.strip()])
        else:
            final.append(m)
    return final


def _require_gnl_backend(model_name: str, backend: str, grad_nonlin: Optional[Path], supported_backend: str) -> None:
    """Fail fast when a CLI backend cannot apply a requested GNL correction."""
    if grad_nonlin and backend.lower() != supported_backend.lower():
        raise ValueError(
            f"{model_name} gradient nonlinearity correction is only supported with the "
            f"'{supported_backend}' backend, not '{backend}'."
        )


@app.command("build-template")
def build_template(
    cohort: Path = typer.Argument(..., help="JSON mapping cohort identifiers to 3D NIfTI paths."),
    output_dir: Path = typer.Argument(..., help="New directory for the template and transforms."),
    image_type: str = typer.Option(..., help="Input contrast or map, such as T1w, T1, or FA."),
    method: str = typer.Option("ants", help="ants, fireants, synthmorph, fsl (fnirt), or mmorf (mmorph)."),
    iterations: int = typer.Option(4, min=1),
    initial_template: Optional[Path] = typer.Option(None),
    initial_registration: str = typer.Option(
        "none", help="Optional seed alignment pass: none, rigid, or affine.",
    ),
    registration_options: Optional[Path] = typer.Option(None, help="JSON object of backend options."),
    nthreads: int = typer.Option(1, min=1),
):
    """Build a population template from a cohort of scalar images."""
    _setup_threading(nthreads)
    from qmri_neuropipe.lib.common.population_template import build_population_template

    entries = json.loads(cohort.read_text())
    if not isinstance(entries, dict) or not all(isinstance(path, str) for path in entries.values()):
        raise typer.BadParameter("Expected a JSON object mapping identifiers to image paths.")
    options = json.loads(registration_options.read_text()) if registration_options else {}
    if not isinstance(options, dict):
        raise typer.BadParameter("Expected a JSON object of backend options.")
    manifest = build_population_template(
        {key: cohort.parent / path for key, path in entries.items()},
        output_dir,
        image_type=image_type,
        method=method,
        iterations=iterations,
        initial_template=initial_template,
        initial_registration=initial_registration,
        options=options,
        nthreads=nthreads,
    )
    typer.echo(str(manifest))


@app.command("apply-template-transform")
def apply_template_transform(
    manifest: Path,
    subject: str,
    moving: Path,
    output: Path,
    nearest: bool = typer.Option(False, help="Use nearest-neighbor interpolation for labels."),
    nthreads: int = typer.Option(1, min=1),
):
    """Apply a saved cohort transform to another image in the subject's space."""
    from qmri_neuropipe.lib.common.population_template import apply_population_transform

    typer.echo(str(apply_population_transform(
        manifest, subject, moving, output, nearest=nearest, nthreads=nthreads,
    )))


@app.command("register")
def register_cli(
    fixed: Path = typer.Option(..., exists=True, dir_okay=False, help="Fixed 3D NIfTI defining the output grid."),
    moving: Path = typer.Option(..., exists=True, dir_okay=False, help="Moving 3D NIfTI to register."),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="New directory for the warped image and transforms."),
    method: str = typer.Option("ants", help="ants, fsl, flirt, fnirt, mmorf, fireants, synthmorph, or freesurfer."),
    transform: str = typer.Option("rigid", "--transform", "--transform-type", help="rigid, affine, or nonlinear, depending on method."),
    registration_options: Optional[Path] = typer.Option(
        None, exists=True, dir_okay=False, help="JSON file of backend settings. The method and transform flags select the registration model.",
    ),
    nthreads: int = typer.Option(1, min=1),
):
    """Register a moving image to a fixed image and save the forward transforms."""
    _setup_threading(nthreads)
    from qmri_neuropipe.lib.common.image_registration import register_images

    try:
        options = json.loads(registration_options.read_text()) if registration_options else {}
        if not isinstance(options, dict):
            raise ValueError("Expected a JSON object of backend options.")
        warped, transforms = register_images(
            fixed, moving, output_dir, method=method, transform=transform,
            options=options, nthreads=nthreads,
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Registered image: {warped}")
    for path in transforms:
        typer.echo(f"Forward transform: {path}")


@app.command("enrich-gnl-metadata")
def enrich_gnl_metadata_cli(
    dicom_dir: Path = typer.Option(..., "--dicom-dir", help="Directory containing source GE DICOMs.", exists=True),
    search_root: Optional[Path] = typer.Option(None, "--search-root", help="Root directory under which to find existing *_dwi.json sidecars.", exists=True),
    json_paths: List[Path] = typer.Option([], "--json", help="Specific DWI JSON sidecar(s) or directories containing them."),
    strict: bool = typer.Option(False, "--strict", help="Fail if any target sidecar cannot be matched to a DICOM series."),
    fix_phase_encoding: bool = typer.Option(False, "--fix-phase-encoding", help="Rewrite AP/PA DWI PhaseEncodingDirection to BIDS j/j-."),
    phase_from: str = typer.Option("dir", "--phase-from", help="Preferred source for phase sign: dir, existing, or polarity."),
):
    """
    Enrich existing DWI JSON sidecars with GE gradient nonlinearity metadata from DICOM headers.
    """
    if not search_root and not json_paths:
        console.print("[bold red]Error:[/bold red] provide either --search-root or at least one --json target.")
        raise typer.Exit(code=2)
    if phase_from not in {"dir", "existing", "polarity"}:
        console.print("[bold red]Error:[/bold red] --phase-from must be one of: dir, existing, polarity.")
        raise typer.Exit(code=2)

    try:
        from qmri_neuropipe.lib.common.gnl_metadata import enrich_existing_dwi_sidecars_with_ge_gnl
        logger = logging.getLogger("qmri_tools.gnl_metadata")

        result = enrich_existing_dwi_sidecars_with_ge_gnl(
            dicom_dir=dicom_dir,
            search_root=search_root,
            json_paths=json_paths or None,
            logger=logger,
            strict=strict,
            fix_phase_encoding=fix_phase_encoding,
            phase_from=phase_from,
        )
        console.print(
            "[bold green]Success![/bold green] "
            f"updated={result['updated']}, unchanged={result['unchanged']}, unmatched={len(result['unmatched'])}"
        )
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("patch-ge-dwi-sidecars")
def patch_ge_dwi_sidecars_cli(
    search_root: Optional[Path] = typer.Option(None, "--search-root", help="Root directory under which to find *_dwi.json sidecars.", exists=True),
    json_paths: List[Path] = typer.Option([], "--json", help="Specific DWI JSON sidecar(s) or directories containing them."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print summary without modifying files."),
    no_backup: bool = typer.Option(False, "--no-backup", help="Do not create .bak backups before overwriting JSON files."),
    no_fix_phase_encoding: bool = typer.Option(False, "--no-fix-phase-encoding", help="Do not rewrite PhaseEncodingDirection."),
    phase_from: str = typer.Option("dir", "--phase-from", help="Preferred source for phase sign: dir, existing, or polarity."),
    no_update_isocenter_offset: bool = typer.Option(False, "--no-update-isocenter-offset", help="Only update the PDB center, not IsocenterOffsetScannerRASmm."),
    strict: bool = typer.Option(False, "--strict", help="Fail immediately on the first sidecar error."),
):
    """
    Patch existing GE DWI sidecars from stored RepresentativeDicom/RepresentativeNifti paths.
    """
    if not search_root and not json_paths:
        console.print("[bold red]Error:[/bold red] provide either --search-root or at least one --json target.")
        raise typer.Exit(code=2)
    if phase_from not in {"dir", "existing", "polarity"}:
        console.print("[bold red]Error:[/bold red] --phase-from must be one of: dir, existing, polarity.")
        raise typer.Exit(code=2)

    try:
        from qmri_neuropipe.lib.common.gnl_metadata import patch_existing_dwi_sidecars_from_representatives
        logger = logging.getLogger("qmri_tools.gnl_metadata")

        result = patch_existing_dwi_sidecars_from_representatives(
            search_root=search_root,
            json_paths=json_paths or None,
            logger=logger,
            dry_run=dry_run,
            backup=not no_backup,
            fix_phase_encoding=not no_fix_phase_encoding,
            phase_from=phase_from,
            update_isocenter_offset=not no_update_isocenter_offset,
            strict=strict,
        )
        status = "Dry run complete." if dry_run else "Success!"
        console.print(
            f"[bold green]{status}[/bold green] "
            f"updated={result['updated']}, unchanged={result['unchanged']}, failed={len(result['failed'])}"
        )
        if dry_run:
            for item in result["details"]:
                marker = "would update" if item["changed"] else "unchanged"
                console.print(
                    f"  [{marker}] {item['json']} "
                    f"PhaseEncodingDirection={item['phase']}, "
                    f"PDBCenter={item['pdb_center']}, "
                    f"IsocenterOffset={item['isocenter_offset']}"
                )
        for failure in result["failed"]:
            console.print(f"[yellow]Failed:[/yellow] {failure['json']} - {failure['error']}")
        if result["failed"]:
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("fit-dti")
def fit_dti_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="Path to bvec file", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    method: str = typer.Option("WLLS", "--method", help="Fitting method (WLLS, OLS, NLLS, RESTORE)"),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads for fitting"),
    smoothing: Optional[float] = typer.Option(None, help="Gaussian smoothing FWHM (mm)."),
    metrics: List[str] = typer.Option(["fa", "md", "ad", "rd", "color_fa", "tensor"], help="Metrics to calculate."),
    grad_nonlin: Optional[Path] = typer.Option(None, help="Path to gradient nonlinearity tensor file for correction."),
):
    """
    Fit Diffusion Tensor Imaging (DTI) model.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"[bold blue]Running DTI Fit ({method})[/bold blue]")
    console.print(f"  Input: {input}")
    console.print(f"  Output: {output_dir}")
    
    from qmri_neuropipe.interfaces.dipy import fit_dti
    
    kwargs = {}
    if smoothing:
        kwargs['smoothing_fwhm'] = smoothing
        
    try:
        fit_dti(
            in_file=input,
            out_dir=output_dir,
            bval_file=bval,
            bvec_file=bvec,
            mask_file=mask,
            fit_method=method,
            metrics=_parse_metric_list(metrics),
            nthreads=nthreads,
            grad_nonlin=grad_nonlin,
            **kwargs
        )
        console.print("[bold green]Success![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("fit-dki")
def fit_dki_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="Path to bvec file", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    method: str = typer.Option(
        "WLLS",
        "--method",
        help="Fitting method (WLLS, OLS, NLLS, RESTORE, IRLS, CLS, or CWLS).",
    ),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads"),
    smoothing: Optional[float] = typer.Option(None, "--smoothing", help="Sigma/FWHM for smoothing (optional)"),
    mean_signal: bool = typer.Option(False, "--mean-signal", help="Use Mean Signal DKI (MSDKI)."),
    metrics: List[str] = typer.Option(["mk", "ak", "rk", "fa", "md"], help="Metrics to calculate."),
    grad_nonlin: Optional[Path] = typer.Option(None, help="Path to gradient nonlinearity tensor file for correction."),
):
    """
    Fit Diffusion Kurtosis Imaging (DKI) model.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"[bold blue]Running DKI Fit ({method})[/bold blue]")
    if mean_signal:
        console.print("  Using Mean Signal DKI (MSDKI)")
        
    from qmri_neuropipe.interfaces.dipy import fit_dki
    
    kwargs = {}
    if smoothing:
        kwargs['smoothing_fwhm'] = smoothing
    
    # Pass mean_signal to fit_dki (it handles it via kwargs)
    kwargs['mean_signal'] = mean_signal

    try:
        fit_dki(
            in_file=input,
            out_dir=output_dir,
            bval_file=bval,
            bvec_file=bvec,
            mask_file=mask,
            fit_method=method,
            metrics=_parse_metric_list(metrics),
            nthreads=nthreads,
            grad_nonlin=grad_nonlin,
            **kwargs
        )
        console.print("[bold green]Success![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


@app.command("fit-noddi")
def fit_noddi_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="Path to bvec file", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    backend: str = typer.Option("dmipy", "--backend", help="Backend implementation (dmipy or amico)"),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads"),
    parallel_diff: float = typer.Option(1.7e-9, "--parallel-diff", help="Parallel diffusivity"),
    iso_diff: float = typer.Option(3.0e-9, "--iso-diff", help="Isotropic diffusivity"),
    # Dmipy specific defaults
    solver: str = typer.Option("brute2fine", "--solver", help="Optimization solver (brute2fine, mix, or jax)"),
    device: str = typer.Option("auto", "--device", help="Execution device (auto, cpu, or gpu; gpu requires jax)."),
    gpu_device: Optional[int] = typer.Option(None, "--gpu-device", min=0, help="CUDA device index exposed to JAX (within scheduler visibility)."),
    jax_cache_dir: Optional[Path] = typer.Option(None, "--jax-cache-dir", help="Private directory for JAX's persistent compilation cache."),
    jax_log_compiles: bool = typer.Option(False, "--jax-log-compiles", help="Print JAX tracing and compilation diagnostics."),
    heartbeat_interval: float = typer.Option(30.0, "--heartbeat-interval", min=1.0, help="Seconds between JAX worker heartbeat messages."),
    grid_samples: int = typer.Option(5, "--grid-samples", help="Brute-grid samples per non-orientation parameter."),
    orientation_samples: int = typer.Option(30, "--orientation-samples", help="Brute-grid spherical orientation samples."),
    maxiter: int = typer.Option(300, "--maxiter", help="Maximum optimizer iterations."),
    batch_size: Optional[int] = typer.Option(None, "--batch-size", help="JAX voxel batch size; omit for automatic sizing."),
    distribution: str = typer.Option("Watson", "--distribution", help="Distribution type (Watson, Bingham)"),
    model_type: str = typer.Option("standard", "--model-type", help="Model structure (standard, smt)"),
    fiso: Optional[Path] = typer.Option(
        None,
        "--fiso",
        help="External voxelwise FISO map to fix during dmipy NODDI fitting.",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
    grad_nonlin: Optional[Path] = typer.Option(None, help="Path to gradient nonlinearity tensor file for correction."),
):
    """
    Fit NODDI model.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"[bold blue]Running NODDI Fit ({backend})[/bold blue]")
    
    try:
        if backend.lower() == 'dmipy':
            from qmri_neuropipe.interfaces.dmipy import fit_noddi
            fit_noddi(
                input,
                output_dir,
                bval_file=bval,
                bvec_file=bvec,
                mask_file=mask,
                nthreads=nthreads,
                parallel_diffusivity=parallel_diff,
                iso_diffusivity=iso_diff,
                solver=solver,
                device=device,
                gpu_device=gpu_device,
                jax_cache_dir=jax_cache_dir,
                jax_log_compiles=jax_log_compiles,
                heartbeat_interval=heartbeat_interval,
                solver_kwargs={
                    "Ns": grid_samples,
                    "N_sphere_samples": orientation_samples,
                    "maxiter": maxiter,
                    **({"batch_size": batch_size} if batch_size is not None else {}),
                },
                distribution=distribution,
                model_type=model_type,
                fiso_file=fiso,
                grad_nonlin=grad_nonlin,
            )
        elif backend.lower() == 'amico':
            _require_gnl_backend("NODDI", backend, grad_nonlin, "dmipy")
            if fiso is not None:
                raise ValueError(
                    "An external FISO constraint is only supported with the "
                    "'dmipy' backend, not 'amico'."
                )
            from qmri_neuropipe.interfaces.amico import fit_noddi
            fit_noddi(
                input,
                output_dir,
                bval_file=bval,
                bvec_file=bvec,
                mask_file=mask,
                n_cpus=nthreads,
                dPar=parallel_diff,
                dIso=iso_diff
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")
            
        console.print("[bold green]Success![/bold green]")
        
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("fit-sandi")
def fit_sandi_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="Path to bvec file", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    backend: str = typer.Option("dmipy", "--backend", help="Backend implementation (dmipy or amico)"),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads"),
    dmipy_soma_diff: float = typer.Option(3.0e-9, "--dmipy-soma-diff", help="DMIPY fixed intra-soma diffusivity in m^2/s."),
    solver: str = typer.Option("brute2fine", "--solver", help="Optimization solver (brute2fine, mix, or jax)"),
    device: str = typer.Option("auto", "--device", help="Execution device (auto, cpu, or gpu; gpu requires jax)."),
    gpu_device: Optional[int] = typer.Option(None, "--gpu-device", min=0, help="CUDA device index exposed to JAX (within scheduler visibility)."),
    jax_cache_dir: Optional[Path] = typer.Option(None, "--jax-cache-dir", help="Private directory for JAX's persistent compilation cache."),
    jax_log_compiles: bool = typer.Option(False, "--jax-log-compiles", help="Print JAX tracing and compilation diagnostics."),
    heartbeat_interval: float = typer.Option(30.0, "--heartbeat-interval", min=1.0, help="Seconds between JAX worker heartbeat messages."),
    grid_samples: int = typer.Option(5, "--grid-samples", help="Brute-grid samples per non-orientation parameter."),
    orientation_samples: int = typer.Option(30, "--orientation-samples", help="Brute-grid spherical orientation samples."),
    maxiter: int = typer.Option(300, "--maxiter", help="Maximum optimizer iterations."),
    batch_size: Optional[int] = typer.Option(None, "--batch-size", help="JAX voxel batch size; omit for automatic sizing."),
    delta: Optional[Path] = typer.Option(None, "--delta", help="Path to small-delta timing file.", exists=True),
    big_delta: Optional[Path] = typer.Option(None, "--big-delta", help="Path to big-Delta timing file.", exists=True),
    soma_diffusivity: float = typer.Option(3.0, "--soma-diffusivity", help="AMICO intra-soma diffusivity in um^2/ms."),
    soma_radius: Optional[list[float]] = typer.Option(None, "--soma-radius", help="AMICO soma radius in um; repeat for each dictionary value."),
    neurite_diffusivity: Optional[list[float]] = typer.Option(None, "--neurite-diffusivity", help="AMICO intra-neurite diffusivity in um^2/ms; repeatable."),
    extra_diffusivity: Optional[list[float]] = typer.Option(None, "--extra-diffusivity", help="AMICO extra-cellular diffusivity in um^2/ms; repeatable."),
    l1_regularization: float = typer.Option(0.0, "--l1-regularization", help="AMICO SANDI L1 regularization."),
    l2_regularization: float = typer.Option(7.5e-4, "--l2-regularization", help="AMICO SANDI L2 regularization."),
    grad_nonlin: Optional[Path] = typer.Option(None, help="Path to gradient nonlinearity tensor file for correction."),
):
    """
    Fit SANDI model.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold blue]Running SANDI Fit ({backend})[/bold blue]")

    try:
        if backend.lower() == 'dmipy':
            from qmri_neuropipe.interfaces.dmipy import fit_sandi

            fit_sandi(
                input,
                output_dir,
                bval_file=bval,
                bvec_file=bvec,
                delta_file=delta,
                Delta_file=big_delta,
                mask_file=mask,
                nthreads=nthreads,
                soma_diffusivity=dmipy_soma_diff,
                solver=solver,
                device=device,
                gpu_device=gpu_device,
                jax_cache_dir=jax_cache_dir,
                jax_log_compiles=jax_log_compiles,
                heartbeat_interval=heartbeat_interval,
                solver_kwargs={
                    "Ns": grid_samples,
                    "N_sphere_samples": orientation_samples,
                    "maxiter": maxiter,
                    **({"batch_size": batch_size} if batch_size is not None else {}),
                },
                grad_nonlin=grad_nonlin,
            )
        elif backend.lower() == 'amico':
            _require_gnl_backend("SANDI", backend, grad_nonlin, "dmipy")
            from qmri_neuropipe.interfaces.amico import fit_sandi

            fit_sandi(
                input,
                output_dir,
                bval_file=bval,
                bvec_file=bvec,
                mask_file=mask,
                n_cpus=nthreads,
                delta_file=delta,
                Delta_file=big_delta,
                soma_diffusivity=soma_diffusivity,
                soma_radii=soma_radius if soma_radius is not None else (1.0, 3.8, 6.6, 9.4, 12.2, 15.0),
                neurite_diffusivities=neurite_diffusivity if neurite_diffusivity is not None else (0.25, 1.1666666667, 2.0833333333, 3.0),
                extra_diffusivities=extra_diffusivity if extra_diffusivity is not None else (0.25, 0.9375, 1.625, 2.3125, 3.0),
                l1_regularization=l1_regularization,
                l2_regularization=l2_regularization,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        console.print("[bold green]Success![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("fit-microglia")
def fit_microglia_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="Path to bvec file", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads"),
    parallel_diff: float = typer.Option(1.0e-9, "--parallel-diff", help="Restricted/parallel diffusivity in m^2/s"),
    iso_diff: float = typer.Option(3.0e-9, "--iso-diff", help="Isotropic diffusivity"),
    small_diameter: float = typer.Option(
        8e-6,
        "--small-diameter",
        help="Initial microglia-sphere diameter in meters (fitted within bounds).",
    ),
    large_diameter: float = typer.Option(
        16e-6,
        "--large-diameter",
        help="Initial astrocyte-sphere diameter in meters (fitted within bounds).",
    ),
    small_diameter_bound: Optional[list[float]] = typer.Option(
        None, "--small-diameter-bound", help="Small-sphere diameter bound in meters; provide twice."
    ),
    large_diameter_bound: Optional[list[float]] = typer.Option(
        None, "--large-diameter-bound", help="Large-sphere diameter bound in meters; provide twice."
    ),
    grid_samples: int = typer.Option(5, "--grid-samples", help="Dmipy brute-force samples per parameter."),
    orientation_samples: int = typer.Option(30, "--orientation-samples", help="Spherical samples for Watson mean orientation."),
    maxiter: int = typer.Option(300, "--maxiter", help="Maximum MIX optimizer iterations."),
    solver: str = typer.Option("brute2fine", "--solver", help="Optimization solver (brute2fine, mix, or jax)"),
    device: str = typer.Option("auto", "--device", help="Execution device (auto, cpu, or gpu; gpu requires jax)."),
    gpu_device: Optional[int] = typer.Option(None, "--gpu-device", min=0, help="CUDA device index exposed to JAX (within scheduler visibility)."),
    jax_cache_dir: Optional[Path] = typer.Option(None, "--jax-cache-dir", help="Private directory for JAX's persistent compilation cache."),
    jax_log_compiles: bool = typer.Option(False, "--jax-log-compiles", help="Print JAX tracing and compilation diagnostics."),
    heartbeat_interval: float = typer.Option(30.0, "--heartbeat-interval", min=1.0, help="Seconds between JAX worker heartbeat messages."),
    batch_size: Optional[int] = typer.Option(None, "--batch-size", help="JAX voxel batch size; omit for automatic sizing."),
    delta: Optional[Path] = typer.Option(None, "--delta", help="Path to small-delta timing file.", exists=True),
    big_delta: Optional[Path] = typer.Option(None, "--big-delta", help="Path to big-Delta timing file.", exists=True),
    grad_nonlin: Optional[Path] = typer.Option(None, help="Path to gradient nonlinearity tensor file for correction."),
):
    """
    Fit the 4-compartment Microglia model.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print("[bold blue]Running Microglia Fit[/bold blue]")

    from qmri_neuropipe.interfaces.dmipy_microglia import fit_microglia

    try:
        fit_microglia(
            input,
            output_dir,
            bval_file=bval,
            bvec_file=bvec,
            delta_file=delta,
            Delta_file=big_delta,
            mask_file=mask,
            nthreads=nthreads,
            parallel_diffusivity=parallel_diff,
            iso_diffusivity=iso_diff,
            small_diameter=small_diameter,
            large_diameter=large_diameter,
            small_diameter_bounds=small_diameter_bound or (5e-6, 11e-6),
            large_diameter_bounds=large_diameter_bound or (12e-6, 18e-6),
            solver=solver,
            device=device,
            gpu_device=gpu_device,
            jax_cache_dir=jax_cache_dir,
            jax_log_compiles=jax_log_compiles,
            heartbeat_interval=heartbeat_interval,
            solver_kwargs=(
                {"batch_size": batch_size} if batch_size is not None else {}
            ),
            Ns=grid_samples,
            N_sphere_samples=orientation_samples,
            maxiter=maxiter,
            grad_nonlin=grad_nonlin,
        )
        console.print("[bold green]Success![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("dmipy-models")
def dmipy_models_cli(
    output_format: str = typer.Option(
        "table",
        "--format",
        help="Output format: table or json.",
    ),
    probe: bool = typer.Option(
        False,
        "--probe",
        help="Construct and simulate every model using a compact validation scheme.",
    ),
):
    """List registered dmipy models and their declared capabilities."""
    import json

    from qmri_neuropipe.interfaces.dmipy_capabilities import (
        probe_registry,
        registry_summary,
    )

    output_format = output_format.lower()
    if output_format not in {"table", "json"}:
        console.print("[bold red]Error:[/bold red] --format must be table or json.")
        raise typer.Exit(code=2)
    records = registry_summary()
    if probe:
        probe_by_name = {item["name"]: item for item in probe_registry()}
        records = [
            {**record, "probe": probe_by_name[record["name"]]}
            for record in records
        ]
    if output_format == "json":
        typer.echo(json.dumps(records, indent=2))
        return

    from rich.table import Table

    table = Table(title="dmipy 2.x model registry")
    table.add_column("Model")
    table.add_column("Family")
    table.add_column("Source")
    table.add_column("Required acquisition")
    table.add_column("Solver interfaces")
    if probe:
        table.add_column("Smoke probe")
    for record in records:
        values = [
            record["name"],
            record["family"],
            record["source"],
            ", ".join(record["acquisition_requirements"]) or "bval/bvec",
            ", ".join(record["solver_interfaces"]),
        ]
        if probe:
            probe_result = record["probe"]
            values.append(
                "passed"
                if probe_result["simulation"] == "passed"
                else probe_result["error"] or probe_result["simulation"]
            )
        table.add_row(*values)
    console.print(table)


@app.command("dmipy-model-info")
def dmipy_model_info_cli(
    model: str = typer.Option(..., "--model", help="Registered dmipy model name."),
    output_format: str = typer.Option(
        "table",
        "--format",
        help="Output format: table or json.",
    ),
    probe: bool = typer.Option(
        False,
        "--probe",
        help="Construct and simulate the model using the validation scheme.",
    ),
):
    """Inspect a resolved dmipy model parameter contract."""
    import json

    from qmri_neuropipe.interfaces.dmipy_capabilities import (
        model_details,
        probe_model,
    )

    output_format = output_format.lower()
    if output_format not in {"table", "json"}:
        console.print("[bold red]Error:[/bold red] --format must be table or json.")
        raise typer.Exit(code=2)
    try:
        details = model_details(model)
        if probe:
            details["probe"] = probe_model(model)
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if output_format == "json":
        typer.echo(json.dumps(details, indent=2))
        return

    console.print(f"[bold]{details['name']}[/bold] ({details['family']})")
    console.print(f"  Factory: {details['factory']}")
    console.print(
        "  Required acquisition: "
        + (", ".join(details["acquisition_requirements"]) or "bval/bvec")
    )
    console.print("  Solver interfaces: " + ", ".join(details["solver_interfaces"]))
    if details["references"]:
        console.print("  References: " + ", ".join(details["references"]))
    if probe:
        console.print(f"  Smoke probe: {details['probe']['simulation']}")

    from rich.table import Table

    table = Table(title=f"{details['parameter_count']} fitted parameters")
    table.add_column("Parameter")
    table.add_column("Cardinality")
    table.add_column("Type")
    table.add_column("Alias")
    table.add_column("Physical range")
    for parameter in details["parameters"]:
        table.add_row(
            parameter["name"],
            str(parameter["cardinality"]),
            str(parameter["type"]),
            parameter["output_alias"] or "",
            json.dumps(parameter["physical_range"]),
        )
    console.print(table)


@app.command("fit-dmipy")
def fit_dmipy_cli(
    model: str = typer.Option(..., "--model", help="dmipy 2.x reference-model name."),
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file.", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory."),
    bval: Path = typer.Option(..., "--bval", help="FSL b-values in s/mm^2.", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="FSL b-vectors.", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Brain mask.", exists=True),
    grad_nonlin: Optional[Path] = typer.Option(
        None,
        "--grad-nonlin",
        help="Voxelwise 3 x 3 gradient-nonlinearity tensor map.",
        exists=True,
    ),
    delta: Optional[Path] = typer.Option(
        None,
        "--delta",
        help="Small-delta file in seconds (one value or one per volume).",
        exists=True,
    ),
    big_delta: Optional[Path] = typer.Option(
        None,
        "--big-delta",
        help="Big-Delta file in seconds (one value or one per volume).",
        exists=True,
    ),
    te: Optional[Path] = typer.Option(
        None,
        "--te",
        help="Echo-time file in seconds (one value or one per volume).",
        exists=True,
    ),
    nthreads: int = typer.Option(1, "--nthreads", "-n", min=1, help="CPU threads."),
    solver: str = typer.Option(
        "brute2fine",
        "--solver",
        help="Optimization solver (brute2fine, mix, or jax).",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Execution device (auto, cpu, or gpu; gpu requires jax).",
    ),
    gpu_device: Optional[int] = typer.Option(
        None,
        "--gpu-device",
        min=0,
        help="CUDA device index within scheduler visibility.",
    ),
    jax_cache_dir: Optional[Path] = typer.Option(
        None,
        "--jax-cache-dir",
        help="Private JAX persistent compilation-cache directory.",
    ),
    jax_log_compiles: bool = typer.Option(
        False,
        "--jax-log-compiles",
        help="Print JAX tracing and compilation diagnostics.",
    ),
    heartbeat_interval: float = typer.Option(
        30.0,
        "--heartbeat-interval",
        min=1.0,
        help="Seconds between JAX liveness messages.",
    ),
    grid_samples: int = typer.Option(
        5,
        "--grid-samples",
        min=1,
        help="Brute-grid samples per non-orientation parameter.",
    ),
    orientation_samples: int = typer.Option(
        30,
        "--orientation-samples",
        min=1,
        help="Brute-grid spherical orientation samples.",
    ),
    maxiter: int = typer.Option(
        300,
        "--maxiter",
        min=1,
        help="Maximum optimizer iterations.",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size",
        min=1,
        help="JAX voxel batch size; omit for automatic sizing.",
    ),
):
    """Fit any allow-listed dmipy 2.x reference model."""
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[bold blue]Running generic dmipy fit ({model})[/bold blue]")

    from qmri_neuropipe.interfaces.dmipy_generic import fit_dmipy_reference

    try:
        fit_dmipy_reference(
            input,
            output_dir,
            model_name=model,
            bval_file=bval,
            bvec_file=bvec,
            mask_file=mask,
            grad_nonlin=grad_nonlin,
            delta_file=delta,
            Delta_file=big_delta,
            TE_file=te,
            solver=solver,
            device=device,
            gpu_device=gpu_device,
            jax_cache_dir=jax_cache_dir,
            jax_log_compiles=jax_log_compiles,
            heartbeat_interval=heartbeat_interval,
            nthreads=nthreads,
            solver_kwargs={
                "Ns": grid_samples,
                "N_sphere_samples": orientation_samples,
                "maxiter": maxiter,
                **({"batch_size": batch_size} if batch_size is not None else {}),
            },
        )
        console.print("[bold green]Success![/bold green]")
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command("fit-nexi")
def fit_nexi_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    td_file: Path = typer.Option(..., "--td-file", help="Path to diffusion time file.", exists=True),
    lowb_noisemap: Path = typer.Option(..., "--lowb-noisemap", help="Path to low-b noise map.", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    debug: bool = typer.Option(False, "--debug", help="Enable NEXI debug mode."),
):
    """
    Fit NEXI model.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print("[bold blue]Running NEXI Fit[/bold blue]")

    from qmri_neuropipe.interfaces.nexi import fit_nexi

    try:
        fit_nexi(
            input,
            output_dir,
            bval_file=bval,
            td_file=td_file,
            lowb_noisemap_file=lowb_noisemap,
            mask_file=mask,
            debug=debug,
        )
        console.print("[bold green]Success![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("fit-fwe-dti")
def fit_fwe_dti_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="Path to bvec file", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    method: str = typer.Option("NLLS", "--method", help="Fitting method (WLS or NLLS)."),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads"),
    metrics: List[str] = typer.Option(["fa", "md", "ad", "rd", "f"], help="Metrics to calculate."),
    grad_nonlin: Optional[Path] = typer.Option(None, help="Path to gradient nonlinearity tensor file for correction."),
):
    """
    Fit free-water elimination DTI model.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold blue]Running FWE-DTI Fit ({method})[/bold blue]")

    from qmri_neuropipe.interfaces.dipy import fit_fwe_dti

    try:
        fit_fwe_dti(
            in_file=input,
            out_dir=output_dir,
            bval_file=bval,
            bvec_file=bvec,
            mask_file=mask,
            fit_method=method,
            metrics=_parse_metric_list(metrics),
            nthreads=nthreads,
            grad_nonlin=grad_nonlin,
        )
        console.print("[bold green]Success![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("fit-mapmri")
def fit_mapmri_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="Path to bvec file", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads"),
    laplacian: bool = typer.Option(True, "--laplacian/--no-laplacian", help="Use Laplacian regularization"),
    positivity: bool = typer.Option(True, help="Enforce positivity constraint."),
    metrics: List[str] = typer.Option(["rtop", "rtap", "rtpp", "qiv", "msd"], help="Metrics to calculate."),
    grad_nonlin: Optional[Path] = typer.Option(None, help="Path to gradient nonlinearity tensor file for correction."),
):
    """
    Fit MAP-MRI model.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"[bold blue]Running MAP-MRI Fit[/bold blue]")
    
    from qmri_neuropipe.interfaces.dipy import fit_mapmri
    
    try:
        fit_mapmri(
            in_file=input,
            out_dir=output_dir,
            bval_file=bval,
            bvec_file=bvec,
            mask_file=mask,
            laplacian=laplacian,
            positivity=positivity,
            metrics=_parse_metric_list(metrics),
            nthreads=nthreads,
            grad_nonlin=grad_nonlin,
        )
        console.print("[bold green]Success![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=1)


@app.command("fit-csd")
def fit_csd_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input DWI NIfTI file", exists=True),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    bval: Path = typer.Option(..., "--bval", help="Path to bval file", exists=True),
    bvec: Path = typer.Option(..., "--bvec", help="Path to bvec file", exists=True),
    mask: Optional[Path] = typer.Option(None, "--mask", "-m", help="Path to brain mask", exists=True),
    method: str = typer.Option("msmt_csd", "--method", help="FOD algorithm (msmt_csd or csd)."),
    response_algorithm: str = typer.Option("dhollander", "--response-algorithm", help="Response estimation algorithm."),
    lmax: Optional[str] = typer.Option(None, "--lmax", help="Optional lmax (single value or comma-separated list)."),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing outputs."),
):
    """
    Fit Constrained Spherical Deconvolution (CSD) using MRtrix3.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold blue]Running CSD Fit ({method})[/bold blue]")
    console.print(f"  Input: {input}")
    console.print(f"  Output: {output_dir}")

    from qmri_neuropipe.core.types import DWIFile
    from qmri_neuropipe.interfaces.mrtrix import dwi2response, dwi2fod
    from qmri_neuropipe.io.bids import build_bids_name, get_entities_from_path
    import json

    try:
        dwi = DWIFile(img=input, entities=get_entities_from_path(input), bval=bval, bvec=bvec)
        ent_base = get_entities_from_path(input)
        ent_base.pop("desc", None)
        ent_base["model"] = "CSD"

        response_out = output_dir / "response"
        response_out.mkdir(parents=True, exist_ok=True)
        responses = dwi2response(
            dwi,
            response_out,
            in_bvec=bvec,
            in_bval=bval,
            mask_file=mask,
            algorithm=response_algorithm,
            nthreads=nthreads,
            force=force,
        )

        lmax_value: Optional[object] = None
        if lmax:
            lmax_value = [int(x.strip()) for x in lmax.split(",")] if "," in lmax else int(lmax)

        fods = dwi2fod(
            dwi,
            responses,
            output_dir,
            in_bvec=bvec,
            in_bval=bval,
            mask_file=mask,
            algorithm=method,
            lmax=lmax_value,
            nthreads=nthreads,
            force=force,
        )

        renamed_outputs: list[Path] = []
        for key, path in fods.items():
            suffix = f"{key}FOD"
            if key == "fod":
                suffix = "FOD"

            new_name = build_bids_name({**ent_base, "suffix": suffix})
            new_path = output_dir / new_name

            if path.exists() and path != new_path:
                if new_path.exists() and force:
                    new_path.unlink()
                path.rename(new_path)
            elif path.exists():
                new_path = path

            if new_path.exists():
                sidecar = {
                    "ModelName": "Constrained Spherical Deconvolution",
                    "FittingSoftware": "MRtrix3",
                    "InputData": input.name,
                    "Algorithm": method,
                    "ResponseAlgorithm": response_algorithm,
                }
                with open(str(new_path).replace(".nii.gz", ".json"), "w") as f:
                    json.dump(sidecar, f, indent=4)
                renamed_outputs.append(new_path)

        if not renamed_outputs:
            raise RuntimeError("CSD fitting completed without producing any FOD outputs.")

        console.print("[bold green]Success![/bold green]")
        for out_path in renamed_outputs:
            console.print(f"  {out_path.name}")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("run-relaxometry")
def run_relaxometry_cli(
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory"),
    spgr: List[Path] = typer.Option(..., "--spgr", help="SPGR Input(s) (4D or multiple 3D)."),
    ssfp: List[Path] = typer.Option([], "--ssfp", help="SSFP Input(s)."),
    irspgr: List[Path] = typer.Option([], "--irspgr", help="IR-SPGR Input(s) for HIFI."),
    b1: List[Path] = typer.Option([], "--b1", help="B1 Map/AFI Inputs."),
    t1w: Optional[Path] = typer.Option(None, "--t1w", help="Structural T1w for coregistration."),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="Configuration YAML file."),
):
    """
    Run Relaxometry Pipeline (DESPOT1/2/HIFI/mcDESPOT).
    Includes Preprocessing, B1 Mapping, Fitting, and Post-processing.
    """
    _setup_threading(nthreads)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"[bold blue]Running Relaxometry Pipeline[/bold blue]")
    
    from qmri_neuropipe.workflows.pipelines.relaxometry import RelaxometryWorkflow
    from qmri_neuropipe.core import PipelineConfig
    from qmri_neuropipe.core.types import ImageFile
    import logging
    
    # Load Config
    cfg = PipelineConfig()
    if config_file:
        cfg.load_yaml(config_file)
        
    # Setup Logger
    logger = logging.getLogger("relaxometry")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(ch)
        
    # Prepare Context input
    context = {'relax_files': []}
    
    # helper
    def _add_files(paths, acq_tag, suffix=""):
        for p in paths:
             ents = {'acq': acq_tag, 'suffix': suffix} # Minimal entities
             context['relax_files'].append(ImageFile(img=p, entities=ents, bids_dir=p.parent))
             
    _add_files(spgr, 'spgr')
    _add_files(ssfp, 'ssfp')
    _add_files(irspgr, 'irspgr')
    _add_files(b1, 'afi', 'b1')
    
    if t1w:
         context['t1w_file'] = ImageFile(img=t1w, entities={'suffix': 'T1w'})
    
    workflow = RelaxometryWorkflow(config=cfg, logger=logger, provenance={})
    
    try:
        workflow.run(output_dir=output_dir, context=context, final_output_dir=output_dir)
        console.print("[bold green]Relaxometry Pipeline Completed![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)

@app.command("create-gnl-tensor")
@app.command("create-gnl-map")
def create_gnl_map_cli(
    input: Path = typer.Option(..., "--input", "-i", help="Input NIfTI file (processed/final grid).", exists=True),
    coeffs: Path = typer.Option(..., "--coeffs", "-c", help="Gradient nonlinearity coefficients file (.dat).", exists=True),
    output: Path = typer.Option(..., "--output", "-o", help="Output path for the .nii.gz tensor map."),
    initial_image: Optional[Path] = typer.Option(None, "--initial-image", help="Optional native space image (for resampled inputs).", exists=True),
    method: str = typer.Option("tortoise", "--method", help="GNL backend: tortoise, native_ge, native, or latest_native."),
    bval: Optional[Path] = typer.Option(None, "--bval", help="Path to bval file (required if input is 4D).", exists=True),
    bvec: Optional[Path] = typer.Option(None, "--bvec", help="Path to bvec file (required if input is 4D).", exists=True),
    initial_bval: Optional[Path] = typer.Option(None, "--initial-bval", help="Path to bval file for initial image (if different).", exists=True),
    initial_bvec: Optional[Path] = typer.Option(None, "--initial-bvec", help="Path to bvec file for initial image (if different).", exists=True),
    nthreads: int = typer.Option(1, "--nthreads", "-n", help="Number of threads."),
    force: bool = typer.Option(False, "--force", help="Force overwrite existing output."),
):
    """
    Generate a Gradient Nonlinearity (GNL) tensor map using TORTOISE or the native GE implementation.
    """
    _setup_threading(nthreads)
    
    console.print(f"[bold blue]Creating GNL Tensor Map[/bold blue]")
    console.print(f"  Input: {input}")
    console.print(f"  Coeffs: {coeffs}")
    console.print(f"  Output: {output}")
    console.print(f"  Method: {method}")
    
    from qmri_neuropipe.lib.dmri.grad_nonlin import create_gnl_map
    from qmri_neuropipe.core.types import ImageFile
    from qmri_neuropipe.io.bids import _sidecar
    
    # Wrap paths in ImageFile for compatibility with the library function
    input_json = _sidecar(input, ".json")
    input_obj = ImageFile(img=input, entities={}, json=input_json if input_json.exists() else None)
    if bval: input_obj.bval = bval
    if bvec: input_obj.bvec = bvec
    
    native_obj = None
    if initial_image:
        native_json = _sidecar(initial_image, ".json")
        native_obj = ImageFile(img=initial_image, entities={}, json=native_json if native_json.exists() else None)
        # Use specific initial grads if provided, otherwise fallback to main grads
        native_obj.bval = initial_bval if initial_bval else bval
        native_obj.bvec = initial_bvec if initial_bvec else bvec
    
    try:
        create_gnl_map(
            input_image=input_obj,
            output_path=output,
            grad_coeffs=coeffs,
            native_reference=native_obj,
            method=method,
            nthreads=nthreads,
            force=force
        )
        console.print("[bold green]Success![/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("create-print-model")
def create_print_model_cli(
    inputs: List[Path] = typer.Argument(..., help="Input 3D NIfTI mask/segmentation image(s)."),
    output: Path = typer.Option(..., "--output", "-o", help="Output mesh path (.stl or .obj)."),
    threshold: float = typer.Option(0.5, "--threshold", help="Voxel threshold for binary masks."),
    labels: Optional[str] = typer.Option(None, "--labels", help="Comma-separated integer labels to extract from segmentation images."),
    smooth_sigma: float = typer.Option(0.5, "--smooth-sigma", help="Gaussian smoothing sigma before surface extraction. Use 0 to disable."),
    fill_holes: bool = typer.Option(True, "--fill-holes/--no-fill-holes", help="Fill internal binary holes before meshing."),
    closing_iterations: int = typer.Option(0, "--closing-iterations", help="Binary closing iterations before meshing."),
    file_format: str = typer.Option("auto", "--format", help="Mesh format: auto, stl, or obj."),
):
    """
    Export a 3D-printable surface mesh from brain or tract/bundle mask NIfTI files.

    This is intended for binary brain masks, tissue masks, segmentation labels, or
    tract/bundle masks such as TractSeg outputs. Use create-tract-print-model for
    native streamline tractograms (.trk/.tck).
    """
    try:
        from qmri_neuropipe.lib.print3d import export_print_mesh

        missing = [path for path in inputs if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Input file not found: {missing[0]}")

        mesh = export_print_mesh(
            inputs=list(inputs),
            output=output,
            threshold=threshold,
            labels=labels,
            smooth_sigma=smooth_sigma,
            fill_holes=fill_holes,
            closing_iterations=closing_iterations,
            file_format=file_format,
        )
        console.print(
            "[bold green]Success![/bold green] "
            f"Wrote {output} with {len(mesh.vertices)} vertices and {len(mesh.faces)} faces."
        )
    except Exception as e:
        console.print(f"[bold red]Error creating print model:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("create-tract-print-model")
def create_tract_print_model_cli(
    tractogram: Path = typer.Argument(..., help="Input tractogram file (.trk or .tck)."),
    output: Path = typer.Option(..., "--output", "-o", help="Output tube mesh path (.stl or .obj)."),
    radius: float = typer.Option(0.4, "--radius", help="Tube radius in tractogram/world millimeters."),
    sides: int = typer.Option(8, "--sides", help="Number of sides around each tube."),
    max_streamlines: Optional[int] = typer.Option(2000, "--max-streamlines", help="Maximum streamlines to convert. Use 0 for no limit."),
    every_n: int = typer.Option(1, "--every-n", help="Use every Nth streamline before max-streamlines sampling."),
    random_sample: bool = typer.Option(False, "--random-sample", help="Randomly sample streamlines when limiting."),
    seed: int = typer.Option(1, "--seed", help="Random seed for --random-sample."),
    min_length: float = typer.Option(5.0, "--min-length", help="Minimum streamline length in millimeters."),
    point_step: int = typer.Option(2, "--point-step", help="Use every Nth point along each streamline."),
    cap_ends: bool = typer.Option(True, "--cap-ends/--no-cap-ends", help="Cap tube ends."),
    file_format: str = typer.Option("auto", "--format", help="Mesh format: auto, stl, or obj."),
):
    """
    Export streamline tractography as tube meshes for 3D-printable tract models.

    Large whole-brain tractograms can produce enormous meshes. Start with
    --max-streamlines or --every-n and increase density after checking the result.
    """
    try:
        from qmri_neuropipe.lib.print3d import export_streamline_tube_mesh

        if not tractogram.exists():
            raise FileNotFoundError(f"Input tractogram not found: {tractogram}")

        mesh = export_streamline_tube_mesh(
            tractogram_path=tractogram,
            output=output,
            radius=radius,
            sides=sides,
            max_streamlines=None if max_streamlines == 0 else max_streamlines,
            every_n=every_n,
            random_sample=random_sample,
            seed=seed,
            min_length=min_length,
            point_step=point_step,
            cap_ends=cap_ends,
            file_format=file_format,
        )
        console.print(
            "[bold green]Success![/bold green] "
            f"Wrote {output} with {len(mesh.vertices)} vertices and {len(mesh.faces)} faces."
        )
        console.print(
            "[yellow]Note:[/yellow] Streamline tube meshes may contain disconnected fibers. "
            "For reliable physical printing, inspect and repair/support the mesh in slicer software."
        )
    except Exception as e:
        console.print(f"[bold red]Error creating tract print model:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


@app.command("tracker-init")
def tracker_init_cli(
    output: Path = typer.Option(..., "--output", "-o", help="Path to create the tracker Excel file."),
):
    """
    Initialize a new tracker Excel file from the template.
    """
    from qmri_neuropipe.lib.common.tracker import NeuroimagingTracker
    try:
        NeuroimagingTracker.create_empty_tracker(output)
        console.print(f"[bold green]Created tracker at {output}[/bold green]")
    except Exception as e:
        console.print(f"[bold red]Error creating tracker:[/bold red] {e}")
        raise typer.Exit(code=1)


@app.command("tracker-dashboard")
def tracker_dashboard_cli(
    tracker: Optional[Path] = typer.Option(None, "--tracker", "-t", help="Path to tracker Excel file."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to pipeline config file (to read tracker_file from)."),
    port: int = typer.Option(8501, "--port", "-p", help="Port to run Streamlit on."),
):
    """
    Launch the Streamlit tracker dashboard.
    """
    import subprocess
    import os
    import yaml
    
    app_path = Path(__file__).parent / "tracker" / "app.py"
    
    if not app_path.exists():
         console.print(f"[bold red]Error:[/bold red] Dashboard app not found at {app_path}")
         raise typer.Exit(code=1)

    # 1. Resolve tracker path
    final_tracker = tracker
    if not final_tracker:
        # Try finding config
        config_path = config
        if not config_path:
             # Look for default preproc.yaml in cwd
             if Path("preproc.yaml").exists():
                 config_path = Path("preproc.yaml")
        
        if config_path and config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    cfg_data = yaml.safe_load(f)
                    t_file = cfg_data.get('tracker_file')
                    if t_file:
                        final_tracker = Path(t_file)
            except Exception as e:
                console.print(f"[yellow]Warning: Failed to read tracker from config {config_path}: {e}[/yellow]")

    if final_tracker:
        os.environ["TRACKER_PATH"] = str(final_tracker.absolute())
        console.print(f"[bold green]Auto-loading tracker: {final_tracker}[/bold green]")
    
    cmd = ["streamlit", "run", str(app_path), "--server.port", str(port)]
    
    # Check if streamlit is installed
    from importlib.util import find_spec
    if find_spec("streamlit") is None:
        console.print("[bold yellow]Streamlit not found.[/bold yellow] Please install it with: pip install streamlit plotly")
        raise typer.Exit(code=1)

    console.print(f"[bold blue]Launching Dashboard on port {port}...[/bold blue]")
    console.print(f"[dim]Press Ctrl+C to stop[/dim]")
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        console.print("\n[yellow]Dashboard stopped.[/yellow]")

@app.command("workbench")
def workbench_cli(
    port: int = typer.Option(8051, min=1, max=65535, help="Local browser port."),
    meshes: Optional[List[Path]] = typer.Option(
        None, "--mesh", exists=True, dir_okay=False, help="Open an STL or OBJ in 3D Print. Repeat to add more meshes.",
    ),
    images: Optional[List[Path]] = typer.Option(
        None, "--image", exists=True, dir_okay=False, help="Open a NIfTI, FreeSurfer, or MRtrix volume. Repeat for more images.",
    ),
    browser: bool = typer.Option(False, "--browser", help="Serve Workbench in a web browser."),
):
    """Run qMRI-NeuroPipe and review study images in a desktop window."""
    from qmri_neuropipe.lib.workbench import create_workbench
    from qmri_neuropipe.lib.workbench_desktop import start_workbench

    try:
        workbench = create_workbench(print_meshes=meshes or (), open_images=images or (), desktop=not browser)
        start_workbench(workbench, port, browser=browser)
    except ImportError as exc:
        console.print("[red]Install the viewer extra with pip install 'qmri-neuropipe[viewer]'.[/red]")
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        console.print(f"[bold red]Workbench Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("viewer")
def viewer_cli(
    images: List[Path] = typer.Argument(None, help="NIfTI, FreeSurfer, or MRtrix volumes to load into the viewer"),
    t1: Optional[Path] = typer.Option(None, "--t1", help="T1 map for synthetic generation"),
    t2: Optional[Path] = typer.Option(None, "--t2", help="T2 map for synthetic generation"),
    m0: Optional[Path] = typer.Option(None, "--m0", help="M0 (PD) map for synthetic generation"),
    adc: Optional[Path] = typer.Option(None, "--adc", help="ADC or MD map for synthetic diffusion"),
    port: int = typer.Option(8050, min=1, max=65535, help="Local port for the image viewer."),
    browser: bool = typer.Option(False, "--browser", help="Serve the NIfTI Viewer in a web browser."),
):
    """Review volumes and export slice figures, or generate synthetic MRI from maps."""
    try:
        from qmri_neuropipe.lib.workbench import create_workbench
        from qmri_neuropipe.lib.workbench_desktop import start_workbench

        for image in [*(images or ()), *(path for path in (t1, t2, m0, adc) if path)]:
            if not image.is_file():
                raise typer.BadParameter(f"Image file not found: {image}", param_hint="images")
        if not any((t1, t2, m0, adc)):
            viewer = create_workbench(images=images or [], desktop=not browser)
            start_workbench(viewer, port, browser=browser, title="qNeuro Viewer")
        else:
            # Synthetic MRI is a Workbench tab; it opens with these maps filled in.
            maps = {"t1": t1, "t2": t2, "m0": m0, "adc": adc}
            workbench = create_workbench(open_images=images or (), desktop=not browser,
                                         synthetic_maps={name: str(path.resolve()) for name, path in maps.items() if path})
            start_workbench(workbench, port, browser=browser, title="qNeuro Workbench")
    except ImportError as e:
        console.print(f"[bold red]Import Error:[/bold red] {e}")
        raise typer.Exit(code=1)
    except RuntimeError as exc:
        console.print(f"[bold red]Viewer Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except Exception as e:
        console.print(f"[bold red]Viewer Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)

if __name__ == "__main__":
    app()
