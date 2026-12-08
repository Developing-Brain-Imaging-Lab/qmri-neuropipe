"""
Gradient Check Module.

This module provides a step to check and correct gradient tables using MRtrix3 dwigradcheck.
"""

from pathlib import Path
from typing import Optional, Any
import logging

from ...core import BaseProcessingStep, ProcessingError
from ...core.types import DWIFile
from ...interfaces import mrtrix

class GradientCheckStep(BaseProcessingStep):
    """
    Step to check and correct gradient tables.
    
    Uses MRtrix3's dwigradcheck to verify and potentially flip gradients if they are incorrect.
    This should be run early in the pipeline.
    """
    
    def __init__(
        self,
        config,
        logger: Optional[logging.Logger] = None,
        provenance = None,
        suffix: Optional[str] = None
    ):
        super().__init__(config, logger, provenance)
        self.suffix = suffix
    
    def validate_inputs(self, first_arg, **kwargs) -> None:
        """
        Validate inputs.
        """
        # Minimal validation or delegate to run
        pass

    def validate_outputs(self, result) -> None:
        pass

    @staticmethod
    def _reuse_gradients(input_img, out_bvec, out_bval, force):
        sources = (input_img.img, input_img.bvec, input_img.bval)
        if any(path is None or not path.is_file() for path in sources):
            raise ProcessingError(
                f"Gradient check requires a DWI and both gradient sidecars for {input_img.img}; "
                f"bvec={input_img.bvec}, bval={input_img.bval}."
            )
        return (
            not force
            and out_bvec.is_file() and out_bval.is_file()
            and min(out_bvec.stat().st_mtime_ns, out_bval.stat().st_mtime_ns)
            >= max(path.stat().st_mtime_ns for path in sources)
        )

    def run(self, first_arg, output_dir: Path, **kwargs) -> Any:
        """
        Run gradient check.
        
        Args:
            first_arg: Context dict or DWIFile.
            output_dir: Output directory.
            
        Returns:
            Updated context or new DWIFile.
        """
        # Support context or direct input
        context, _ = self.unpack_input(first_arg)
            
        if context:
            # Global execution mode: process all files in context
            dwi_files = context.get("dwi_files", [])
            processed_files = []
            
            grad_check_dir = self.get_step_output_dir(output_dir)
            if self.suffix:
                grad_check_dir = grad_check_dir.parent / f"{grad_check_dir.name}_{self.suffix}"
                grad_check_dir.mkdir(parents=True, exist_ok=True)
            
            for input_img in dwi_files:
                # We only create new bvec/bval
                # Standard names based on input, but in grad_check dir
                base_name = grad_check_dir / input_img.img.name.replace("".join(input_img.img.suffixes), "")
                out_bvec = base_name.with_suffix(".bvec")
                out_bval = base_name.with_suffix(".bval")
                
                # Check existing
                if self._reuse_gradients(input_img, out_bvec, out_bval, kwargs.get('force', False)):
                    self.logger.info(f"Skipping GradientCheck for {input_img.img.name} (Outputs exist)")
                    result_img = DWIFile(
                        entities=input_img.entities, img=input_img.img, json=input_img.json, bval=out_bval, bvec=out_bvec,
                        Delta=getattr(input_img, "Delta", None), delta=getattr(input_img, "delta", None),
                    )
                else:
                    self.logger.info(f"Running dwigradcheck on {input_img.img.name}...")
                    nthreads = kwargs.get('nthreads', self.config.n_cpus)
                    try:
                        mrtrix.dwigradcheck(
                            in_file=input_img,
                            in_bvec=input_img.bvec,
                            in_bval=input_img.bval,
                            export_grad_fsl=(out_bvec, out_bval),
                            nthreads=nthreads,
                            force=True
                        )
                    except Exception as e:
                        raise ProcessingError(f"Gradient check failed for {input_img.img.name}: {e}") from e
                        
                    result_img = DWIFile(
                        entities=input_img.entities, img=input_img.img, json=input_img.json, bval=out_bval, bvec=out_bvec,
                        Delta=getattr(input_img, "Delta", None), delta=getattr(input_img, "delta", None),
                    )
                
                processed_files.append(result_img)
            
            # Update context
            context["dwi_files"] = processed_files
            return context
        
        else:
            # Standalone/Single-file mode
            input_img = first_arg
            if not isinstance(input_img, DWIFile):
                self.logger.warning("GradientCheckStep: Input is not a DWIFile. Skipping.")
                return input_img

            grad_check_dir = self.get_step_output_dir(output_dir)
            if self.suffix:
                grad_check_dir = grad_check_dir.parent / f"{grad_check_dir.name}_{self.suffix}"
                grad_check_dir.mkdir(parents=True, exist_ok=True)
            
            base_name = grad_check_dir / input_img.img.name.replace("".join(input_img.img.suffixes), "")
            out_bvec = base_name.with_suffix(".bvec")
            out_bval = base_name.with_suffix(".bval")

            if self._reuse_gradients(input_img, out_bvec, out_bval, kwargs.get('force', False)):
                self.logger.info(f"Skipping GradientCheckStep (Outputs exist)")
                return DWIFile(
                    entities=input_img.entities, img=input_img.img, json=input_img.json, bval=out_bval, bvec=out_bvec,
                    Delta=getattr(input_img, "Delta", None), delta=getattr(input_img, "delta", None),
                )

            self.logger.info(f"Running dwigradcheck on {input_img.img.name}...")
            nthreads = kwargs.get('nthreads', self.config.n_cpus)
            try:
                mrtrix.dwigradcheck(
                    in_file=input_img,
                    in_bvec=input_img.bvec,
                    in_bval=input_img.bval,
                    export_grad_fsl=(out_bvec, out_bval),
                    nthreads=nthreads,
                    force=True
                )
            except Exception as e:
                raise ProcessingError(f"Gradient check failed: {e}") from e
            
            return DWIFile(
                entities=input_img.entities, img=input_img.img, json=input_img.json, bval=out_bval, bvec=out_bvec,
                Delta=getattr(input_img, "Delta", None), delta=getattr(input_img, "delta", None),
            )
