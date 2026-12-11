from __future__ import annotations

from pathlib import Path

from qmri_neuropipe.core import BaseWorkflow, PipelineContext
from qmri_neuropipe.lib.dmri.normalization import NormalizationStep


class NormalizationWorkflow(BaseWorkflow):
    """
    Workflow wrapper for diffusion metric normalization.
    """

    def _initialize_steps(self) -> None:
        self.modality = "Diffusion"
        self.steps = []

    def build_pipeline(self, context: dict) -> None:
        self.steps = []

        cfg = (self.config.get("dmri") or {}).get("normalization", {})
        if not cfg:
            return

        enabled = cfg.get("enabled")
        if enabled is False:
            return

        step = NormalizationStep(
            self.config,
            self.logger,
            self.provenance,
            template=cfg.get("template"),
            driving_metric=cfg.get("driving_metric", "FA"),
            space_name=cfg.get("space_name", cfg.get("space_entity", cfg.get("space", "Standard"))),
            space_entity=cfg.get("space_entity", cfg.get("space_name", cfg.get("space", "Standard"))),
            tool=cfg.get("tool", "ants"),
            save_transforms=cfg.get("save_transforms", True),
            transform_type=cfg.get("transform_type", "SyN"),
            include_all_metrics=cfg.get("include_all_metrics", True),
            synthmorph_args=cfg.get("synthmorph_args", ""),
            synthmorph_moving_flag=cfg.get("synthmorph_moving_flag", "--mov"),
            synthmorph_target_flag=cfg.get("synthmorph_target_flag", "--targ"),
            synthmorph_output_flag=cfg.get("synthmorph_output_flag", "--o"),
            synthmorph_model=cfg.get("synthmorph_model"),
            synthmorph_transform_ext=cfg.get("synthmorph_transform_ext"),
            synthmorph_register_args=cfg.get("synthmorph_register_args", ""),
            synthmorph_apply_args=cfg.get("synthmorph_apply_args", ""),
            robust_iterative=cfg.get("robust_iterative", {}),
            skull_strip=cfg.get("skull_strip", cfg.get("skull_strip_registration")),
            skull_strip_method=cfg.get("skull_strip_method", cfg.get("brain_extraction_method")),
            skull_strip_moving=cfg.get("skull_strip_moving", True),
            skull_strip_fixed=cfg.get("skull_strip_fixed", True),
            skull_strip_use_gpu=cfg.get("skull_strip_use_gpu", cfg.get("use_gpu", False)),
        )
        self.add_step(step)

    def run(
        self,
        output_dir: Path,
        context: dict,
        reporter=None,
        final_output_dir: Path | None = None,
    ) -> PipelineContext:
        context = PipelineContext.ensure(context)
        if not self.steps:
            return context

        out_dir = final_output_dir or output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        # Only one step for now, keep it explicit for clarity.
        result = self.steps[0].run(context, out_dir)
        return PipelineContext.ensure(result)
