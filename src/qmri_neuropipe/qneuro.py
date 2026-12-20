"""Public command groups for the qMRI-NeuroPipe framework."""

import typer
from typer.core import TyperCommand

from . import cli, diffusion_cli, relaxometry_cli, tools

app = typer.Typer(add_completion=False, help="qNeuro neuroimaging workflows and tools.")
fit = typer.Typer(help="Fit a model to prepared imaging data.", no_args_is_help=True)
convert = typer.Typer(help="Convert and import imaging data.", no_args_is_help=True)


class _RunCommand(TyperCommand):
    """Accept a leading pipeline name while retaining the NeuroPipe run options."""

    def collect_usage_pieces(self, ctx):
        return [*super().collect_usage_pieces(ctx), "[PIPELINE]"]

    def parse_args(self, ctx, args):
        if args and not args[0].startswith("-"):
            if any(arg == "--pipeline" or arg.startswith("--pipeline=") for arg in args[1:]):
                ctx.fail("Specify the pipeline either as the first argument or with --pipeline.")
            args = ["--pipeline", args[0], *args[1:]]
        return super().parse_args(ctx, args)


app.command("run", cls=_RunCommand, help="Run the configured pipelines or select one by name.")(cli.main)
app.command("inspect")(cli.inspect_command)
app.command("group-tables")(cli.group_tables_command)
app.command("report")(cli.report_command)
app.command(
    "container",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run a configured study through an Apptainer/Singularity container with automatic path binds.",
)(cli.container_run)
convert.command("dicom-to-bids")(cli.import_command)
app.add_typer(convert, name="convert")
app.add_typer(diffusion_cli.app, name="diffusion")

# Register the same callables as qmri-tools so help, defaults, and validation stay in sync.
for command in tools.app.registered_commands:
    if command.name.startswith("fit-"):
        fit.command(command.name.removeprefix("fit-"))(command.callback)
    else:
        app.command(command.name)(command.callback)
fit.registered_commands.extend(relaxometry_cli.app.registered_commands)
app.add_typer(fit, name="fit")


@app.callback()
def _root(
    version: bool = typer.Option(False, "--version", callback=cli._version_callback, is_eager=True),
):
    """Run a study, open Workbench, or use a standalone imaging tool."""


if __name__ == "__main__":
    app()
