"""Entry points for the older ``qmri-neuropipe`` and ``qmri-tools`` commands.

Both commands still work exactly as before. When run by a person at a
terminal they first print one line on stderr naming the matching ``qneuro``
command. The note is skipped when stderr is not a terminal (scripts, logs,
HTCondor jobs), inside containers started by ``qneuro container`` /
``qmri-neuropipe container`` (``QMRI_CONTAINER_IMAGE`` is set), or when
``QNEURO_NO_DEPRECATION_NOTE`` is set.
"""

from __future__ import annotations

import os
import sys

# qmri-neuropipe subcommand -> qneuro command. No subcommand means "run".
_NEUROPIPE = {"run": "qneuro run", "inspect": "qneuro inspect", "import": "qneuro convert dicom-to-bids",
              "container": "qneuro container"}


def qneuro_equivalent(program: str, argv: list[str]) -> str:
    """The qneuro command that replaces ``program argv``."""
    command = next((arg for arg in argv if not arg.startswith("-")), "")
    if program == "qmri-neuropipe":
        return _NEUROPIPE.get(command, "qneuro run")
    if command.startswith("fit-"):
        return f"qneuro fit {command.removeprefix('fit-')}"
    return f"qneuro {command}" if command else "qneuro --help"


def deprecation_note(program: str, argv: list[str]) -> str | None:
    """One-line note for a person at a terminal, or None when it should be skipped."""
    if (os.environ.get("QNEURO_NO_DEPRECATION_NOTE") or os.environ.get("QMRI_CONTAINER_IMAGE")
            or not sys.stderr.isatty()):
        return None
    return (f"Note: '{program}' will be retired in a future release; use "
            f"'{qneuro_equivalent(program, argv)}' instead (same options).")


def _run(program: str, app) -> None:
    note = deprecation_note(program, sys.argv[1:])
    if note:
        print(note, file=sys.stderr)
    app()


def qmri_neuropipe_main() -> None:
    from .cli import app

    _run("qmri-neuropipe", app)


def qmri_tools_main() -> None:
    from .tools import app

    _run("qmri-tools", app)
