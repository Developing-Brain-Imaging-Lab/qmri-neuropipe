"""qmri-neuropipe and qmri-tools keep working and point people to qneuro."""

import io

import pytest

from qmri_neuropipe import legacy_commands
from qmri_neuropipe.legacy_commands import deprecation_note, qneuro_equivalent


@pytest.mark.parametrize("program, argv, expected", [
    ("qmri-neuropipe", ["--config", "c.yaml"], "qneuro run"),
    ("qmri-neuropipe", ["run", "--config", "c.yaml"], "qneuro run"),
    ("qmri-neuropipe", ["inspect", "/bids"], "qneuro inspect"),
    ("qmri-neuropipe", ["import"], "qneuro convert dicom-to-bids"),
    ("qmri-neuropipe", ["container", "--settings", "s.yaml"], "qneuro container"),
    ("qmri-tools", ["fit-noddi", "--dwi", "x"], "qneuro fit noddi"),
    ("qmri-tools", ["dmipy-models"], "qneuro dmipy-models"),
    ("qmri-tools", ["run-relaxometry"], "qneuro run-relaxometry"),
    ("qmri-tools", [], "qneuro --help"),
])
def test_equivalent_qneuro_command(program, argv, expected):
    assert qneuro_equivalent(program, argv) == expected


class _Terminal(io.StringIO):
    def isatty(self):
        return True


def test_note_only_for_a_person_at_a_terminal(monkeypatch):
    monkeypatch.delenv("QNEURO_NO_DEPRECATION_NOTE", raising=False)
    monkeypatch.delenv("QMRI_CONTAINER_IMAGE", raising=False)
    monkeypatch.setattr(legacy_commands.sys, "stderr", _Terminal())
    assert "qneuro fit dti" in deprecation_note("qmri-tools", ["fit-dti"])
    monkeypatch.setenv("QMRI_CONTAINER_IMAGE", "image.sif")  # inside qneuro container
    assert deprecation_note("qmri-neuropipe", []) is None
    monkeypatch.delenv("QMRI_CONTAINER_IMAGE")
    monkeypatch.setenv("QNEURO_NO_DEPRECATION_NOTE", "1")
    assert deprecation_note("qmri-neuropipe", []) is None
    monkeypatch.delenv("QNEURO_NO_DEPRECATION_NOTE")
    monkeypatch.setattr(legacy_commands.sys, "stderr", io.StringIO())  # scripts, logs, Condor
    assert deprecation_note("qmri-neuropipe", []) is None


def test_legacy_entry_points_run_the_same_apps(monkeypatch):
    seen = []
    import qmri_neuropipe.cli as cli
    import qmri_neuropipe.tools as tools

    monkeypatch.setattr(cli, "app", lambda: seen.append("cli"))
    monkeypatch.setattr(tools, "app", lambda: seen.append("tools"))
    monkeypatch.setattr(legacy_commands.sys, "argv", ["qmri-tools", "fit-dti"])
    legacy_commands.qmri_neuropipe_main()
    legacy_commands.qmri_tools_main()
    assert seen == ["cli", "tools"]


def test_qneuro_container_uses_the_same_runner():
    import qmri_neuropipe.cli as cli
    from qmri_neuropipe.qneuro import app

    command = next(c for c in app.registered_commands if c.name == "container")
    assert command.callback is cli.container_run
