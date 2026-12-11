"""fMRIPrep command construction for Docker and Singularity runtimes."""

import shlex
from pathlib import Path

import pytest

from qmri_neuropipe.interfaces import fmriprep


@pytest.fixture
def captured(monkeypatch):
    commands = []
    monkeypatch.setattr(fmriprep, "run_cmd", lambda cmd, label=None: commands.append(cmd))
    return commands


def test_docker_command_needs_no_terminal(captured, tmp_path):
    fmriprep.run_fmriprep(tmp_path / "bids", tmp_path / "out", "01", docker_image="nipreps/fmriprep:24.1.1")
    args = shlex.split(captured[0])
    assert args[:3] == ["docker", "run", "--rm"]
    assert "-it" not in args and "-t" not in args
    assert "nipreps/fmriprep:24.1.1" in args


def test_singularity_command_unchanged(captured, tmp_path):
    image = tmp_path / "fmriprep.sif"
    fmriprep.run_fmriprep(Path("/b"), Path("/o"), "01", container_path=image)
    args = shlex.split(captured[0])
    assert args[:3] == ["singularity", "run", "--cleanenv"]
    assert args[args.index("-B") + 1] == "/b:/data:ro,/o:/out"
    assert args[args.index(str(image)) + 1:] [:3] == ["/data", "/out", "participant"]
