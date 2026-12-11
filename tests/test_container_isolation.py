"""Container runs are isolated by default (roadmap P4)."""

import pytest

from qmri_neuropipe import container_runner


def _command(tmp_path, *extra):
    args = container_runner.build_parser().parse_args([
        "--container-image", str(tmp_path / "qmri.sif"),
        "--config", str(tmp_path / "config.yaml"),
        "--bids-dir", str(tmp_path / "bids"),
        "--output-dir", str(tmp_path / "out"),
        *extra,
    ])
    return container_runner.build_container_command(
        args=args, runtime="apptainer", support_dir=tmp_path,
        config_name="config.yaml", fs_license_name="", subject="01", session="",
    )


def test_isolation_is_on_by_default(tmp_path):
    command = _command(tmp_path)
    image = command.index(str(tmp_path / "qmri.sif"))
    assert "--cleanenv" in command[:image]
    assert "--containall" in command[:image]


@pytest.mark.parametrize("flag", ["--cleanenv", "--contain-all"])
def test_old_positive_flags_still_accepted(tmp_path, flag):
    command = _command(tmp_path, flag)
    assert "--cleanenv" in command and "--containall" in command


def test_isolation_can_be_switched_off_explicitly(tmp_path):
    command = _command(tmp_path, "--no-cleanenv", "--no-containall")
    assert "--cleanenv" not in command
    assert "--containall" not in command


@pytest.mark.parametrize(
    ("value", "expected"),
    [(False, ["--no-cleanenv", "--no-contain-all"]), (True, [])],
)
def test_settings_values_map_to_flags(tmp_path, value, expected):
    settings = tmp_path / "settings.yaml"
    settings.write_text(f"cleanenv: {str(value).lower()}\ncontain_all: {str(value).lower()}\n", encoding="utf-8")
    argv = container_runner.expand_settings_args(["--settings", str(settings)])
    for flag in ("--no-cleanenv", "--no-contain-all"):
        assert (flag in argv) == (flag in expected)
