from pathlib import Path

from typer.testing import CliRunner

from qmri_neuropipe.cli import app
from qmri_neuropipe.cli import merge_cli_and_config
from qmri_neuropipe import __version__
from qmri_neuropipe.io.bids import select_participants_sessions


def test_cli_reports_package_version():
    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == f"qmri-neuropipe {__version__}"


def test_cli_rerun_from_step_overrides_config(tmp_path: Path):
    bids_dir = tmp_path / "bids"
    output_dir = tmp_path / "derivatives"
    bids_dir.mkdir()

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"bids_dir: {bids_dir}",
                f"output_dir: {output_dir}",
                "rerun_from_step: brain_masking",
            ]
        ),
        encoding="utf-8",
    )

    config = merge_cli_and_config(
        config_path,
        {"rerun_from_step": "normalization"},
    )

    assert config.get("rerun_from_step") == "normalization"


def test_cli_comma_separated_subject_and_session_labels(tmp_path: Path):
    bids_dir = tmp_path / "bids"
    for session in ("01", "02", "03", "04"):
        (bids_dir / "sub-019" / f"ses-{session}").mkdir(parents=True)
    (bids_dir / "sub-020" / "ses-01").mkdir(parents=True)

    config = merge_cli_and_config(
        None,
        {
            "bids_dir": bids_dir,
            "participant_label": "019",
            "session_label": "01, 02,03",
        },
    )

    assert config.participant_label == ["019"]
    assert config.session_label == ["01", "02", "03"]
    assert select_participants_sessions(
        bids_dir,
        config.participant_label,
        config.session_label,
    ) == [
        ("019", "01"),
        ("019", "02"),
        ("019", "03"),
    ]


def test_cli_accepts_comma_separated_sessions_in_command(tmp_path: Path):
    bids_dir = tmp_path / "bids"
    output_dir = tmp_path / "derivatives"
    bids_dir.mkdir()

    result = CliRunner().invoke(
        app,
        [
            "--bids-dir",
            str(bids_dir),
            "--output-dir",
            str(output_dir),
            "--participant-label",
            "019",
            "--session-label",
            "01,02,03",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "['01', '02', '03']" in result.output


def test_pipeline_still_runs_without_explicit_run_subcommand(tmp_path: Path):
    bids_dir = tmp_path / "bids"
    output_dir = tmp_path / "derivatives"
    bids_dir.mkdir()

    result = CliRunner().invoke(
        app,
        [
            "--bids-dir",
            str(bids_dir),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Configuration validated successfully" in result.output
    assert "Dry run complete" in result.output


def test_explicit_run_subcommand_remains_available(tmp_path: Path):
    bids_dir = tmp_path / "bids"
    output_dir = tmp_path / "derivatives"
    bids_dir.mkdir()

    result = CliRunner().invoke(
        app,
        [
            "run",
            "--bids-dir",
            str(bids_dir),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Dry run complete" in result.output


def test_output_resolution_cli_overrides_yaml(tmp_path, monkeypatch):
    import qmri_neuropipe.cli as cli

    bids_dir = tmp_path / "bids"
    bids_dir.mkdir()
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        f"bids_dir: {bids_dir}\noutput_dir: {tmp_path / 'out'}\n"
        "dmri:\n  preprocessing:\n    coregistration:\n"
        "      enabled: true\n      output_resolution: anatomical\n"
    )
    configurations = []
    merge = cli.merge_cli_and_config

    def capture(config_file, cli_args):
        config = merge(config_file, cli_args)
        configurations.append(config)
        return config

    monkeypatch.setattr(cli, "merge_cli_and_config", capture)
    result = CliRunner().invoke(
        app, ["--config", str(yaml_path), "--output-resolution", "1.5", "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert configurations[0].get("dmri.preprocessing.coregistration.output_resolution") == 1.5
    assert configurations[0].get("rerun_from_step") == "coregistration"
