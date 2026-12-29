"""Reports and logs follow the BIDS-Apps derivatives layout; --log-dir moves logs."""

import logging
from pathlib import Path

import pytest

from qmri_neuropipe.core import BasePipeline, PipelineConfig
from qmri_neuropipe.core.layout import (
    RUN_ID_ENV,
    DerivativeLayout,
    current_run_id,
    report_path_for_subject_dir,
    subject_prefix,
)


class _Pipeline(BasePipeline):
    @property
    def name(self):
        return "layout-test"

    @property
    def version(self):
        return "1.0"

    def _initialize_pipeline(self):
        pass

    def process_subject(self, subject, session=None):
        logging.getLogger("qmri-neuropipe").info("hello from %s", subject)


@pytest.fixture(autouse=True)
def _fixed_run_id(monkeypatch):
    monkeypatch.setenv(RUN_ID_ENV, "20261220-120000_abcd1234")


def _pipeline(tmp_path, **extra):
    (tmp_path / "bids").mkdir(exist_ok=True)
    config = PipelineConfig(
        bids_dir=tmp_path / "bids", output_dir=tmp_path / "out", config_data=extra or None,
    )
    return _Pipeline(config)


def test_default_layout_paths(tmp_path):
    layout = DerivativeLayout(tmp_path, run_id="RUN")
    assert layout.report_path("01", "02") == tmp_path / "reports" / "sub-01_ses-02.html"
    assert layout.report_path("01") == tmp_path / "reports" / "sub-01.html"
    assert layout.run_log_file("dmri") == tmp_path / "log" / "RUN" / "dmri.log"
    assert layout.subject_log_file("dmri", "01", "02") == tmp_path / "log" / "RUN" / "sub-01_ses-02_dmri.log"
    assert layout.outputs_manifest("01", "02") == tmp_path / "provenance" / "sub-01_ses-02_provenance.json"


def test_log_dir_override_keeps_subject_and_session_in_names(tmp_path):
    layout = DerivativeLayout(tmp_path / "out", log_dir=tmp_path / "logs", run_id="RUN")
    assert layout.run_log_file("anat") == tmp_path / "logs" / "RUN" / "anat.log"
    assert layout.subject_log_file("anat", "01", None) == tmp_path / "logs" / "RUN" / "sub-01_anat.log"
    assert layout.subject_log_file("anat", "02", "b") == tmp_path / "logs" / "RUN" / "sub-02_ses-b_anat.log"
    # The report and manifest stay with the derivatives.
    assert layout.report_path("01") == tmp_path / "out" / "reports" / "sub-01.html"


def test_labels_may_carry_their_prefix():
    assert subject_prefix("sub-01", "ses-02") == subject_prefix("01", "02") == "sub-01_ses-02"


def test_run_id_is_created_once_and_shared(monkeypatch):
    monkeypatch.delenv(RUN_ID_ENV)
    first = current_run_id()
    assert first == current_run_id()
    import os

    assert os.environ[RUN_ID_ENV] == first


def test_report_path_for_subject_dir(tmp_path):
    assert report_path_for_subject_dir(tmp_path / "sub-01" / "ses-02") == tmp_path / "reports" / "sub-01_ses-02.html"
    assert report_path_for_subject_dir(tmp_path / "sub-01") == tmp_path / "reports" / "sub-01.html"
    assert report_path_for_subject_dir(tmp_path / "other") is None


def test_pipeline_writes_run_and_subject_logs_in_run_folders(tmp_path):
    pipeline = _pipeline(tmp_path)
    pipeline._process_subject_with_subject_log("01", "02")
    out = tmp_path / "out"
    run_log = out / "log" / "20261220-120000_abcd1234" / "layout-test.log"
    subject_log = run_log.with_name("sub-01_ses-02_layout-test.log")
    assert run_log.is_file()
    assert "hello from 01" in subject_log.read_text()
    assert subject_log.with_name("sub-01_ses-02_layout-test_provenance.json").is_file()
    assert not (out / "logs").exists()
    # No log folders inside the subject tree (next to anat/, dwi/, ...).
    assert not [p for p in (out / "sub-01").rglob("*") if p.is_dir() and p.name in {"log", "logs"}]


def test_pipeline_honours_log_dir(tmp_path):
    pipeline = _pipeline(tmp_path, log_dir=str(tmp_path / "logs"))
    pipeline._process_subject_with_subject_log("01", None)
    run = tmp_path / "logs" / "20261220-120000_abcd1234"
    assert (run / "layout-test.log").is_file()
    assert (run / "sub-01_layout-test.log").is_file()
    assert (run / "sub-01_layout-test_provenance.json").is_file()
    assert not (tmp_path / "out" / "sub-01" / "log").exists()


def test_cli_log_dir_reaches_the_config(tmp_path):
    from qmri_neuropipe.cli import merge_cli_and_config

    config = merge_cli_and_config(None, {
        "bids_dir": tmp_path, "output_dir": tmp_path / "out", "log_dir": str(tmp_path / "logs"),
    })
    assert DerivativeLayout.from_config(config).log_dir == tmp_path / "logs"


def test_container_wrapper_binds_the_log_dir(tmp_path):
    from qmri_neuropipe import container_runner

    args = container_runner.build_parser().parse_args([
        "--container-image", str(tmp_path / "qmri.sif"),
        "--config", str(tmp_path / "config.yaml"),
        "--bids-dir", str(tmp_path / "bids"),
        "--output-dir", str(tmp_path / "out"),
        "--log-dir", str(tmp_path / "logs"),
    ])
    command = container_runner.build_container_command(
        args=args, runtime="apptainer", support_dir=tmp_path,
        config_name="config.yaml", fs_license_name="", subject="01", session="",
    )
    assert f"{tmp_path / 'logs'}:/logs" in command
    assert command[command.index("--log-dir") + 1] == "/logs"


def test_container_wrapper_without_log_dir_adds_nothing(tmp_path):
    from qmri_neuropipe import container_runner

    args = container_runner.build_parser().parse_args([
        "--container-image", str(tmp_path / "qmri.sif"),
        "--config", str(tmp_path / "config.yaml"),
        "--bids-dir", str(tmp_path / "bids"),
        "--output-dir", str(tmp_path / "out"),
    ])
    command = container_runner.build_container_command(
        args=args, runtime="apptainer", support_dir=tmp_path,
        config_name="config.yaml", fs_license_name="", subject="01", session="",
    )
    assert "--log-dir" not in command


@pytest.mark.parametrize("member, expected", [
    ("out/sub-01_ses-02.html", Path("sub-01_ses-02.html")),
    ("out/reports/sub-01_ses-02.html", Path("reports/sub-01_ses-02.html")),
    ("out/provenance/sub-01_ses-02_provenance.json", Path("provenance/sub-01_ses-02_provenance.json")),
    ("out/log/RUN/dmri.log", Path("log/RUN/dmri.log")),
    ("out/log/RUN/sub-01_ses-02_dmri.log", Path("log/RUN/sub-01_ses-02_dmri.log")),
])
def test_condor_archives_keep_reports_and_logs_in_place(member, expected):
    from qmri_neuropipe.hpc.condor.qneuro_condor import normalize_output_member_path

    assert normalize_output_member_path(
        member, subject="01", session="02", derivative_name="qmri-neuropipe",
    ) == expected


def test_report_generator_writes_to_the_derivatives_root(tmp_path):
    from qmri_neuropipe.lib.reporting.report import ReportGenerator

    session = tmp_path / "sub-01" / "ses-02"
    reporter = ReportGenerator(session, title="t", qc=False)
    path = reporter.generate()
    assert path == tmp_path / "reports" / "sub-01_ses-02.html"
    assert path.is_file()
    assert (tmp_path / "reports" / "sub-01_ses-02_report-data.json").is_file()
    assert not list(session.iterdir()), "nothing is written inside the session folder"
    # An explicit file name keeps the old location.
    assert reporter.generate("report.html") == session / "report.html"


def test_report_data_from_older_runs_is_still_read(tmp_path):
    import json

    from qmri_neuropipe.lib.reporting.report import ReportGenerator

    session = tmp_path / "sub-01" / "ses-02"
    session.mkdir(parents=True)
    (session / "report_data.json").write_text(json.dumps({"participant": {"summary": "old run"}}))
    reporter = ReportGenerator(session, title="t", qc=False)
    assert reporter.data["participant"]["summary"] == "old run"


def test_tracker_finds_report_data_in_both_layouts(tmp_path):
    from qmri_neuropipe.lib.common.tracking import _report_data_file

    dwi = tmp_path / "sub-01" / "ses-02" / "dwi"
    dwi.mkdir(parents=True)
    assert _report_data_file(dwi) is None
    legacy = dwi.parent / "report_data.json"
    legacy.write_text("{}")
    assert _report_data_file(dwi) == legacy
    new = tmp_path / "reports" / "sub-01_ses-02_report-data.json"
    new.parent.mkdir()
    new.write_text("{}")
    assert _report_data_file(dwi) == new


def test_parallel_workers_share_the_run_id(tmp_path):
    """Workers inherit QMRI_RUN_ID, so their logs land in one run folder."""
    pipeline = _pipeline(tmp_path)
    assert pipeline.layout.run_id == "20261220-120000_abcd1234"
