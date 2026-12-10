"""Thread-count environment helper and the call sites that use it."""

import os

from qmri_neuropipe.core import run as run_module
from qmri_neuropipe.core.threads import (
    BLAS_THREAD_VARS,
    EXTRA_MATH_THREAD_VARS,
    ITK_THREAD_VARS,
    set_thread_env,
    thread_env,
)


def test_thread_env_maps_each_name_to_a_string():
    assert thread_env(4, ("A", "B")) == {"A": "4", "B": "4"}
    assert thread_env("2") == {name: "2" for name in BLAS_THREAD_VARS}


def test_set_thread_env_targets_a_given_mapping_or_the_process(monkeypatch):
    env = {"OTHER": "x"}
    set_thread_env(3, ITK_THREAD_VARS, environ=env)
    assert env == {"OTHER": "x", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "3"}

    for name in BLAS_THREAD_VARS:
        monkeypatch.delenv(name, raising=False)
    set_thread_env(5)
    assert all(os.environ[name] == "5" for name in BLAS_THREAD_VARS)


def test_tools_threading_sets_math_and_itk_variables(monkeypatch):
    from qmri_neuropipe import tools

    names = BLAS_THREAD_VARS + EXTRA_MATH_THREAD_VARS + ITK_THREAD_VARS
    for name in names:
        monkeypatch.delenv(name, raising=False)
    tools._setup_threading(6)
    assert {name: os.environ[name] for name in names} == {name: "6" for name in names}


def test_run_cmd_passes_thread_limits_to_the_command(monkeypatch):
    seen = {}

    class _Proc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(args, **kwargs):
        seen.update(kwargs["env"])
        return _Proc()

    monkeypatch.setattr(run_module.subprocess, "run", fake_run)
    run_module.run_cmd("true", n_threads=2)
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
        assert seen[name] == "2"


def test_ants_run_cmd_sets_itk_threads_for_the_command_only(monkeypatch):
    from qmri_neuropipe.interfaces import ants

    seen = {}

    class _Proc:
        returncode = 0
        stderr = ""

    def fake_run(args, env, **kwargs):
        seen.update(env)
        return _Proc()

    monkeypatch.setattr(ants.subprocess, "run", fake_run)
    monkeypatch.delenv("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", raising=False)
    ants.run_cmd(["antsRegistration", "--version"], n_threads=7)
    assert seen["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] == "7"
    assert "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS" not in os.environ
