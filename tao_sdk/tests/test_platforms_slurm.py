# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for the SLURM platform handler.

Validates package wiring, init paths, and credential handling. Real-cluster
behavior (SSH, sbatch, squeue) needs an actual SLURM cluster — out of scope
for unit tests.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


def _make_handler(monkeypatch, tmp_path, *, creds=None):
    from tao_sdk.platforms.slurm import handler as module

    monkeypatch.setattr(module, "STATE_PATH", tmp_path / "slurm-state.json")
    for key in (
        "SLURM_USE_SQSH",
        "SLURM_STRICT_SQSH",
        "SLURM_MAX_JOB_RETRIES",
    ):
        monkeypatch.delenv(key, raising=False)
    return module.SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["login01"],
        creds=creds,
        base_results_dir="/lustre/fsw/tao",
    )


def test_handler_class_exposed_at_package_level():
    from tao_sdk.platforms.slurm import SlurmHandler, SlurmSDK
    assert SlurmHandler.__module__ == "tao_sdk.platforms.slurm.handler"
    assert SlurmSDK.__module__ == "tao_sdk.platforms.slurm.sdk"


def test_handler_inherits_from_base():
    from tao_sdk.platforms.slurm.handler import SlurmHandler
    from tao_sdk.platforms.base import BaseHandler
    assert issubclass(SlurmHandler, BaseHandler)


def test_registry_entry_point_resolves_slurm():
    from importlib.metadata import entry_points
    eps = list(entry_points(group="tao_sdk.platforms"))
    slurm_eps = [e for e in eps if e.name == "slurm"]
    assert slurm_eps
    cls = slurm_eps[0].load()
    assert cls.__name__ == "SlurmHandler"


def test_handler_requires_user(monkeypatch):
    from tao_sdk.platforms.slurm.handler import SlurmHandler
    monkeypatch.delenv("SLURM_USER", raising=False)
    monkeypatch.delenv("SSH_USER", raising=False)
    with pytest.raises(ValueError, match="SLURM_USER"):
        SlurmHandler(slurm_user="", slurm_hostnames=["host"])


def test_handler_requires_hostnames():
    from tao_sdk.platforms.slurm.handler import SlurmHandler
    with pytest.raises(ValueError, match="SLURM_HOSTNAME"):
        SlurmHandler(slurm_user="alice", slurm_hostnames=[])


def test_from_credentials_raises_credential_error_when_missing(monkeypatch):
    from tao_sdk.platforms.slurm.handler import SlurmHandler
    from tao_sdk.models import CredentialError
    monkeypatch.delenv("SLURM_USER", raising=False)
    monkeypatch.delenv("SSH_USER", raising=False)
    monkeypatch.delenv("SLURM_HOSTNAME", raising=False)
    monkeypatch.delenv("SSH_HOST", raising=False)
    with pytest.raises(CredentialError, match="SLURM"):
        SlurmHandler.from_credentials({})


def test_from_credentials_error_message_no_secrets_json(monkeypatch):
    """The 'secrets.json' wording should be gone from the error message."""
    from tao_sdk.platforms.slurm.handler import SlurmHandler
    from tao_sdk.models import CredentialError
    monkeypatch.delenv("SLURM_USER", raising=False)
    monkeypatch.delenv("SSH_USER", raising=False)
    monkeypatch.delenv("SLURM_HOSTNAME", raising=False)
    monkeypatch.delenv("SSH_HOST", raising=False)
    try:
        SlurmHandler.from_credentials({})
    except CredentialError as e:
        assert "secrets.json" not in str(e)
        assert ".env" in str(e)
    else:
        pytest.fail("Expected CredentialError")


def test_results_root_prefix_is_lustre_path():
    """SLURM never uses S3 — Lustre is the persistence layer (avoids
    GPU-idle scheduler kill). The prefix gets injected into the container
    as ``TAO_RESULTS_ROOT``; script_runner appends the job id at runtime."""
    from tao_sdk.platforms.slurm.handler import SlurmHandler
    from tao_sdk.platforms.slurm.sdk import SlurmSDK
    handler = SlurmHandler(
        slurm_user="alice", slurm_hostnames=["login01"],
        base_results_dir="/lustre/fsw/tao",
    )
    sdk = object.__new__(SlurmSDK)
    sdk._handler = handler
    assert sdk._results_root_prefix() == "/lustre/fsw/tao/results"


def test_results_root_prefix_uses_handler_default_when_not_set():
    """Handler auto-fills base_results_dir from SLURM_BASE_RESULTS_DIR or
    a per-user Lustre template — matches TAO Core's convention. SDK never
    raises; just reads what the handler computed."""
    from tao_sdk.platforms.slurm.handler import SlurmHandler
    from tao_sdk.platforms.slurm.sdk import SlurmSDK
    handler = SlurmHandler(slurm_user="alice", slurm_hostnames=["login01"])
    sdk = object.__new__(SlurmSDK)
    sdk._handler = handler
    prefix = sdk._results_root_prefix()
    assert prefix.endswith("/results")
    assert handler.base_results_dir in prefix


def test_slurm_script_lets_lightning_spawn_gpu_workers_in_one_container():
    """One Pyxis task launches the container, then Lightning spawns GPU workers."""
    from tao_sdk.platforms.slurm.handler import SlurmHandler

    handler = SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["login01"],
        base_results_dir="/lustre/fsw/tao",
    )
    script = handler._build_slurm_script(
        job_name="dino-eight-gpu",
        num_nodes=1,
        num_gpus=8,
        cpus_per_task=16,
        time_hours=4,
        account=None,
        partition="polar",
        log_dir="/lustre/fsw/tao/slurm-logs",
        mail_user=None,
        image="nvcr.io/nvidia/tao/tao-toolkit:7.0.1-pyt",
        container_mounts="/lustre",
        use_timeout=True,
        timeout_hours=3.8,
        use_requeue=True,
        use_srun=False,
        command="/bin/bash /lustre/fsw/tao/entrypoints/job.sh",
        docker_env_vars={},
        exclusive=True,
    )

    assert "#SBATCH --ntasks-per-node=1" in script
    assert "#SBATCH --gres=gpu:8" in script
    launch_line = next(
        line for line in script.splitlines()
        if "srun --container-image=" in line
    )
    assert "--job-name=interactive -- env " in launch_line
    assert "-u RANK -u WORLD_SIZE -u LOCAL_RANK" in launch_line
    assert "-u SLURM_NTASKS -u SLURM_NTASKS_PER_NODE" in launch_line
    assert launch_line.endswith("/bin/bash /lustre/fsw/tao/entrypoints/job.sh")
    assert "env SLURM_NTASKS_PER_NODE=8" not in script


def test_slurm_sqsh_fallback_and_retry_defaults_remain_backward_compatible(
    monkeypatch,
    tmp_path,
):
    from tao_sdk.platforms.slurm.handler import MAX_JOB_RETRIES

    handler = _make_handler(monkeypatch, tmp_path)

    assert handler.strict_sqsh is False
    assert handler.max_job_retries == MAX_JOB_RETRIES == 10


def test_strict_sqsh_refuses_registry_image_fallback(monkeypatch, tmp_path):
    handler = _make_handler(
        monkeypatch,
        tmp_path,
        creds={"SLURM_STRICT_SQSH": "true"},
    )
    monkeypatch.setattr(handler, "_check_sqsh_exists", lambda _path: False)
    convert = MagicMock(return_value=False)
    monkeypatch.setattr(handler, "_convert_to_sqsh_via_srun", convert)

    with pytest.raises(
        RuntimeError,
        match="SLURM_STRICT_SQSH.*refusing registry-image fallback",
    ):
        handler._prepare_container_image(  # noqa: SLF001
            "nvcr.io/nvidia/tao/tao-toolkit:7.0.1-pyt",
            "/lustre/fsw/tao/sqsh",
        )

    convert.assert_called_once()


def test_non_strict_sqsh_preserves_registry_image_fallback(monkeypatch, tmp_path):
    image = "nvcr.io/nvidia/tao/tao-toolkit:7.0.1-pyt"
    handler = _make_handler(monkeypatch, tmp_path)
    monkeypatch.setattr(handler, "_check_sqsh_exists", lambda _path: False)
    monkeypatch.setattr(
        handler,
        "_convert_to_sqsh_via_srun",
        MagicMock(return_value=False),
    )

    assert (
        handler._prepare_container_image(image, "/lustre/fsw/tao/sqsh")  # noqa: SLF001
        == image
    )


def test_strict_sqsh_requires_sqsh_conversion_enabled(monkeypatch, tmp_path):
    with pytest.raises(
        ValueError,
        match="SLURM_STRICT_SQSH requires SLURM_USE_SQSH",
    ):
        _make_handler(
            monkeypatch,
            tmp_path,
            creds={
                "SLURM_USE_SQSH": "false",
                "SLURM_STRICT_SQSH": "true",
            },
        )


def test_strict_sqsh_rejects_ambiguous_boolean(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="SLURM_STRICT_SQSH must be one of"):
        _make_handler(
            monkeypatch,
            tmp_path,
            creds={"SLURM_STRICT_SQSH": "sometimes"},
        )


@pytest.mark.parametrize(
    "value",
    (-1, "-1", "1.5", "many", True),
)
def test_slurm_max_job_retries_rejects_invalid_values(
    monkeypatch,
    tmp_path,
    value,
):
    with pytest.raises(ValueError, match="SLURM_MAX_JOB_RETRIES"):
        _make_handler(
            monkeypatch,
            tmp_path,
            creds={"SLURM_MAX_JOB_RETRIES": value},
        )


def test_slurm_max_job_retries_accepts_zero_and_positive_caps(
    monkeypatch,
    tmp_path,
):
    zero = _make_handler(
        monkeypatch,
        tmp_path,
        creds={"SLURM_MAX_JOB_RETRIES": 0},
    )
    positive = _make_handler(
        monkeypatch,
        tmp_path,
        creds={"SLURM_MAX_JOB_RETRIES": "3"},
    )

    assert zero.max_job_retries == 0
    assert positive.max_job_retries == 3


def test_configured_slurm_retry_cap_blocks_resubmission(monkeypatch, tmp_path):
    handler = _make_handler(
        monkeypatch,
        tmp_path,
        creds={"SLURM_MAX_JOB_RETRIES": "1"},
    )
    metadata = handler._default_runtime_identity("job-1")  # noqa: SLF001
    metadata.update({
        "slurm_job_id": "42",
        "retry_count": 1,
        "submission_attempted": True,
    })
    handler._jobs["job-1"] = metadata  # noqa: SLF001
    monkeypatch.setattr(
        handler,
        "_select_recorded_hostname",
        MagicMock(return_value=True),
    )
    monkeypatch.setattr(
        handler,
        "get_slurm_job_status",
        MagicMock(return_value="NODE_FAIL"),
    )
    monkeypatch.setattr(
        handler,
        "_is_retriable_failure",
        MagicMock(return_value=True),
    )
    resubmit = MagicMock()
    monkeypatch.setattr(handler, "_resubmit_failed_job", resubmit)

    assert handler.get_tao_job_status("job-1") == "Error"
    resubmit.assert_not_called()
