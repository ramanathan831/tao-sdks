# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for the SLURM platform handler.

Validates package wiring, init paths, and credential handling. Real-cluster
behavior (SSH, sbatch, squeue) needs an actual SLURM cluster — out of scope
for unit tests.
"""

from __future__ import annotations

import subprocess
import time

import pytest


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


def test_single_node_multi_gpu_uses_one_slurm_task_and_masks_slurm_env():
    """Single-node multi-GPU TAO jobs should launch one TAO process.

    Lightning's SlurmEnvironment validates task counts when SLURM_* variables
    are present, so the entry command masks those variables inside the container
    instead of starting one full TAO command per GPU.
    """
    from tao_sdk.platforms.slurm.handler import SlurmHandler

    handler = SlurmHandler(slurm_user="alice", slurm_hostnames=["login01"])
    script = handler._build_slurm_script(
        job_name="tao-job-test",
        num_nodes=1,
        num_gpus=8,
        cpus_per_task=16,
        time_hours=1.0,
        account=None,
        partition="",
        log_dir="/logs",
        mail_user=None,
        image="nvcr.io/nvidia/tao/tao-toolkit:7.0.0-pyt",
        container_mounts="/lustre",
        use_timeout=False,
        timeout_hours=0.0,
        use_requeue=False,
        use_srun=False,
        command="/bin/bash /job.sh",
        docker_env_vars={},
        exclusive=True,
    )

    assert "#SBATCH --ntasks-per-node=1" in script
    assert "#SBATCH --gpus-per-node=8" in script
    assert "#SBATCH --ntasks=1" not in script
    assert "export WORLD_SIZE=1" not in script
    assert "export NUM_GPU_PER_NODE=8" not in script
    assert "--container-env=NODE_RANK,WORLD_SIZE" not in script
    assert "/^(SLURM|PMI)_/" in script
    assert "exec /bin/bash /job.sh" in script


def test_single_node_multi_gpu_sets_torchrun_env(monkeypatch):
    from tao_sdk.platforms.slurm.handler import SlurmHandler

    handler = SlurmHandler(slurm_user="alice", slurm_hostnames=["login01"])
    handler.use_sqsh = False
    captured = {}

    def fake_build_slurm_script(**kwargs):
        captured.update(kwargs)
        return "#!/bin/bash\n"

    monkeypatch.setattr(handler, "_scp_text", lambda *args, **kwargs: None)
    monkeypatch.setattr(handler, "_build_slurm_script", fake_build_slurm_script)
    monkeypatch.setattr(
        handler,
        "_ssh",
        lambda *args, **kwargs: type(
            "Result",
            (),
            {"returncode": 0, "stdout": "Submitted batch job 123\n", "stderr": ""},
        )(),
    )

    handler.create_job(
        image="image",
        network="",
        action="",
        job_id="job-1",
        entrypoint={"command": "/bin/bash /job.sh"},
        resource_shape="gpu.8",
    )

    assert captured["docker_env_vars"]["TAO_TORCHRUN_NPROC_PER_NODE"] == "8"


def test_multinode_cosmos_exports_node_ip_list_to_container():
    from tao_sdk.platforms.slurm.handler import SlurmHandler

    handler = SlurmHandler(slurm_user="alice", slurm_hostnames=["login01"])
    script = handler._build_slurm_script(
        job_name="tao-job-test",
        num_nodes=8,
        num_gpus=8,
        cpus_per_task=16,
        time_hours=1.0,
        account=None,
        partition="",
        log_dir="/logs",
        mail_user=None,
        image="nvcr.io/nvstaging/tao/cosmos_rl:7.0.0",
        container_mounts="/lustre",
        use_timeout=False,
        timeout_hours=0.0,
        use_requeue=False,
        use_srun=True,
        command='cosmos-rl --node-ip-list "$NODE_IP_LIST" train.py',
        docker_env_vars={},
        exclusive=True,
        network="cosmos-rl",
    )

    assert "#SBATCH --nodes=8" in script
    assert "NODELIST=$(scontrol show hostname $SLURM_JOB_NODELIST)" in script
    assert "export NODE_IP_LIST=$(scontrol show hostname $SLURM_JOB_NODELIST | paste -sd ';' -)" in script
    assert "export NODE_RANK=$SLURM_NODEID" not in script
    assert 'export NODE_RANK="${SLURM_NODEID:-${SLURM_PROCID:-0}}"; exec cosmos-rl' in script
    assert "--container-env=SLURM_NODEID,SLURM_PROCID,NODE_RANK,NODE_IP_LIST,WORLD_SIZE" in script
    assert "_tao_completion_marker=\"${TAO_RESULTS_ROOT%/}/${TAO_JOB_ID}/_tao_job_complete\"" in script
    assert "scancel \"${SLURM_JOB_ID}.0\"" in script
    assert "exit $_tao_srun_rc" in script


def test_slurm_script_sources_restricted_env_file_without_inline_secret():
    from tao_sdk.platforms.slurm.handler import SlurmHandler

    handler = SlurmHandler(slurm_user="alice", slurm_hostnames=["login01"])
    script = handler._build_slurm_script(
        job_name="tao-job-test",
        num_nodes=1,
        num_gpus=1,
        cpus_per_task=16,
        time_hours=1.0,
        account=None,
        partition="",
        log_dir="/logs",
        mail_user=None,
        image="image",
        container_mounts="/lustre",
        use_timeout=False,
        timeout_hours=0.0,
        use_requeue=False,
        use_srun=False,
        command="/bin/bash /job.sh",
        docker_env_vars={"NGC_KEY": "secret-token", "TAO_JOB_ID": "job-1"},
        remote_env_script="/lustre/fsw/tao/env/job-1.sh",
        exclusive=False,
    )

    assert "source /lustre/fsw/tao/env/job-1.sh" in script
    assert "secret-token" not in script
    assert "--container-env=NGC_KEY,TAO_JOB_ID" in script
    assert "exit $_tao_srun_rc" in script


def test_generic_slurmsdk_cosmos_command_gets_cosmos_multinode_guards():
    from tao_sdk.platforms.slurm.handler import SlurmHandler

    handler = SlurmHandler(slurm_user="alice", slurm_hostnames=["login01"])
    script = handler._build_slurm_script(
        job_name="tao-job-test",
        num_nodes=8,
        num_gpus=8,
        cpus_per_task=16,
        time_hours=1.0,
        account=None,
        partition="",
        log_dir="/logs",
        mail_user=None,
        image="nvcr.io/nvstaging/tao/cosmos_rl:7.0.0",
        container_mounts="/lustre",
        use_timeout=True,
        timeout_hours=0.8,
        use_requeue=True,
        use_srun=False,
        command='/bin/bash /entrypoint.sh # cosmos-rl --config spec.toml',
        docker_env_vars={"TAO_RESULTS_ROOT": "/results", "TAO_JOB_ID": "job-1"},
        remote_env_script="/lustre/fsw/tao/env/job-1.sh",
        exclusive=True,
        network="",
    )

    assert "#SBATCH --mem=0" in script
    assert "--no-container-mount-home --export=ALL" in script
    assert "_tao_completion_marker=\"${TAO_RESULTS_ROOT%/}/${TAO_JOB_ID}/_tao_job_complete\"" in script
    assert "scancel \"${SLURM_JOB_ID}.0\"" in script


def test_slurm_env_export_script_quotes_values():
    from tao_sdk.platforms.slurm.handler import SlurmHandler

    env_script = SlurmHandler._build_env_exports_script({
        "PLAIN": "value",
        "QUOTED": "a'b",
    })

    assert "export PLAIN='value'" in env_script
    assert "export QUOTED='a'\"'\"'b'" in env_script


def test_empty_slurm_partition_omits_partition_directive():
    from tao_sdk.platforms.slurm.handler import SlurmHandler

    handler = SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["login01"],
        partition="",
    )
    script = handler._build_slurm_script(
        job_name="tao-job-test",
        num_nodes=8,
        num_gpus=8,
        cpus_per_task=16,
        time_hours=1.0,
        account=None,
        partition=handler.partition,
        log_dir="/logs",
        mail_user=None,
        image="nvcr.io/nvstaging/tao/cosmos_rl:7.0.0",
        container_mounts="/lustre",
        use_timeout=False,
        timeout_hours=0.0,
        use_requeue=False,
        use_srun=True,
        command='cosmos-rl --node-ip-list "$NODE_IP_LIST" train.py',
        docker_env_vars={},
        exclusive=True,
        network="cosmos-rl",
    )

    assert handler.partition == ""
    assert "#SBATCH --partition=" not in script


def test_sbatch_timeout_recovers_accepted_job_by_name(monkeypatch, tmp_path):
    from tao_sdk.platforms.slurm import handler as slurm_handler

    monkeypatch.setattr(slurm_handler, "STATE_PATH", tmp_path / "slurm_state.json")
    handler = slurm_handler.SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["login01"],
        base_results_dir="/lustre/fsw/tao",
    )
    handler.use_sqsh = False
    job_id = "job-1"
    job_name = handler.get_job_name(job_id)
    sbatch_calls = 0

    class Result:
        def __init__(self, returncode=0, stdout="", stderr=""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_ssh(
        remote_command,
        check=True,
        timeout=slurm_handler.TIMEOUT_SECONDS,
        retry_on_timeout=True,
        retry_on_connection_failure=True,
    ):
        nonlocal sbatch_calls
        if remote_command.startswith("squeue"):
            return Result(stdout=f"456|{job_name}|PENDING|2026-06-07T22:00:00\n")
        if remote_command.startswith("sbatch"):
            sbatch_calls += 1
            assert timeout == slurm_handler.SBATCH_TIMEOUT_SECONDS
            assert retry_on_timeout is False
            assert retry_on_connection_failure is False
            raise subprocess.TimeoutExpired(remote_command, timeout)
        return Result()

    monkeypatch.setattr(handler, "_ssh", fake_ssh)
    monkeypatch.setattr(handler, "_scp_text", lambda *args, **kwargs: None)
    monkeypatch.setattr(handler, "_build_slurm_script", lambda **kwargs: "#!/bin/bash\n")

    output = handler.create_job(
        image="image",
        network="",
        action="",
        job_id=job_id,
        entrypoint={"command": "/bin/bash /job.sh"},
        resource_shape="gpu.8",
    )

    assert output == "Submitted batch job 456"
    assert sbatch_calls == 0
    assert handler._jobs[job_id]["slurm_job_id"] == "456"


def test_resubmit_timeout_recovers_accepted_retry_job(monkeypatch, tmp_path):
    from tao_sdk.platforms.slurm import handler as slurm_handler

    monkeypatch.setattr(slurm_handler, "STATE_PATH", tmp_path / "slurm_state.json")
    handler = slurm_handler.SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["login01"],
        base_results_dir="/lustre/fsw/tao",
    )
    job_id = "job-1"
    job_name = handler.get_job_name(job_id)
    handler._jobs[job_id] = {
        "slurm_job_id": "123",
        "failed_slurm_job_ids": [],
        "retry_count": 0,
        "job_name": job_name,
        "remote_script": "/lustre/fsw/tao/sbatch/job_job-1.sbatch",
    }
    class Result:
        def __init__(self, returncode=0, stdout="", stderr=""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_ssh(
        remote_command,
        check=True,
        timeout=slurm_handler.TIMEOUT_SECONDS,
        retry_on_timeout=True,
        retry_on_connection_failure=True,
    ):
        if remote_command.startswith("squeue"):
            return Result(
                stdout=(
                    f"123|{job_name}|RUNNING|2026-06-07T21:00:00\n"
                    f"456|{job_name}|PENDING|2026-06-07T22:00:00\n"
                )
            )
        if remote_command.startswith("sbatch"):
            assert timeout == slurm_handler.SBATCH_TIMEOUT_SECONDS
            assert retry_on_timeout is False
            assert retry_on_connection_failure is False
            raise subprocess.TimeoutExpired(remote_command, timeout)
        return Result()

    monkeypatch.setattr(handler, "_ssh", fake_ssh)
    monkeypatch.setattr(handler, "check_path_exists", lambda path: True)

    success, new_slurm_job_id, error = handler._resubmit_failed_job(
        job_id,
        failed_slurm_job_id="123",
        retry_count=0,
    )

    assert success is True
    assert error is None
    assert new_slurm_job_id == "456"
    assert handler._jobs[job_id]["slurm_job_id"] == "456"
    assert handler._jobs[job_id]["failed_slurm_job_ids"] == ["123"]


def test_sbatch_timeout_without_immediate_recovery_polls_by_name(monkeypatch, tmp_path):
    from tao_sdk.platforms.slurm import handler as slurm_handler

    monkeypatch.setattr(slurm_handler, "STATE_PATH", tmp_path / "slurm_state.json")
    handler = slurm_handler.SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["login01"],
        base_results_dir="/lustre/fsw/tao",
    )
    handler.use_sqsh = False
    job_id = "job-1"
    job_name = handler.get_job_name(job_id)
    recovery_ready = False

    class Result:
        def __init__(self, returncode=0, stdout="", stderr=""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_ssh(
        remote_command,
        check=True,
        timeout=slurm_handler.TIMEOUT_SECONDS,
        retry_on_timeout=True,
        retry_on_connection_failure=True,
    ):
        if remote_command.startswith("sbatch"):
            assert timeout == slurm_handler.SBATCH_TIMEOUT_SECONDS
            raise subprocess.TimeoutExpired(remote_command, timeout)
        if remote_command.startswith("squeue -h -u"):
            if recovery_ready:
                return Result(stdout=f"789|{job_name}|RUNNING|2026-06-07T22:00:00\n")
            return Result(stdout="")
        if remote_command.startswith("squeue --job=789"):
            return Result(stdout="RUNNING\n")
        return Result()

    monkeypatch.setattr(handler, "_ssh", fake_ssh)
    monkeypatch.setattr(handler, "_scp_text", lambda *args, **kwargs: None)
    monkeypatch.setattr(handler, "_build_slurm_script", lambda **kwargs: "#!/bin/bash\n")

    output = handler.create_job(
        image="image",
        network="",
        action="",
        job_id=job_id,
        entrypoint={"command": "/bin/bash /job.sh"},
        resource_shape="gpu.8",
    )

    assert "sbatch timed out" in output
    assert handler._jobs[job_id]["slurm_job_id"] is None
    assert "submission_unknown_since" in handler._jobs[job_id]

    recovery_ready = True
    assert handler.get_tao_job_status(job_id) == "Running"
    assert handler._jobs[job_id]["slurm_job_id"] == "789"
    assert "submission_unknown_since" not in handler._jobs[job_id]


def test_missing_slurm_id_query_failure_stays_pending_after_recovery_window(monkeypatch, tmp_path):
    from tao_sdk.platforms.slurm import handler as slurm_handler

    monkeypatch.setattr(slurm_handler, "STATE_PATH", tmp_path / "slurm_state.json")
    handler = slurm_handler.SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["login01"],
        base_results_dir="/lustre/fsw/tao",
    )
    job_id = "job-1"
    job_name = handler.get_job_name(job_id)
    handler._jobs[job_id] = {
        "slurm_job_id": None,
        "job_name": job_name,
        "submission_unknown_since": time.time() - slurm_handler.SUBMISSION_RECOVERY_SECONDS - 1,
    }

    class Result:
        returncode = 255
        stdout = ""
        stderr = "exec request failed on channel 0"

    monkeypatch.setattr(handler, "_ssh", lambda *args, **kwargs: Result())

    assert handler.get_tao_job_status(job_id) == "Pending"
    assert handler._jobs[job_id]["slurm_job_recovery_last_result"] == "query_failed"
    assert "exec request failed" in handler._jobs[job_id]["slurm_job_recovery_last_error"]


def test_missing_slurm_id_not_found_errors_after_recovery_window(monkeypatch, tmp_path):
    from tao_sdk.platforms.slurm import handler as slurm_handler

    monkeypatch.setattr(slurm_handler, "STATE_PATH", tmp_path / "slurm_state.json")
    handler = slurm_handler.SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["login01"],
        base_results_dir="/lustre/fsw/tao",
    )
    job_id = "job-1"
    job_name = handler.get_job_name(job_id)
    handler._jobs[job_id] = {
        "slurm_job_id": None,
        "job_name": job_name,
        "submission_unknown_since": time.time() - slurm_handler.SUBMISSION_RECOVERY_SECONDS - 1,
    }

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(handler, "_ssh", lambda *args, **kwargs: Result())

    assert handler.get_tao_job_status(job_id) == "Error"
    assert handler._jobs[job_id]["slurm_job_recovery_last_result"] == "not_found"


def test_sbatch_timeout_does_not_fail_over_to_second_login(monkeypatch):
    from tao_sdk.platforms.slurm import handler as slurm_handler

    handler = slurm_handler.SlurmHandler(
        slurm_user="alice",
        slurm_hostnames=["localhost", "127.0.0.1"],
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

    monkeypatch.setattr(slurm_handler.subprocess, "run", fake_run)

    with pytest.raises(subprocess.TimeoutExpired):
        handler._ssh("sbatch --export=ALL /tmp/job.sbatch", retry_on_timeout=False)

    assert len(calls) == 1
