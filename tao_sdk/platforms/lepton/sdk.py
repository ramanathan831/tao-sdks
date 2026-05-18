# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lepton platform SDK for TAO.

Submits and monitors GPU training jobs on DGX Cloud Lepton.
Credentials come from environment variables only — no secrets.json.

Usage::

    from tao_sdk.platforms.lepton import LeptonSDK
    sdk = LeptonSDK()  # reads LEPTON_WORKSPACE_ID, LEPTON_AUTH_TOKEN from env
    job = sdk.create_job(
        image='nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt',
        command='visual_changenet train -e /tmp/spec.yaml',
        gpu_count=8,
        inputs={'/data/train.csv': 's3://bucket/data/train.csv'},
        outputs=['/results/'],
    )
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from tao_sdk.platforms.lepton.handler import LeptonHandler
from tao_sdk.job_store import JobStore
from tao_sdk.models import Checkpoint, CredentialError, Job, JobStatus
from tao_sdk.monitor import JobMonitor

logger = logging.getLogger(__name__)


class LeptonSDK:
    """SDK for running jobs on DGX Cloud Lepton.

    Reads credentials from environment variables:
        - LEPTON_WORKSPACE_ID (required)
        - LEPTON_AUTH_TOKEN (required)
        - S3_BUCKET_NAME, ACCESS_KEY, SECRET_KEY, S3_ENDPOINT_URL (for S3 I/O)
        - NGC_KEY, HF_TOKEN (passed to containers)
    """

    def __init__(
        self,
        poll_interval: int = 30,
        epoch_milestone_interval: int = 10,
        state_file: str = "tao_session_state.json",
    ):
        # Platform credentials from env vars only
        self._workspace_id = os.environ.get("LEPTON_WORKSPACE_ID", "")
        self._auth_token = os.environ.get("LEPTON_AUTH_TOKEN", "")
        if not self._workspace_id:
            raise CredentialError(
                "Missing LEPTON_WORKSPACE_ID environment variable.\n"
                "Set it before using LeptonSDK."
            )
        if not self._auth_token:
            raise CredentialError(
                "Missing LEPTON_AUTH_TOKEN environment variable.\n"
                "Set it before using LeptonSDK."
            )

        self._handler = LeptonHandler(
            self._workspace_id, self._auth_token,
            creds=self._get_creds_from_env(),
        )

        db_path = state_file.replace(".json", ".db") if state_file.endswith(".json") else state_file + ".db"
        self._store = JobStore(db_path=db_path)
        self._monitor = JobMonitor(
            poll_interval=poll_interval,
            epoch_milestone_interval=epoch_milestone_interval,
            state_file=state_file,
            store=self._store,
        )
        self._monitor.start()
        self._jobs: dict[str, Job] = {}

    @staticmethod
    def _get_creds_from_env() -> dict:
        """Collect all recognized credentials from env vars."""
        keys = (
            "LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN",
            "NGC_KEY", "ACCESS_KEY", "SECRET_KEY",
            "S3_ENDPOINT_URL", "S3_BUCKET_NAME", "CLOUD_REGION",
            "HF_TOKEN",
        )
        return {k: os.environ[k] for k in keys if k in os.environ}

    def _results_root_prefix(self) -> str | None:
        """Mount-based prefix injected as ``TAO_RESULTS_ROOT`` in the container.

        Returns the mount path (e.g. ``/mnt/my-volume/results``) when a
        workspace volume is attached, otherwise ``None`` — script_runner
        falls back to ``s3://$S3_BUCKET_NAME/results/<job_id>`` for upload.
        """
        try:
            mount_path, _ = self._handler.get_mount_objects()
        except Exception as e:
            logger.warning("Could not detect Lepton mounts: %s", e)
            return None
        if mount_path:
            return f"{mount_path.rstrip('/')}/results"
        return None

    # ------------------------------------------------------------------
    # Job submission
    # ------------------------------------------------------------------

    def create_job(
        self,
        image: str,
        command: str,
        gpu_count: int = 1,
        env_vars: dict | None = None,
        hooks: dict | None = None,
        # Lepton-specific:
        resource_shape: str | None = None,
        dedicated_node_group: str | None = None,
        num_nodes: int = 1,
        mounts: list | None = None,
    ) -> Job:
        """Submit a job to Lepton.

        The agent constructs ``command`` itself — typically by calling
        ``tao_sdk.script_runner.build_entrypoint(...)`` first to inline the
        in-container runtime + S3/HF/NGC download + spec rewriting + output
        upload, then passing the resulting command string here.

        Args:
            image: Container image URI.
            command: Full shell command. Runs directly inside the container
                shell as-is — the SDK does not wrap it. Use ``build_entrypoint``
                to bake S3 I/O / spec rewriting into the command.
            gpu_count: Number of GPUs. Auto-resolved to resource shape.
            env_vars: Additional container env vars. S3/NGC/HF credentials
                are auto-injected from os.environ.
            hooks: Callbacks: on_complete, on_error, on_epoch_milestone.
            resource_shape: Optional explicit Lepton resource-shape ID
                (e.g., ``"gpu.8xh100-sxm"``). When set, skips the
                auto-resolution from ``gpu_count`` via the Lepton API.
                Use ``sdk.list_resource_shapes()`` to discover valid IDs
                for the workspace.
            dedicated_node_group: Lepton node group for GPU allocation.
            num_nodes: Number of nodes for distributed training.
            mounts: Pre-built mount objects for NFS/Lustre.
        """
        job_id = str(uuid.uuid4())

        # Results dir for SDK / store metadata only (no S3 wrapping happens
        # here — if the agent wants S3 I/O they call build_entrypoint).
        bucket = os.environ.get("S3_BUCKET_NAME", "")
        results_dir = f"s3://{bucket}/results/{job_id}" if bucket else ""

        # Build container env vars — auto-inject credentials + script_runner contract.
        container_env = dict(env_vars or {})
        _CRED_TO_ENV = {
            "ACCESS_KEY": "AWS_ACCESS_KEY_ID",
            "SECRET_KEY": "AWS_SECRET_ACCESS_KEY",
            "S3_ENDPOINT_URL": "AWS_ENDPOINT_URL",
            "S3_BUCKET_NAME": "S3_BUCKET_NAME",     # script_runner cloud fallback
            "HF_TOKEN": "HF_TOKEN",
            "NGC_KEY": "NGC_KEY",
        }
        for cred_key, env_key in _CRED_TO_ENV.items():
            val = os.environ.get(cred_key, "")
            if val and env_key not in container_env:
                container_env[env_key] = val

        # script_runner contract: job_id (always) + mount-based results root (optional).
        container_env["TAO_JOB_ID"] = job_id
        prefix = self._results_root_prefix()
        if prefix:
            container_env["TAO_RESULTS_ROOT"] = prefix

        # Build cloud_metadata for container S3 access
        cloud_metadata = self._build_cloud_metadata()

        # Resource shape: explicit passthrough wins; otherwise auto-resolve
        # from gpu_count via Lepton's API.
        if resource_shape:
            resolved_node_group = dedicated_node_group
        else:
            resource_shape, resolved_node_group = self._handler.resolve_resource_shape(
                gpu_count, dedicated_node_group,
            )

        # Auto-detect mounts if not provided
        if not mounts:
            _mount_path, auto_mounts = self._handler.get_mount_objects()
            if auto_mounts:
                mounts = auto_mounts

        # Build entrypoint — agent's command runs as-is.
        entrypoint = {"command": command, "args_template": ""}

        # Store job
        self._store.create_job(
            job_id=job_id, network_arch="", action="",
            workspace_id=self._workspace_id, backend_type="lepton",
            results_dir=results_dir,
        )

        # Submit to handler
        self._handler.create_job(
            image=image,
            network="",
            action="",
            cloud_metadata=cloud_metadata,
            specs={},
            job_id=job_id,
            docker_env_vars=container_env,
            resource_shape=resource_shape,
            dedicated_node_group=resolved_node_group,
            num_nodes=num_nodes,
            num_gpus_per_node=gpu_count,    # for the multi-node NUM_GPU_PER_NODE env var
            entrypoint=entrypoint,
            mounts=mounts,
        )

        backend_job_id = self._handler.get_job_name(job_id)
        job = Job(
            id=job_id,
            network_arch="",
            action="",
            workspace_id=self._workspace_id,
            backend_type="lepton",
            backend_job_id=backend_job_id,
            results_dir=results_dir,
        )
        self._jobs[job_id] = job

        # Update store with backend details
        self._store.create_job(
            job_id=job_id, network_arch="", action="",
            workspace_id=self._workspace_id, backend_type="lepton",
            backend_job_id=backend_job_id, image=image,
            results_dir=results_dir,
        )

        if hooks:
            self._monitor.watch(job, hooks, self._handler)

        logger.info("Job %s submitted (backend: %s, results: %s)",
                     job_id, backend_job_id, results_dir)
        return job

    # ------------------------------------------------------------------
    # Job monitoring
    # ------------------------------------------------------------------

    def get_job_status(self, job_id: str) -> JobStatus:
        """Get current job status."""
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            return JobStatus(job_id=job_id, status="Unknown", message="Job not found")

        raw = self._handler.get_tao_job_status(job_id)
        status = self._handler.normalize_status(raw)
        message = self._handler.get_job_message(job_id)

        job.status = status
        self._store.update_job_status(job_id, status)

        return JobStatus(job_id=job_id, status=status, message=message)

    def get_job_logs(self, job_id: str, tail: int | None = None) -> str:
        """Fetch job logs."""
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            return ""
        logs = self._handler.get_job_logs(job_id, tail_lines=tail)
        return logs or ""

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running job."""
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            return False
        success = self._handler.cancel_job(job_id)
        if success:
            job.status = "Canceled"
            self._monitor.unwatch(job_id)
        return success

    def get_failure_analysis(self, job_id: str) -> dict | None:
        """Get failure analysis for a failed job."""
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            return None
        if hasattr(self._handler, "get_failure_analysis"):
            return self._handler.get_failure_analysis(job_id)
        return None

    def get_job_replicas(self, job_id: str) -> list[dict]:
        """Get replica-level status (startup diagnostics)."""
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            return []
        if hasattr(self._handler, "get_job_replicas"):
            return self._handler.get_job_replicas(job_id)
        return []

    def get_job_results_dir(self, job_id: str) -> str:
        """Get the S3 results directory for a job."""
        entry = self._store.get_job(job_id)
        return entry.get("results_dir", "") if entry else ""

    def get_job(self, job_id: str) -> dict | None:
        """Read a job's record from the persistent store."""
        return self._store.get_job(job_id)

    def list_jobs(self, status: str | None = None) -> list[dict]:
        """List all jobs in the persistent store, optionally filtered by status."""
        return self._store.list_jobs(status=status)

    def get_checkpoints(self, job_id: str) -> list[str]:
        """List checkpoint files in the job's results dir.

        Returns filenames (relative to ``results_dir``) filtered by typical
        checkpoint extensions. Empty list when the job has no results dir
        or the listing fails.
        """
        results = self.get_job_results_dir(job_id)
        if not results:
            return []
        try:
            files = self.list_path(results)
        except Exception:
            return []
        exts = (".pth", ".tlt", ".hdf5", ".pt", ".ckpt", ".engine", ".onnx", ".trt")
        return [f for f in files if f.lower().endswith(exts)]

    # ------------------------------------------------------------------
    # Lepton-specific introspection (restored from the pre-refactor SDK)
    # ------------------------------------------------------------------

    def list_resource_shapes(self) -> dict:
        """List GPU resource shapes available in this workspace.

        Returns the dict shape from ``LeptonHandler.get_available_instances()``:
        ``{platform_id: {cluster, gpu_type, gpu_count, ...}}``.
        """
        return self._handler.get_available_instances()

    def get_volumes(self, node_group_id: str | None = None) -> list[dict]:
        """List NFS / Lustre volumes available on the node group."""
        return self._handler.get_volumes(node_group_id)

    def get_storage_permissions(
        self, volume_name: str, node_group_id: str | None = None,
    ) -> list[str]:
        """Return allowed path prefixes for a named volume on the node group."""
        return self._handler.get_storage_permissions(volume_name, node_group_id)

    # ------------------------------------------------------------------
    # Dataset utilities
    # ------------------------------------------------------------------

    def check_path(self, remote_path: str) -> bool:
        """Check if a path exists on S3."""
        try:
            fs = self._get_fs()
            path = remote_path.split("://", 1)[1] if "://" in remote_path else remote_path
            return fs.exists(path)
        except Exception as e:
            logger.warning("check_path failed for %s: %s", remote_path, e)
            return False

    def list_path(self, remote_path: str) -> list[str]:
        """List files at a path on S3."""
        try:
            fs = self._get_fs()
            path = remote_path.split("://", 1)[1] if "://" in remote_path else remote_path
            path = path.rstrip("/")
            entries = fs.ls(path)
            return [e.split("/")[-1] for e in entries]
        except Exception as e:
            logger.warning("list_path failed for %s: %s", remote_path, e)
            return []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_job_from_store(self, job_id: str):
        """Reload a job from SQLite store."""
        entry = self._store.get_job(job_id)
        if not entry:
            return None
        job = Job(
            id=entry["job_id"],
            network_arch=entry.get("network_arch", ""),
            action=entry.get("action", ""),
            workspace_id=entry.get("workspace_id", ""),
            backend_type="lepton",
            status=entry.get("status", "Unknown"),
            created_at=entry.get("created_at", ""),
            backend_job_id=entry.get("backend_job_id", ""),
            results_dir=entry.get("results_dir", ""),
        )
        self._jobs[job_id] = job
        return job

    def _get_fs(self):
        """Get an authenticated fsspec filesystem for S3."""
        import fsspec
        storage_opts = {}
        ak = os.environ.get("ACCESS_KEY", "")
        sk = os.environ.get("SECRET_KEY", "")
        ep = os.environ.get("S3_ENDPOINT_URL", "")
        if ak:
            storage_opts["key"] = ak
        if sk:
            storage_opts["secret"] = sk
        if ep:
            storage_opts["client_kwargs"] = {"endpoint_url": ep}
        return fsspec.filesystem("s3", **storage_opts)

    def _build_cloud_metadata(self) -> dict:
        """Build CLOUD_METADATA dict from env vars for container S3 access."""
        bucket = os.environ.get("S3_BUCKET_NAME", "")
        cloud_metadata = {
            "aws": {
                bucket: {
                    "cloud_region": os.environ.get("CLOUD_REGION", ""),
                    "access_key": os.environ.get("ACCESS_KEY", ""),
                    "secret_key": os.environ.get("SECRET_KEY", ""),
                    "endpoint_url": os.environ.get("S3_ENDPOINT_URL", ""),
                }
            }
        }
        return cloud_metadata
