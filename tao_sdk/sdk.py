# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TAO Execution SDK — thin wrapper over TAO Core execution functions."""

import json
import logging
import os
import uuid

from tao_sdk.handlers.registry import get_handler_class
from tao_sdk.job_store import JobStore
from tao_sdk.models import Checkpoint, CredentialError, Job, JobStatus
from tao_sdk.monitor import JobMonitor

logger = logging.getLogger(__name__)

# Credential keys recognized by the SDK.
# Platform-specific required keys are validated lazily when a handler is
# constructed (via handler.from_credentials). These optional keys are
# used by _build_cloud_metadata for S3/cloud storage.
OPTIONAL_CRED_KEYS = (
    "NGC_KEY",
    "ACCESS_KEY",
    "SECRET_KEY",
    "S3_ENDPOINT_URL",
    "S3_BUCKET_NAME",
    "CLOUD_REGION",
)
# Legacy: keep ALL_CRED_KEYS for backward compat with _load_credentials
ALL_CRED_KEYS = (
    "LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN",
) + OPTIONAL_CRED_KEYS


def load_job_config(config_file: str) -> dict:
    """Load a job configuration file.

    The job config file is a JSON file specifying dataset URIs, model,
    image, and other job parameters. Credentials should go in a separate
    secrets.json file.

    Example job_config.json::

        {
            "network_arch": "clip",
            "action": "train",
            "image": "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt",
            "train_dataset_uri": "s3://bucket/clip/train",
            "eval_dataset_uri": "s3://bucket/clip/val",
            "base_checkpoint": "",
            "backend_details": {
                "backend_type": "lepton",
                "resource_shape": "gpu.a100-80gb.8"
            },
            "spec_overrides": {
                "train": {"num_epochs": 20}
            }
        }

    Args:
        config_file: Path to the JSON config file.

    Returns:
        Dict with job parameters.
    """
    try:
        with open(config_file) as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError("Job config file must contain a JSON object")
        logger.info("Loaded job config from %s", config_file)
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Job config file not found: {config_file}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in job config file {config_file}: {e}")


_AUTO_DISCOVER_FILENAME = "secrets.json"


def _load_credentials(creds_file: str = None) -> dict:
    """Load credentials from file + env vars.

    Discovery order for the credentials file:
        1. Explicit ``creds_file`` argument
        2. ``TAONEXT_CREDS_FILE`` environment variable
        3. ``secrets.json`` in the current working directory (auto-discovery)

    Priority (highest wins) for individual credential values:
        1. Environment variables
        2. Credentials file

    Args:
        creds_file: Explicit path to a JSON credentials file.

    Returns:
        Dict of credential key → value for all recognized keys that have a value.
    """
    creds: dict[str, str] = {}

    # --- Layer 1: credentials file ---
    path = creds_file or os.environ.get("TAONEXT_CREDS_FILE")
    if not path and os.path.isfile(_AUTO_DISCOVER_FILENAME):
        path = _AUTO_DISCOVER_FILENAME
        logger.info("Auto-discovered credentials file: %s", path)
    if path:
        try:
            with open(path) as f:
                content = f.read().strip()
            if not content:
                logger.debug("Credentials file %s is empty — skipping", path)
            else:
                file_creds = json.loads(content)
                if not isinstance(file_creds, dict):
                    raise ValueError("Credentials file must contain a JSON object")
                # Load all non-empty string values from the file.
                # Model-specific credentials (HF_TOKEN, WANDB_API_KEY, etc.)
                # are defined in skill files and resolved at runtime.
                for key, value in file_creds.items():
                    if value and isinstance(value, str):
                        creds[key] = value
                logger.info("Loaded credentials from %s", path)
        except FileNotFoundError:
            if creds_file or os.environ.get("TAONEXT_CREDS_FILE"):
                # Explicit path was given — that's an error
                raise CredentialError(f"Credentials file not found: {path}")
            # Auto-discovered path doesn't exist — silently skip
        except json.JSONDecodeError as e:
            raise CredentialError(f"Invalid JSON in credentials file {path}: {e}")

    # --- Layer 2: env vars override ---
    for key in ALL_CRED_KEYS:
        env_val = os.environ.get(key)
        if env_val:
            creds[key] = env_val

    return creds


# ---------------------------------------------------------------------------
# Main SDK class
# ---------------------------------------------------------------------------

class TaoExecutionSDK:
    """Thin SDK for launching and monitoring TAO training jobs.

    Wraps TAO Core execution handlers directly — no HTTP, no Flask, no MongoDB.
    """

    def __init__(self, workspace_id: str = None, auth_token: str = None,
                 creds_file: str = None, poll_interval: int = 30,
                 epoch_milestone_interval: int = 10,
                 state_file: str = "tao_session_state.json"):
        """Initialize the SDK.

        Credentials are resolved in priority order (highest wins):
            1. Constructor args (workspace_id, auth_token)
            2. Environment variables
            3. Credentials file (creds_file param or TAONEXT_CREDS_FILE env var)

        Platform-specific credential validation happens lazily when a
        handler is first constructed (not at SDK init time).

        Args:
            workspace_id: Workspace ID override (platform-specific).
            auth_token: Auth token override (platform-specific).
            creds_file: Path to a JSON credentials file. Alternatively set
                TAONEXT_CREDS_FILE env var.
            poll_interval: Seconds between status polls for monitored jobs.
            epoch_milestone_interval: Fire on_epoch_milestone hook every N epochs.
            state_file: Path to the JSON state file for job persistence.
        """
        # Load credentials: file first, env vars override, constructor args win
        self._creds = _load_credentials(creds_file)

        # Apply explicit constructor overrides into the creds dict
        if workspace_id:
            self._creds["LEPTON_WORKSPACE_ID"] = workspace_id
        if auth_token:
            self._creds["LEPTON_AUTH_TOKEN"] = auth_token

        # Backward compat: expose workspace_id for planner/agent_runner
        self._workspace_id = self._creds.get("LEPTON_WORKSPACE_ID", "")

        # Handlers are constructed lazily via _get_handler()
        self._handlers: dict[str, object] = {}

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

    # -------------------------------------------------------------------
    # Backend factory
    # -------------------------------------------------------------------

    def _get_handler(self, backend_type: str):
        """Return the appropriate SDK handler for the given backend.

        Handlers are constructed lazily on first use via the handler
        registry (entry points or fallback imports).
        """
        if backend_type not in self._handlers:
            cls = get_handler_class(backend_type)
            self._handlers[backend_type] = cls.from_credentials(self._creds)
        return self._handlers[backend_type]

    def get_volumes(self, node_group_id: str | None = None,
                    backend_type: str = "lepton") -> list[dict]:
        """Query available NFS/Lustre volumes from the compute backend.

        Returns list of dicts with name, from_path, type.
        """
        handler = self._get_handler(backend_type)
        return handler.get_volumes(node_group_id)

    def get_storage_permissions(
        self, volume_name: str, node_group_id: str,
        backend_type: str = "lepton",
    ) -> list[dict]:
        """Query storage permissions for a volume on a node group.

        Returns list of dicts with path_prefix, allowed_users, nodegroup_id.
        """
        handler = self._get_handler(backend_type)
        return handler.get_storage_permissions(volume_name, node_group_id)

    # -------------------------------------------------------------------
    # Skill Discovery
    # -------------------------------------------------------------------

    def list_skills(self) -> list[dict]:
        """Return a lightweight skill catalog for agent discovery.

        Each entry contains name, layer, description, actions, tags,
        and the filesystem path where the skill's config.json and .md
        live. The agent reads those files directly when it needs full
        detail — no extra SDK call needed.

        Call this at session start to load the catalog into context.
        Call again if the skill bank changes or the agent needs to refresh.

        Returns:
            List of skill summary dicts sorted by layer then name.
        """
        from tao_sdk.planner import SkillBank
        skill_bank = SkillBank()
        return skill_bank.get_catalog()

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def create_job(self, network_arch: str, workspace_id: str = "",
                   train_dataset_uri: str = "", eval_dataset_uri: str = "",
                   base_checkpoint: str = "", action: str = "train",
                   specs: dict = None, backend_details: dict = None,
                   hooks: dict = None, image: str = None,
                   data_format: str = None,
                   docker_env_vars: dict = None,
                   script_runner: dict = None,
                   job_id: str = None,
                   plan_id: str = "", step_id: int = 0) -> Job:
        """Create and submit a TAO job.

        Args:
            network_arch: Model architecture name (e.g., 'nvdinov2', 'clip').
            workspace_id: Workspace identifier for output artifact storage.
            train_dataset_uri: URI of the training dataset.
            eval_dataset_uri: URI of the evaluation dataset.
            base_checkpoint: Pretrained checkpoint path/URI.
            action: TAO action ('train', 'eval', 'export', etc.).
            specs: Training spec dict (from get_default_specs + overrides).
            backend_details: Dict with 'backend_type' and platform-specific params.
            hooks: Dict of callbacks: on_complete, on_error, on_epoch_milestone.
            image: Docker image override. If provided, skips automatic image
                resolution from network config. Use this when you need a specific
                container version (e.g., 'nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt').
            data_format: Dataset format name for resolving media paths from
                path_from_format configs (e.g., 'llava' for video datasets).
                If None, uses the '*' wildcard fallback.
            docker_env_vars: Dict of environment variables to pass to the
                container. These are set via os.environ.update() inside the
                container_handler. Use for HF_TOKEN, WANDB_API_KEY, etc.

        Returns:
            Job object with .id attribute.
        """
        backend_details = backend_details or {}
        backend_type = backend_details.get("backend_type", "lepton")
        handler = self._get_handler(backend_type)

        job_id = job_id or str(uuid.uuid4())
        if not image:
            raise ValueError(
                f"No image provided for '{network_arch}'. "
                f"Set container_image in the model skill's config.json."
            )
        resolved_image = image

        # Network/action names pass through as-is from skill config.
        ms_network, ms_action = network_arch, action

        cloud_metadata = self._build_cloud_metadata(
            workspace_id, train_dataset_uri, eval_dataset_uri, base_checkpoint,
            self._creds,
        )

        # Auto-inject container env vars from SDK credentials.
        # Maps credential keys to the env var names containers expect.
        _CRED_TO_ENV = {
            "ACCESS_KEY": "AWS_ACCESS_KEY_ID",
            "SECRET_KEY": "AWS_SECRET_ACCESS_KEY",
            "S3_ENDPOINT_URL": "AWS_ENDPOINT_URL",
            "HF_TOKEN": "HF_TOKEN",
            "NGC_KEY": "NGC_KEY",
        }
        if docker_env_vars is None:
            docker_env_vars = {}
        for cred_key, env_key in _CRED_TO_ENV.items():
            val = self._creds.get(cred_key, os.environ.get(cred_key, ""))
            if val and env_key not in docker_env_vars:
                docker_env_vars[env_key] = val

        # Compute results_dir and local equivalent for the store
        bucket = self._creds.get("S3_BUCKET_NAME", "")
        results_dir = f"s3://{bucket}/results/{job_id}" if bucket else ""
        local_results_dir = ""
        if results_dir and "://" in results_dir:
            after_proto = results_dir.split("://", 1)[1]
            local_results_dir = "/" + after_proto.split("/", 1)[1] if "/" in after_proto else ""

        # Register job in the store
        self._store.create_job(
            job_id=job_id, network_arch=network_arch, action=action,
            workspace_id=workspace_id, backend_type=backend_type,
            results_dir=results_dir, local_results_dir=local_results_dir,
            base_checkpoint=base_checkpoint,
            plan_id=plan_id, step_id=step_id,
        )

        # Agent passes fully resolved specs — no injection needed.
        # Set results_dir in specs if not already present.
        final_specs = dict(specs or {})
        if results_dir and not final_specs.get("results_dir"):
            final_specs["results_dir"] = results_dir

        resource_shape = backend_details.get("resource_shape")
        dedicated_node_group = backend_details.get("dedicated_node_group")
        num_nodes = backend_details.get("num_nodes", 1)
        entrypoint = backend_details.get("entrypoint")
        mounts = backend_details.get("mounts")

        # Build entrypoint from script_runner config if provided.
        # The agent passes a script_runner dict with command, inputs, outputs.
        # The SDK inlines script_runner.py into a heredoc for the container.
        if not entrypoint and script_runner:
            from tao_sdk.entrypoint import build_script_runner_entrypoint
            mount_path, auto_mounts = handler.get_mount_objects()
            if auto_mounts and not mounts:
                mounts = auto_mounts
                backend_details["mounts"] = mounts
            entrypoint = build_script_runner_entrypoint(
                script_runner, final_specs, job_id, mount_path,
            )

        if not entrypoint:
            raise ValueError(
                "No entrypoint or script_runner provided. Pass script_runner={'command': ...} "
                "with the skill's action command, or provide a pre-built entrypoint in backend_details."
            )

        # Auto-resolve resource shape if not explicitly set.
        if not resource_shape:
            step_type = backend_details.get("step_type", "gpu")
            if step_type == "cpu":
                cpu_preference = backend_details.get("cpu_shape_preference")
                resource_shape, dedicated_node_group = handler.resolve_cpu_shape(
                    dedicated_node_group, preference=cpu_preference
                )
            else:
                num_gpus = backend_details.get("num_gpus", 1)
                resource_shape, dedicated_node_group = handler.resolve_resource_shape(
                    num_gpus, dedicated_node_group
                )

        logger.info("Creating job %s: %s/%s on %s (shape=%s, node_group=%s)",
                     job_id, network_arch, action, backend_type,
                     resource_shape, dedicated_node_group)

        handler.create_job(
            image=resolved_image,
            network=ms_network,
            action=ms_action,
            cloud_metadata=cloud_metadata,
            specs=final_specs,
            job_id=job_id,
            docker_env_vars=docker_env_vars or {},
            resource_shape=resource_shape,
            dedicated_node_group=dedicated_node_group,
            num_nodes=num_nodes,
            entrypoint=entrypoint,
            mounts=mounts,
            allowed_nodes=backend_details.get("allowed_nodes"),
        )

        backend_job_id = handler.get_job_name(job_id)
        job = Job(
            id=job_id,
            network_arch=network_arch,
            action=action,
            workspace_id=workspace_id,
            backend_type=backend_type,
            backend_job_id=backend_job_id,
            results_dir=results_dir,
            local_results_dir=local_results_dir,
            base_checkpoint=base_checkpoint,
        )
        self._jobs[job_id] = job

        # Update the pre-registered store entry with backend details and final specs
        self._store.create_job(
            job_id=job_id, network_arch=network_arch, action=action,
            workspace_id=workspace_id, backend_type=backend_type,
            backend_job_id=backend_job_id, image=resolved_image,
            specs=final_specs, results_dir=results_dir,
            local_results_dir=local_results_dir, base_checkpoint=base_checkpoint,
            plan_id=plan_id, step_id=step_id,
            created_at=job.created_at,
        )

        if hooks:
            self._monitor.watch(job, hooks, handler)

        logger.info("Job %s submitted (backend ID: %s)", job_id, backend_job_id)
        return job

    def get_job_status(self, job_id: str) -> JobStatus:
        """Query current status of a job and persist it to the store."""
        job = self._jobs.get(job_id)
        if not job:
            job = self._load_job_from_store(job_id)
        if not job:
            return JobStatus(job_id=job_id, status="Unknown", message="Job not found in SDK")

        handler = self._get_handler(job.backend_type)
        raw = handler.get_tao_job_status(job_id)
        status = handler.normalize_status(raw)
        message = handler.get_job_message(job_id) if hasattr(handler, 'get_job_message') else ""
        job.status = status

        self._store.update_job_status(job_id, status)

        return JobStatus(job_id=job_id, status=status, message=message)

    def _load_job_from_store(self, job_id: str):
        """Try to reload a job from the SQLite store.

        Handles the case where a job was created by agent_runner in a
        separate process and the in-memory _jobs dict doesn't have it.
        """
        entry = self._store.get_job(job_id)
        if not entry:
            return None
        job = Job(
            id=entry["job_id"],
            network_arch=entry.get("network_arch", ""),
            action=entry.get("action", ""),
            workspace_id=entry.get("workspace_id", ""),
            backend_type=entry.get("backend_type", "lepton"),
            status=entry.get("status", "Unknown"),
            created_at=entry.get("created_at", ""),
            backend_job_id=entry.get("backend_job_id", ""),
            results_dir=entry.get("results_dir", ""),
            local_results_dir=entry.get("local_results_dir", ""),
            base_checkpoint=entry.get("base_checkpoint", ""),
            parent_job_id=entry.get("parent_job_id", ""),
        )
        self._jobs[job_id] = job
        return job

    def get_job_logs(self, job_id: str, tail: int = None) -> str:
        """Fetch job logs.

        Args:
            job_id: Job identifier.
            tail: Return only the last N lines.

        Returns:
            Log text string, or empty string if unavailable.
        """
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            return ""
        handler = self._get_handler(job.backend_type)
        logs = handler.get_job_logs(job_id, tail_lines=tail)
        return logs or ""

    def get_job_replicas(self, job_id: str) -> list[dict]:
        """Get replica-level status for a job.

        Returns detailed info about each replica including node assignment,
        image pull progress, readiness issues, and resource usage. Useful
        during job startup to diagnose image pull failures or unhealthy nodes.

        Args:
            job_id: Job identifier.

        Returns:
            List of replica dicts, or empty list if unavailable.
        """
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            return []
        handler = self._get_handler(job.backend_type)
        if hasattr(handler, "get_job_replicas"):
            return handler.get_job_replicas(job_id)
        return []

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running job.

        Returns:
            True if cancellation succeeded.
        """
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            logger.warning("cancel_job: job %s not found", job_id)
            return False

        handler = self._get_handler(job.backend_type)
        success = handler.cancel_job(job_id)

        if success:
            job.status = "Canceled"
            self._monitor.unwatch(job_id)
        return success

    def get_job(self, job_id: str) -> dict | None:
        """Get full job metadata.

        Returns dict with: job_id, network_arch, action, workspace_id,
        backend_type, backend_job_id, status, image, specs, results_dir,
        local_results_dir, base_checkpoint, parent_job_id, last_epoch,
        created_at, updated_at. Returns None if not found.
        """
        return self._store.get_job(job_id)

    def list_jobs(
        self,
        network_arch: str = None,
        action: str = None,
        status: str = None,
        limit: int = None,
    ) -> list[dict]:
        """List jobs with optional filters, newest first.

        Args:
            network_arch: Filter by model (e.g., "cosmos-rl").
            action: Filter by action (e.g., "evaluate", "train").
            status: Filter by status (e.g., "Complete", "Running").
            limit: Max number of results.
        """
        return self._store.list_jobs(
            network_arch=network_arch, action=action,
            status=status, limit=limit,
        )

    def get_job_results_dir(self, job_id: str) -> str:
        """Get the S3 results directory for a job.

        Convenience method for downstream steps that need to read
        outputs from a previous job (e.g., gap analysis reading eval results).
        """
        entry = self._store.get_job(job_id)
        return entry.get("results_dir", "") if entry else ""

    def check_path(self, remote_path: str) -> bool:
        """Check if a path exists on cloud storage (S3).

        Uses SDK credentials — the agent never handles credentials directly.
        Only works for cloud storage (s3://) — cannot check Lustre/NFS paths
        as those are only accessible from inside containers.

        Args:
            remote_path: S3 URI (e.g., s3://bucket/path/file.json)

        Returns:
            True if the path exists (file or directory).
        """
        try:
            import fsspec
            fs = self._get_fs()
            path = remote_path.split("://", 1)[1] if "://" in remote_path else remote_path
            return fs.exists(path)
        except Exception as e:
            logger.warning("check_path failed for %s: %s", remote_path, e)
            return False

    def list_path(self, remote_path: str) -> list[str]:
        """List files at a path on cloud storage (S3).

        Uses SDK credentials — the agent never handles credentials directly.
        Only works for cloud storage (s3://) — cannot list Lustre/NFS paths
        as those are only accessible from inside containers.

        Args:
            remote_path: S3 URI (e.g., s3://bucket/dataset/)

        Returns:
            List of filenames (not full paths) at the given path.
        """
        try:
            fs = self._get_fs()
            path = remote_path.split("://", 1)[1] if "://" in remote_path else remote_path
            path = path.rstrip("/")
            entries = fs.ls(path)
            return [e.split("/")[-1] for e in entries]
        except Exception as e:
            logger.warning("list_path failed for %s: %s", remote_path, e)
            return []

    def _get_fs(self):
        """Get an authenticated fsspec filesystem for S3."""
        import fsspec
        storage_opts = {}
        if self._creds.get("ACCESS_KEY"):
            storage_opts["key"] = self._creds["ACCESS_KEY"]
        if self._creds.get("SECRET_KEY"):
            storage_opts["secret"] = self._creds["SECRET_KEY"]
        if self._creds.get("S3_ENDPOINT_URL"):
            storage_opts["client_kwargs"] = {"endpoint_url": self._creds["S3_ENDPOINT_URL"]}
        return fsspec.filesystem("s3", **storage_opts)

    def get_failure_analysis(self, job_id: str) -> dict | None:
        """Get failure analysis for a failed job.

        Returns dict with:
            err_class: Error classification (e.g., "ERR_PROGRAM")
            suggestion: Human-readable fix suggestion
            job_failure_by_node_event: List of node events (OOM, GPU errors)
            log_streams: Relevant log snippets with error context

        Returns None if the job hasn't failed or analysis is unavailable.
        """
        job = self._jobs.get(job_id) or self._load_job_from_store(job_id)
        if not job:
            return None
        handler = self._get_handler(job.backend_type)
        if hasattr(handler, "get_failure_analysis"):
            return handler.get_failure_analysis(job_id)
        return None

    def get_checkpoints(self, job_id: str) -> list[Checkpoint]:
        """List checkpoints for a job.

        Note: v1 stub — full implementation requires cloud storage listing.
        """
        logger.info("get_checkpoints is a v1 stub — returns empty list")
        return []

    def get_available_instances(self, backend_type: str = "lepton") -> dict:
        """Query available GPU instances from the backend.

        Returns:
            Dict of platform_id -> instance info. Each entry contains:
                cluster, gpu_type (resource_shape), instance_type,
                gpu_count, cpu_cores, system_memory, gpu_memory, backend_type.
        """
        handler = self._get_handler(backend_type)
        return handler.get_available_instances()

    # -------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------

    @staticmethod
    def _build_cloud_metadata(workspace_id: str, train_dataset_uri: str,
                              eval_dataset_uri: str, base_checkpoint: str,
                              creds: dict = None) -> dict:
        """Build the CLOUD_METADATA dict for the container environment.

        The container expects a nested structure:
            { "<cloud_type>": { "<bucket_name>": { creds... } } }

        This is what get_cloud_storage_class_object() reads at line 871 of
        cloud_handlers/utils.py: cloud_data[csp_provider][bucket_name].
        """
        creds = creds or {}
        bucket_name = creds.get("S3_BUCKET_NAME", "")

        # Determine cloud type from dataset URIs
        # URI format: lepton://bucket/path or s3://bucket/path
        cloud_type = "aws"  # default for Lepton platform (S3-compatible)
        for uri in (train_dataset_uri, eval_dataset_uri):
            if uri:
                proto = uri.split("://")[0] if "://" in uri else ""
                if proto in ("aws", "s3"):
                    cloud_type = "aws"
                elif proto == "lepton":
                    cloud_type = "lepton"
                elif proto == "azure":
                    cloud_type = "azure"
                break

        cred_entry = {
            "cloud_region": creds.get("CLOUD_REGION", ""),
            "access_key": creds.get("ACCESS_KEY", ""),
            "account_name": "",
            "secret_key": creds.get("SECRET_KEY", ""),
            "endpoint_url": creds.get("S3_ENDPOINT_URL", ""),
        }

        cloud_metadata = {}
        if bucket_name:
            cloud_metadata[cloud_type] = {bucket_name: cred_entry}

        return cloud_metadata
