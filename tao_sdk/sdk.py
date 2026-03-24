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

from nvidia_tao_core.microservices.handlers.docker_images import (
    DOCKER_IMAGE_MAPPER,
    DOCKER_IMAGE_VERSION,
)
from nvidia_tao_core.microservices.handlers.execution_handlers.lepton_handler import (
    LeptonHandler,
)
from nvidia_tao_core.microservices.utils.core_utils import (
    get_microservices_network_and_action,
    read_network_config,
)
from nvidia_tao_core.scripts.generate_schema import generate_schema

from tao_sdk.models import Checkpoint, CredentialError, Job, JobStatus
from tao_sdk.monitor import JobMonitor

logger = logging.getLogger(__name__)

# Credential keys recognized by the SDK.
# Required keys must be present (from file, env var, or constructor arg).
# Optional keys are used if available.
REQUIRED_CRED_KEYS = ("LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN")
OPTIONAL_CRED_KEYS = (
    "NGC_KEY",
    "ACCESS_KEY",
    "SECRET_KEY",
    "S3_ENDPOINT_URL",
    "S3_BUCKET_NAME",
    "CLOUD_REGION",
)
ALL_CRED_KEYS = REQUIRED_CRED_KEYS + OPTIONAL_CRED_KEYS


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
                for key in ALL_CRED_KEYS:
                    if key in file_creds and file_creds[key]:
                        creds[key] = str(file_creds[key])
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
# Handler subclasses — isolate TAO Core handlers from MongoDB/K8s deps
# ---------------------------------------------------------------------------

class _SDKLeptonHandler(LeptonHandler):
    """LeptonHandler with MongoDB and K8s dependencies disabled."""

    def __init__(self, workspace_id, auth_token, creds=None):
        super().__init__(workspace_id, auth_token)
        self._creds = creds or {}
        self._job_messages: dict[str, str] = {}  # job_name -> last message

    def update_job_status(self, job_name, status, job_message):
        """Capture the detailed status message instead of writing to MongoDB."""
        self._job_messages[job_name] = job_message
        logger.info("Job %s: [%s] %s", job_name, status, job_message)

    def get_job_message(self, job_id: str) -> str:
        """Get the last detailed status message for a job."""
        # Try both the raw job_id and the lepton job name
        return (self._job_messages.get(job_id, "") or
                self._job_messages.get(self.get_job_name(job_id), ""))

    def get_tao_image_pull_secret(self):
        """Use NGC_KEY from resolved credentials instead of K8s secret lookup."""
        # Check if secret already exists
        secrets = self.list_image_pull_secrets()
        for secret in secrets:
            if secret.get("metadata", {}).get("id") == "tao-image-pull-secret":
                return "tao-image-pull-secret"
        # Create if not found
        ngc_key = self._creds.get("NGC_KEY")
        if ngc_key:
            return self.create_image_pull_secret(ngc_key)
        logger.warning("NGC_KEY not set — image pull secret will not be created. "
                       "Job may fail if image requires authentication.")
        return None

    def normalize_status(self, raw_status):
        """Map Lepton-specific status to generic SDK status.

        LeptonHandler.get_tao_job_status() returns None when the Lepton job
        state is Completed — this maps that to 'Complete'.
        """
        if raw_status is None:
            return "Complete"
        return raw_status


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
            2. Environment variables (LEPTON_WORKSPACE_ID, LEPTON_AUTH_TOKEN, ...)
            3. Credentials file (creds_file param or TAONEXT_CREDS_FILE env var)

        Args:
            workspace_id: Lepton workspace ID override.
            auth_token: Lepton auth token override.
            creds_file: Path to a JSON credentials file. Alternatively set
                TAONEXT_CREDS_FILE env var. File format::

                    {
                        "LEPTON_WORKSPACE_ID": "...",
                        "LEPTON_AUTH_TOKEN": "...",
                        "NGC_KEY": "...",
                        "AWS_ACCESS_KEY_ID": "...",
                        "AWS_SECRET_ACCESS_KEY": "...",
                        "S3_ENDPOINT_URL": "...",    (optional)
                        "S3_BUCKET_NAME": "..."
                    }

            poll_interval: Seconds between status polls for monitored jobs.
            epoch_milestone_interval: Fire on_epoch_milestone hook every N epochs.
            state_file: Path to the JSON state file for job persistence.
        """
        # Load credentials: file first, env vars override, constructor args win
        self._creds = _load_credentials(creds_file)

        self._workspace_id = workspace_id or self._creds.get("LEPTON_WORKSPACE_ID", "")
        self._auth_token = auth_token or self._creds.get("LEPTON_AUTH_TOKEN", "")

        if not self._workspace_id:
            raise CredentialError(
                "Missing required credential: LEPTON_WORKSPACE_ID\n"
                "Set this environment variable, pass creds_file, or provide workspace_id."
            )
        if not self._auth_token:
            raise CredentialError(
                "Missing required credential: LEPTON_AUTH_TOKEN\n"
                "Set this environment variable, pass creds_file, or provide auth_token."
            )

        self._lepton_handler = _SDKLeptonHandler(
            self._workspace_id, self._auth_token, creds=self._creds
        )
        self._monitor = JobMonitor(
            poll_interval=poll_interval,
            epoch_milestone_interval=epoch_milestone_interval,
            state_file=state_file,
        )
        self._monitor.start()
        self._jobs: dict[str, Job] = {}

    # -------------------------------------------------------------------
    # Backend factory
    # -------------------------------------------------------------------

    def _get_handler(self, backend_type: str):
        """Return the appropriate SDK handler for the given backend."""
        if backend_type == "lepton":
            return self._lepton_handler
        raise NotImplementedError(
            f"Backend '{backend_type}' not yet supported. Available: lepton"
        )

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def get_default_specs(self, network_arch: str, action: str) -> dict:
        """Fetch default training specs for a network architecture and action.

        Returns:
            Dict of default parameter values from the TAO Core schema.
        """
        ms_network, ms_action = get_microservices_network_and_action(network_arch, action)
        schema = generate_schema(ms_network, ms_action)
        defaults = schema.get("default", {})
        if not defaults:
            raise ValueError(
                f"No default specs found for {network_arch}/{action} "
                f"(mapped to {ms_network}/{ms_action})"
            )
        return defaults

    def create_job(self, network_arch: str, workspace_id: str,
                   train_dataset_uri: str, eval_dataset_uri: str = "",
                   base_checkpoint: str = "", action: str = "train",
                   specs: dict = None, backend_details: dict = None,
                   hooks: dict = None, image: str = None) -> Job:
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

        Returns:
            Job object with .id attribute.
        """
        backend_details = backend_details or {}
        backend_type = backend_details.get("backend_type", "lepton")
        handler = self._get_handler(backend_type)

        job_id = str(uuid.uuid4())
        resolved_image = image or self._resolve_image(network_arch)
        ms_network, ms_action = get_microservices_network_and_action(network_arch, action)
        cloud_metadata = self._build_cloud_metadata(
            workspace_id, train_dataset_uri, eval_dataset_uri, base_checkpoint,
            self._creds,
        )

        # Inject dataset URIs and results_dir into specs
        final_specs = self._inject_datasets_into_specs(
            specs or {}, network_arch, action, job_id,
            train_dataset_uri, eval_dataset_uri,
            self._creds.get("S3_BUCKET_NAME", ""),
        )

        resource_shape = backend_details.get("resource_shape")
        dedicated_node_group = backend_details.get("dedicated_node_group")
        num_nodes = backend_details.get("num_nodes", 1)

        # Auto-resolve resource shape from num_gpus if not explicitly set
        if not resource_shape and backend_type == "lepton":
            num_gpus = final_specs.get("train", {}).get("num_gpus", 1)
            resource_shape, dedicated_node_group = self._resolve_resource_shape(
                handler, num_gpus, dedicated_node_group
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
            docker_env_vars={},
            resource_shape=resource_shape,
            dedicated_node_group=dedicated_node_group,
            num_nodes=num_nodes,
        )

        backend_job_id = handler.get_job_name(job_id)
        job = Job(
            id=job_id,
            network_arch=network_arch,
            action=action,
            workspace_id=workspace_id,
            backend_type=backend_type,
            backend_job_id=backend_job_id,
        )
        self._jobs[job_id] = job

        if hooks:
            self._monitor.watch(job, hooks, handler)

        logger.info("Job %s submitted (backend ID: %s)", job_id, backend_job_id)
        return job

    def get_job_status(self, job_id: str) -> JobStatus:
        """Query current status of a job."""
        job = self._jobs.get(job_id)
        if not job:
            # Try reloading from state file
            job = self._load_job_from_state_file(job_id)
        if not job:
            return JobStatus(job_id=job_id, status="Unknown", message="Job not found in SDK")

        handler = self._get_handler(job.backend_type)
        raw = handler.get_tao_job_status(job_id)
        status = handler.normalize_status(raw)
        message = handler.get_job_message(job_id) if hasattr(handler, 'get_job_message') else ""
        job.status = status
        return JobStatus(job_id=job_id, status=status, message=message)

    def _load_job_from_state_file(self, job_id: str):
        """Try to reload a job from tao_session_state.json.

        This handles the case where a job was created by agent_runner in a
        separate process and the in-memory _jobs dict doesn't have it.
        """
        state_file = self._monitor._state_file
        try:
            with open(state_file) as f:
                state = json.load(f)
            for entry in state.get("active_jobs", []):
                if entry.get("job_id") == job_id:
                    job = Job(
                        id=entry["job_id"],
                        network_arch=entry.get("network_arch", ""),
                        action=entry.get("action", ""),
                        workspace_id=entry.get("workspace_id", ""),
                        backend_type=entry.get("backend_type", "lepton"),
                        status=entry.get("status", "Unknown"),
                        created_at=entry.get("created_at", ""),
                        backend_job_id=entry.get("backend_job_id", ""),
                    )
                    self._jobs[job_id] = job
                    return job
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass
        return None

    def get_job_logs(self, job_id: str, tail: int = None) -> str:
        """Fetch job logs.

        Args:
            job_id: Job identifier.
            tail: Return only the last N lines.

        Returns:
            Log text string, or empty string if unavailable.
        """
        job = self._jobs.get(job_id) or self._load_job_from_state_file(job_id)
        if not job:
            return ""
        handler = self._get_handler(job.backend_type)
        logs = handler.get_job_logs(job_id, tail_lines=tail)
        return logs or ""

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running job.

        Returns:
            True if cancellation succeeded.
        """
        job = self._jobs.get(job_id) or self._load_job_from_state_file(job_id)
        if not job:
            logger.warning("cancel_job: job %s not found", job_id)
            return False

        handler = self._get_handler(job.backend_type)
        success = handler.delete(job_id)
        if success:
            job.status = "Canceled"
            self._monitor.unwatch(job_id)
            logger.info("Job %s canceled", job_id)
        return success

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
    def _inject_datasets_into_specs(specs: dict, network_arch: str, action: str,
                                     job_id: str, train_dataset_uri: str,
                                     eval_dataset_uri: str,
                                     bucket_name: str) -> dict:
        """Inject dataset URIs and results_dir into the spec dict.

        Reads the network's data_sources config to determine which spec fields
        map to dataset URIs, then populates them with the correct paths.
        This replicates what FTMS's apply_data_source_config does.

        Args:
            specs: The spec dict (default specs + user overrides).
            network_arch: Model name (used to load network config).
            action: TAO action ('train', 'eval', etc.).
            job_id: Job ID (used to construct results_dir).
            train_dataset_uri: Training dataset URI.
            eval_dataset_uri: Evaluation dataset URI.
            bucket_name: S3 bucket name for results_dir.

        Returns:
            Updated spec dict with dataset paths and results_dir injected.
        """
        import copy
        specs = copy.deepcopy(specs)

        # Load network config data_sources
        config = read_network_config(network_arch)
        data_sources = config.get("data_sources", {})
        action_sources = data_sources.get(action, data_sources.get("train", {}))

        # Map source names to URIs
        uri_map = {
            "train_datasets": train_dataset_uri,
            "train_dataset": train_dataset_uri,
            "eval_dataset": eval_dataset_uri,
            "inference_dataset": eval_dataset_uri,
            "calibration_dataset": "",
        }

        for spec_path, source_config in action_sources.items():
            source_name = source_config.get("source", "")
            base_uri = uri_map.get(source_name, "")
            if not base_uri:
                continue

            mapping = source_config.get("mapping", {})
            entry = {}
            for field_name, field_config in mapping.items():
                if isinstance(field_config, dict):
                    path_suffix = field_config.get("path", "")
                    optional = field_config.get("optional", False)
                    if path_suffix:
                        entry[field_name] = f"{base_uri}/{path_suffix}"
                    elif not optional:
                        entry[field_name] = base_uri
                else:
                    entry[field_name] = base_uri

            if entry:
                # Set nested value in specs: "dataset.train.datasets" -> specs["dataset"]["train"]["datasets"]
                parts = spec_path.split(".")
                target = specs
                for part in parts[:-1]:
                    if part not in target:
                        target[part] = {}
                    target = target[part]

                if source_config.get("multiple_sources", False):
                    target[parts[-1]] = [entry]
                else:
                    target[parts[-1]] = entry

        # Inject results_dir
        if bucket_name:
            # Pattern: lepton://{bucket}/results/{job_id}
            specs["results_dir"] = f"aws://{bucket_name}/results/{job_id}"

        return specs

    @staticmethod
    def _resolve_resource_shape(handler, num_gpus: int,
                                preferred_node_group: str = None) -> tuple[str, str]:
        """Match a num_gpus request to an available Lepton resource shape.

        Queries the workspace's available instances and finds a shape whose
        gpu_count matches the requested num_gpus. Prefers the preferred_node_group
        if given, otherwise picks the first match.

        Args:
            handler: The Lepton handler instance.
            num_gpus: Number of GPUs requested.
            preferred_node_group: Optional node group preference.

        Returns:
            Tuple of (resource_shape, dedicated_node_group). Either may be None
            if no match is found — the job will be submitted without a shape
            and Lepton will assign from the default pool.
        """
        try:
            instances = handler.get_available_instances()
        except Exception:
            logger.warning("Failed to query available instances — submitting without resource_shape")
            return None, preferred_node_group

        if not instances:
            logger.warning("No available instances returned — submitting without resource_shape")
            return None, preferred_node_group

        # Find matching shapes
        matches = []
        for platform_id, info in instances.items():
            if info.get("gpu_count") == num_gpus:
                matches.append(info)

        if not matches:
            # Try to find the closest match with >= requested GPUs
            for platform_id, info in instances.items():
                count = info.get("gpu_count", 0)
                if count and count >= num_gpus:
                    matches.append(info)
            if matches:
                matches.sort(key=lambda x: x.get("gpu_count", 0))

        if not matches:
            logger.warning("No instance with %d GPUs found — submitting without resource_shape. "
                           "Available GPU counts: %s",
                           num_gpus,
                           sorted(set(i.get("gpu_count", 0) for i in instances.values())))
            return None, preferred_node_group

        # Prefer the preferred_node_group if specified
        if preferred_node_group:
            for m in matches:
                if m.get("cluster") == preferred_node_group:
                    logger.info("Resolved resource_shape=%s on node_group=%s for %d GPUs",
                                m["gpu_type"], m["cluster"], num_gpus)
                    return m["gpu_type"], m["cluster"]

        # Pick first match
        best = matches[0]
        logger.info("Resolved resource_shape=%s on node_group=%s for %d GPUs",
                     best["gpu_type"], best["cluster"], num_gpus)
        return best["gpu_type"], best["cluster"]

    def _resolve_image(self, network_arch: str) -> str:
        """Resolve the Docker image URI for a network architecture."""
        config = read_network_config(network_arch)
        if not config:
            raise ValueError(f"No network config found for '{network_arch}'")

        api_params = config.get("api_params", {})
        image_key = api_params.get("image", "")
        if not image_key:
            raise ValueError(
                f"No 'image' key in api_params for '{network_arch}'. "
                f"Available keys: {list(api_params.keys())}"
            )

        image = DOCKER_IMAGE_MAPPER.get(image_key)
        if not image:
            raise ValueError(
                f"Image key '{image_key}' not found in DOCKER_IMAGE_MAPPER. "
                f"Available: {list(DOCKER_IMAGE_MAPPER.keys())}"
            )

        # Apply version override if one exists for this network
        if network_arch in DOCKER_IMAGE_VERSION:
            framework_ver, override_ver = DOCKER_IMAGE_VERSION[network_arch]
            image = image.replace(framework_ver, override_ver)

        return image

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
        # URI format: lepton://bucket/path or aws://bucket/path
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
