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

"""Standalone Lepton execution handler for TAO SDK.

Forked from nvidia_tao_core's LeptonHandler to remove the dependency on
TAO Core's ExecutionHandler base class (which pulls in MongoDB, K8s, and
microservice utilities the SDK does not need).

This handler communicates directly with the Lepton API via the leptonai
SDK and raw REST calls. It is self-contained — no TAO Core imports.
"""

from __future__ import annotations

import json
import logging
import re
import traceback
import uuid
from datetime import datetime, timezone

import requests
from leptonai.api.v1.types.affinity import LeptonResourceAffinity
from leptonai.api.v1.types.common import LeptonVisibility, Metadata
from leptonai.api.v1.types.deployment import (
    ContainerPort,
    LeptonContainer,
    LeptonDeployment,
    LeptonDeploymentUserSpec,
    LeptonLog,
    EnvVar,
    ResourceRequirement,
)
from leptonai.api.v1.types.job import (
    LeptonJob,
    LeptonJobState,
    LeptonJobUserSpec,
)
from leptonai.api.v2.client import APIClient

logger = logging.getLogger(__name__)

LEPTON_API_BASE_URL = "https://gateway.dgxc-lepton.nvidia.com"



class LeptonHandler:
    """Execution handler for DGX Cloud Lepton.

    Manages job lifecycle on Lepton: creation, status polling, log retrieval,
    cancellation, and resource discovery. Supports configurable container
    entrypoints for non-TAO models.

    Args:
        workspace_id: Lepton workspace identifier.
        auth_token: Lepton API authentication token.
        creds: Optional credentials dict (for NGC_KEY, etc.).
    """

    def __init__(self, workspace_id: str, auth_token: str, creds: dict | None = None):
        self.workspace_id = workspace_id
        self.auth_token = auth_token
        self.api_client = APIClient(workspace_id=workspace_id, auth_token=auth_token)
        self._creds = creds or {}
        self._job_messages: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Job naming
    # ------------------------------------------------------------------

    def get_job_name(self, job_id: str) -> str:
        """Generate the Lepton job name (max 36 characters)."""
        return f"tao-job-{job_id}"[:36]

    # ------------------------------------------------------------------
    # Image pull secrets
    # ------------------------------------------------------------------

    def list_image_pull_secrets(self) -> list:
        """List image pull secrets in the workspace."""
        try:
            endpoint = f"{LEPTON_API_BASE_URL}/api/v2/workspaces/{self.workspace_id}/imagepullsecrets"
            headers = {"Authorization": f"Bearer {self.auth_token}"}
            response = requests.get(endpoint, headers=headers, timeout=30)
            if response.status_code == 200:
                return response.json()
            logger.error("Failed to list image pull secrets: %s", response.json())
        except Exception as e:
            logger.error("Error in list_image_pull_secrets: %s", e)
        return []

    def create_image_pull_secret(
        self,
        api_key: str,
        username: str = "$oauthtoken",
        secret_name: str = "tao-image-pull-secret",
        registry_server: str = "https://nvcr.io",
    ) -> str | None:
        """Create an image pull secret for NGC registry access."""
        try:
            endpoint = f"{LEPTON_API_BASE_URL}/api/v2/workspaces/{self.workspace_id}/imagepullsecrets"
            headers = {
                "Authorization": f"Bearer {self.auth_token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "origin": LEPTON_API_BASE_URL,
            }
            data = {
                "metadata": {"name": secret_name, "id": secret_name},
                "spec": {
                    "registry_server": registry_server,
                    "username": username,
                    "password": api_key,
                },
            }
            response = requests.post(endpoint, headers=headers, json=data, timeout=30)
            if response.status_code == 201:
                logger.info("Image pull secret created successfully")
                return secret_name
            logger.error("Response: %s, %s", response.status_code, response.text)
        except Exception as e:
            logger.error("Error in create_image_pull_secret: %s", e)
        return None

    def get_tao_image_pull_secret(self) -> str | None:
        """Get or create the TAO image pull secret.

        Uses NGC_KEY from the credentials dict instead of K8s secret lookup.
        """
        secrets = self.list_image_pull_secrets()
        for secret in secrets:
            if secret.get("metadata", {}).get("id") == "tao-image-pull-secret":
                return "tao-image-pull-secret"
        ngc_key = self._creds.get("NGC_KEY")
        if ngc_key:
            return self.create_image_pull_secret(ngc_key)
        logger.warning(
            "NGC_KEY not set — image pull secret will not be created. "
            "Job may fail if image requires authentication."
        )
        return None

    # ------------------------------------------------------------------
    # Storage / volumes
    # ------------------------------------------------------------------

    def get_node_group_volumes(self, node_group_id: str | None = None) -> list[dict]:
        """Query available NFS/Lustre volumes from node group spec.

        Returns list of dicts with name, from_path, type for each volume.
        """
        try:
            node_groups = self.api_client.nodegroup.list_all()
            for ng in node_groups:
                if node_group_id and ng.metadata.id_ != node_group_id:
                    continue
                volumes = []
                for v in (ng.spec.volumes or []):
                    volumes.append({
                        "name": v.name,
                        "from_path": v.from_path,
                        "type": str(v.from_),
                    })
                return volumes
        except Exception as e:
            logger.error("Failed to get node group volumes: %s", e)
        return []

    def get_storage_permissions(
        self, volume_name: str, node_group_id: str,
    ) -> list[dict]:
        """Query storage permissions for a volume on a node group.

        Returns list of dicts with path_prefix, allowed_users, nodegroup_id.
        Uses the Lepton v2 storage-permission API (not in the Python SDK).
        """
        try:
            url = (
                f"{LEPTON_API_BASE_URL}/api/v2/workspaces/"
                f"{self.workspace_id}/storage-permission/{volume_name}"
            )
            resp = requests.get(
                url,
                headers={"Authorization": f"Bearer {self.auth_token}"},
                params={"nodegroup_id": node_group_id},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Failed to get storage permissions for %s: %s", volume_name, e)
            return []

    def get_failure_analysis(self, job_id: str) -> dict | None:
        """Get failure analysis for a failed job.

        Uses the Lepton v2 failure-analysis API (not in the Python SDK).
        Returns dict with err_class, suggestion, node events (OOM, GPU errors),
        and relevant log snippets. Returns None if unavailable.
        """
        lepton_job = self.get_lepton_job(self.get_job_name(job_id))
        if not lepton_job:
            return None

        actual_id = lepton_job.status.job_name
        try:
            url = (
                f"{LEPTON_API_BASE_URL}/api/v2/workspaces/"
                f"{self.workspace_id}/jobs/{actual_id}/failure-analysis"
            )
            resp = requests.get(
                url,
                headers={"Authorization": f"Bearer {self.auth_token}"},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Failed to get failure analysis for %s: %s", job_id, e)
            return None

    # ------------------------------------------------------------------
    # Job creation
    # ------------------------------------------------------------------

    def create_job(
        self,
        image: str,
        network: str,
        action: str,
        cloud_metadata: dict | None = None,
        specs: dict | None = None,
        job_id: str = "",
        docker_env_vars: dict | None = None,
        resource_shape: str | None = None,
        dedicated_node_group: str | None = None,
        num_nodes: int = 1,
        entrypoint: dict = None,
        mounts: list | None = None,
        **kwargs,
    ) -> LeptonJob:
        """Create a job on Lepton.

        Args:
            image: Container image URI.
            network: Network architecture name.
            action: TAO action (train, eval, etc.).
            cloud_metadata: Cloud storage credentials.
            specs: Training spec dict.
            job_id: Unique job identifier.
            docker_env_vars: Environment variables for the container.
            resource_shape: GPU resource shape.
            dedicated_node_group: Dedicated node group name.
            num_nodes: Number of nodes for distributed training.
            entrypoint: Entrypoint dict with "command" key. Built by
                script_runner — the command is fully baked with all
                arguments, no template resolution needed.
        """
        if not entrypoint or "command" not in entrypoint:
            raise ValueError(
                "entrypoint with 'command' key is required. "
                "Ensure the model's config.json has an 'actions' section."
            )
        cloud_metadata = cloud_metadata or {}
        specs = specs or {}
        docker_env_vars = docker_env_vars or {}

        # Build the container command
        command_parts = []
        if num_nodes > 1:
            command_parts += [
                "wget -O init.sh https://raw.githubusercontent.com/leptonai/scripts/main/lepton_env_to_pytorch.sh",
                "chmod +x init.sh",
                "source init.sh",
            ]
        command_parts.append(entrypoint["command"])
        command = "; ".join(command_parts)

        # Image pull secrets
        secret = self.get_tao_image_pull_secret()
        image_pull_secrets = [secret] if secret else []
        if not secret:
            logger.error("Failed to get TAO image pull secret, attempting job without it")

        # Node group and node affinity
        affinity = None
        allowed_nodes = kwargs.get("allowed_nodes")
        if dedicated_node_group or allowed_nodes:
            affinity_kwargs = {}
            if dedicated_node_group:
                affinity_kwargs["allowed_dedicated_node_groups"] = [dedicated_node_group]
            if allowed_nodes:
                affinity_kwargs["allowed_nodes_in_node_group"] = (
                    allowed_nodes if isinstance(allowed_nodes, list) else [allowed_nodes]
                )
            affinity = LeptonResourceAffinity(**affinity_kwargs)
            logger.info(
                "Creating job with node_group=%s, resource_shape=%s, allowed_nodes=%s",
                dedicated_node_group, resource_shape, allowed_nodes,
            )

        # Environment variables
        envs = [EnvVar(name="CLOUD_METADATA", value=json.dumps(cloud_metadata))]
        for k, v in docker_env_vars.items():
            envs.append(EnvVar(name=k, value=str(v)))
        if num_nodes > 1:
            # TAO PyTorch container contract (nvidia_tao_pytorch/core/entrypoint.py
            # reads these to construct the torchrun command):
            envs.append(EnvVar(name="WORLD_SIZE", value=str(num_nodes)))
            # gpu_count was passed by the SDK; the resource_shape string format
            # is not contractual (it's Lepton's opaque metadata.id), so we use
            # the gpu_count the SDK already resolved rather than parsing.
            num_gpus_per_node = kwargs.get("num_gpus_per_node") or kwargs.get("num_gpus") or 0
            if num_gpus_per_node:
                envs.append(EnvVar(name="NUM_GPU_PER_NODE", value=str(int(num_gpus_per_node))))

        # Shared memory — only set when explicitly requested via kwargs
        shared_memory_size = kwargs.get("shared_memory_size")

        lepton_job = LeptonJob(
            metadata=Metadata(
                name=self.get_job_name(job_id),
                visibility=LeptonVisibility.PRIVATE,
            ),
            spec=LeptonJobUserSpec(
                container=LeptonContainer(
                    image=image,
                    command=["/bin/bash", "-c", command],
                ),
                shared_memory_size=shared_memory_size,
                affinity=affinity,
                intra_job_communication=True if num_nodes > 1 else None,
                parallelism=num_nodes if num_nodes > 1 else None,
                completions=num_nodes,
                resource_shape=resource_shape,
                ttl_seconds_after_finished=259200,
                image_pull_secrets=image_pull_secrets,
                mounts=mounts or [],
                log=LeptonLog(enable_collection=True, save_termination_logs=True),
                envs=envs,
            ),
        )
        self.api_client.job.create(lepton_job)
        logger.info("Lepton Job %s created successfully", job_id)
        return lepton_job

    # ------------------------------------------------------------------
    # Job status
    # ------------------------------------------------------------------

    def get_lepton_job(self, job_name: str) -> LeptonJob | None:
        """Fetch a Lepton job by name."""
        try:
            jobs = self.api_client.job.list_all(
                job_query_mode="alive_and_archive", q=job_name
            )
            for job in jobs:
                if job.metadata.name == job_name:
                    return job
            return None
        except Exception as e:
            logger.error("Failed to get Lepton job for %s: %s", job_name, e)
            return None

    def get_job_replicas(self, job_id: str) -> list[dict]:
        """Get replica-level status for a job.

        Returns detailed info about each replica including node assignment,
        image pull status, readiness issues, and resource usage.

        Args:
            job_id: Job identifier (raw UUID, not the lepton job name).

        Returns:
            List of replica dicts with metadata, status, and readiness_issue.
        """
        try:
            # The replicas API requires the actual Lepton job_name (with
            # random suffix like -cvd5), not the metadata.name we submitted.
            lepton_job_name = self.get_job_name(job_id)
            job = self.get_lepton_job(lepton_job_name)
            if not job or not job.status:
                return []
            actual_job_name = getattr(job.status, "job_name", lepton_job_name)
            endpoint = (
                f"{LEPTON_API_BASE_URL}/api/v2/workspaces/{self.workspace_id}"
                f"/jobs/{actual_job_name}/replicas"
            )
            headers = {"Authorization": f"Bearer {self.auth_token}"}
            params = {"job_query_mode": "archive_and_live"}
            response = requests.get(
                endpoint, headers=headers, params=params, timeout=30
            )
            if response.status_code == 200:
                return response.json()
            logger.error(
                "Failed to get replicas for job %s: %s",
                job_id, response.text,
            )
        except Exception as e:
            logger.error("Error in get_job_replicas for %s: %s", job_id, e)
        return []

    def get_lepton_job_status(self, job_name: str) -> LeptonJobState:
        """Get the raw Lepton job state."""
        try:
            lepton_job_name = self.get_job_name(job_name)
            logger.info("Getting Lepton job status for %s", lepton_job_name)
            job = self.get_lepton_job(lepton_job_name)
            if not job:
                return LeptonJobState.Unknown
            if not job.status or not job.status.state:
                return LeptonJobState.Awaiting
            return job.status.state
        except Exception as e:
            logger.error("Failed to get Lepton job status for %s: %s", job_name, e)
            return LeptonJobState.Unknown

    def get_tao_job_status(self, job_name: str) -> str | None:
        """Map Lepton job state to TAO status string.

        Returns:
            'Pending', 'Running', 'Paused', 'Canceled', 'Error',
            or None (Lepton reports Completed — caller should check logs).
        """
        job_state = self.get_lepton_job_status(job_name)
        logger.info("Lepton job %s status: %s", job_name, job_state)

        if job_state == LeptonJobState.Unknown:
            logger.warning("Lepton job %s not found", job_name)
            return "Pending"
        if job_state in (LeptonJobState.Queueing, LeptonJobState.Starting):
            message = f"Lepton job {job_name} is {str(job_state).lower()}"
            self.update_job_status(job_name, "RUNNING", message)
            return "Pending"
        if job_state == LeptonJobState.Running:
            message = f"Lepton job {job_name} is running"
            self.update_job_status(job_name, "RUNNING", message)
            return "Running"
        if job_state == LeptonJobState.Completed:
            return None
        if job_state == LeptonJobState.Stopped:
            self.update_job_status(
                job_name, "PAUSED",
                f"Lepton job {job_name} was stopped (status: {job_state})",
            )
            return "Paused"
        if job_state == LeptonJobState.Deleted:
            self.update_job_status(
                job_name, "CANCELLED",
                f"Lepton job {job_name} was deleted (status: {job_state})",
            )
            return "Canceled"
        if job_state in (LeptonJobState.Archived, LeptonJobState.Failed):
            self.update_job_status(
                job_name, "FAILURE",
                f"Lepton job {job_name} failed with status: {job_state}",
            )
            return "Error"

        logger.warning("Unknown Lepton job status '%s' for job %s", job_state, job_name)
        return "Pending"

    def update_job_status(self, job_name: str, status: str, job_message: str):
        """Capture status message in memory (no MongoDB dependency)."""
        self._job_messages[job_name] = job_message
        logger.info("Job %s: [%s] %s", job_name, status, job_message)

    def get_job_message(self, job_id: str) -> str:
        """Get the last detailed status message for a job."""
        return (
            self._job_messages.get(job_id, "")
            or self._job_messages.get(self.get_job_name(job_id), "")
        )

    def normalize_status(self, raw_status: str | None) -> str:
        """Map Lepton-specific status to SDK status.

        LeptonHandler.get_tao_job_status() returns None when the Lepton job
        state is Completed — this maps that to 'Complete'.
        """
        if raw_status is None:
            return "Complete"
        return raw_status

    # ------------------------------------------------------------------
    # Job logs
    # ------------------------------------------------------------------

    def get_job_logs(self, job_id: str, tail_lines: int | None = None) -> str | None:
        """Fetch container logs for a job."""
        try:
            lepton_job_name = self.get_job_name(job_id)
            job = self.get_lepton_job(lepton_job_name)
            if not job or not job.status:
                return None
            creation_time = job.status.creation_time or "now"
            end_time = job.status.completion_time or "now"
            start_ns = self._preprocess_time_to_nanoseconds(creation_time)
            end_ns = self._preprocess_time_to_nanoseconds(end_time)
            response = self.api_client.log.get_log(
                name_or_job=job, start=start_ns, end=end_ns
            )
            log_lines = []
            if response and response.get("data", {}).get("result", []):
                results = response["data"]["result"]
                for result in results:
                    for value in result.get("values", []):
                        idx = 1 if len(value) > 1 else 0
                        log_lines.append(value[idx])
            if not log_lines:
                return None
            # Lepton API returns logs newest-first — reverse to chronological.
            log_lines = list(reversed(log_lines))
            # Tail after reversing so we get the most recent lines.
            if tail_lines is not None:
                log_lines = log_lines[-tail_lines:]
            return "\n".join(log_lines)
        except Exception as e:
            logger.error("Failed to get Lepton job logs for %s: %s", job_id, e)
            return None

    # ------------------------------------------------------------------
    # Job deletion
    # ------------------------------------------------------------------

    def delete_job(self, job_id: str) -> bool:
        """Delete a job on Lepton."""
        try:
            self.api_client.job.delete(self.get_job_name(job_id))
            logger.info("Lepton Job %s deleted successfully", job_id)
            return True
        except Exception as e:
            logger.error("Failed to delete Lepton job %s: %s", job_id, e)
            logger.error(traceback.format_exc())
            return False

    def delete(self, job_id: str) -> bool:
        """Delete a job, checking existence first."""
        job = self.get_lepton_job(self.get_job_name(job_id))
        if job:
            return self.delete_job(job_id)
        logger.error("Lepton Job %s not found, skipping deletion", job_id)
        return True

    # ------------------------------------------------------------------
    # Resource discovery
    # ------------------------------------------------------------------

    def get_shapes_for_node_group(self, node_group: str) -> list:
        """Get available resource shapes for a dedicated node group."""
        try:
            endpoint = f"{LEPTON_API_BASE_URL}/api/v2/workspaces/{self.workspace_id}/shapes"
            headers = {"Authorization": f"Bearer {self.auth_token}"}
            params = {"node_groups": node_group}
            response = requests.get(endpoint, headers=headers, params=params, timeout=30)
            if response.status_code == 200:
                return response.json()
            logger.error("Failed to get shapes for node group %s: %s", node_group, response.json())
        except Exception as e:
            logger.error("Error in get_shapes_for_node_group for %s: %s", node_group, e)
        return []

    def get_available_instances(self, **kwargs) -> dict:
        """List available GPU instances across all node groups."""
        available = {}
        node_groups = self.api_client.nodegroup.list_all()
        for node_group in node_groups:
            resource_shapes = self.get_shapes_for_node_group(node_group.metadata.id_)
            for resource_shape in resource_shapes:
                spec = resource_shape.get("spec", {})
                metadata = resource_shape.get("metadata", {})
                accelerator_type = spec.get("accelerator_type")
                listable_in = spec.get("listable_in", [])
                if not listable_in or "deployment" not in listable_in or not accelerator_type:
                    continue
                instance_id = metadata.get("id")
                platform_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_X500,
                        f"{node_group.metadata.id_}_{instance_id}_{accelerator_type}",
                    )
                )
                available[platform_id] = {
                    "cluster": node_group.metadata.id_,
                    "gpu_type": instance_id,
                    "instance_type": accelerator_type,
                    "gpu_count": spec.get("accelerator_num"),
                    "cpu_cores": spec.get("cpu"),
                    "system_memory": f"{spec.get('memory_in_mb', 0) / 1024}GB",
                    "gpu_memory": f"{spec.get('accelerator_memory_in_mb', 0) / 1024}GB",
                    "backend_type": "lepton",
                }
        return available

    # ------------------------------------------------------------------
    # Protocol methods (platform abstraction)
    # ------------------------------------------------------------------

    @classmethod
    def from_credentials(cls, creds: dict) -> "LeptonHandler":
        """Construct a LeptonHandler from a credentials dict."""
        workspace_id = creds.get("LEPTON_WORKSPACE_ID", "")
        auth_token = creds.get("LEPTON_AUTH_TOKEN", "")
        if not workspace_id or not auth_token:
            from tao_sdk.models import CredentialError
            missing = []
            if not workspace_id:
                missing.append("LEPTON_WORKSPACE_ID")
            if not auth_token:
                missing.append("LEPTON_AUTH_TOKEN")
            raise CredentialError(
                f"Missing required Lepton credentials: {', '.join(missing)}\n"
                "Set these as environment variables."
            )
        return cls(workspace_id=workspace_id, auth_token=auth_token, creds=creds)

    def get_volumes(self, node_group_id: str | None = None) -> list[dict]:
        """Query available NFS/Lustre volumes. Delegates to get_node_group_volumes."""
        return self.get_node_group_volumes(node_group_id)

    def resolve_resource_shape(
        self, num_gpus: int, preferred_node_group: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Match a GPU count to an available Lepton resource shape."""
        try:
            instances = self.get_available_instances()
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
            logger.warning(
                "No instance with %d GPUs found — submitting without resource_shape. "
                "Available GPU counts: %s",
                num_gpus,
                sorted(set(i.get("gpu_count", 0) for i in instances.values())),
            )
            return None, preferred_node_group

        # Prefer the preferred_node_group if specified
        if preferred_node_group:
            for m in matches:
                if m.get("cluster") == preferred_node_group:
                    logger.info("Resolved resource_shape=%s on node_group=%s for %d GPUs",
                                m["gpu_type"], m["cluster"], num_gpus)
                    return m["gpu_type"], m["cluster"]

        best = matches[0]
        logger.info("Resolved resource_shape=%s on node_group=%s for %d GPUs",
                     best["gpu_type"], best["cluster"], num_gpus)
        return best["gpu_type"], best["cluster"]

    def resolve_cpu_shape(
        self,
        preferred_node_group: str | None = None,
        preference: list[str] | None = None,
    ) -> tuple[str | None, str | None]:
        """Find an appropriate CPU resource shape from available shapes."""
        try:
            ngs = self.api_client.nodegroup.list_all()
            if not ngs:
                return None, preferred_node_group
            ng_id = preferred_node_group or ngs[0].metadata.id_
            shapes = self.get_shapes_for_node_group(ng_id)
        except Exception:
            logger.warning("Failed to query shapes for CPU resolution")
            return None, preferred_node_group

        cpu_shapes = {}
        for s in shapes:
            if isinstance(s, dict):
                name = s.get("metadata", {}).get("id", "")
                if name.startswith("cpu."):
                    cpu_shapes[name] = s

        for preferred in (preference or []):
            if preferred in cpu_shapes:
                logger.info("Resolved CPU shape: %s on node_group=%s", preferred, ng_id)
                return preferred, ng_id

        if cpu_shapes:
            first = next(iter(cpu_shapes))
            logger.info("Resolved CPU shape: %s on node_group=%s (first available)", first, ng_id)
            return first, ng_id

        logger.warning("No CPU shapes available on node_group=%s", ng_id)
        return None, preferred_node_group

    def get_mount_objects(
        self, volumes: list[dict] | None = None,
        path_prefix: str = "/",
    ) -> tuple[str | None, list | None]:
        """Build Lepton Mount objects for attaching storage to jobs.

        Auto-detects volumes if not provided. Prefers lustre > filestore.

        Returns (mount_path, mounts_list) or (None, None) if no volumes.
        """
        from leptonai.api.v1.types.deployment import Mount

        if volumes is None:
            try:
                volumes = self.get_node_group_volumes()
            except Exception as e:
                logger.warning("Failed to detect volumes: %s", e)
                return None, None

        if not volumes:
            return None, None

        # Prefer lustre > filestore > first available
        volume = None
        for v in volumes:
            if "lustre" in v["name"].lower():
                volume = v
                break
        if not volume:
            for v in volumes:
                if "filestore" in v["name"].lower():
                    volume = v
                    break
        if not volume:
            volume = volumes[0]

        # Resolve path_prefix from storage permissions if not provided
        resolved_prefix = path_prefix
        if resolved_prefix == "/":
            try:
                ngs = self.api_client.nodegroup.list_all()
                ng_id = ngs[0].metadata.id_ if ngs else None
                if ng_id:
                    perms = self.get_storage_permissions(volume["name"], ng_id)
                    if perms and perms[0].get("path_prefix"):
                        resolved_prefix = perms[0]["path_prefix"]
            except Exception as e:
                logger.warning("Failed to get storage permissions, using '/': %s", e)

        mount_path = f"/mnt/{volume['name']}"
        mount = Mount.model_validate({
            "from": f"node-nfs:{volume['name']}",
            "path": resolved_prefix,
            "mount_path": mount_path,
        })
        logger.info(
            "Auto-detected volume '%s' (path=%s) → mount at %s",
            volume["name"], resolved_prefix, mount_path,
        )
        return mount_path, [mount]

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running job on Lepton.

        Handles Lepton's random suffix naming: fetches the actual job name
        from the Lepton API before deleting.
        """
        lepton_job = self.get_lepton_job(self.get_job_name(job_id))
        if lepton_job:
            actual_id = lepton_job.status.job_name
            try:
                self.api_client.job.delete(actual_id)
                logger.info("Job %s canceled (lepton id: %s)", job_id, actual_id)
                return True
            except Exception as e:
                logger.error("Failed to cancel job %s: %s", job_id, e)
                return False
        else:
            logger.warning("cancel_job: Lepton job %s not found", job_id)
            return False

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _preprocess_time_to_nanoseconds(input_time) -> int | None:
        """Convert various time formats to nanosecond epoch for Lepton API.

        Supports:
        - "now" — current time
        - "YYYY-MM-DD HH:MM:SS[.ffffff]" or ISO format
        - Epoch timestamps (seconds, ms, us, or ns)
        """
        if isinstance(input_time, (int, float)) or (
            isinstance(input_time, str) and re.fullmatch(r"-?\d+", input_time.strip())
        ):
            epoch_int = int(input_time)
            abs_val = abs(epoch_int)
            if abs_val < 100_000_000_000:
                return epoch_int * 1_000_000_000
            if abs_val < 100_000_000_000_000:
                return epoch_int * 1_000_000
            if abs_val < 100_000_000_000_000_000:
                return epoch_int * 1_000
            return epoch_int

        now = datetime.now(timezone.utc)
        input_time = input_time.replace("/", "-")
        input_time = re.sub(
            r"(\.\d{1,5})(?!\d)", lambda m: m.group(1).ljust(7, "0"), input_time
        )
        str_time_format = "%Y-%m-%d %H:%M:%S.%f"
        if input_time.lower() == "now":
            input_time = now.strftime(str_time_format)

        try:
            parsed_time = datetime.fromisoformat(input_time)
            parsed_time = parsed_time.replace(tzinfo=timezone.utc)
        except ValueError as e:
            logger.error("Error: Invalid time format '%s': %s", input_time, e)
            return None

        return int(parsed_time.timestamp() * 1_000_000_000)
