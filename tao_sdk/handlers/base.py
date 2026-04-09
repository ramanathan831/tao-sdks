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

"""Base execution handler protocol for TAO SDK.

Defines the interface that all execution handlers (Lepton, Slurm, Docker,
Kubernetes) must implement. The SDK interacts with handlers exclusively
through this interface.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ExecutionHandler(Protocol):
    """Protocol for execution handlers.

    Each handler manages job lifecycle on a specific backend (Lepton, Slurm,
    Docker, Kubernetes). The SDK calls these methods without knowing which
    backend is in use.
    """

    def create_job(
        self,
        image: str,
        network: str,
        action: str,
        cloud_metadata: dict,
        specs: dict,
        job_id: str,
        docker_env_vars: dict,
        resource_shape: str | None,
        dedicated_node_group: str | None,
        num_nodes: int,
        entrypoint: dict | None = None,
        **kwargs,
    ) -> object:
        """Submit a job to the backend.

        Args:
            image: Container image URI.
            network: Network architecture name.
            action: TAO action (train, eval, export, etc.).
            cloud_metadata: Cloud storage credentials and config.
            specs: Training spec dict.
            job_id: Unique job identifier.
            docker_env_vars: Environment variables for the container.
            resource_shape: GPU resource shape (e.g., 'gpu.a100.8').
            dedicated_node_group: Node group for dedicated resources.
            num_nodes: Number of nodes for distributed training.
            entrypoint: Optional custom entrypoint from skill config.
                If provided, overrides the default container command.
                Schema: {"command": str, "args_template": str}
        """
        ...

    def get_job_name(self, job_id: str) -> str:
        """Generate the backend-specific job name from a job ID."""
        ...

    def get_tao_job_status(self, job_id: str) -> str | None:
        """Get job status mapped to TAO status strings.

        Returns:
            One of: 'Pending', 'Running', 'Paused', 'Canceled', 'Error',
            or None (meaning backend reports complete — check logs for
            actual success/failure).
        """
        ...

    def normalize_status(self, raw_status: str | None) -> str:
        """Map raw backend status to SDK status string."""
        ...

    def get_job_message(self, job_id: str) -> str:
        """Get the last detailed status message for a job."""
        ...

    def get_job_logs(self, job_id: str, tail_lines: int | None = None) -> str | None:
        """Fetch container logs for a job."""
        ...

    def delete_job(self, job_id: str) -> bool:
        """Delete/cancel a job on the backend."""
        ...

    def get_available_instances(self, **kwargs) -> dict:
        """List available compute resources on the backend."""
        ...
