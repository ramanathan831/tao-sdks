# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA TAO Execution SDK.

Usage::

    from tao_sdk.platforms.lepton import LeptonSDK    # DGX Cloud
    from tao_sdk.platforms.brev import BrevSDK         # Brev instances

    sdk = LeptonSDK()
    job = sdk.create_job(image='...', command='...', gpu_count=8)

The platform SDKs live under ``tao_sdk.platforms.<name>``. Each platform
package also exports its low-level handler (e.g., ``LeptonHandler``) for code
that needs direct API access.
"""

from tao_sdk.job_store import JobStore
from tao_sdk.models import Checkpoint, CredentialError, Job, JobStatus

__all__ = [
    "Job", "JobStatus", "Checkpoint", "CredentialError", "JobStore",
]
