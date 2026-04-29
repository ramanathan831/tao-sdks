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
