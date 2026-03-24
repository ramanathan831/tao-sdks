#!/usr/bin/env python3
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

"""Agent runner: executes an approved plan via the TAO Execution SDK.

Usage:
    python -m tao_sdk.agent_runner plan.json [secrets.json]

The plan JSON is the output of Planner.generate_plan() after user approval.
secrets.json is optional — credentials can come from env vars instead.
"""

import json
import logging
import signal
import sys
from datetime import datetime, timezone

from tao_sdk.sdk import TaoExecutionSDK

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global refs for signal handler
_sdk = None
_job = None


def _signal_handler(signum, frame):
    """Cancel job on Ctrl+C."""
    if _sdk and _job:
        logger.info("Interrupt received — canceling job %s", _job.id)
        try:
            _sdk.cancel_job(_job.id)
            print(f"Job {_job.id} canceled.")
        except Exception as e:
            print(f"Failed to cancel job: {e}")
    sys.exit(1)


signal.signal(signal.SIGINT, _signal_handler)


def execute_plan(plan: dict, creds_file: str = None) -> dict:
    """Execute an approved plan.

    Args:
        plan: Plan dict from Planner.generate_plan().
        creds_file: Optional path to secrets.json.

    Returns:
        Dict with job_id, backend_job_id, status.
    """
    global _sdk, _job

    if not plan.get("ready"):
        issues = plan.get("blocking_issues", ["Unknown issue"])
        print("Plan is not ready to execute:")
        for issue in issues:
            print(f"  - {issue}")
        sys.exit(1)

    step = plan["steps"][0]
    params = step["params"]

    sdk = TaoExecutionSDK(creds_file=creds_file)
    _sdk = sdk

    logger.info("Executing plan %s: %s", plan["plan_id"], plan["intent"])

    job = sdk.create_job(
        network_arch=params["network_arch"],
        workspace_id=params["workspace_id"],
        train_dataset_uri=params["train_dataset_uri"],
        eval_dataset_uri=params.get("eval_dataset_uri", ""),
        base_checkpoint=params.get("base_checkpoint", ""),
        action=step["action"],
        specs=params.get("specs"),
        backend_details=params.get("backend_details"),
        image=params.get("image"),
    )
    _job = job

    result = {
        "job_id": job.id,
        "backend_job_id": job.backend_job_id,
        "status": job.status,
        "plan_id": plan["plan_id"],
    }

    # Write state file so subsequent SDK calls (in new processes) can find this job
    state = {
        "active_jobs": [
            {
                "job_id": job.id,
                "network_arch": job.network_arch,
                "action": job.action,
                "workspace_id": job.workspace_id,
                "backend_type": job.backend_type,
                "status": job.status,
                "backend_job_id": job.backend_job_id,
                "created_at": job.created_at,
                "last_epoch": 0,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        ]
    }
    state_file = sdk._monitor._state_file
    with open(state_file, "w") as f:
        json.dump(state, f, indent=2)
    logger.info("Wrote state to %s", state_file)

    print(json.dumps(result, indent=2))
    return result


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m tao_sdk.agent_runner plan.json [secrets.json]")
        sys.exit(1)

    plan_path = sys.argv[1]
    creds_file = sys.argv[2] if len(sys.argv) > 2 else None

    with open(plan_path) as f:
        plan = json.load(f)

    execute_plan(plan, creds_file)


if __name__ == "__main__":
    main()
