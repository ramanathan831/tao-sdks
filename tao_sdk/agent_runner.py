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

import copy
import json
import logging
import os
import signal
import sys
from pathlib import Path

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

# Path to script_runner.py source (inlined into containers at runtime)
_SCRIPT_RUNNER_PATH = Path(__file__).parent / "script_runner.py"

# Default mount path prefix inside the container
_DEFAULT_MOUNT_PREFIX = "/mnt"


def _auto_detect_mounts(sdk) -> tuple[str | None, list | None]:
    """Auto-detect NFS/Lustre volumes and create Mount objects.

    Queries available volumes, then fetches storage permissions to get the
    correct path_prefix for the mount. Uses the Lepton mount format:
        from="node-nfs:<volume_name>", path=<path_prefix>, mount_path=<container_path>

    Returns (mount_path, mounts_list) where mount_path is the container
    path for the script runner, and mounts_list is the Lepton Mount objects.
    Returns (None, None) if no volumes found.
    """
    try:
        from leptonai.api.v1.types.deployment import Mount
    except ImportError:
        logger.warning("leptonai not available — skipping mount auto-detection")
        return None, None

    try:
        volumes = sdk.get_volumes()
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

    # Query storage permissions to get the path_prefix
    path_prefix = "/"
    try:
        handler = sdk._get_handler("lepton")
        # Get the node group ID that has this volume
        ngs = handler.api_client.nodegroup.list_all()
        ng_id = ngs[0].metadata.id_ if ngs else None
        if ng_id:
            perms = sdk.get_storage_permissions(volume["name"], ng_id)
            if perms and perms[0].get("path_prefix"):
                path_prefix = perms[0]["path_prefix"]
    except Exception as e:
        logger.warning("Failed to get storage permissions, using '/': %s", e)

    mount_path = f"{_DEFAULT_MOUNT_PREFIX}/{volume['name']}"
    # Lepton mount format: from="node-nfs:<name>", path=<path_prefix>
    mount = Mount.model_validate({
        "from": f"node-nfs:{volume['name']}",
        "path": path_prefix,
        "mount_path": mount_path,
    })
    logger.info(
        "Auto-detected volume '%s' (path=%s) → mount at %s",
        volume["name"], path_prefix, mount_path,
    )

    return mount_path, [mount]


def _build_script_runner_entrypoint(
    script_runner_config: dict,
    specs: dict,
    job_id: str,
    mount_path: str | None = None,
) -> dict:
    """Build an entrypoint that inlines script_runner.py as a heredoc.

    Returns an entrypoint dict compatible with LeptonHandler.create_job():
        {"command": str, "args_template": ""}

    The entire command is self-contained — no args_template needed since
    all arguments are baked into the command string.
    """
    runner_source = _SCRIPT_RUNNER_PATH.read_text()

    mode = script_runner_config.get("mode", "config")
    inputs_json = json.dumps(script_runner_config["inputs"])
    outputs_json = json.dumps(script_runner_config["outputs"])
    excludes_json = json.dumps(script_runner_config.get("upload_excludes", []))
    command_template = script_runner_config["command"]

    if mode == "args":
        # Args mode: specs is the flat args dict
        specs_json = json.dumps(script_runner_config.get("args", specs))
    else:
        specs_json = json.dumps(specs)

    runner_cmd = (
        "python /tmp/script_runner.py"
        f" --mode {mode}"
        f" --specs '{specs_json}'"
        f" --job-id '{job_id}'"
        f" --command '{command_template}'"
        f" --inputs '{inputs_json}'"
        f" --outputs '{outputs_json}'"
        + (f" --config-format {script_runner_config.get('config_format', 'toml')}" if mode == "config" else "")
        + f" --upload-excludes '{excludes_json}'"
        + (f" --mount-path '{mount_path}'" if mount_path else "")
        + (f" --flags '{json.dumps(script_runner_config.get('flags', []))}'" if script_runner_config.get("flags") else "")
    )

    # Heredoc delimiter MUST be on its own line — use newlines, not semicolons
    parts = [
        "pip install fsspec s3fs toml pandas pyyaml 2>/dev/null",
        f"cat > /tmp/script_runner.py << 'RUNNER_EOF'\n{runner_source}RUNNER_EOF",
    ]

    # Inline user script if source is provided (skill bank scripts
    # aren't available inside the container)
    script_source = script_runner_config.get("script_source")
    if script_source:
        parts.append(
            f"cat > /tmp/user_script.py << 'SCRIPT_EOF'\n{script_source}SCRIPT_EOF"
        )

    parts.append(runner_cmd)
    command = "\n".join(parts)

    return {
        "command": command,
        "args_template": "",
    }


def execute_plan(plan: dict, creds_file: str = None,
                 step_id: int = None) -> dict:
    """Execute a step from an approved plan.

    Validates readiness and delegates to execute_step. Defaults to the
    first step if step_id is not specified.

    Args:
        plan: Plan dict from Planner.generate_plan() or generate_plan().
        creds_file: Optional path to secrets.json.
        step_id: Optional step to execute. Defaults to first step.

    Returns:
        Dict with job_id, backend_job_id, status.
    """
    if not plan.get("ready"):
        issues = plan.get("blocking_issues", ["Unknown issue"])
        print("Plan is not ready to execute:")
        for issue in issues:
            print(f"  - {issue}")
        sys.exit(1)

    target = step_id if step_id is not None else plan["steps"][0]["step_id"]
    step = next((s for s in plan["steps"] if s["step_id"] == target), None)
    if not step:
        raise ValueError(f"Step {target} not found in plan")

    parallel = step.get("parallel") or (step.get("params") or {}).get("parallel")
    if parallel and parallel > 1:
        results = []
        for split_id in range(parallel):
            logger.info("Launching parallel split %d/%d for step %d",
                        split_id + 1, parallel, target)
            result = execute_step(plan, step_id=target,
                                  creds_file=creds_file,
                                  extra_args={"split_id": split_id})
            results.append(result)
        return results

    return execute_step(plan, step_id=target,
                        creds_file=creds_file)


def execute_step(plan: dict, step_id: int, creds_file: str = None,
                 extra_args: dict = None) -> dict:
    """Execute a single step from a plan.

    Unified execution path for all step types: action steps (from
    generate_plan), script steps, and skill steps (from
    generate_plan). Single-step plans use this via execute_plan.

    Args:
        plan: Plan dict from generate_plan() or generate_plan().
        step_id: The step_id to execute.
        creds_file: Optional path to secrets.json.
        extra_args: Additional args to resolve remaining placeholders
            (e.g., {"split_id": 3}).

    Returns:
        Dict with job_id, backend_job_id, status, step_id.
    """
    global _sdk, _job

    step = next((s for s in plan["steps"] if s["step_id"] == step_id), None)
    if not step:
        raise ValueError(f"Step {step_id} not found in plan")
    step = copy.deepcopy(step)

    # Resolve remaining placeholders with extra_args
    if extra_args:
        # Script runner args (for parallel steps like video generation)
        sr = (step.get("params") or step).get("script_runner")
        if sr and sr.get("args"):
            for key, val in sr["args"].items():
                if isinstance(val, str) and "{" in val:
                    try:
                        sr["args"][key] = val.format(**extra_args)
                    except KeyError:
                        pass

    sdk = TaoExecutionSDK(creds_file=creds_file)
    _sdk = sdk

    # Resolve {step_results:N} references from the job store.
    # These are emitted by the planner when a step's input depends on
    # a previous step's results_dir (only known after execution).
    # The agent_runner persists plan_id + step_id on every job, so we
    # can look up any prior step's results_dir atomically from SQLite.
    import re
    _STEP_RESULTS_RE = re.compile(r"\{step_results:(\d+)\}")
    plan_id = plan.get("plan_id", "")
    params_to_resolve = step.get("params") or step
    sr = params_to_resolve.get("script_runner")
    if sr and sr.get("args"):
        for key, val in sr["args"].items():
            if not isinstance(val, str):
                continue
            match = _STEP_RESULTS_RE.search(val)
            if match:
                ref_step_id = int(match.group(1))
                prev_job = sdk._store.get_job_by_plan_step(
                    plan_id, ref_step_id
                )
                if not prev_job or not prev_job.get("results_dir"):
                    raise ValueError(
                        f"Cannot resolve {{step_results:{ref_step_id}}} for "
                        f"arg '{key}': no completed job found for plan "
                        f"'{plan_id}' step {ref_step_id}. "
                        f"Run step {ref_step_id} first."
                    )
                sr["args"][key] = _STEP_RESULTS_RE.sub(
                    prev_job["results_dir"], val
                )
                logger.info(
                    "Resolved {step_results:%d} → %s",
                    ref_step_id, prev_job["results_dir"],
                )

    # Validate no unresolved templates remain
    _TEMPLATE_RE = re.compile(r"\{[a-zA-Z_]\w*\}")
    params_to_check = step.get("params") or step
    for source_name, source in [
        ("script_runner.args", (params_to_check.get("script_runner") or {}).get("args", {})),
    ]:
        if not source:
            continue
        for key, val in source.items():
            if isinstance(val, str) and _TEMPLATE_RE.search(val):
                raise ValueError(
                    f"Unresolved template in {source_name}['{key}']: {val}. "
                    f"Pass it via extra_args to execute_step()."
                )

    logger.info("Executing step %d: %s", step_id, step.get("name", ""))

    # Normalize step structure: action steps store details under "params",
    # script/skill steps store them directly on the step.
    params = step.get("params") or step

    # --- Resolve docker env vars ---
    # All standard credentials are passed to every container unconditionally.
    # No per-skill docker_env_vars_needed — the agent_runner handles it.
    docker_env_vars = {}
    _CRED_MAP = {
        "AWS_ACCESS_KEY_ID": "ACCESS_KEY",
        "AWS_SECRET_ACCESS_KEY": "SECRET_KEY",
        "AWS_ENDPOINT_URL": "S3_ENDPOINT_URL",
        "HF_TOKEN": "HF_TOKEN",
    }
    for env_key, cred_key in _CRED_MAP.items():
        value = sdk._creds.get(cred_key, os.environ.get(cred_key, ""))
        if value:
            docker_env_vars[env_key] = value

    # --- Build backend_details ---
    backend_details = copy.deepcopy(params.get("backend_details") or {})
    backend_details.setdefault("backend_type", "lepton")
    if params.get("gpu_spec_key"):
        backend_details["gpu_spec_key"] = params["gpu_spec_key"]
    if params.get("spec_params"):
        backend_details["spec_params"] = params["spec_params"]
    # Platform config (cpu_shape_preference, etc.) from plan level
    platform_config = plan.get("platform_config", {})
    if platform_config.get("cpu_shape_preference"):
        backend_details.setdefault("cpu_shape_preference",
                                   platform_config["cpu_shape_preference"])
    if step.get("type"):
        backend_details["step_type"] = step["type"]

    # --- Script runner mode ---
    script_runner_cfg = params.get("script_runner")
    pre_generated_job_id = None

    if script_runner_cfg:
        import uuid as _uuid
        pre_generated_job_id = str(_uuid.uuid4())

        docker_env_vars["TAO_API_JOB_ID"] = pre_generated_job_id

        # Pre-resolve specs BEFORE baking into heredoc.
        # This replicates what sdk.create_job does (data_sources injection,
        # spec_params resolution) so the script runner gets final specs.
        specs = copy.deepcopy(params.get("specs") or {})
        bucket = sdk._creds.get("S3_BUCKET_NAME", "")
        results_dir = f"s3://{bucket}/results/{pre_generated_job_id}" if bucket else ""

        if results_dir and not specs.get("results_dir"):
            specs["results_dir"] = results_dir

        # Pre-register job so spec_params can resolve
        action_name = step.get("action", step.get("name", "run"))
        sdk._store.create_job(
            job_id=pre_generated_job_id,
            network_arch=params.get("network_arch", ""),
            action=action_name,
            workspace_id=params.get("workspace_id", sdk._workspace_id),
            backend_type="lepton",
            results_dir=results_dir,
            base_checkpoint=params.get("base_checkpoint", ""),
            plan_id=plan.get("plan_id", ""),
            step_id=step_id,
        )

        # Inject dataset URIs into specs via data_sources
        skill_data_sources = params.get("data_sources", {}).get(action_name, {})
        if skill_data_sources:
            specs = sdk._inject_datasets_into_specs(
                specs,
                params.get("network_arch", ""),
                action_name,
                pre_generated_job_id,
                params.get("train_dataset_uri", ""),
                params.get("eval_dataset_uri", ""),
                bucket,
                data_format=params.get("data_format"),
                cloud_storage=sdk._create_cloud_storage(),
                data_sources={action_name: skill_data_sources},
            )

        # Apply spec_params (output_dir, resume_model, etc.)
        spec_params_config = params.get("spec_params", {}).get(action_name, {})
        if spec_params_config:
            for spec_key, inference_fn in spec_params_config.items():
                resolved = sdk._store.resolve_spec_param(pre_generated_job_id, inference_fn)
                if resolved is None:
                    continue
                parts = spec_key.split(".")
                target = specs
                for part in parts[:-1]:
                    if part not in target:
                        target[part] = {}
                    target = target[part]
                target[parts[-1]] = resolved
                logger.info("Pre-resolved spec_param: %s = %s", spec_key, resolved)

        # Auto-detect volumes and create mounts
        mount_path, mounts = _auto_detect_mounts(sdk)
        if mounts:
            backend_details["mounts"] = mounts

        entrypoint = _build_script_runner_entrypoint(
            script_runner_cfg,
            specs=specs,
            job_id=pre_generated_job_id,
            mount_path=mount_path,
        )
        backend_details["entrypoint"] = entrypoint
    else:
        raise ValueError(
            f"Step '{step.get('name', '')}' has no script_runner config. "
            f"Ensure the model's config.json has an 'actions' section."
        )

    # --- Create job ---
    network_arch = params.get("network_arch",
                              step.get("skill", step.get("name", "unknown")))

    job = sdk.create_job(
        network_arch=network_arch,
        workspace_id=params.get("workspace_id", sdk._workspace_id),
        train_dataset_uri=params.get("train_dataset_uri", ""),
        eval_dataset_uri=params.get("eval_dataset_uri", ""),
        base_checkpoint=params.get("base_checkpoint", ""),
        action=step.get("action", step.get("name", "run")),
        specs=params.get("specs") or {},
        backend_details=backend_details,
        image=params.get("image", step.get("image", "")),
        data_format=params.get("data_format"),
        docker_env_vars=docker_env_vars,
        job_id=pre_generated_job_id,
        plan_id=plan.get("plan_id", ""),
        step_id=step_id,
    )
    _job = job

    result = {
        "job_id": job.id,
        "backend_job_id": job.backend_job_id,
        "status": job.status,
        "step_id": step_id,
        "step_name": step.get("name", ""),
        "plan_id": plan["plan_id"],
    }

    logger.info("Job stored in %s", sdk._store._db_path)
    print(json.dumps(result, indent=2))
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Execute an approved TAO plan.",
        usage="python -m tao_sdk.agent_runner plan.json [secrets.json] [--step N]",
    )
    parser.add_argument("plan", help="Path to plan JSON file")
    parser.add_argument("creds", nargs="?", default=None,
                        help="Path to secrets.json (optional)")
    parser.add_argument("--step", type=int, default=None,
                        help="Step ID to execute (default: first step)")
    args = parser.parse_args()

    with open(args.plan) as f:
        plan = json.load(f)

    execute_plan(plan, creds_file=args.creds, step_id=args.step)


if __name__ == "__main__":
    main()
