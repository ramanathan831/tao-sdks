"""Entrypoint builder for TAO SDK.

Builds self-contained shell commands that inline script_runner.py as a
heredoc. The entrypoint handles S3 data download/upload, spec file
writing, and command execution inside containers.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_SCRIPT_RUNNER_PATH = Path(__file__).parent / "script_runner.py"


def build_script_runner_entrypoint(
    script_runner_config: dict,
    specs: dict,
    job_id: str,
    mount_path: str | None = None,
) -> dict:
    """Build an entrypoint that inlines script_runner.py as a heredoc.

    The script_runner handles data download from S3, spec file writing,
    command execution, and result upload — all inside the container.

    Args:
        script_runner_config: Dict with keys:
            - command: Shell command template (e.g., "clip train -e {config_path}")
            - mode: "config" (write spec file) or "args" (pass as CLI args)
            - inputs: Dict of input spec paths → S3 URIs
            - outputs: Dict of output spec paths
            - config_format: "yaml", "toml", or "json" (for config mode)
            - upload_excludes: List of glob patterns to skip during upload
            - flags: List of boolean CLI flags (args mode)
            - args: Dict of CLI args (args mode, overrides specs)
            - script_source: Optional Python script to inline
        specs: Fully resolved spec dict (agent already applied overrides).
        job_id: Unique job identifier.
        mount_path: Optional container mount path for Lustre/NFS caching.

    Returns:
        Entrypoint dict: {"command": str, "args_template": ""}
    """
    runner_source = _SCRIPT_RUNNER_PATH.read_text()

    mode = script_runner_config.get("mode", "config")
    inputs_json = json.dumps(script_runner_config.get("inputs", {}))
    outputs_json = json.dumps(script_runner_config.get("outputs", {}))
    excludes_json = json.dumps(script_runner_config.get("upload_excludes", []))
    command_template = script_runner_config["command"]

    if mode == "args":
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
        + (f" --config-format {script_runner_config.get('config_format', 'toml')}"
           if mode == "config" else "")
        + f" --upload-excludes '{excludes_json}'"
        + (f" --mount-path '{mount_path}'" if mount_path else "")
        + (f" --flags '{json.dumps(script_runner_config.get('flags', []))}'"
           if script_runner_config.get("flags") else "")
    )

    parts = [
        "pip install fsspec s3fs toml pandas pyyaml 2>/dev/null",
        f"cat > /tmp/script_runner.py << 'RUNNER_EOF'\n{runner_source}RUNNER_EOF",
    ]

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
