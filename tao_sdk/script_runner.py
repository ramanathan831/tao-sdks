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

"""Lightweight job runner with S3 I/O via fsspec.

Replaces TAO Core's container_handler. Downloads declared inputs from S3,
rewrites spec paths to local, runs the command, uploads results. Supports
selective download (only annotation-referenced files) and Lustre/NFS mounts.

Gets inlined into containers at runtime via heredoc — no container rebuild
or dependency installation needed beyond fsspec.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import os
import shutil
import subprocess
import sys

import fsspec

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _is_remote(path: str) -> bool:
    return "://" in str(path)


def _s3_to_lustre(remote_path: str, mount_path: str) -> str:
    """Map an S3 URI to a deterministic Lustre path.

    s3://bucket/path/to/file → {mount_path}/bucket/path/to/file
    """
    after_proto = remote_path.split("://", 1)[1]
    return os.path.join(mount_path, after_proto)


def _parse_dot_part(part: str):
    """Parse a dot-path segment, returning (key, index) or (key, None).

    Examples: "datasets[0]" -> ("datasets", 0), "train" -> ("train", None)
    """
    import re
    m = re.match(r'^(\w+)\[(\d+)\]$', part)
    if m:
        return m.group(1), int(m.group(2))
    return part, None


def _get_nested(d: dict, dotted_key: str):
    """Get a value from a nested dict using dot-notation key.

    Supports array indices: "dataset.train.datasets[0].image_dir"
    """
    parts = dotted_key.split(".")
    for part in parts:
        key, idx = _parse_dot_part(part)
        if isinstance(d, dict):
            d = d.get(key)
        else:
            return None
        if idx is not None:
            if isinstance(d, list) and idx < len(d):
                d = d[idx]
            else:
                return None
    return d


def _set_nested(d: dict, dotted_key: str, value):
    """Set a value in a nested dict using dot-notation key.

    Supports array indices: "dataset.train.datasets[0].image_dir"
    """
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        key, idx = _parse_dot_part(part)
        if key not in d:
            d[key] = {} if idx is None else []
        d = d[key]
        if idx is not None:
            while len(d) <= idx:
                d.append({})
            d = d[idx]
    last_key, last_idx = _parse_dot_part(parts[-1])
    if last_idx is not None:
        if last_key not in d:
            d[last_key] = []
        while len(d[last_key]) <= last_idx:
            d[last_key].append(None)
        d[last_key][last_idx] = value
    else:
        d[last_key] = value


def _parse_selective_config(input_cfg: dict) -> tuple[str | None, str, list[str]]:
    """Parse the selective download config from an input declaration.

    Format: {"selective": {"annotation": "key", "format": "json", "keys": ["video"]}}

    Returns (annotation_ref, format, keys) or (None, "", []) if not selective.
    """
    selective = input_cfg.get("selective")
    if not isinstance(selective, dict):
        return None, "", []
    return (
        selective.get("annotation"),
        selective.get("format", "json"),
        selective.get("keys", ["video"]),
    )


def download_file(remote_path: str, local_path: str):
    """Download a single file from S3 to local."""
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    if os.path.exists(local_path):
        logger.info("Already exists: %s", local_path)
        return
    with fsspec.open(remote_path, "rb") as src, open(local_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    logger.info("Downloaded: %s → %s", remote_path, local_path)


def download_folder(remote_path: str, local_path: str):
    """Download an entire folder from S3 to local."""
    fs, _ = fsspec.core.url_to_fs(remote_path)
    root = remote_path.split("://", 1)[1]
    proto = remote_path.split("://")[0]
    files = fs.glob(f"{root}/**")
    for f in files:
        if fs.isdir(f):
            continue
        rel = f[len(root):].lstrip("/")
        local_file = os.path.join(local_path, rel)
        remote_file = f"{proto}://{f}"
        download_file(remote_file, local_file)
    logger.info("Downloaded folder: %s (%d files)", remote_path, len(files))


def parse_references(annotation_path: str, fmt: str = "json",
                     keys: list[str] | None = None) -> set[str]:
    """Extract file references from an annotation file.

    Supports multiple formats — all model-specific parsing is driven
    by the skill config, not hardcoded here.

    Args:
        annotation_path: Local path to the annotation file.
        fmt: Annotation format ('json', 'jsonl', 'csv', 'parquet').
        keys: Column/field names to extract as file paths.

    Returns:
        Set of relative file paths referenced in the annotation.
    """
    keys = keys or ["video"]
    paths = set()

    if fmt == "json":
        with open(annotation_path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]
        for entry in data:
            for key in keys:
                val = entry.get(key, "")
                if val:
                    paths.add(val)

    elif fmt == "jsonl":
        with open(annotation_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                for key in keys:
                    val = entry.get(key, "")
                    if val:
                        paths.add(val)

    elif fmt == "csv":
        import csv
        with open(annotation_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                for key in keys:
                    val = row.get(key, "")
                    if val:
                        paths.add(val)

    elif fmt == "parquet":
        import pandas as pd
        df = pd.read_parquet(annotation_path)
        for key in keys:
            if key in df.columns:
                paths.update(df[key].dropna().astype(str).tolist())

    return paths


def download_selective(remote_dir: str, local_dir: str,
                       annotation_data=None, video_key: str = "video",
                       annotation_path: str = None, fmt: str = "json",
                       keys: list[str] | None = None):
    """Download only files referenced in the annotation.

    Supports two calling patterns:
      - Legacy: annotation_data (list) + video_key (string)
      - New: annotation_path (file) + fmt + keys (from skill config)
    """
    if annotation_path and os.path.exists(annotation_path):
        paths = parse_references(annotation_path, fmt, keys)
    elif annotation_data is not None:
        # Legacy: in-memory annotation data with single key
        paths = set()
        for entry in annotation_data:
            val = entry.get(video_key, "")
            if val:
                paths.add(val)
    else:
        logger.warning("No annotation data for selective download")
        return

    root = remote_dir.rstrip("/")
    logger.info("Selective download: %d files from %s", len(paths), remote_dir)
    for rel_path in paths:
        remote_file = f"{root}/{rel_path}"
        local_file = os.path.join(local_dir, rel_path)
        download_file(remote_file, local_file)


def upload_results(local_dir: str, remote_dir: str,
                   excludes: list[str] | None = None):
    """Upload local results to S3, excluding patterns."""
    import time
    excludes = excludes or []

    # Count files first for progress tracking
    files_to_upload = []
    for dirpath, _, filenames in os.walk(local_dir):
        for fname in filenames:
            local_file = os.path.join(dirpath, fname)
            rel = os.path.relpath(local_file, local_dir)
            if any(fnmatch.fnmatch(rel, pat) for pat in excludes):
                continue
            files_to_upload.append((local_file, rel))

    total = len(files_to_upload)
    if total == 0:
        logger.info("No files to upload from %s", local_dir)
        return

    total_bytes = sum(os.path.getsize(f) for f, _ in files_to_upload)
    logger.info("Uploading %d files (%.1f MB) to %s",
                total, total_bytes / 1024 / 1024, remote_dir)

    uploaded_bytes = 0
    start_time = time.time()
    for i, (local_file, rel) in enumerate(files_to_upload, 1):
        file_size = os.path.getsize(local_file)
        remote_file = f"{remote_dir.rstrip('/')}/{rel}"
        with open(local_file, "rb") as src, fsspec.open(remote_file, "wb") as dst:
            shutil.copyfileobj(src, dst)
        uploaded_bytes += file_size
        elapsed = time.time() - start_time
        rate_mbps = (uploaded_bytes / 1024 / 1024) / elapsed if elapsed > 0 else 0
        remaining = total - i
        eta = (remaining * elapsed / i) if i > 0 else 0
        logger.info("Uploaded [%d/%d] %s (%.1f MB, %.1f MB/s, ETA %.0fs)",
                     i, total, rel, file_size / 1024 / 1024, rate_mbps, eta)

    elapsed = time.time() - start_time
    logger.info("Upload complete: %d files, %.1f MB in %.0fs (%.1f MB/s)",
                total, total_bytes / 1024 / 1024, elapsed,
                (total_bytes / 1024 / 1024) / elapsed if elapsed > 0 else 0)


def run(specs: dict, job_id: str, command: str, inputs: dict,
        outputs: dict, config_format: str = "toml",
        upload_excludes: list[str] | None = None,
        mount_path: str | None = None):
    """Run a job with S3 I/O.

    Args:
        specs: The spec dict with S3 paths.
        job_id: Unique job identifier.
        command: Command template (use {config_path} for spec file).
        inputs: Input declarations from skill config.
        outputs: Output declarations from skill config.
        config_format: How to write the spec file (toml, yaml, json).
        upload_excludes: Patterns to exclude from upload.
        mount_path: If set, use Lustre/NFS mount instead of downloading.
    """
    results_dir = f"/results/{job_id}"
    os.makedirs(results_dir, exist_ok=True)

    # Phase 1: Download inputs and rewrite spec paths
    annotation_cache = {}  # cache parsed annotations for selective download

    for spec_key, input_cfg in inputs.items():
        remote_path = _get_nested(specs, spec_key)
        if not remote_path or not _is_remote(remote_path):
            continue

        input_type = input_cfg.get("type", "file")

        # Determine local destination: Lustre (persistent) or container disk (ephemeral)
        if mount_path:
            lustre_path = _s3_to_lustre(remote_path, mount_path)
            if input_type == "file":
                # For files, lustre_path is the exact file location
                if os.path.exists(lustre_path):
                    logger.info("Lustre hit: %s", lustre_path)
                    _set_nested(specs, spec_key, lustre_path)
                    if lustre_path.endswith(".json"):
                        with open(lustre_path) as f:
                            annotation_cache[spec_key] = json.load(f)
                    continue
                # Miss: download from S3 to Lustre (persists for future jobs)
                logger.info("Lustre miss, downloading: %s → %s", remote_path, lustre_path)
                download_file(remote_path, lustre_path)
                _set_nested(specs, spec_key, lustre_path)
                if lustre_path.endswith(".json"):
                    with open(lustre_path) as f:
                        annotation_cache[spec_key] = json.load(f)
                continue

            elif input_type == "folder":
                # For folders, lustre_path is the directory
                ann_ref, sel_fmt, sel_keys = _parse_selective_config(input_cfg)
                video_key = sel_keys[0] if sel_keys else "video"
                if ann_ref and ann_ref in annotation_cache:
                    # Check if all referenced files exist on Lustre
                    paths = {e.get(video_key, "") for e in annotation_cache[ann_ref] if e.get(video_key)}
                    all_present = all(os.path.exists(os.path.join(lustre_path, p)) for p in paths)
                    if all_present:
                        logger.info("Lustre hit (selective, %d files): %s", len(paths), lustre_path)
                        _set_nested(specs, spec_key, lustre_path)
                        continue
                    # Miss: selectively download to Lustre
                    logger.info("Lustre miss (selective), downloading %d files to %s", len(paths), lustre_path)
                    download_selective(remote_path, lustre_path,
                                       annotation_cache[ann_ref], video_key)
                else:
                    if os.path.exists(lustre_path) and os.listdir(lustre_path):
                        logger.info("Lustre hit (folder): %s", lustre_path)
                        _set_nested(specs, spec_key, lustre_path)
                        continue
                    logger.info("Lustre miss (folder), downloading: %s → %s", remote_path, lustre_path)
                    download_folder(remote_path, lustre_path)
                _set_nested(specs, spec_key, lustre_path)
                continue

        # No mount: download to container-local disk
        local_base = os.path.join(results_dir, "inputs", spec_key.replace(".", "_"))

        if input_type == "file":
            fname = os.path.basename(remote_path.rstrip("/"))
            local_file = os.path.join(local_base, fname)
            download_file(remote_path, local_file)
            _set_nested(specs, spec_key, local_file)
            if local_file.endswith(".json"):
                with open(local_file) as f:
                    annotation_cache[spec_key] = json.load(f)

        elif input_type == "folder":
            ann_ref, sel_fmt, sel_keys = _parse_selective_config(input_cfg)
            video_key = sel_keys[0] if sel_keys else "video"
            if ann_ref and ann_ref in annotation_cache:
                download_selective(remote_path, local_base,
                                   annotation_cache[ann_ref], video_key)
            else:
                download_folder(remote_path, local_base)
            _set_nested(specs, spec_key, local_base)

    # Rewrite output paths to local (or Lustre for persistence across jobs)
    output_remote_map = {}
    for spec_key, output_cfg in outputs.items():
        remote_path = _get_nested(specs, spec_key)
        if remote_path and _is_remote(remote_path):
            if mount_path:
                # Write to Lustre — persists for downstream jobs (e.g., gap analysis)
                local_path = _s3_to_lustre(remote_path, mount_path)
            else:
                local_path = os.path.join(results_dir, spec_key.replace(".", "_"))
            os.makedirs(local_path, exist_ok=True)
            output_remote_map[local_path] = remote_path
            _set_nested(specs, spec_key, local_path)
        elif not remote_path:
            local_path = os.path.join(results_dir, spec_key.replace(".", "_"))
            os.makedirs(local_path, exist_ok=True)
            _set_nested(specs, spec_key, local_path)
            output_remote_map[local_path] = ""

    # Phase 2: Write config file
    config_path = os.path.join(results_dir, f"spec.{config_format}")
    if config_format == "toml":
        import toml
        with open(config_path, "w") as f:
            toml.dump(specs, f)
    elif config_format == "yaml":
        import yaml
        with open(config_path, "w") as f:
            yaml.dump(specs, f)
    else:
        with open(config_path, "w") as f:
            json.dump(specs, f, indent=2)
    logger.info("Config written: %s", config_path)

    # Phase 3: Run command
    resolved_command = command.format(config_path=config_path)
    logger.info("Running: %s", resolved_command)
    result = subprocess.run(resolved_command, shell=True)
    if result.returncode != 0:
        logger.error("Command failed with exit code %d", result.returncode)
        sys.exit(result.returncode)

    # Phase 4: Upload outputs
    for local_path, remote_path in output_remote_map.items():
        if remote_path and os.path.isdir(local_path):
            upload_results(local_path, remote_path, upload_excludes)
        elif remote_path and os.path.isfile(local_path):
            with open(local_path, "rb") as src, fsspec.open(remote_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            logger.info("Uploaded: %s", remote_path)

    logger.info("Job complete.")


def run_args(args_dict: dict, job_id: str, command: str, inputs: dict,
             outputs: dict, upload_excludes: list[str] | None = None,
             mount_path: str | None = None,
             flags: list[str] | None = None):
    """Run a job with S3 I/O in args mode.

    Like run(), but for scripts that take CLI args instead of a config file.
    The args_dict is a flat dict of arg_name → value, and the command is
    invoked with --arg_name value for each entry. Flags are appended as
    --flag_name with no value (for argparse store_true arguments).

    Args:
        args_dict: Flat dict of CLI arg names to values (may contain S3 URIs).
        flags: List of flag names to append as --name (no value).
        job_id: Unique job identifier.
        command: Base command (e.g., "python /path/to/script.py").
        inputs: Input declarations keyed by arg name.
        outputs: Output declarations keyed by arg name.
        upload_excludes: Patterns to exclude from upload.
        mount_path: If set, use Lustre/NFS mount for S3 paths.
    """
    results_dir = f"/results/{job_id}"
    os.makedirs(results_dir, exist_ok=True)

    # Phase 1: Download inputs and rewrite arg values to local paths
    annotation_cache = {}

    for arg_name, input_cfg in inputs.items():
        remote_path = args_dict.get(arg_name)
        if not remote_path or not _is_remote(remote_path):
            continue

        input_type = input_cfg.get("type", "file")

        # Lustre mode
        if mount_path:
            lustre_path = _s3_to_lustre(remote_path, mount_path)
            if input_type == "file":
                if os.path.exists(lustre_path):
                    logger.info("Lustre hit: %s", lustre_path)
                    args_dict[arg_name] = lustre_path
                    if lustre_path.endswith(".json"):
                        with open(lustre_path) as f:
                            annotation_cache[arg_name] = json.load(f)
                    continue
                logger.info("Lustre miss, downloading: %s → %s", remote_path, lustre_path)
                download_file(remote_path, lustre_path)
                args_dict[arg_name] = lustre_path
                if lustre_path.endswith(".json"):
                    with open(lustre_path) as f:
                        annotation_cache[arg_name] = json.load(f)
                continue

            elif input_type == "folder":
                ann_ref, sel_fmt, sel_keys = _parse_selective_config(input_cfg)
                video_key = sel_keys[0] if sel_keys else "video"
                if ann_ref and ann_ref in annotation_cache:
                    paths = {e.get(video_key, "") for e in annotation_cache[ann_ref] if e.get(video_key)}
                    all_present = all(os.path.exists(os.path.join(lustre_path, p)) for p in paths)
                    if all_present:
                        logger.info("Lustre hit (selective, %d files): %s", len(paths), lustre_path)
                        args_dict[arg_name] = lustre_path
                        continue
                    logger.info("Lustre miss (selective), downloading %d files to %s", len(paths), lustre_path)
                    download_selective(remote_path, lustre_path,
                                       annotation_cache[ann_ref], video_key)
                else:
                    if os.path.exists(lustre_path) and os.listdir(lustre_path):
                        logger.info("Lustre hit (folder): %s", lustre_path)
                        args_dict[arg_name] = lustre_path
                        continue
                    logger.info("Lustre miss (folder), downloading: %s → %s", remote_path, lustre_path)
                    download_folder(remote_path, lustre_path)
                args_dict[arg_name] = lustre_path
                continue

        # No mount: download to container-local disk
        local_base = os.path.join(results_dir, "inputs", arg_name.replace("-", "_"))

        if input_type == "file":
            fname = os.path.basename(remote_path.rstrip("/"))
            local_file = os.path.join(local_base, fname)
            download_file(remote_path, local_file)
            args_dict[arg_name] = local_file
            if local_file.endswith(".json"):
                with open(local_file) as f:
                    annotation_cache[arg_name] = json.load(f)

        elif input_type == "folder":
            ann_ref, sel_fmt, sel_keys = _parse_selective_config(input_cfg)
            video_key = sel_keys[0] if sel_keys else "video"
            if ann_ref and ann_ref in annotation_cache:
                download_selective(remote_path, local_base,
                                   annotation_cache[ann_ref], video_key)
            else:
                download_folder(remote_path, local_base)
            args_dict[arg_name] = local_base

    # Rewrite output paths to local
    output_remote_map = {}
    for arg_name, output_cfg in outputs.items():
        remote_path = args_dict.get(arg_name)
        if remote_path and _is_remote(remote_path):
            output_type = output_cfg.get("type", "folder")
            if mount_path:
                local_path = _s3_to_lustre(remote_path, mount_path)
            else:
                local_path = os.path.join(results_dir, "outputs", arg_name.replace("-", "_"))
            if output_type == "folder":
                os.makedirs(local_path, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
            output_remote_map[local_path] = remote_path
            args_dict[arg_name] = local_path

    # Phase 2: Build and run command with CLI args
    # Build CLI args: --key 'value' for regular args, --key for flags
    cli_parts = []
    for k, v in args_dict.items():
        cli_parts.append(f"--{k} '{v}'")
    for flag in (flags or []):
        cli_parts.append(f"--{flag}")
    cli_args = " ".join(cli_parts)
    full_command = f"{command} {cli_args}"
    logger.info("Running: %s", full_command)
    result = subprocess.run(full_command, shell=True)
    if result.returncode != 0:
        logger.error("Command failed with exit code %d", result.returncode)
        sys.exit(result.returncode)

    # Phase 3: Upload outputs
    for local_path, remote_path in output_remote_map.items():
        if remote_path and os.path.isdir(local_path):
            upload_results(local_path, remote_path, upload_excludes)
        elif remote_path and os.path.isfile(local_path):
            with open(local_path, "rb") as src, fsspec.open(remote_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            logger.info("Uploaded: %s → %s", local_path, remote_path)

    logger.info("Job complete.")


def main():
    parser = argparse.ArgumentParser(description="TAONext Script Runner")
    parser.add_argument("--mode", default="config", choices=["config", "args"],
                        help="config: write spec file; args: pass CLI args")
    parser.add_argument("--specs", required=True, help="JSON specs/args string")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--command", required=True, help="Command template")
    parser.add_argument("--inputs", required=True, help="JSON inputs declaration")
    parser.add_argument("--outputs", required=True, help="JSON outputs declaration")
    parser.add_argument("--config-format", default="toml")
    parser.add_argument("--upload-excludes", default="[]", help="JSON list of exclude patterns")
    parser.add_argument("--mount-path", default=None, help="Lustre/NFS mount path")
    parser.add_argument("--flags", default="[]", help="JSON list of flag names (store_true args)")
    args = parser.parse_args()

    if args.mode == "args":
        run_args(
            args_dict=json.loads(args.specs),
            job_id=args.job_id,
            command=args.command,
            inputs=json.loads(args.inputs),
            outputs=json.loads(args.outputs),
            upload_excludes=json.loads(args.upload_excludes),
            mount_path=args.mount_path,
            flags=json.loads(args.flags),
        )
    else:
        run(
            specs=json.loads(args.specs),
            job_id=args.job_id,
            command=args.command,
            inputs=json.loads(args.inputs),
            outputs=json.loads(args.outputs),
            config_format=args.config_format,
            upload_excludes=json.loads(args.upload_excludes),
            mount_path=args.mount_path,
        )


if __name__ == "__main__":
    main()
