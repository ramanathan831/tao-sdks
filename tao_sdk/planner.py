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

"""Planning module: resolves skills, prerequisites, and assembles execution plans."""

import copy
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Optional

import yaml

from tao_sdk.models import CredentialError

logger = logging.getLogger(__name__)

# Skill bank discovery order:
# 1. Explicit skill_bank_path argument to SkillBank()
# 2. TAO_SKILL_BANK_PATH env var
# 3. tao-skill-marketplace submodule (canonical source of truth)
# 4. skill-bank/ relative to repo root (legacy fallback for development)
_SUBMODULE_SKILL_BANK = Path(__file__).parent.parent / "tao-skills-external"


def _discover_skill_bank() -> Path:
    env_path = os.environ.get("TAO_SKILL_BANK_PATH")
    if env_path:
        return Path(env_path)
    if _SUBMODULE_SKILL_BANK.is_dir():
        return _SUBMODULE_SKILL_BANK
    return Path(__file__).parent.parent / "skill-bank"

_DEFAULT_SKILL_BANK = _discover_skill_bank()


class SkillBank:
    """Loads and provides access to skill files (Markdown with YAML frontmatter)."""

    # Directory mapping for the 4-layer taxonomy.
    # Model skills live in both models/ and data/ — search both.
    _MODEL_DIRS = ["models", "data"]
    _WORKFLOW_DIR = "applications"
    _PLATFORM_DIR = "platform"

    # Legacy directory names (tao-skill-marketplace layout)
    _LEGACY_MODEL_DIR = "model"
    _LEGACY_WORKFLOW_DIR = "workflow"

    def __init__(self, skill_bank_path: str = None):
        self._path = Path(skill_bank_path) if skill_bank_path else _DEFAULT_SKILL_BANK
        self._cache: dict[str, dict] = {}
        self._is_legacy = self._detect_legacy_layout()

    def _detect_legacy_layout(self) -> bool:
        """Detect if the skill bank uses the legacy directory layout."""
        return (self._path / self._LEGACY_MODEL_DIR).is_dir() and not (
            self._path / "models"
        ).is_dir()

    @staticmethod
    def _parse_skill_file(path: Path) -> dict:
        """Parse a skill file. Supports both .md (YAML frontmatter) and .yaml."""
        content = path.read_text()
        if path.suffix == ".md":
            # Split YAML frontmatter from Markdown body
            if content.startswith("---"):
                parts = content.split("---", 2)
                if len(parts) >= 3:
                    frontmatter = parts[1]
                    body = parts[2].strip()
                    skill = yaml.safe_load(frontmatter) or {}
                    skill["_body"] = body
                    return skill
            # No frontmatter — treat entire content as body
            return {"_body": content}
        else:
            return yaml.safe_load(content) or {}

    def _resolve_dirs(self, skill_type: str) -> list[str]:
        """Map a logical skill type to the actual directory name(s) to search."""
        if self._is_legacy:
            return [skill_type]  # model, workflow, platform as-is
        if skill_type == "model":
            return self._MODEL_DIRS
        if skill_type == "workflow":
            return [self._WORKFLOW_DIR]
        if skill_type == "platform":
            return [self._PLATFORM_DIR]
        return [skill_type]

    def _find_skill_path(self, skill_type: str, file_name: str) -> Path | None:
        """Find a skill directory or file across resolved directories."""
        for d in self._resolve_dirs(skill_type):
            dir_path = self._path / d / file_name
            if dir_path.is_dir():
                return dir_path
            md_path = self._path / d / f"{file_name}.md"
            if md_path.exists():
                return md_path
            yaml_path = self._path / d / f"{file_name}.yaml"
            if yaml_path.exists():
                return yaml_path
        return None

    def get_skill(self, skill_type: str, name: str) -> dict:
        """Load a skill by type and name.

        Looks for .md first, falls back to .yaml for backwards compatibility.

        Args:
            skill_type: One of 'workflow', 'model', 'platform', 'sdk'.
            name: Skill name (e.g., 'normal-train', 'clip', 'lepton').

        Returns:
            Parsed skill dict. Markdown body available as '_body' key.

        Raises:
            FileNotFoundError: If the skill file does not exist.
        """
        file_name = name.replace("_", "-")
        cache_key = f"{skill_type}/{file_name}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        found = self._find_skill_path(skill_type, file_name)
        if found is None:
            raise FileNotFoundError(
                f"Skill not found: {skill_type}/{name} "
                f"(searched {self._resolve_dirs(skill_type)} in {self._path})"
            )

        if found.is_dir():
            inner_md = found / f"{file_name}.md"
            if inner_md.exists():
                path = inner_md
            else:
                md_files = list(found.glob("*.md"))
                if md_files:
                    path = md_files[0]
                else:
                    raise FileNotFoundError(
                        f"Skill package found but no .md file in {found}"
                    )
        else:
            path = found

        skill = self._parse_skill_file(path)
        self._cache[cache_key] = skill
        return skill

    def _find_model_dir(self, model_name: str) -> Path | None:
        """Find the directory for a model skill, searching models/ and data/."""
        file_name = model_name.replace("_", "-")
        for d in self._resolve_dirs("model"):
            model_dir = self._path / d / file_name
            if model_dir.is_dir():
                return model_dir
        return None

    def get_model_config(self, model_name: str) -> dict:
        """Load config.json from a model skill package.

        Searches both models/ and data/ directories.
        Returns empty dict if no config.json exists.
        """
        model_dir = self._find_model_dir(model_name)
        if model_dir:
            config_path = model_dir / "config.json"
            if config_path.exists():
                with open(config_path) as f:
                    return json.load(f)
        return {}

    def get_default_specs(self, model_name: str, action: str = None) -> dict | None:
        """Load default specs from a model skill package.

        Tries action-specific file first (defaults-{action}.json), then
        falls back to defaults.json. Returns None if neither exists.
        """
        model_dir = self._find_model_dir(model_name)
        if not model_dir:
            return None

        # Try action-specific defaults first
        if action:
            action_path = model_dir / f"defaults-{action}.json"
            if action_path.exists():
                with open(action_path) as f:
                    return json.load(f)

        # Fall back to generic defaults.json
        defaults_path = model_dir / "defaults.json"
        if defaults_path.exists():
            with open(defaults_path) as f:
                return json.load(f)
        return None

    def get_workflow_config(self, workflow_name: str) -> dict | None:
        """Load config.json from a workflow skill package.

        Returns None if no config.json exists (flat workflow .md).
        """
        file_name = workflow_name.replace("_", "-")
        workflow_dir = self._resolve_dirs("workflow")[0]
        config_path = self._path / workflow_dir / file_name / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                return json.load(f)
        return None

    def get_platform_config(self, platform_name: str) -> dict:
        """Load config.json from a platform skill package.

        Returns empty dict if no config.json exists.
        """
        file_name = platform_name.replace("_", "-")
        platform_dir = self._resolve_dirs("platform")[0]
        config_path = self._path / platform_dir / file_name / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                return json.load(f)
        return {}

    def list_skills(self, skill_type: str) -> list[str]:
        """List available skill names for a type."""
        names = set()
        for d in self._resolve_dirs(skill_type):
            type_dir = self._path / d
            if not type_dir.exists():
                continue
            names |= {p.stem for p in type_dir.glob("*.md")}
            names |= {p.stem for p in type_dir.glob("*.yaml")}
            names |= {p.name for p in type_dir.iterdir() if p.is_dir()}
        return list(names)

    def get_catalog(self) -> list[dict]:
        """Build a lightweight skill catalog for agent discovery.

        Scans all skill directories and returns a compact index with
        name, layer, description, actions, tags, and file path for
        each skill. The agent uses this to pick the right skill, then
        reads the config.json / .md directly from the path.

        Returns:
            List of skill summary dicts, sorted by layer then name.
        """
        catalog = []
        layer_dirs = {
            "applications": self._resolve_dirs("workflow"),
            "models": [d for d in self._resolve_dirs("model")
                       if d == "models"],
            "data": [d for d in self._resolve_dirs("model")
                     if d == "data"],
            "platform": self._resolve_dirs("platform"),
        }

        for layer, dirs in layer_dirs.items():
            for d in dirs:
                type_dir = self._path / d
                if not type_dir.exists():
                    continue
                for skill_dir in sorted(type_dir.iterdir()):
                    if not skill_dir.is_dir():
                        continue
                    config_path = skill_dir / "config.json"
                    if not config_path.exists():
                        continue
                    with open(config_path) as f:
                        config = json.load(f)
                    entry = {
                        "name": config.get("name", skill_dir.name),
                        "layer": layer,
                        "description": config.get("description", ""),
                        "actions": list(config.get("actions", {}).keys()),
                        "tags": config.get("tags", []),
                        "path": str(skill_dir),
                    }
                    catalog.append(entry)

        return catalog


class Planner:
    """Generates structured execution plans from user intent.

    The planner is deterministic — no LLM calls. It resolves skills,
    fetches default specs, checks prerequisites, and assembles a plan
    dict that the agent presents to the user for review.
    """

    def __init__(self, sdk, skill_bank: SkillBank = None):
        self._sdk = sdk
        self._skill_bank = skill_bank or SkillBank()

    def generate_plan(
        self,
        intent: str,
        network_arch: str,
        action: str = "train",
        train_dataset_uri: str = "",
        eval_dataset_uri: str = "",
        base_checkpoint: str = "",
        platform: str = "lepton",
        image: str = None,
        backend_details: dict = None,
        spec_overrides: dict = None,
        workspace_id: str = None,
        data_format: str = None,
        storage_root: str = None,
        extra_args: dict = None,
        workflow: str = None,
        iteration: int = 1,
    ) -> dict:
        """Generate a structured execution plan.

        Unified entry point for all plan types. When workflow is None,
        generates a single action step. When workflow is set, reads
        stages from the workflow config.json.

        Args:
            intent: Natural language description of what the user wants.
            network_arch: Model architecture name (e.g., 'cosmos-rl').
            action: Action for single-step plans (default: 'train').
            train_dataset_uri: Training dataset URI.
            eval_dataset_uri: Evaluation dataset URI.
            base_checkpoint: Pretrained checkpoint URI.
            platform: Compute platform (default: 'lepton').
            image: Docker image override.
            backend_details: Platform-specific params (resource_shape, etc.).
            spec_overrides: Dict of spec keys to override from defaults.
            workspace_id: Workspace ID for output artifacts.
            data_format: Dataset format name for resolving media paths.
            storage_root: S3 root for workflow artifacts.
            extra_args: Additional context for args resolution.
            workflow: Workflow name (e.g., 'deft-cosmos-rl'). If None,
                generates a single action step.
            iteration: Iteration number for multi-step workflows.

        Returns:
            Plan dict ready for user review and execution.
        """
        plan_id = str(uuid.uuid4())[:8]
        extra_args = extra_args or {}

        # --- Resolve skills and configs ---
        model_skill = self._resolve_model(network_arch)  # .md for _body (agent docs)
        model_config = self._skill_bank.get_model_config(network_arch)  # config.json
        platform_config_json = self._skill_bank.get_platform_config(platform)  # config.json

        # Workflow: read config.json for prerequisites, .md for agent docs
        if workflow:
            workflow_config = self._skill_bank.get_workflow_config(workflow) or {}
        else:
            workflow_config = {}

        # --- Resolve prerequisites (from config.json) ---
        prereq_context = {
            "model": model_config.get("network_arch", network_arch),
            "train_dataset_uri": train_dataset_uri,
            "eval_dataset_uri": eval_dataset_uri,
            "kpi_dataset_uri": eval_dataset_uri,
            "base_checkpoint": base_checkpoint,
            "init_checkpoint": base_checkpoint,
            "platform": platform,
            "workspace_id": workspace_id or self._sdk._workspace_id,
        }
        if extra_args:
            prereq_context.update(extra_args)
        prereqs = self._resolve_prerequisites(
            workflow_config=workflow_config,
            model_config=model_config,
            prereq_context=prereq_context,
        )
        # Propagate any defaults resolved by _resolve_prerequisites into
        # extra_args so _build_workflow_steps can reference them.
        if extra_args is None:
            extra_args = {}
        for name, entry in prereqs.items():
            if entry.get("from_default") and name not in extra_args:
                extra_args[name] = entry["value"]

        # --- Check credentials (from config.json) ---
        cred_status = self._check_credentials(platform_config_json, model_config)

        # --- Platform config ---
        resource_defaults = platform_config_json.get("resource_defaults", {})
        platform_config = {
            "cpu_shape_preference": resource_defaults.get("cpu_shape_preference", []),
        }

        # --- Build steps ---
        if workflow:
            # Auto-generate storage_root for workflow plans if not provided
            if not storage_root:
                bucket = self._sdk._creds.get("S3_BUCKET_NAME", "")
                if bucket:
                    storage_root = (
                        f"s3://{bucket}/results/{workflow}/{plan_id}"
                        f"/iter_{iteration}"
                    )
            steps = self._build_workflow_steps(
                workflow=workflow,
                network_arch=network_arch,
                platform=platform,
                storage_root=storage_root or "",
                iteration=iteration,
                train_dataset_uri=train_dataset_uri,
                eval_dataset_uri=eval_dataset_uri,
                base_checkpoint=base_checkpoint,
                spec_overrides=spec_overrides,
                extra_args=extra_args,
                backend_details=backend_details,
            )
        else:
            steps = [self._build_action_step(
                step_id=1,
                name=f"Run {action.title()} Job",
                network_arch=network_arch,
                action=action,
                train_dataset_uri=train_dataset_uri,
                eval_dataset_uri=eval_dataset_uri,
                base_checkpoint=base_checkpoint,
                platform=platform,
                image=image,
                backend_details=backend_details,
                spec_overrides=spec_overrides,
                workspace_id=workspace_id,
                data_format=data_format,
                storage_root=storage_root,
                extra_args=extra_args,
                model_skill=model_skill,
                model_config=model_config,
            )]

        # --- Assemble plan ---
        plan = {
            "plan_id": plan_id,
            "intent": intent,
            "status": "proposed",
            "skills": {
                "workflow": workflow,
                "model": model_config.get("network_arch", network_arch),
                "platform": platform_config_json.get("name", platform),
            },
            "platform_config": platform_config,
            "prerequisites": prereqs,
            "credentials": cred_status,
            "steps": steps,
        }

        # Add workflow-specific fields
        if workflow:
            plan["workflow"] = workflow
            plan["iteration"] = iteration
            plan["storage_root"] = storage_root
        else:
            shorthand_map = model_config.get("spec_shorthand_keys", {})
            plan["skill_context"] = {
                "spec_source": steps[0].get("_spec_source", "empty"),
                "applied_key_defaults": [],
                "shorthand_keys": shorthand_map,
                "skill_body": model_skill.get("_body", ""),
            }

        # --- Check readiness ---
        missing = [p for p in prereqs if prereqs[p]["status"] == "missing"]
        plan["ready"] = len(missing) == 0 and cred_status["all_present"]
        if not plan["ready"]:
            plan["blocking_issues"] = []
            for name in missing:
                plan["blocking_issues"].append(
                    f"Missing: {name} — {prereqs[name]['description']}. "
                    f"Pass via extra_args={{'{name}': '<value>'}}"
                )
            if not cred_status["all_present"]:
                for var in cred_status.get("missing", []):
                    plan["blocking_issues"].append(
                        f"Missing credential env var: {var}"
                    )

        return plan

    # -------------------------------------------------------------------
    # Step builders
    # -------------------------------------------------------------------

    def _build_action_step(
        self, step_id, name, network_arch, action,
        train_dataset_uri="", eval_dataset_uri="", base_checkpoint="",
        platform="lepton", image=None, backend_details=None,
        spec_overrides=None, workspace_id=None, data_format=None,
        storage_root=None, extra_args=None,
        model_skill=None, model_config=None,
        depends_on=None,
    ) -> dict:
        """Build a plan step for a model action (train, evaluate, etc.)."""
        model_skill = model_skill or self._resolve_model(network_arch)
        model_config = model_config or self._skill_bank.get_model_config(network_arch)
        shorthand_map = model_config.get("spec_shorthand_keys", {})

        # Fetch default specs
        spec_source = "empty"
        default_specs = self._skill_bank.get_default_specs(network_arch, action)
        if default_specs is not None:
            spec_source = "skill_json"
        else:
            config_defaults = model_config.get("defaults", {})
            if config_defaults:
                default_specs = config_defaults
                spec_source = "config_defaults"
            else:
                default_specs = {}

        # Apply key_defaults if present
        all_key_defaults = model_config.get("key_defaults", {})
        if action and action in all_key_defaults and isinstance(all_key_defaults.get(action), dict):
            key_defaults = all_key_defaults[action]
        elif all_key_defaults and not any(isinstance(v, dict) for v in all_key_defaults.values()):
            key_defaults = all_key_defaults
        else:
            key_defaults = {}
        if key_defaults:
            default_specs = self._apply_overrides(default_specs, key_defaults)

        # Apply user spec_overrides
        final_specs = self._apply_overrides(
            default_specs, spec_overrides, shorthand_map=shorthand_map
        )

        # Resolve image
        if not image:
            image = model_config.get("container_image", "")

        # Resolve data_format
        if not data_format:
            data_format = model_config.get("data_format")

        # Script runner config — from skill's actions.{action}
        action_config = model_config.get("actions", {}).get(action, {})
        if not action_config.get("command"):
            raise ValueError(
                f"Model '{network_arch}' has no 'actions.{action}' config. "
                f"Add an actions section to its config.json."
            )
        script_runner_config = None
        if action_config.get("command"):
            mode = action_config.get("mode", "config")
            script_runner_config = {
                "command": action_config["command"],
                "mode": mode,
                "inputs": action_config.get("inputs", {}),
                "outputs": action_config.get("outputs", {}),
                "upload_excludes": action_config.get("upload_excludes", []),
            }
            if mode == "config":
                script_runner_config["config_format"] = action_config.get("config_format", "toml")
            elif mode == "args":
                # Build merge context: action defaults < extra_args
                action_defaults = action_config.get("defaults", {})
                merge_ctx = {"storage_root": storage_root or ""}
                merge_ctx.update(action_defaults)
                if extra_args:
                    merge_ctx.update(extra_args)

                # Resolve args templates — partially resolve what we can,
                # leave unresolved templates (e.g., {split_id}) for execute_step
                class _PartialResolver(dict):
                    def __missing__(self, key):
                        return "{" + key + "}"

                raw_args = action_config.get("args", {})
                resolved_args = {}
                partial = _PartialResolver(merge_ctx)
                for key, template in raw_args.items():
                    if isinstance(template, str) and "{" in template:
                        resolved_args[key] = template.format_map(partial)
                    else:
                        resolved_args[key] = template
                script_runner_config["args"] = resolved_args
                flags = action_config.get("flags", [])
                if flags:
                    script_runner_config["flags"] = flags

        # Backend details
        resolved_backend = backend_details or {}
        resolved_backend.setdefault("backend_type", platform)
        # GPU count — resolve from action config template or literal
        raw_num_gpus = action_config.get("num_gpus")
        if raw_num_gpus:
            if isinstance(raw_num_gpus, str) and "{" in raw_num_gpus:
                action_defaults = action_config.get("defaults", {})
                ctx = dict(action_defaults)
                if extra_args:
                    ctx.update(extra_args)
                try:
                    resolved_backend["num_gpus"] = int(raw_num_gpus.format(**ctx))
                except (KeyError, ValueError):
                    pass
            else:
                resolved_backend["num_gpus"] = int(raw_num_gpus)

        # Docker env vars

        step = {
            "step_id": step_id,
            "name": name,
            "action": action,
            "params": {
                "network_arch": network_arch,
                "workspace_id": workspace_id or self._sdk._workspace_id,
                "train_dataset_uri": train_dataset_uri,
                "eval_dataset_uri": eval_dataset_uri,
                "base_checkpoint": base_checkpoint,
                "image": image,
                "data_format": data_format,
                "specs": final_specs,
                "backend_details": resolved_backend,
                "gpu_spec_key": model_config.get("gpu_spec_key") or "",
                "data_sources": model_config.get("data_sources") or {},
                "spec_params": model_config.get("spec_params") or {},
                "script_runner": script_runner_config,
            },
            "_spec_source": spec_source,
        }
        if depends_on is not None:
            step["depends_on"] = depends_on

        return step

    def _build_script_step(self, step_id, name, stage_def, ctx, depends_on):
        """Build a plan step for a script-based stage."""
        args = {}
        for key, template in stage_def.get("args", {}).items():
            if isinstance(template, str) and "{" in template:
                try:
                    args[key] = template.format(**ctx)
                except KeyError:
                    args[key] = template
            else:
                args[key] = template

        step = {
            "step_id": step_id,
            "name": name.replace("_", " ").title(),
            "type": stage_def.get("type", "cpu"),
            "image": stage_def.get("image", ""),
            "depends_on": depends_on,
            "parallel": stage_def.get("parallel"),
        }

        # If the stage declares inputs/outputs, use the script runner
        # for S3 I/O, Lustre caching, and consistent path handling.
        stage_inputs = stage_def.get("inputs", {})
        stage_outputs = stage_def.get("outputs", {})
        if stage_inputs or stage_outputs:
            script_rel = stage_def.get("script", "")
            # Read script source from skill bank so it can be inlined
            script_source = None
            if script_rel:
                script_abs = self._skill_bank._path / script_rel
                if script_abs.exists():
                    script_source = script_abs.read_text()
            step["script_runner"] = {
                "command": "python /tmp/user_script.py",
                "mode": "args",
                "args": args,
                "inputs": stage_inputs,
                "outputs": stage_outputs,
                "script_source": script_source,
            }
        else:
            # Legacy: inline script command without script runner
            step["entrypoint"] = {
                "command": f"pip install s3fs 2>/dev/null; python {stage_def.get('script', '')}",
                "args_template": " ".join(
                    f"--{k} {{{k}}}" for k in args
                ),
            }
            step["entrypoint_args"] = args

        return step

    def _build_skill_step(self, step_id, name, stage_def, ctx, depends_on):
        """Build a plan step for a skill-based stage."""
        skill_name = stage_def["skill"]
        skill_config = self._skill_bank.get_model_config(skill_name)

        # Resolve args from skill's args_mapping
        args = {}
        for key, template in skill_config.get("args_mapping", {}).items():
            if isinstance(template, str) and "{" in template:
                try:
                    args[key] = template.format(**ctx)
                except KeyError:
                    args[key] = template
            else:
                args[key] = template

        return {
            "step_id": step_id,
            "name": name.replace("_", " ").title(),
            "type": stage_def.get("type", "gpu"),
            "skill": skill_name,
            "image": skill_config.get("container_image", ""),
            "entrypoint": skill_config.get("entrypoint"),
            "entrypoint_args": args,
            "depends_on": depends_on,
            "parallel": stage_def.get("parallel"),
        }

    def _build_workflow_steps(
        self, workflow, network_arch, platform, storage_root,
        iteration, train_dataset_uri, eval_dataset_uri, base_checkpoint,
        spec_overrides, extra_args, backend_details=None,
    ) -> list[dict]:
        """Build steps from a workflow config."""
        extra_args = extra_args or {}
        workflow_config = self._skill_bank.get_workflow_config(workflow)
        if not workflow_config:
            raise FileNotFoundError(
                f"Workflow '{workflow}' has no config.json with stages"
            )

        # Seed context with iteration_defaults from workflow config
        # (these provide default values for template variables like {min_recall})
        iter_defaults = workflow_config.get("iteration_defaults", {})

        # Build initial context for conditional evaluation
        init_ctx = {
            "storage_root": storage_root,
            "kpi_dataset_uri": eval_dataset_uri,
            "train_dataset_uri": train_dataset_uri,
            **{k: str(v) for k, v in iter_defaults.items()},
            **extra_args,
        }

        steps = []
        step_id = 0
        last_init_step_id = None

        # Init stages (zero-shot eval, optional SFT) — run before iteration
        included_stages = set()
        for wf_stage in workflow_config.get("stages", {}).get("init", []):
            # Evaluate conditional — skip stage if condition not met
            if not self._evaluate_conditional(
                wf_stage.get("conditional", ""),
                prereq_context=init_ctx,
                included_stages=included_stages,
            ):
                continue

            stage_name = wf_stage["name"]
            step_id += 1
            dep = [step_id - 1] if step_id > 1 else []

            if wf_stage.get("script"):
                step = self._build_script_step(
                    step_id, stage_name, wf_stage, init_ctx, dep,
                )
                step["phase"] = "init"
                steps.append(step)
                included_stages.add(stage_name)
                last_init_step_id = step_id
            elif wf_stage.get("action"):
                action_name = wf_stage["action"]
                skill = wf_stage.get("skill", network_arch)
                merged_overrides = self._merge_stage_overrides(
                    spec_overrides, wf_stage.get("spec_overrides"), init_ctx,
                )
                step = self._build_action_step(
                    step_id=step_id,
                    name=stage_name.replace("_", " ").title(),
                    network_arch=skill,
                    action=action_name,
                    train_dataset_uri=train_dataset_uri if action_name == "train" else "",
                    eval_dataset_uri=eval_dataset_uri,
                    base_checkpoint=base_checkpoint,
                    platform=platform,
                    spec_overrides=merged_overrides,
                    storage_root=storage_root,
                    extra_args=extra_args,
                    backend_details=backend_details,
                    depends_on=dep,
                )
                if wf_stage.get("type"):
                    step["type"] = wf_stage["type"]
                step["phase"] = "init"
                steps.append(step)
                included_stages.add(stage_name)
                last_init_step_id = step_id

        # Build context for iteration stages.
        # For iteration 1, prev_storage_root references the last init
        # step's results_dir — which is only known after execution.
        # Use {step_results:N} so the agent_runner resolves it at runtime.
        prev_iteration = iteration - 1
        if iteration > 1:
            prev_storage_root = storage_root.replace(
                f"iter_{iteration}", f"iter_{prev_iteration}"
            )
        elif last_init_step_id is not None:
            prev_storage_root = f"{{step_results:{last_init_step_id}}}"
        else:
            prev_storage_root = storage_root

        resolve_ctx = {
            "storage_root": storage_root,
            "prev_storage_root": prev_storage_root,
            "kpi_dataset_uri": eval_dataset_uri,
            "train_dataset_uri": train_dataset_uri,
            "prev_annotations_path": extra_args.get(
                "prev_annotations_path",
                f"{prev_storage_root}/training_data/annotations.json"
            ),
            "prev_train_csv": extra_args.get(
                "prev_train_csv",
                f"{prev_storage_root}/training_data/annotations.csv"
            ),
            **{k: str(v) for k, v in iter_defaults.items()},
            **extra_args,
        }

        # Iteration stages
        for wf_stage in workflow_config.get("stages", {}).get("iteration", []):
            stage_name = wf_stage["name"]
            step_id += 1
            dep = [step_id - 1] if step_id > 1 else []

            if wf_stage.get("script"):
                steps.append(self._build_script_step(
                    step_id, stage_name, wf_stage, resolve_ctx, dep,
                ))
            elif wf_stage.get("action"):
                action = wf_stage["action"]
                skill = wf_stage.get("skill", network_arch)
                merged_overrides = self._merge_stage_overrides(
                    spec_overrides, wf_stage.get("spec_overrides"), resolve_ctx,
                )
                # Resolve train_dataset_uri: honor stage-level override
                # (e.g., workflow config declares train_dataset_uri
                # for iteration training steps that use generated data),
                # falling back to the user-provided value.
                stage_train_uri = wf_stage.get("train_dataset_uri", "")
                if stage_train_uri and "{" in stage_train_uri:
                    stage_train_uri = stage_train_uri.format_map(
                        type(resolve_ctx)(resolve_ctx)
                    )
                iter_train_uri = (
                    stage_train_uri
                    or (train_dataset_uri if action == "train" else "")
                )
                # Merge stage-level extra_args (from workflow config)
                # with user-level extra_args, resolving templates
                stage_extra = dict(extra_args) if extra_args else {}
                for k, v in wf_stage.get("extra_args", {}).items():
                    if isinstance(v, str) and "{" in v:
                        try:
                            v = v.format(**resolve_ctx)
                        except KeyError:
                            pass
                    stage_extra[k] = v
                step = self._build_action_step(
                    step_id=step_id,
                    name=stage_name.replace("_", " ").title(),
                    network_arch=skill,
                    action=action,
                    train_dataset_uri=iter_train_uri,
                    eval_dataset_uri=eval_dataset_uri,
                    base_checkpoint=base_checkpoint,
                    platform=platform,
                    spec_overrides=merged_overrides,
                    storage_root=storage_root,
                    extra_args=stage_extra,
                    backend_details=backend_details,
                    depends_on=dep,
                )
                # Preserve step type from workflow stage (cpu, gpu)
                # Preserve workflow stage metadata on the step
                if wf_stage.get("type"):
                    step["type"] = wf_stage["type"]
                if wf_stage.get("parallel"):
                    step["parallel"] = wf_stage["parallel"]
                steps.append(step)
            elif wf_stage.get("skill"):
                steps.append(self._build_skill_step(
                    step_id, stage_name, wf_stage, resolve_ctx, dep,
                ))

        return steps

    # -------------------------------------------------------------------
    # Render and update
    # -------------------------------------------------------------------

    def render_plan(self, plan: dict) -> str:
        """Render a plan as human-readable text for user review."""
        lines = []
        lines.append(f"**Proposed Plan: {plan['intent']}**")
        lines.append("")

        if plan.get("workflow") and len(plan.get("steps", [])) > 1:
            lines.append(f"  Workflow: `{plan['workflow']}` | "
                         f"Iteration: {plan.get('iteration', '-')}")
            lines.append(f"  Model: `{plan['skills']['model']}` | "
                         f"Platform: `{plan['skills']['platform']}`")
            lines.append(f"  Storage: `{plan.get('storage_root', '')}`")
            lines.append("")

            for step in plan["steps"]:
                parallel = f" (x{step['parallel']})" if step.get("parallel") else ""
                step_type = step.get("type", "")
                lines.append(f"**Step {step['step_id']}: {step['name']}** "
                             f"({step_type}{parallel})")
                if step.get("image"):
                    lines.append(f"  Image: `{step['image']}`")
                if step.get("skill"):
                    lines.append(f"  Skill: `{step['skill']}`")
                if step.get("action"):
                    lines.append(f"  Action: `{step['action']}`")
                if step.get("entrypoint_args"):
                    for k, v in step["entrypoint_args"].items():
                        lines.append(f"  {k}: `{v}`")
                params = step.get("params", {})
                if params.get("specs"):
                    specs = params["specs"]
                    if specs.get("train", {}).get("epoch"):
                        lines.append(f"  epochs: {specs['train']['epoch']}")
                lines.append("")

        else:
            step = plan["steps"][0]
            params = step.get("params", step)
            specs = params.get("specs", {})

            lines.append(f"**Step 1 — {step['name']}**")
            if params.get("network_arch"):
                lines.append(f"  Network: `{params['network_arch']}` | "
                             f"Action: `{step['action']}`")
            lines.append(f"  Platform: `{plan['skills']['platform']}`")
            if params.get("image"):
                lines.append(f"  Image: `{params['image']}`")
            if params.get("workspace_id"):
                lines.append(f"  Workspace: `{params['workspace_id']}`")
            lines.append("")

            if params.get("train_dataset_uri"):
                lines.append(f"  Train dataset: `{params['train_dataset_uri']}`")
            if params.get("eval_dataset_uri"):
                lines.append(f"  Eval dataset: `{params['eval_dataset_uri']}`")
            lines.append("")

            train_spec = specs.get("train", {})
            if train_spec:
                lines.append("  **Training spec (defaults — edit any value "
                             "before proceeding):**")
                for key in ("num_epochs", "num_gpus", "num_nodes"):
                    if key in train_spec:
                        lines.append(f"    {key}: {train_spec[key]}")
            lines.append("")

        if not plan["ready"]:
            lines.append("**Blocking issues:**")
            for issue in plan.get("blocking_issues", []):
                lines.append(f"  - {issue}")
        else:
            lines.append("All prerequisites satisfied. Ready to execute.")
            lines.append("")
            lines.append("Would you like to proceed, or adjust any parameters?")

        return "\n".join(lines)

    def update_plan(self, plan: dict, **overrides) -> dict:
        """Update a plan with user-requested changes."""
        plan = copy.deepcopy(plan)
        params = plan["steps"][0]["params"]

        if "spec_overrides" in overrides:
            params["specs"] = self._apply_overrides(
                params["specs"], overrides.pop("spec_overrides")
            )

        if "backend_details" in overrides:
            params["backend_details"].update(overrides.pop("backend_details"))

        for key in ("image", "train_dataset_uri", "eval_dataset_uri",
                     "base_checkpoint", "workspace_id"):
            if key in overrides:
                params[key] = overrides[key]

        plan["status"] = "revised"
        return plan

    # -------------------------------------------------------------------
    # Internal resolution methods
    # -------------------------------------------------------------------

    @staticmethod
    def _merge_stage_overrides(user_overrides, stage_overrides, resolve_ctx):
        """Merge workflow stage spec_overrides with user-level overrides.

        Stage overrides are resolved against resolve_ctx (e.g. {kpi_dataset_uri}).
        User overrides take precedence over stage overrides.
        """
        if not stage_overrides:
            return user_overrides
        resolved = {}
        for key, val in stage_overrides.items():
            if isinstance(val, str) and "{" in val:
                try:
                    val = val.format(**resolve_ctx)
                except KeyError:
                    pass
            resolved[key] = val
        if user_overrides:
            resolved.update(user_overrides)
        return resolved

    @staticmethod
    def _evaluate_conditional(conditional: str, prereq_context: dict,
                              included_stages: set) -> bool:
        """Evaluate a stage conditional expression.

        Supports two patterns (parsed generically from the string):
          - "{variable} provided" — true if variable has a value in context
          - "after {stage_name}" — true if that stage was already included

        Empty conditional = always true (unconditional stage).
        """
        if not conditional:
            return True

        conditional = conditional.strip().lower()

        # Pattern: "{var} provided"
        if conditional.endswith(" provided"):
            var_name = conditional[:-len(" provided")].strip()
            return bool(prereq_context.get(var_name, ""))

        # Pattern: "after {stage_name}"
        if conditional.startswith("after "):
            stage_name = conditional[len("after "):].strip()
            return stage_name in included_stages

        # Unknown conditional — include by default
        return True

    def _resolve_workflow(self, name: str) -> dict:
        return self._skill_bank.get_skill("workflow", name)

    def _resolve_model(self, network_arch: str) -> dict:
        try:
            return self._skill_bank.get_skill("model", network_arch)
        except FileNotFoundError:
            logger.warning("No model skill found for '%s' — using minimal defaults", network_arch)
            return {"name": network_arch, "network_arch": network_arch}

    def _resolve_platform(self, platform: str) -> dict:
        return self._skill_bank.get_skill("platform", platform)

    @staticmethod
    def _resolve_prerequisites(workflow_config, model_config, prereq_context) -> dict:
        """Resolve prerequisites from workflow config.json.

        Optional prerequisites may declare a ``"default"`` value with
        template variables (e.g. ``"{kpi_dataset_uri}/annotations.json"``).
        When the caller does not supply a value, the default is resolved
        against *prereq_context* and injected back into it so that
        downstream template resolution (script args, spec_overrides) can
        reference the derived value.
        """
        prereqs = {}

        def _resolve_default(raw_default: str) -> str:
            """Best-effort format; return empty string on failure."""
            try:
                return raw_default.format(**prereq_context)
            except (KeyError, ValueError):
                return ""

        def _check(name, description, required, default=""):
            value = prereq_context.get(name, "")
            used_default = False
            if not value and default:
                value = _resolve_default(default)
                if value:
                    prereq_context[name] = value
                    used_default = True
            entry = {
                "status": "resolved" if value else ("missing" if required else "optional_skipped"),
                "value": value,
                "description": description,
            }
            if used_default:
                entry["from_default"] = True
            if required and not value:
                entry["required"] = True
            return entry

        prerequisites = workflow_config.get("prerequisites", {})
        for req in prerequisites.get("required", []):
            prereqs[req["name"]] = _check(req["name"], req["description"], required=True)

        for opt in prerequisites.get("optional", []):
            prereqs[opt["name"]] = _check(
                opt["name"], opt["description"], required=False,
                default=opt.get("default", ""),
            )

        return prereqs

    def _check_credentials(self, platform_config: dict,
                           model_config: dict = None) -> dict:
        """Check required credentials from config.json.

        Supports both formats:
          - List of dicts: [{"name": "HF_TOKEN", "source": "secrets.json"}]
          - Simple list: ["HF_TOKEN"]
        """
        raw = list(platform_config.get("required_credentials", []))
        if model_config:
            raw = raw + list(model_config.get("required_credentials", []))
        present = []
        missing = []
        for cred in raw:
            name = cred["name"] if isinstance(cred, dict) else cred
            if os.environ.get(name) or self._sdk._creds.get(name):
                present.append(name)
            else:
                missing.append(name)
        return {
            "all_present": len(missing) == 0,
            "present": present,
            "missing": missing,
        }

    _TRAIN_SPEC_KEYS = {"num_epochs", "num_gpus", "num_nodes", "gpu_ids"}

    @staticmethod
    def _apply_overrides(defaults: dict, overrides: dict = None,
                         shorthand_map: dict = None) -> dict:
        if not overrides:
            return copy.deepcopy(defaults)
        if shorthand_map:
            translated = {}
            for key, value in overrides.items():
                translated[shorthand_map.get(key, key)] = value
            overrides = translated
        result = copy.deepcopy(defaults)
        for key, value in overrides.items():
            if key in Planner._TRAIN_SPEC_KEYS and "train" in result:
                result["train"][key] = value
            elif "." in key:
                parts = key.split(".")
                target = result
                for part in parts[:-1]:
                    if part not in target:
                        target[part] = {}
                    target = target[part]
                target[parts[-1]] = value
            elif isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = Planner._apply_overrides(result[key], value)
            else:
                result[key] = value
        return result
