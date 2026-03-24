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
_SUBMODULE_SKILL_BANK = (
    Path(__file__).parent.parent
    / "tao-skill-marketplace"
    / "plugins"
    / "tao-claw-plugin"
    / "skills"
    / "tao-claw"
    / "skill-bank"
)


def _discover_skill_bank() -> Path:
    env_path = os.environ.get("TAO_SKILL_BANK_PATH")
    if env_path:
        return Path(env_path)
    if _SUBMODULE_SKILL_BANK.is_dir():
        return _SUBMODULE_SKILL_BANK
    return Path(__file__).parent.parent / "skill-bank"

_DEFAULT_SKILL_BANK = _discover_skill_bank()


class SkillBank:
    """Loads and provides access to skill YAML files."""

    def __init__(self, skill_bank_path: str = None):
        self._path = Path(skill_bank_path) if skill_bank_path else _DEFAULT_SKILL_BANK
        self._cache: dict[str, dict] = {}

    def get_skill(self, skill_type: str, name: str) -> dict:
        """Load a skill YAML by type and name.

        Args:
            skill_type: One of 'workflow', 'container', 'model', 'platform', 'sdk'.
            name: Skill name (e.g., 'normal_train', 'clip', 'lepton').

        Returns:
            Parsed YAML dict.

        Raises:
            FileNotFoundError: If the skill file does not exist.
        """
        cache_key = f"{skill_type}/{name}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        path = self._path / skill_type / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(
                f"Skill not found: {skill_type}/{name}.yaml "
                f"(looked in {self._path})"
            )
        with open(path) as f:
            skill = yaml.safe_load(f)
        self._cache[cache_key] = skill
        return skill

    def list_skills(self, skill_type: str) -> list[str]:
        """List available skill names for a type."""
        type_dir = self._path / skill_type
        if not type_dir.exists():
            return []
        return [p.stem for p in type_dir.glob("*.yaml")]


class Planner:
    """Generates structured execution plans from user intent.

    The planner is deterministic — no LLM calls. It resolves skills,
    fetches default specs, checks prerequisites, and assembles a plan
    dict that the agent presents to the user for review.
    """

    def __init__(self, sdk, skill_bank: SkillBank = None):
        """Initialize the planner.

        Args:
            sdk: A TaoExecutionSDK instance (used for get_default_specs).
            skill_bank: SkillBank instance. Defaults to the built-in skill-bank/.
        """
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
    ) -> dict:
        """Generate a structured execution plan.

        Args:
            intent: Natural language description of what the user wants.
            network_arch: Model architecture name (e.g., 'clip').
            action: TAO action (default: 'train').
            train_dataset_uri: Training dataset URI.
            eval_dataset_uri: Evaluation dataset URI.
            base_checkpoint: Pretrained checkpoint URI.
            platform: Compute platform (default: 'lepton').
            image: Docker image override.
            backend_details: Platform-specific params (resource_shape, etc.).
            spec_overrides: Dict of spec keys to override from defaults.
            workspace_id: Workspace ID for output artifacts.

        Returns:
            Plan dict ready for user review and execution.
        """
        plan_id = str(uuid.uuid4())[:8]

        # --- Step 1: Resolve skills ---
        workflow_skill = self._resolve_workflow("normal_train")
        model_skill = self._resolve_model(network_arch)
        platform_skill = self._resolve_platform(platform)
        container_name = self._resolve_container(model_skill)

        # --- Step 2: Resolve prerequisites ---
        prereqs = self._resolve_prerequisites(
            workflow_skill=workflow_skill,
            model_skill=model_skill,
            platform_skill=platform_skill,
            train_dataset_uri=train_dataset_uri,
            eval_dataset_uri=eval_dataset_uri,
            base_checkpoint=base_checkpoint,
            platform=platform,
            workspace_id=workspace_id,
        )

        # --- Step 3: Check credentials ---
        cred_status = self._check_credentials(platform_skill)

        # --- Step 4: Fetch default specs + apply overrides ---
        default_specs = self._sdk.get_default_specs(network_arch, action)
        final_specs = self._apply_overrides(default_specs, spec_overrides)

        # --- Step 5: Resolve image ---
        # Priority: explicit image arg > container skill default > SDK _resolve_image fallback
        if not image:
            try:
                container_skill = self._skill_bank.get_skill("container", container_name)
                image = container_skill.get("default_image", "")
            except FileNotFoundError:
                pass
        if not image:
            try:
                image = self._sdk._resolve_image(network_arch)
            except ValueError:
                image = ""

        # --- Step 6: Build backend_details ---
        resolved_backend = backend_details or {}
        resolved_backend.setdefault("backend_type", platform)

        # --- Step 7: Assemble plan ---
        plan = {
            "plan_id": plan_id,
            "intent": intent,
            "status": "proposed",
            "skills": {
                "workflow": workflow_skill.get("name"),
                "model": model_skill.get("name", network_arch),
                "platform": platform_skill.get("name", platform),
                "container": container_name,
            },
            "prerequisites": prereqs,
            "credentials": cred_status,
            "steps": [
                {
                    "step_id": 1,
                    "name": f"Run {action.title()} Job",
                    "action": action,
                    "params": {
                        "network_arch": network_arch,
                        "workspace_id": workspace_id or self._sdk._workspace_id,
                        "train_dataset_uri": train_dataset_uri,
                        "eval_dataset_uri": eval_dataset_uri,
                        "base_checkpoint": base_checkpoint,
                        "image": image,
                        "specs": final_specs,
                        "backend_details": resolved_backend,
                    },
                }
            ],
        }

        # --- Step 8: Check if plan is executable ---
        missing = [p for p in prereqs if prereqs[p]["status"] == "missing"]
        plan["ready"] = len(missing) == 0 and cred_status["all_present"]
        if not plan["ready"]:
            plan["blocking_issues"] = []
            for name in missing:
                plan["blocking_issues"].append(
                    f"Missing required prerequisite: {name} — {prereqs[name]['description']}"
                )
            if not cred_status["all_present"]:
                for var in cred_status.get("missing", []):
                    plan["blocking_issues"].append(
                        f"Missing credential env var: {var}"
                    )

        return plan

    def render_plan(self, plan: dict) -> str:
        """Render a plan as human-readable text for user review.

        Args:
            plan: Plan dict from generate_plan().

        Returns:
            Formatted string.
        """
        step = plan["steps"][0]
        params = step["params"]
        specs = params.get("specs", {})

        lines = []
        lines.append(f"**Proposed Plan: {plan['intent']}**")
        lines.append("")
        lines.append(f"**Step 1 — {step['name']}**")
        lines.append(f"  Network: `{params['network_arch']}` | Action: `{step['action']}`")
        lines.append(f"  Platform: `{plan['skills']['platform']}`")
        lines.append(f"  Image: `{params['image']}`")
        lines.append(f"  Workspace: `{params['workspace_id']}`")
        lines.append("")

        if params.get("train_dataset_uri"):
            lines.append(f"  Train dataset: `{params['train_dataset_uri']}`")
        if params.get("eval_dataset_uri"):
            lines.append(f"  Eval dataset: `{params['eval_dataset_uri']}`")
        if params.get("base_checkpoint"):
            lines.append(f"  Base checkpoint: `{params['base_checkpoint']}`")
        lines.append("")

        # Show key spec values
        train_spec = specs.get("train", {})
        if train_spec:
            lines.append("  **Training spec (defaults — edit any value before proceeding):**")
            for key in ("num_epochs", "num_gpus", "num_nodes"):
                if key in train_spec:
                    lines.append(f"    {key}: {train_spec[key]}")

        bd = params.get("backend_details", {})
        if bd.get("resource_shape"):
            lines.append(f"  Resource shape: `{bd['resource_shape']}`")
        if bd.get("num_nodes", 1) > 1:
            lines.append(f"  Nodes: {bd['num_nodes']}")
        lines.append("")

        if not plan["ready"]:
            lines.append("**Blocking issues:**")
            for issue in plan.get("blocking_issues", []):
                lines.append(f"  - {issue}")
            lines.append("")
        else:
            lines.append("All prerequisites satisfied. Ready to execute.")
            lines.append("")
            lines.append("Would you like to proceed, or adjust any parameters?")

        return "\n".join(lines)

    def update_plan(self, plan: dict, **overrides) -> dict:
        """Update a plan with user-requested changes.

        Args:
            plan: Existing plan dict.
            **overrides: Keys to update. Supports:
                - spec_overrides: dict merged into plan specs
                - image: new image string
                - train_dataset_uri, eval_dataset_uri, base_checkpoint: URI strings
                - backend_details: dict merged into existing backend_details
                - Any key in steps[0].params

        Returns:
            Updated plan dict.
        """
        plan = copy.deepcopy(plan)
        params = plan["steps"][0]["params"]

        if "spec_overrides" in overrides:
            params["specs"] = self._apply_overrides(
                params["specs"], overrides.pop("spec_overrides")
            )

        if "backend_details" in overrides:
            params["backend_details"].update(overrides.pop("backend_details"))

        # Direct param overrides
        for key in ("image", "train_dataset_uri", "eval_dataset_uri",
                     "base_checkpoint", "workspace_id"):
            if key in overrides:
                params[key] = overrides[key]

        plan["status"] = "revised"
        return plan

    # -------------------------------------------------------------------
    # Internal resolution methods
    # -------------------------------------------------------------------

    def _resolve_workflow(self, name: str) -> dict:
        """Load a workflow skill."""
        return self._skill_bank.get_skill("workflow", name)

    def _resolve_model(self, network_arch: str) -> dict:
        """Load a model skill. Returns empty dict if not found (Tier 3 fallback)."""
        try:
            return self._skill_bank.get_skill("model", network_arch)
        except FileNotFoundError:
            logger.warning("No model skill found for '%s' — using minimal defaults", network_arch)
            return {"name": network_arch, "network_arch": network_arch}

    def _resolve_platform(self, platform: str) -> dict:
        """Load a platform skill."""
        return self._skill_bank.get_skill("platform", platform)

    def _resolve_container(self, model_skill: dict) -> str:
        """Determine the container skill name from the model skill."""
        containers = model_skill.get("compatible_containers", ["tao_pytorch"])
        return containers[0] if containers else "tao_pytorch"

    def _resolve_prerequisites(self, workflow_skill, model_skill, platform_skill,
                                train_dataset_uri, eval_dataset_uri, base_checkpoint,
                                platform, workspace_id) -> dict:
        """Check all prerequisites and return their status."""
        prereqs = {}

        # From workflow skill
        wf_required = workflow_skill.get("prerequisites", {}).get("required", [])
        wf_optional = workflow_skill.get("prerequisites", {}).get("optional", [])

        # Check required
        for req in wf_required:
            name = req["name"]
            if name == "model":
                prereqs[name] = {"status": "resolved", "value": model_skill.get("name", ""),
                                 "description": req["description"]}
            elif name == "train_dataset_uri":
                prereqs[name] = {
                    "status": "resolved" if train_dataset_uri else "missing",
                    "value": train_dataset_uri,
                    "description": req["description"],
                }
            elif name == "platform":
                prereqs[name] = {"status": "resolved", "value": platform,
                                 "description": req["description"]}

        # Check optional — may be upgraded by model skill
        eval_required_by_model = False
        eval_config = model_skill.get("eval_dataset", {})
        if isinstance(eval_config, dict) and eval_config.get("required"):
            eval_required_by_model = True

        for opt in wf_optional:
            name = opt["name"]
            if name == "eval_dataset_uri":
                is_required = eval_required_by_model
                prereqs[name] = {
                    "status": "resolved" if eval_dataset_uri else (
                        "missing" if is_required else "optional_skipped"
                    ),
                    "value": eval_dataset_uri,
                    "required": is_required,
                    "description": opt["description"],
                }
            elif name == "base_checkpoint":
                # Default to model skill's pretrained checkpoint
                default_ptm = model_skill.get("pretrained_model", {}).get("ngc_path", "")
                resolved = base_checkpoint or default_ptm
                prereqs[name] = {
                    "status": "resolved" if resolved else "optional_skipped",
                    "value": resolved,
                    "description": opt["description"],
                }

        # Workspace ID
        prereqs["workspace_id"] = {
            "status": "resolved" if workspace_id else "from_sdk",
            "value": workspace_id or "(SDK default)",
            "description": "Workspace for output artifacts",
        }

        return prereqs

    def _check_credentials(self, platform_skill: dict) -> dict:
        """Check that required platform credentials are present."""
        required = platform_skill.get("required_credentials", [])
        present = []
        missing = []
        for cred in required:
            name = cred["name"]
            if os.environ.get(name) or self._sdk._creds.get(name):
                present.append(name)
            else:
                missing.append(name)
        return {
            "all_present": len(missing) == 0,
            "present": present,
            "missing": missing,
        }

    # Keys that the user specifies as flat shorthand but actually live
    # under ``train.*`` in the Hydra spec schema.
    _TRAIN_SPEC_KEYS = {"num_epochs", "num_gpus", "num_nodes", "gpu_ids"}

    @staticmethod
    def _apply_overrides(defaults: dict, overrides: dict = None) -> dict:
        """Deep-merge spec overrides into defaults.

        Flat shorthand keys listed in ``_TRAIN_SPEC_KEYS`` are automatically
        nested under ``train.*`` so the resulting spec passes Hydra schema
        validation.
        """
        if not overrides:
            return copy.deepcopy(defaults)
        result = copy.deepcopy(defaults)
        for key, value in overrides.items():
            # Redirect well-known shorthand keys into the train sub-dict.
            if key in Planner._TRAIN_SPEC_KEYS and "train" in result:
                result["train"][key] = value
            elif isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = Planner._apply_overrides(result[key], value)
            else:
                result[key] = value
        return result
