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
            # Prefer SKILL.md (new convention) > {name}.md (legacy)
            skill_md = found / "SKILL.md"
            inner_md = found / f"{file_name}.md"
            if skill_md.exists():
                path = skill_md
            elif inner_md.exists():
                path = inner_md
            else:
                md_files = list(found.glob("*.md"))
                if md_files:
                    path = md_files[0]
                else:
                    raise FileNotFoundError(
                        f"Skill package found but no SKILL.md or .md file in {found}"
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

    def _load_config(self, skill_dir: Path) -> dict:
        """Load skill config from references/model_info.yaml or config.json.

        Prefers the new references/ structure. Falls back to config.json
        for backward compatibility.
        """
        # New path: references/model_info.yaml
        model_info_path = skill_dir / "references" / "model_info.yaml"
        if model_info_path.exists():
            with open(model_info_path) as f:
                return yaml.safe_load(f) or {}

        # Fallback: config.json (deprecated)
        config_path = skill_dir / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                return json.load(f)

        return {}

    def get_model_config(self, model_name: str) -> dict:
        """Load config from a model skill package.

        Reads references/model_info.yaml first, falls back to config.json.
        Searches both models/ and data/ directories.
        """
        model_dir = self._find_model_dir(model_name)
        if model_dir:
            return self._load_config(model_dir)
        return {}

    def get_default_specs(self, model_name: str, action: str = None) -> dict | None:
        """Load default specs from a model skill package.

        Reads from references/spec_template_{action}.yaml first, then
        references/spec_template.yaml, then falls back to legacy
        defaults-{action}.json / defaults.json.
        """
        model_dir = self._find_model_dir(model_name)
        if not model_dir:
            return None

        refs_dir = model_dir / "references"

        # New path: references/spec_template_{action}.yaml
        if action and refs_dir.exists():
            spec_path = refs_dir / f"spec_template_{action}.yaml"
            if spec_path.exists():
                with open(spec_path) as f:
                    return yaml.safe_load(f)

        # New path: references/spec_template.yaml (generic)
        if refs_dir.exists():
            spec_path = refs_dir / "spec_template.yaml"
            if spec_path.exists():
                with open(spec_path) as f:
                    return yaml.safe_load(f)

        # Fallback: defaults-{action}.json (deprecated)
        if action:
            action_path = model_dir / f"defaults-{action}.json"
            if action_path.exists():
                with open(action_path) as f:
                    return json.load(f)

        # Fallback: defaults.json (deprecated)
        defaults_path = model_dir / "defaults.json"
        if defaults_path.exists():
            with open(defaults_path) as f:
                return json.load(f)
        return None

    def get_workflow_config(self, workflow_name: str) -> dict | None:
        """Load config from a workflow skill package.

        Reads references/model_info.yaml first, falls back to config.json.
        """
        file_name = workflow_name.replace("_", "-")
        workflow_dir = self._resolve_dirs("workflow")[0]
        skill_dir = self._path / workflow_dir / file_name
        if skill_dir.is_dir():
            config = self._load_config(skill_dir)
            return config if config else None
        return None

    def get_platform_config(self, platform_name: str) -> dict:
        """Load config from a platform skill package.

        Reads references/model_info.yaml first, falls back to config.json.
        """
        file_name = platform_name.replace("_", "-")
        platform_dir = self._resolve_dirs("platform")[0]
        skill_dir = self._path / platform_dir / file_name
        if skill_dir.is_dir():
            return self._load_config(skill_dir)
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
                    model_info_path = skill_dir / "references" / "model_info.yaml"
                    config_path = skill_dir / "config.json"
                    skill_md_path = skill_dir / "SKILL.md"
                    has_structured = model_info_path.exists() or config_path.exists()
                    has_skill_md = skill_md_path.exists()

                    if not has_structured and not has_skill_md:
                        continue

                    # Build entry from model_info.yaml/config.json + SKILL.md
                    if has_structured:
                        config = self._load_config(skill_dir)
                        # Name and description: prefer SKILL.md frontmatter,
                        # fall back to config (for backward compat with config.json)
                        name = config.get("name", skill_dir.name)
                        description = config.get("description", "")
                        if has_skill_md:
                            skill_data = self._parse_skill_file(skill_md_path)
                            name = skill_data.get("name", name)
                            description = skill_data.get("description", description)
                        entry = {
                            "name": name,
                            "layer": layer,
                            "description": description,
                            "actions": list(config.get("actions", {}).keys()),
                            "tags": config.get("tags", []),
                            "path": str(skill_dir),
                            "has_skill_md": has_skill_md,
                            "agent_native": False,
                        }
                    else:
                        # Agent-native skill (SKILL.md only, no config.json)
                        skill_data = self._parse_skill_file(skill_md_path)
                        entry = {
                            "name": skill_data.get("name", skill_dir.name),
                            "layer": layer,
                            "description": skill_data.get("description", ""),
                            "actions": [],
                            "tags": skill_data.get("tags", []),
                            "path": str(skill_dir),
                            "has_skill_md": True,
                            "agent_native": True,
                        }
                    catalog.append(entry)

        return catalog


