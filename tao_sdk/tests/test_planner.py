"""Tests for tao_sdk.planner."""

import json
import os

import pytest

from tao_sdk.planner import SkillBank


@pytest.fixture
def skill_bank():
    """Use the real skill-bank/ directory."""
    return SkillBank()


class TestSkillBank:

    def test_load_workflow_config(self, skill_bank):
        config = skill_bank.get_workflow_config("normal-train")
        assert "prerequisites" in config

    def test_load_model_config(self, skill_bank):
        config = skill_bank.get_model_config("clip")
        assert config.get("network_arch") == "clip"

    def test_load_platform_config(self, skill_bank):
        config = skill_bank.get_platform_config("lepton")
        assert any(c["name"] == "LEPTON_AUTH_TOKEN"
                    for c in config["required_credentials"])

    def test_load_skill_body(self, skill_bank):
        """get_skill still returns the markdown body for agent docs."""
        skill = skill_bank.get_skill("model", "cosmos-rl")
        assert "_body" in skill
        assert "Cosmos-RL" in skill["_body"]

    def test_missing_skill_raises(self, skill_bank):
        with pytest.raises(FileNotFoundError, match="nonexistent"):
            skill_bank.get_skill("model", "nonexistent")

    def test_list_skills(self, skill_bank):
        models = skill_bank.list_skills("model")
        assert "clip" in models

    def test_caching(self, skill_bank):
        s1 = skill_bank.get_skill("model", "clip")
        s2 = skill_bank.get_skill("model", "clip")
        assert s1 is s2  # same object from cache


class TestSkillBankPackages:

    def test_load_model_from_directory(self, skill_bank):
        """cosmos-rl is a directory package — config from config.json, docs from .md."""
        config = skill_bank.get_model_config("cosmos-rl")
        assert config["network_arch"] == "cosmos-rl"
        skill = skill_bank.get_skill("model", "cosmos-rl")
        assert "Cosmos-RL" in skill.get("_body", "")

    def test_get_model_config(self, skill_bank):
        config = skill_bank.get_model_config("cosmos-rl")
        assert config["network_arch"] == "cosmos-rl"
        assert "data_sources" in config
        assert "spec_shorthand_keys" in config
        assert "spec_params" in config

    def test_get_model_config_missing(self, skill_bank):
        assert skill_bank.get_model_config("nonexistent") == {}

    def test_get_default_specs_train(self, skill_bank):
        specs = skill_bank.get_default_specs("cosmos-rl", action="train")
        assert specs is not None
        assert "train" in specs
        assert "policy" in specs

    def test_get_default_specs_evaluate(self, skill_bank):
        specs = skill_bank.get_default_specs("cosmos-rl", action="evaluate")
        assert specs is not None
        # Flat structure — top-level keys match what the evaluator expects
        assert "dataset" in specs
        assert "model" in specs

    def test_get_default_specs_missing(self, skill_bank):
        assert skill_bank.get_default_specs("nonexistent") is None

    def test_list_skills_includes_directories(self, skill_bank):
        models = skill_bank.list_skills("model")
        assert "cosmos-rl" in models
        assert "clip" in models

    def test_data_skill_loaded_as_model(self, skill_bank):
        """Data skills (in data/) are discoverable via get_model_config."""
        config = skill_bank.get_model_config("siglip-embed")
        assert config, "siglip-embed should be found in data/ directory"

    def test_data_skill_in_list_skills(self, skill_bank):
        """list_skills('model') includes data/ skills."""
        models = skill_bank.list_skills("model")
        assert "siglip-embed" in models
        assert "knn-mining" in models

    def test_workflow_from_applications(self, skill_bank):
        """Workflows load from applications/ directory."""
        config = skill_bank.get_workflow_config("deft-vcn-aoi")
        assert config is not None
        assert "stages" in config or "prerequisites" in config

    def test_automl_workflow_from_applications(self, skill_bank):
        """AutoML is discoverable as a workflow skill."""
        config = skill_bank.get_workflow_config("tao-automl")
        assert config is not None
        assert config["type"] == "workflow"
        assert "run" in config["actions"]
        skill = skill_bank.get_skill("workflow", "tao-automl")
        assert "AutoMLRunner" in skill["_body"]

    def test_visual_changenet_json_defaults(self, skill_bank):
        """Visual ChangeNet defaults are now JSON (not YAML)."""
        specs = skill_bank.get_default_specs("visual-changenet", action="train")
        assert specs is not None
        assert specs["task"] == "classify"
        assert specs["train"]["num_epochs"] == 100

    def test_visual_changenet_segment_defaults(self, skill_bank):
        """Segment defaults are available."""
        specs = skill_bank.get_default_specs("visual-changenet", action="segment")
        assert specs is not None
        assert specs["task"] == "segment"


# ---------------------------------------------------------------------------
# SkillBank — catalog API
# ---------------------------------------------------------------------------

class TestSkillBankCatalog:

    def test_get_catalog_returns_all_skills(self, skill_bank):
        catalog = skill_bank.get_catalog()
        assert len(catalog) >= 10
        names = {s["name"] for s in catalog}
        assert "cosmos-rl" in names
        assert "siglip-embed" in names
        assert "deft-vcn-aoi" in names
        assert "tao-automl" in names
        assert "lepton" in names

    def test_catalog_entries_have_required_fields(self, skill_bank):
        catalog = skill_bank.get_catalog()
        for entry in catalog:
            assert "name" in entry
            assert "layer" in entry
            assert "description" in entry
            assert "actions" in entry
            assert "tags" in entry
            assert "path" in entry
            assert entry["layer"] in ("applications", "models", "data", "platform")

    def test_catalog_has_descriptions(self, skill_bank):
        catalog = skill_bank.get_catalog()
        for entry in catalog:
            assert entry["description"], f"{entry['name']} missing description"

    def test_catalog_has_tags(self, skill_bank):
        catalog = skill_bank.get_catalog()
        for entry in catalog:
            if not entry.get("agent_native"):
                assert entry["tags"], f"{entry['name']} missing tags"

    def test_catalog_layer_classification(self, skill_bank):
        catalog = skill_bank.get_catalog()
        by_layer = {}
        for s in catalog:
            by_layer.setdefault(s["layer"], []).append(s["name"])
        assert "cosmos-rl" in by_layer["models"]
        assert "siglip-embed" in by_layer["data"]
        assert "deft-vcn-aoi" in by_layer["applications"]
        assert "tao-automl" in by_layer["applications"]
        assert "lepton" in by_layer["platform"]

    def test_catalog_paths_exist(self, skill_bank):
        catalog = skill_bank.get_catalog()
        import os
        for entry in catalog:
            assert os.path.isdir(entry["path"]), f"Path missing: {entry['path']}"
            if not entry.get("agent_native"):
                assert os.path.isfile(os.path.join(entry["path"], "config.json"))


# ---------------------------------------------------------------------------
# Planner — skill-aware plan generation
# ---------------------------------------------------------------------------
