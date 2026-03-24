"""Tests for tao_sdk.planner."""

import json
import os

import pytest
from unittest.mock import MagicMock, patch

from tao_sdk.planner import Planner, SkillBank


@pytest.fixture
def skill_bank():
    """Use the real skill-bank/ directory."""
    return SkillBank()


@pytest.fixture
def mock_sdk(lepton_env):
    """SDK mock with get_default_specs and _resolve_image."""
    sdk = MagicMock()
    sdk._workspace_id = "test-workspace"
    sdk._creds = {
        "LEPTON_WORKSPACE_ID": "test-workspace",
        "LEPTON_AUTH_TOKEN": "test-token",
    }
    sdk.get_default_specs.return_value = {
        "train": {"num_epochs": 10, "num_gpus": 1, "num_nodes": 1},
        "model": {"type": "ViT-B-32"},
        "dataset": {"train": {}},
    }
    sdk._resolve_image.return_value = "nvcr.io/nvidia/tao/tao-toolkit:6.0.0-pyt"
    return sdk


@pytest.fixture
def planner(mock_sdk, skill_bank):
    return Planner(mock_sdk, skill_bank)


class TestSkillBank:

    def test_load_workflow_skill(self, skill_bank):
        skill = skill_bank.get_skill("workflow", "normal_train")
        assert skill["name"] == "normal_train"
        assert skill["type"] == "workflow"
        assert "prerequisites" in skill

    def test_load_model_skill(self, skill_bank):
        skill = skill_bank.get_skill("model", "clip")
        assert skill["network_arch"] == "clip"
        assert "train" in skill["supported_actions"]

    def test_load_platform_skill(self, skill_bank):
        skill = skill_bank.get_skill("platform", "lepton")
        assert skill["name"] == "lepton"
        assert any(c["name"] == "LEPTON_AUTH_TOKEN"
                    for c in skill["required_credentials"])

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


class TestPlannerGeneratePlan:

    def test_basic_plan_generation(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP on my dataset",
            network_arch="clip",
            action="train",
            train_dataset_uri="s3://bucket/train",
            platform="lepton",
        )

        assert plan["intent"] == "Train CLIP on my dataset"
        assert plan["skills"]["model"] == "clip"
        assert plan["skills"]["workflow"] == "normal_train"
        assert plan["skills"]["platform"] == "lepton"
        assert plan["ready"] is True
        assert len(plan["steps"]) == 1
        assert plan["steps"][0]["action"] == "train"

    def test_plan_includes_specs(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        specs = plan["steps"][0]["params"]["specs"]
        assert specs["train"]["num_epochs"] == 10

    def test_spec_overrides_applied(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
            spec_overrides={"train": {"num_epochs": 50}},
        )
        assert plan["steps"][0]["params"]["specs"]["train"]["num_epochs"] == 50

    def test_image_override(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
            image="nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt",
        )
        assert plan["steps"][0]["params"]["image"] == "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt"

    def test_missing_train_dataset_blocks(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="",  # missing
            platform="lepton",
        )
        assert plan["ready"] is False
        assert any("train_dataset_uri" in issue for issue in plan["blocking_issues"])

    def test_eval_dataset_optional_for_clip(self, planner):
        """CLIP's model skill says eval_dataset is not required."""
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            eval_dataset_uri="",  # not provided
            platform="lepton",
        )
        assert plan["ready"] is True
        assert plan["prerequisites"]["eval_dataset_uri"]["status"] == "optional_skipped"

    def test_credentials_checked(self, planner, monkeypatch):
        # Remove creds from SDK mock
        planner._sdk._creds = {}
        monkeypatch.delenv("LEPTON_WORKSPACE_ID", raising=False)
        monkeypatch.delenv("LEPTON_AUTH_TOKEN", raising=False)

        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert plan["ready"] is False
        assert any("LEPTON" in issue for issue in plan["blocking_issues"])

    def test_missing_model_skill_falls_back(self, planner):
        """Unknown model should not crash — falls back to minimal defaults."""
        plan = planner.generate_plan(
            intent="Train unknown model",
            network_arch="some_new_model",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert plan["skills"]["model"] == "some_new_model"
        assert plan["ready"] is True

    def test_workspace_id_from_param(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
            workspace_id="custom-ws",
        )
        assert plan["steps"][0]["params"]["workspace_id"] == "custom-ws"

    def test_backend_details_passed(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
            backend_details={"backend_type": "lepton", "resource_shape": "gpu.a100.8"},
        )
        bd = plan["steps"][0]["params"]["backend_details"]
        assert bd["resource_shape"] == "gpu.a100.8"
        assert bd["backend_type"] == "lepton"


class TestPlannerRenderPlan:

    def test_render_includes_key_info(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP on NVPCB",
            network_arch="clip",
            train_dataset_uri="s3://bucket/train",
            eval_dataset_uri="s3://bucket/val",
            platform="lepton",
            image="nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt",
        )
        rendered = planner.render_plan(plan)

        assert "Train CLIP on NVPCB" in rendered
        assert "clip" in rendered
        assert "lepton" in rendered
        assert "6.26.3-pyt" in rendered
        assert "s3://bucket/train" in rendered
        assert "s3://bucket/val" in rendered
        assert "num_epochs" in rendered

    def test_render_shows_blocking_issues(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="",
            platform="lepton",
        )
        rendered = planner.render_plan(plan)
        assert "Blocking issues" in rendered
        assert "train_dataset_uri" in rendered


class TestPlannerUpdatePlan:

    def test_update_spec_overrides(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        updated = planner.update_plan(plan, spec_overrides={"train": {"num_epochs": 100}})
        assert updated["steps"][0]["params"]["specs"]["train"]["num_epochs"] == 100
        assert updated["status"] == "revised"

    def test_update_image(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        updated = planner.update_plan(plan, image="nvcr.io/custom:v2")
        assert updated["steps"][0]["params"]["image"] == "nvcr.io/custom:v2"

    def test_update_dataset_uri(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://old",
            platform="lepton",
        )
        updated = planner.update_plan(plan, train_dataset_uri="s3://new")
        assert updated["steps"][0]["params"]["train_dataset_uri"] == "s3://new"

    def test_update_does_not_mutate_original(self, planner):
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        original_epochs = plan["steps"][0]["params"]["specs"]["train"]["num_epochs"]
        planner.update_plan(plan, spec_overrides={"train": {"num_epochs": 999}})
        assert plan["steps"][0]["params"]["specs"]["train"]["num_epochs"] == original_epochs


class TestApplyOverrides:

    def test_shallow_override(self):
        result = Planner._apply_overrides({"a": 1, "b": 2}, {"b": 3})
        assert result == {"a": 1, "b": 3}

    def test_deep_merge(self):
        defaults = {"train": {"num_epochs": 10, "lr": 0.001}}
        overrides = {"train": {"num_epochs": 50}}
        result = Planner._apply_overrides(defaults, overrides)
        assert result["train"]["num_epochs"] == 50
        assert result["train"]["lr"] == 0.001  # preserved

    def test_none_overrides(self):
        defaults = {"a": 1}
        result = Planner._apply_overrides(defaults, None)
        assert result == {"a": 1}
