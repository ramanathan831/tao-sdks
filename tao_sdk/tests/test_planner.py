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

    def test_load_workflow_config(self, skill_bank):
        config = skill_bank.get_workflow_config("normal-train")
        assert config["name"] == "normal-train"
        assert "prerequisites" in config

    def test_load_model_config(self, skill_bank):
        config = skill_bank.get_model_config("clip")
        assert config["network_arch"] == "clip"

    def test_load_platform_config(self, skill_bank):
        config = skill_bank.get_platform_config("lepton")
        assert config["name"] == "lepton"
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
        assert plan["skills"]["workflow"] is None  # single-step, no workflow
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

    def test_no_prerequisites_without_workflow(self, planner):
        """Without a workflow, single-step plans have no prerequisites."""
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="",
            platform="lepton",
        )
        # No workflow = no prerequisite enforcement
        assert plan["prerequisites"] == {} or plan["ready"] is True

    def test_single_step_plan_always_ready(self, planner):
        """Without a workflow, single-step plans are always ready (credentials permitting)."""
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://t",
            eval_dataset_uri="",
            platform="lepton",
        )
        assert plan["ready"] is True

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

    def test_missing_model_skill_raises_error(self, planner):
        """Unknown model with no actions config should raise ValueError."""
        with pytest.raises(ValueError, match="has no 'actions.train' config"):
            planner.generate_plan(
                intent="Train unknown model",
                network_arch="some_new_model",
                train_dataset_uri="s3://t",
                platform="lepton",
            )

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

    def test_render_single_step_does_not_error(self, planner):
        """render_plan handles a valid single-step plan without crashing."""
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="s3://bucket/train",
            platform="lepton",
        )
        rendered = planner.render_plan(plan)
        assert isinstance(rendered, str)

    def test_render_blocking_plan_does_not_error(self, planner):
        """render_plan handles a blocking (not ready) plan without crashing."""
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            train_dataset_uri="",
            platform="lepton",
        )
        # Force not-ready for render test
        plan["ready"] = False
        plan["blocking_issues"] = ["Test blocking issue"]
        rendered = planner.render_plan(plan)
        assert isinstance(rendered, str)
        assert "Blocking" in rendered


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


# ---------------------------------------------------------------------------
# SkillBank — skill package (directory) loading
# ---------------------------------------------------------------------------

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
        assert config["name"] == "deft-vcn-aoi"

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
            assert entry["tags"], f"{entry['name']} missing tags"

    def test_catalog_layer_classification(self, skill_bank):
        catalog = skill_bank.get_catalog()
        by_layer = {}
        for s in catalog:
            by_layer.setdefault(s["layer"], []).append(s["name"])
        assert "cosmos-rl" in by_layer["models"]
        assert "siglip-embed" in by_layer["data"]
        assert "deft-vcn-aoi" in by_layer["applications"]
        assert "lepton" in by_layer["platform"]

    def test_catalog_paths_exist(self, skill_bank):
        catalog = skill_bank.get_catalog()
        import os
        for entry in catalog:
            assert os.path.isdir(entry["path"]), f"Path missing: {entry['path']}"
            assert os.path.isfile(os.path.join(entry["path"], "config.json"))


# ---------------------------------------------------------------------------
# Planner — skill-aware plan generation
# ---------------------------------------------------------------------------

class TestPlannerSkillAware:

    def test_spec_source_from_skill_json(self, planner):
        """When skill has defaults.json, spec_source should be 'skill_json'."""
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert plan["skill_context"]["spec_source"] == "skill_json"

    def test_defaults_have_correct_values(self, planner):
        """defaults-train.json should have correct values (not broken schema defaults)."""
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        specs = plan["steps"][0]["params"]["specs"]
        assert specs["train"]["train_batch_per_replica"] == 32
        assert specs["policy"]["model_max_length"] == 40960
        assert specs["policy"]["model_name_or_path"] == "nvidia/Cosmos-Reason2-8B"

    def test_shorthand_key_translation(self, planner):
        """dp_shard_size should translate to policy.parallelism.dp_shard_size."""
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
            spec_overrides={"dp_shard_size": 8, "num_epochs": 1},
        )
        specs = plan["steps"][0]["params"]["specs"]
        assert specs["policy"]["parallelism"]["dp_shard_size"] == 8
        assert specs["train"]["epoch"] == 1

    def test_model_credentials_checked(self, planner):
        """HF_TOKEN from cosmos-rl model skill should be checked."""
        # Remove HF_TOKEN from SDK creds to trigger missing
        planner._sdk._creds = {
            "LEPTON_WORKSPACE_ID": "test-workspace",
            "LEPTON_AUTH_TOKEN": "test-token",
        }
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert not plan["credentials"]["all_present"]
        assert "HF_TOKEN" in plan["credentials"]["missing"]

    def test_credentials_checked_from_config(self, planner):
        """Credentials are checked from config.json required_credentials."""
        planner._sdk._creds["HF_TOKEN"] = "test-hf-token"
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert "HF_TOKEN" in plan["credentials"]["present"]

    def test_skill_context_in_plan(self, planner):
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        ctx = plan["skill_context"]
        assert "spec_source" in ctx
        assert "applied_key_defaults" in ctx
        assert "shorthand_keys" in ctx
        assert "skill_body" in ctx
        assert len(ctx["skill_body"]) > 0  # markdown body from .md
        assert "dp_shard_size" in ctx["shorthand_keys"]

    def test_spec_params_in_plan(self, planner):
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        sp = plan["steps"][0]["params"]["spec_params"]
        assert sp is not None
        assert "train" in sp
        assert sp["train"]["results_dir"] == "output_dir"
        assert sp["train"]["train.output_dir"] == "output_dir"

    def test_script_runner_in_plan(self, planner):
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        sr = plan["steps"][0]["params"]["script_runner"]
        assert sr is not None
        assert "command" in sr
        assert "cosmos-rl" in sr["command"]
        assert sr["mode"] == "config"
        assert sr["config_format"] == "toml"
        assert "entrypoint" not in plan["steps"][0]["params"]

    def test_gpu_spec_key_in_plan(self, planner):
        plan = planner.generate_plan(
            intent="Test",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert plan["steps"][0]["params"]["gpu_spec_key"] == "policy.parallelism.dp_shard_size"


# ---------------------------------------------------------------------------
# _apply_overrides — shorthand_map parameter
# ---------------------------------------------------------------------------

class TestApplyOverridesShorthand:

    def test_shorthand_map_translates_keys(self):
        defaults = {"policy": {"parallelism": {"dp_shard_size": 1}}}
        overrides = {"dp_shard_size": 8}
        shorthand = {"dp_shard_size": "policy.parallelism.dp_shard_size"}
        result = Planner._apply_overrides(defaults, overrides, shorthand_map=shorthand)
        assert result["policy"]["parallelism"]["dp_shard_size"] == 8

    def test_shorthand_map_none_is_noop(self):
        defaults = {"a": 1}
        overrides = {"a": 2}
        result = Planner._apply_overrides(defaults, overrides, shorthand_map=None)
        assert result == {"a": 2}

    def test_shorthand_map_with_dot_notation(self):
        defaults = {"train": {"epoch": 10}}
        overrides = {"num_epochs": 5}
        shorthand = {"num_epochs": "train.epoch"}
        result = Planner._apply_overrides(defaults, overrides, shorthand_map=shorthand)
        assert result["train"]["epoch"] == 5


# ---------------------------------------------------------------------------
# Non-TAO skill support (args_mapping, storage_root, config defaults)
# ---------------------------------------------------------------------------

class TestNonTaoSkills:

    def test_cosmos_predict_plan_with_split_id(self, planner):
        """Cosmos-predict-2-5 resolves args via script_runner with split_id."""
        plan = planner.generate_plan(
            intent="Generate videos split 5",
            network_arch="cosmos-predict-2-5",
            action="generate",
            platform="lepton",
            storage_root="s3://bucket/sda/exp/iter_1",
            extra_args={"split_id": 5},
        )
        sr = plan["steps"][0]["params"].get("script_runner")
        assert sr is not None
        assert sr["mode"] == "args"
        assert "split_5" in sr["args"]["input-json"]
        assert "split_5" in sr["args"]["output-dir"]
        assert str(sr["args"]["num-gpus"]) == "8"
        assert sr["args"]["guidance"] == 7

    def test_qwen_caption_plan_with_extra_args(self, planner):
        """Qwen-caption resolves endpoint and prompt_file via script_runner args mode."""
        plan = planner.generate_plan(
            intent="Generate captions",
            network_arch="qwen-caption",
            action="caption",
            platform="lepton",
            storage_root="s3://bucket/sda/exp/iter_1",
            extra_args={"qwen_endpoint": "https://qwen.test", "prompt_file": "/data/p.txt"},
        )
        sr = plan["steps"][0]["params"].get("script_runner")
        assert sr is not None
        assert sr["mode"] == "args"
        assert sr["args"]["base-url"] == "https://qwen.test"
        assert sr["args"]["prompt-file"] == "/data/p.txt"
        assert "gaps/gaps.parquet" in sr["args"]["weak-video-list"]

    def test_tao_model_no_entrypoint_args(self, planner):
        """TAO models should not have entrypoint_args (they use specs_json)."""
        plan = planner.generate_plan(
            intent="Train",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert plan["steps"][0]["params"].get("entrypoint_args") is None

    def test_config_defaults_not_override_defaults_json(self, planner):
        """TAO models with defaults.json ignore config.json defaults field."""
        plan = planner.generate_plan(
            intent="Train",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert plan["skill_context"]["spec_source"] == "skill_json"

    def test_image_from_config_json(self, planner):
        """Non-TAO skills resolve image from config.json container_image."""
        plan = planner.generate_plan(
            intent="Generate captions",
            network_arch="qwen-caption",
            action="caption",
            platform="lepton",
            storage_root="s3://bucket/sda/exp/iter_1",
            extra_args={"qwen_endpoint": "https://qwen.test", "prompt_file": "/data/p.txt"},
        )
        assert plan["steps"][0]["params"]["image"] == "nvcr.io/nvidian/iva/its-cosmos-sda"


# ---------------------------------------------------------------------------
# Multi-step workflow plan generation
# ---------------------------------------------------------------------------

class TestWorkflowPlan:

    @pytest.fixture
    def deft_plan(self, planner):
        return planner.generate_plan(
            intent="DEFT iteration 1",
            workflow="deft-cosmos-rl",
            network_arch="cosmos-rl",
            platform="lepton",
            storage_root="s3://bucket/sda/exp/iter_1",
            eval_dataset_uri="s3://bucket/kpi",
            spec_overrides={"dp_shard_size": 8, "num_epochs": 1},
            extra_args={
                "qwen_endpoint": "https://qwen.test",
                "prompt_file": "/data/prompt.txt",
                "hf_tokens": "tok1,tok2",
            },
        )

    def test_storage_root_auto_generated_when_omitted(self, planner):
        """When storage_root is not provided, planner auto-generates from S3_BUCKET_NAME."""
        planner._sdk._creds["S3_BUCKET_NAME"] = "my-bucket"
        plan = planner.generate_plan(
            intent="DEFT auto storage",
            workflow="deft-cosmos-rl",
            network_arch="cosmos-rl",
            platform="lepton",
            eval_dataset_uri="s3://my-bucket/kpi",
            extra_args={
                "qwen_endpoint": "https://qwen.test",
                "prompt_file": "/data/prompt.txt",
            },
        )
        sr = plan["storage_root"]
        assert sr.startswith("s3://my-bucket/results/deft-cosmos-rl/")
        assert sr.endswith("/iter_1")
        # Verify templates resolved (not empty)
        gap = plan["steps"][1]
        assert gap["script_runner"]["args"]["gaps-parquet"].startswith("s3://my-bucket/")
        assert gap["script_runner"]["args"]["results-dir"] != ""

    def test_storage_root_explicit_overrides_auto(self, planner):
        """Explicit storage_root takes precedence over auto-generation."""
        planner._sdk._creds["S3_BUCKET_NAME"] = "my-bucket"
        plan = planner.generate_plan(
            intent="DEFT explicit storage",
            workflow="deft-cosmos-rl",
            network_arch="cosmos-rl",
            platform="lepton",
            storage_root="s3://custom-bucket/my/path/iter_1",
            eval_dataset_uri="s3://my-bucket/kpi",
            extra_args={
                "qwen_endpoint": "https://qwen.test",
                "prompt_file": "/data/prompt.txt",
            },
        )
        assert plan["storage_root"] == "s3://custom-bucket/my/path/iter_1"

    def test_generates_correct_step_count(self, deft_plan):
        """Pipeline: init(zero_shot_eval) + iteration(gap, caption, split, vidgen, merge, create_json, data_merge, train, eval)."""
        assert len(deft_plan["steps"]) == 10

    def test_plan_metadata(self, deft_plan):
        assert deft_plan["workflow"] == "deft-cosmos-rl"
        assert deft_plan["iteration"] == 1
        assert deft_plan["storage_root"] == "s3://bucket/sda/exp/iter_1"
        assert deft_plan["skills"]["model"] == "cosmos-rl"

    def test_init_step_is_zero_shot_eval(self, deft_plan):
        """First step is zero-shot eval from init phase."""
        zs = deft_plan["steps"][0]
        assert zs["name"] == "Zero Shot Eval"
        assert zs["action"] == "evaluate"
        assert zs.get("phase") == "init"

    def test_script_steps_have_image_and_script_runner(self, deft_plan):
        """Script steps with inputs/outputs use script_runner, not entrypoint_args."""
        gap = deft_plan["steps"][1]
        assert gap["name"] == "Gap Analysis"
        assert gap["type"] == "cpu"
        assert "smart_data_augmentation" in gap["image"]
        sr = gap["script_runner"]
        assert sr["mode"] == "args"
        assert sr["args"]["gaps-parquet"] == "s3://bucket/sda/exp/iter_1/gaps/gaps.parquet"
        assert "results-dir" in sr["inputs"]
        assert "gaps-parquet" in sr["outputs"]

    def test_caption_step_uses_script_runner(self, deft_plan):
        """Caption step uses script_runner args mode with resolved endpoint."""
        caption = deft_plan["steps"][2]
        assert caption["action"] == "caption"
        assert caption["type"] == "cpu"
        sr = caption["params"]["script_runner"]
        assert sr["mode"] == "args"
        assert sr["args"]["base-url"] == "https://qwen.test"
        assert "its-cosmos-sda" in caption["params"]["image"]

    def test_action_steps_have_tao_specs(self, deft_plan):
        """Training step has full TAO specs with correct defaults."""
        training = deft_plan["steps"][8]  # Step 9 (0-indexed: 8) after init + physics removal
        assert training["action"] == "train"
        params = training["params"]
        specs = params["specs"]
        assert specs["train"]["train_batch_per_replica"] == 4  # Workflow overrides for small SDA datasets
        assert specs["policy"]["model_max_length"] == 40960
        assert specs["policy"]["parallelism"]["dp_shard_size"] == 8

    def test_parallel_step_marked(self, deft_plan):
        """Video generation step has parallel=8."""
        video_gen = deft_plan["steps"][4]
        assert video_gen["name"] == "Video Generation"
        assert video_gen["parallel"] == 8

    def test_storage_root_resolved_in_script_args(self, deft_plan):
        """storage_root placeholders resolved in script step args."""
        split = deft_plan["steps"][3]
        sr = split["script_runner"]
        assert "s3://bucket/sda/exp/iter_1/captions/" in sr["args"]["captions-jsonl"]

    def test_gap_analysis_uses_step_results_ref(self, deft_plan):
        """Without SFT, gap analysis references zero-shot eval via {step_results:1}."""
        gap = deft_plan["steps"][1]
        results_dir = gap["script_runner"]["args"]["results-dir"]
        assert results_dir == "{step_results:1}"

    def test_prev_annotations_uses_step_results_ref(self, deft_plan):
        """data_merge prev_annotations_path uses {step_results:N} for iter 1."""
        data_merge = deft_plan["steps"][7]
        prev_ann = data_merge["script_runner"]["args"]["prev-annotations-path"]
        assert "{step_results:1}" in prev_ann

    def test_render_multi_step_does_not_error(self, planner, deft_plan):
        """render_plan handles a multi-step workflow plan without crashing."""
        rendered = planner.render_plan(deft_plan)
        assert isinstance(rendered, str)

    def test_single_step_plan_still_works(self, planner):
        """Backward compat: generate_plan still produces single-step plan."""
        plan = planner.generate_plan(
            intent="Train",
            network_arch="cosmos-rl",
            train_dataset_uri="s3://t",
            platform="lepton",
        )
        assert len(plan["steps"]) == 1
        assert plan["steps"][0]["action"] == "train"


class TestScriptRunnerInPlan:
    """Tests that the planner generates script_runner config for skills with actions."""

    @pytest.fixture
    def planner(self, mock_sdk, skill_bank):
        return Planner(mock_sdk, skill_bank=skill_bank)

    def test_evaluate_plan_has_script_runner(self, planner):
        """cosmos-rl evaluate should include script_runner config in plan."""
        plan = planner.generate_plan(
            intent="Evaluate cosmos-rl",
            network_arch="cosmos-rl",
            action="evaluate",
            eval_dataset_uri="s3://bucket/eval",
            platform="lepton",
        )
        step = plan["steps"][0]
        sr = step["params"]["script_runner"]
        assert sr is not None
        assert sr["command"] == "cosmos-rl-evaluate --config {config_path}"
        assert sr["config_format"] == "toml"
        assert "dataset.annotation_path" in sr["inputs"]
        assert "dataset.media_dir" in sr["inputs"]
        assert "results_dir" in sr["outputs"]
        assert "inputs/" in sr["upload_excludes"]

    def test_train_plan_has_script_runner(self, planner):
        """cosmos-rl train should include script_runner config from actions."""
        plan = planner.generate_plan(
            intent="Train cosmos-rl",
            network_arch="cosmos-rl",
            action="train",
            train_dataset_uri="s3://bucket/train",
            platform="lepton",
        )
        step = plan["steps"][0]
        sr = step["params"]["script_runner"]
        assert sr is not None
        assert "cosmos-rl --config" in sr["command"]
        assert sr["config_format"] == "toml"

    def test_clip_has_yaml_script_runner(self, planner):
        """clip should have script_runner with yaml config format."""
        plan = planner.generate_plan(
            intent="Train CLIP",
            network_arch="clip",
            action="train",
            train_dataset_uri="s3://bucket/train",
            platform="lepton",
        )
        sr = plan["steps"][0]["params"]["script_runner"]
        assert sr is not None
        assert sr["config_format"] == "yaml"
        assert "clip train" in sr["command"]

    def test_evaluate_defaults_correct(self, planner):
        """Evaluate defaults should have correct values (empty task.type, empty system_prompt)."""
        plan = planner.generate_plan(
            intent="Evaluate cosmos-rl",
            network_arch="cosmos-rl",
            action="evaluate",
            eval_dataset_uri="s3://bucket/eval",
            platform="lepton",
        )
        specs = plan["steps"][0]["params"]["specs"]
        assert specs.get("task", {}).get("type") == ""
        assert specs.get("dataset", {}).get("system_prompt") == ""

    def test_evaluate_defaults_loaded(self, planner):
        """Evaluate plan should load defaults-evaluate.json."""
        plan = planner.generate_plan(
            intent="Evaluate cosmos-rl",
            network_arch="cosmos-rl",
            action="evaluate",
            platform="lepton",
        )
        specs = plan["steps"][0]["params"]["specs"]
        # Flat structure — defaults-evaluate.json has generation.max_tokens = 1024
        assert specs.get("generation", {}).get("max_tokens") == 1024
        assert "model_name" in specs.get("model", {})
