"""Tests for tao_sdk.agent_runner."""

import json

import pytest
from unittest.mock import MagicMock, patch

from tao_sdk.agent_runner import (
    execute_plan, execute_step, _build_script_runner_entrypoint, _auto_detect_mounts,
)


@pytest.fixture
def ready_plan():
    """A minimal plan that is ready to execute."""
    return {
        "plan_id": "test-001",
        "intent": "Train CLIP",
        "ready": True,
        "steps": [
            {
                "step_id": 1,
                "name": "Run Train Job",
                "action": "train",
                "params": {
                    "network_arch": "clip",
                    "workspace_id": "ws-1",
                    "train_dataset_uri": "s3://bucket/train",
                    "eval_dataset_uri": "",
                    "base_checkpoint": "",
                    "image": "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt",
                    "specs": {"train": {"num_epochs": 10}},
                    "backend_details": {"backend_type": "lepton"},
                    "script_runner": {
                        "command": "clip train -e {config_path}",
                        "mode": "config",
                        "config_format": "yaml",
                        "inputs": {},
                        "outputs": {"results_dir": {"type": "folder"}},
                        "upload_excludes": ["inputs/"],
                    },
                },
            }
        ],
    }


@pytest.fixture
def not_ready_plan():
    return {
        "plan_id": "test-002",
        "intent": "Train CLIP",
        "ready": False,
        "blocking_issues": ["Missing required prerequisite: train_dataset_uri"],
        "steps": [{"step_id": 1, "action": "train", "params": {}}],
    }


class TestExecutePlan:

    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_execute_ready_plan(self, MockSDK, ready_plan, cloud_env, tmp_path):
        mock_sdk = MockSDK.return_value
        mock_sdk._monitor._state_file = str(tmp_path / "state.json")
        mock_job = MagicMock()
        mock_job.id = "job-123"
        mock_job.backend_job_id = "tao-job-123"
        mock_job.status = "Pending"
        mock_job.network_arch = "clip"
        mock_job.action = "train"
        mock_job.workspace_id = "ws-1"
        mock_job.backend_type = "lepton"
        mock_job.created_at = "2026-01-01T00:00:00"
        mock_sdk.create_job.return_value = mock_job
        mock_sdk.get_volumes.return_value = []
        mock_sdk._creds = {}
        mock_sdk._workspace_id = "ws-1"
        mock_sdk._store = MagicMock()
        mock_sdk._store.create_job.return_value = None
        mock_sdk._store.resolve_spec_param.return_value = None
        mock_sdk._create_cloud_storage.return_value = None

        result = execute_plan(ready_plan)

        assert result["job_id"] is not None
        assert result["plan_id"] == "test-001"
        mock_sdk.create_job.assert_called_once()

        call_kwargs = mock_sdk.create_job.call_args.kwargs
        assert call_kwargs["network_arch"] == "clip"
        assert call_kwargs["image"] == "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt"
        assert call_kwargs["action"] == "train"

    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_execute_plan_with_step_id(self, MockSDK, cloud_env, tmp_path):
        """execute_plan with step_id targets the specified step."""
        mock_sdk = MockSDK.return_value
        mock_sdk._monitor._state_file = str(tmp_path / "state.json")
        mock_job = MagicMock()
        mock_job.id = "job-step2"
        mock_job.backend_job_id = "tao-job-step2"
        mock_job.status = "Pending"
        mock_job.network_arch = "clip"
        mock_job.action = "evaluate"
        mock_job.workspace_id = "ws-1"
        mock_job.backend_type = "lepton"
        mock_job.created_at = "2026-01-01T00:00:00"
        mock_sdk.create_job.return_value = mock_job
        mock_sdk.get_volumes.return_value = []
        mock_sdk._creds = {}
        mock_sdk._workspace_id = "ws-1"
        mock_sdk._store = MagicMock()
        mock_sdk._store.create_job.return_value = None
        mock_sdk._store.resolve_spec_param.return_value = None
        mock_sdk._create_cloud_storage.return_value = None

        plan = {
            "plan_id": "test-step-id",
            "intent": "Multi-step test",
            "ready": True,
            "steps": [
                {
                    "step_id": 1,
                    "name": "Step One",
                    "action": "train",
                    "params": {
                        "network_arch": "clip",
                        "workspace_id": "ws-1",
                        "train_dataset_uri": "s3://bucket/train",
                        "image": "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt",
                        "specs": {"train": {"num_epochs": 10}},
                        "backend_details": {"backend_type": "lepton"},
                        "script_runner": {
                            "command": "clip train -e {config_path}",
                            "mode": "config",
                            "config_format": "yaml",
                            "inputs": {},
                            "outputs": {"results_dir": {"type": "folder"}},
                        },
                    },
                },
                {
                    "step_id": 2,
                    "name": "Step Two",
                    "action": "evaluate",
                    "params": {
                        "network_arch": "clip",
                        "workspace_id": "ws-1",
                        "train_dataset_uri": "",
                        "image": "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt",
                        "specs": {"evaluate": {"model": {"name": "test"}}},
                        "backend_details": {"backend_type": "lepton"},
                        "script_runner": {
                            "command": "clip evaluate -e {config_path}",
                            "mode": "config",
                            "config_format": "yaml",
                            "inputs": {},
                            "outputs": {"results_dir": {"type": "folder"}},
                        },
                    },
                },
            ],
        }

        result = execute_plan(plan, step_id=2)

        assert result["step_id"] == 2
        assert result["step_name"] == "Step Two"
        call_kwargs = mock_sdk.create_job.call_args.kwargs
        assert call_kwargs["action"] == "evaluate"

    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_execute_plan_defaults_to_first_step(self, MockSDK, ready_plan, cloud_env, tmp_path):
        """execute_plan without step_id defaults to first step."""
        mock_sdk = MockSDK.return_value
        mock_sdk._monitor._state_file = str(tmp_path / "state.json")
        mock_job = MagicMock()
        mock_job.id = "job-default"
        mock_job.backend_job_id = "tao-job-default"
        mock_job.status = "Pending"
        mock_job.network_arch = "clip"
        mock_job.action = "train"
        mock_job.workspace_id = "ws-1"
        mock_job.backend_type = "lepton"
        mock_job.created_at = "2026-01-01T00:00:00"
        mock_sdk.create_job.return_value = mock_job
        mock_sdk.get_volumes.return_value = []
        mock_sdk._creds = {}
        mock_sdk._workspace_id = "ws-1"
        mock_sdk._store = MagicMock()
        mock_sdk._store.create_job.return_value = None
        mock_sdk._store.resolve_spec_param.return_value = None
        mock_sdk._create_cloud_storage.return_value = None

        result = execute_plan(ready_plan)

        assert result["step_id"] == 1
        assert result["step_name"] == "Run Train Job"

    def test_not_ready_plan_exits(self, not_ready_plan, capsys):
        with pytest.raises(SystemExit):
            execute_plan(not_ready_plan)
        captured = capsys.readouterr()
        assert "not ready" in captured.out

    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_execute_with_creds_file(self, MockSDK, ready_plan, tmp_path, cloud_env):
        mock_sdk = MockSDK.return_value
        mock_sdk._monitor._state_file = str(tmp_path / "state.json")
        mock_job = MagicMock()
        mock_job.id = "job-456"
        mock_job.backend_job_id = "tao-job-456"
        mock_job.status = "Pending"
        mock_job.network_arch = "clip"
        mock_job.action = "train"
        mock_job.workspace_id = "ws-1"
        mock_job.backend_type = "lepton"
        mock_job.created_at = "2026-01-01T00:00:00"
        mock_sdk.create_job.return_value = mock_job
        mock_sdk.get_volumes.return_value = []
        mock_sdk._creds = {}
        mock_sdk._workspace_id = "ws-1"
        mock_sdk._store = MagicMock()
        mock_sdk._store.create_job.return_value = None
        mock_sdk._store.resolve_spec_param.return_value = None
        mock_sdk._create_cloud_storage.return_value = None

        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "ws",
            "LEPTON_AUTH_TOKEN": "tok",
        }))

        result = execute_plan(ready_plan, creds_file=str(creds_path))
        MockSDK.assert_called_once_with(creds_file=str(creds_path))
        assert result["job_id"] is not None

    @patch("tao_sdk.agent_runner._auto_detect_mounts", return_value=(None, None))
    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_execute_plan_with_script_runner(self, MockSDK, mock_mounts, cloud_env, tmp_path):
        """When plan has script_runner config, entrypoint is built with heredoc."""
        mock_sdk = MockSDK.return_value
        mock_sdk._creds = {
            "ACCESS_KEY": "ak", "SECRET_KEY": "sk", "S3_ENDPOINT_URL": "https://s3.test"
        }
        mock_sdk._monitor._state_file = str(tmp_path / "state.json")
        mock_job = MagicMock()
        mock_job.id = "job-sr"
        mock_job.backend_job_id = "tao-job-sr"
        mock_job.status = "Pending"
        mock_sdk.create_job.return_value = mock_job

        plan = {
            "plan_id": "sr-001",
            "intent": "Evaluate cosmos-rl",
            "ready": True,
            "steps": [{
                "step_id": 1,
                "name": "Run Evaluate Job",
                "action": "evaluate",
                "params": {
                    "network_arch": "cosmos-rl",
                    "workspace_id": "ws-1",
                    "train_dataset_uri": "",
                    "image": "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-cosmos-rl",
                    "specs": {"evaluate": {"model": {"model_name": "test"}}},
                    "backend_details": {"backend_type": "lepton"},
                    "script_runner": {
                        "command": "cosmos-rl-evaluate --config {config_path}",
                        "config_format": "toml",
                        "inputs": {"evaluate.dataset.annotation_path": {"type": "file"}},
                        "outputs": {"results_dir": {"type": "folder"}},
                        "upload_excludes": ["inputs/"],
                    },
                },
            }],
        }

        result = execute_plan(plan)

        assert result["job_id"] == "job-sr"
        call_kwargs = mock_sdk.create_job.call_args.kwargs
        bd = call_kwargs["backend_details"]
        # Entrypoint should contain heredoc with script_runner.py
        assert "cat > /tmp/script_runner.py" in bd["entrypoint"]["command"]
        assert "RUNNER_EOF" in bd["entrypoint"]["command"]
        assert "python /tmp/script_runner.py" in bd["entrypoint"]["command"]
        assert "cosmos-rl-evaluate" in bd["entrypoint"]["command"]
        # args_template should be empty (all baked into command)
        assert bd["entrypoint"]["args_template"] == ""
        # S3 creds should be in docker_env_vars
        env_vars = call_kwargs["docker_env_vars"]
        assert env_vars["AWS_ACCESS_KEY_ID"] == "ak"
        assert env_vars["AWS_SECRET_ACCESS_KEY"] == "sk"

    @patch("tao_sdk.agent_runner._auto_detect_mounts", return_value=(None, None))
    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_execute_plan_without_script_runner_raises_error(self, MockSDK, mock_mounts, cloud_env, tmp_path):
        """Without script_runner, execution should raise ValueError."""
        mock_sdk = MockSDK.return_value
        mock_sdk._creds = {}
        mock_sdk._monitor._state_file = str(tmp_path / "state.json")

        plan = {
            "plan_id": "tao-001",
            "intent": "Train CLIP",
            "ready": True,
            "steps": [{
                "step_id": 1,
                "name": "Run Train Job",
                "action": "train",
                "params": {
                    "network_arch": "clip",
                    "workspace_id": "ws-1",
                    "train_dataset_uri": "s3://bucket/train",
                    "image": "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt",
                    "specs": {"train": {"num_epochs": 10}},
                    "backend_details": {"backend_type": "lepton"},
                },
            }],
        }

        with pytest.raises(ValueError, match="has no script_runner config"):
            execute_plan(plan)


class TestBuildScriptRunnerEntrypoint:

    def test_contains_heredoc(self):
        cfg = {
            "command": "my-tool --config {config_path}",
            "config_format": "toml",
            "inputs": {"data.path": {"type": "file"}},
            "outputs": {"results_dir": {"type": "folder"}},
            "upload_excludes": ["inputs/"],
        }
        ep = _build_script_runner_entrypoint(cfg, specs={"data": {"path": "s3://x"}}, job_id="j1")

        assert "cat > /tmp/script_runner.py << 'RUNNER_EOF'" in ep["command"]
        assert "RUNNER_EOF" in ep["command"]
        assert "python /tmp/script_runner.py" in ep["command"]
        assert ep["args_template"] == ""

    def test_contains_specs_and_command(self):
        cfg = {
            "command": "cosmos-rl-evaluate --config {config_path}",
            "config_format": "toml",
            "inputs": {},
            "outputs": {},
        }
        specs = {"evaluate": {"model": {"name": "test"}}}
        ep = _build_script_runner_entrypoint(cfg, specs=specs, job_id="j2")

        assert "--command 'cosmos-rl-evaluate --config {config_path}'" in ep["command"]
        assert "--config-format toml" in ep["command"]
        assert json.dumps(specs) in ep["command"]

    def test_includes_mount_path(self):
        cfg = {
            "command": "eval --config {config_path}",
            "config_format": "json",
            "inputs": {},
            "outputs": {},
        }
        ep = _build_script_runner_entrypoint(cfg, specs={}, job_id="j3", mount_path="/mnt/lustre")
        assert "--mount-path '/mnt/lustre'" in ep["command"]

    def test_no_mount_path_by_default(self):
        cfg = {
            "command": "eval --config {config_path}",
            "config_format": "json",
            "inputs": {},
            "outputs": {},
        }
        ep = _build_script_runner_entrypoint(cfg, specs={}, job_id="j4")
        # The CLI invocation at the end should NOT have --mount-path
        # (the inlined source code will contain the string in argparse, so check the CLI args)
        cli_part = ep["command"].split("python /tmp/script_runner.py")[1]
        assert "--mount-path" not in cli_part

    def test_installs_dependencies(self):
        cfg = {
            "command": "eval --config {config_path}",
            "config_format": "json",
            "inputs": {},
            "outputs": {},
        }
        ep = _build_script_runner_entrypoint(cfg, specs={}, job_id="j5")
        assert "pip install fsspec s3fs toml" in ep["command"]

    def test_inlines_actual_script_runner_source(self):
        """The heredoc should contain the actual script_runner.py source."""
        cfg = {
            "command": "eval --config {config_path}",
            "config_format": "json",
            "inputs": {},
            "outputs": {},
        }
        ep = _build_script_runner_entrypoint(cfg, specs={}, job_id="j6")
        # Script runner source has these key functions
        assert "def run(" in ep["command"]
        assert "def download_file(" in ep["command"]
        assert "def _s3_to_lustre(" in ep["command"]


class TestExecuteStepWithScriptRunner:

    @patch("tao_sdk.agent_runner._auto_detect_mounts", return_value=(None, None))
    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_action_step_with_script_runner(self, MockSDK, mock_mounts, cloud_env):
        """Action step with script_runner builds heredoc entrypoint."""
        mock_sdk = MockSDK.return_value
        mock_sdk._creds = {"ACCESS_KEY": "ak", "SECRET_KEY": "sk"}
        mock_sdk._workspace_id = "ws-1"
        mock_job = MagicMock()
        mock_job.id = "job-step-sr"
        mock_job.backend_job_id = "tao-step-sr"
        mock_job.status = "Pending"
        mock_sdk.create_job.return_value = mock_job

        plan = {
            "plan_id": "wf-001",
            "steps": [{
                "step_id": 1,
                "name": "Evaluate",
                "action": "evaluate",
                "params": {
                    "network_arch": "cosmos-rl",
                    "workspace_id": "ws-1",
                    "image": "nvcr.io/nvidia/tao/cosmos-rl",
                    "specs": {"evaluate": {"model": {"name": "test"}}},
                    "backend_details": {"backend_type": "lepton"},
                    "script_runner": {
                        "command": "cosmos-rl-evaluate --config {config_path}",
                        "config_format": "toml",
                        "inputs": {"evaluate.dataset.annotation_path": {"type": "file"}},
                        "outputs": {"results_dir": {"type": "folder"}},
                    },
                },
            }],
        }

        result = execute_step(plan, step_id=1)

        call_kwargs = mock_sdk.create_job.call_args.kwargs
        bd = call_kwargs["backend_details"]
        assert "cat > /tmp/script_runner.py" in bd["entrypoint"]["command"]
        assert "python /tmp/script_runner.py" in bd["entrypoint"]["command"]
        assert call_kwargs["docker_env_vars"]["AWS_ACCESS_KEY_ID"] == "ak"

    @patch("tao_sdk.agent_runner._auto_detect_mounts", return_value=(None, None))
    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_action_step_without_script_runner_raises_error(self, MockSDK, mock_mounts, cloud_env):
        """Action step without script_runner should raise ValueError."""
        mock_sdk = MockSDK.return_value
        mock_sdk._creds = {}
        mock_sdk._workspace_id = "ws-1"

        plan = {
            "plan_id": "wf-002",
            "steps": [{
                "step_id": 1,
                "name": "Train",
                "action": "train",
                "params": {
                    "network_arch": "clip",
                    "workspace_id": "ws-1",
                    "image": "nvcr.io/nvidia/tao/pyt",
                    "specs": {"train": {"num_epochs": 5}},
                    "backend_details": {"backend_type": "lepton"},
                },
            }],
        }

        with pytest.raises(ValueError, match="has no script_runner config"):
            execute_step(plan, step_id=1)


class TestStepResultsResolution:

    @patch("tao_sdk.agent_runner._auto_detect_mounts", return_value=(None, None))
    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_step_results_resolved_from_job_store(self, MockSDK, mock_mounts, cloud_env):
        """Script runner args with {step_results:N} are resolved from DB."""
        mock_sdk = MockSDK.return_value
        mock_sdk._creds = {"ACCESS_KEY": "ak", "SECRET_KEY": "sk"}
        mock_sdk._workspace_id = "ws-1"
        mock_job = MagicMock()
        mock_job.id = "job-gap"
        mock_job.backend_job_id = "tao-job-gap"
        mock_job.status = "Pending"
        mock_job.results_dir = "s3://bucket/results/job-gap"
        mock_sdk.create_job.return_value = mock_job
        # Simulate step 1's completed job in the store
        mock_sdk._store.get_job_by_plan_step.return_value = {
            "job_id": "job-eval",
            "results_dir": "s3://bucket/results/job-eval",
        }

        plan = {
            "plan_id": "deft-001",
            "steps": [
                {"step_id": 1, "name": "Zero Shot Eval"},
                {
                    "step_id": 2,
                    "name": "Gap Analysis",
                    "action": "Gap Analysis",
                    "image": "nvcr.io/nvidian/iva/sda",
                    "params": {
                        "network_arch": "gap-analysis",
                        "workspace_id": "ws-1",
                        "image": "nvcr.io/nvidian/iva/sda",
                        "specs": {},
                        "backend_details": {"backend_type": "lepton"},
                        "script_runner": {
                            "command": "python /tmp/user_script.py",
                            "mode": "args",
                            "args": {
                                "results-dir": "{step_results:1}",
                                "gaps-parquet": "s3://bucket/gaps.parquet",
                            },
                            "inputs": {"results-dir": {"type": "folder"}},
                            "outputs": {"gaps-parquet": {"type": "file"}},
                        },
                    },
                },
            ],
        }

        result = execute_step(plan, step_id=2)

        # Verify the store was queried for step 1
        mock_sdk._store.get_job_by_plan_step.assert_called_with("deft-001", 1)
        # The resolved arg should be in the create_job call's entrypoint
        assert result["job_id"] == "job-gap"

    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_step_results_missing_raises_error(self, MockSDK, cloud_env):
        """Unresolvable {step_results:N} raises ValueError."""
        mock_sdk = MockSDK.return_value
        mock_sdk._creds = {}
        mock_sdk._workspace_id = "ws-1"
        mock_sdk._store.get_job_by_plan_step.return_value = None

        plan = {
            "plan_id": "deft-002",
            "steps": [{
                "step_id": 2,
                "name": "Gap Analysis",
                "action": "Gap Analysis",
                "params": {
                    "script_runner": {
                        "args": {"results-dir": "{step_results:1}"},
                        "inputs": {}, "outputs": {},
                    },
                },
            }],
        }

        with pytest.raises(ValueError, match="step_results:1"):
            execute_step(plan, step_id=2)


class TestAutoDetectMounts:

    def test_lustre_preferred(self):
        """Lustre volume is preferred over filestore."""
        mock_sdk = MagicMock()
        mock_sdk.get_volumes.return_value = [
            {"name": "filestore", "from_path": "/nfs/filestore", "type": "nfs"},
            {"name": "lustre", "from_path": "/scratch/fsw", "type": "nfs"},
        ]
        mock_sdk.get_storage_permissions.return_value = [
            {"path_prefix": "/MetropolisTAO", "allowed_users": ["*"]},
        ]
        mock_ng = MagicMock()
        mock_ng.metadata.id_ = "ng-1"
        mock_sdk._get_handler.return_value.api_client.nodegroup.list_all.return_value = [mock_ng]

        mount_path, mounts = _auto_detect_mounts(mock_sdk)
        assert mount_path == "/mnt/lustre"
        assert len(mounts) == 1
        assert mounts[0].from_ == "node-nfs:lustre"
        assert mounts[0].path == "/MetropolisTAO"
        assert mounts[0].mount_path == "/mnt/lustre"

    def test_filestore_fallback(self):
        """Falls back to filestore when no lustre."""
        mock_sdk = MagicMock()
        mock_sdk.get_volumes.return_value = [
            {"name": "filestore", "from_path": "/nfs/filestore", "type": "nfs"},
        ]
        mock_sdk.get_storage_permissions.return_value = [
            {"path_prefix": "/shared", "allowed_users": ["*"]},
        ]
        mock_ng = MagicMock()
        mock_ng.metadata.id_ = "ng-1"
        mock_sdk._get_handler.return_value.api_client.nodegroup.list_all.return_value = [mock_ng]

        mount_path, mounts = _auto_detect_mounts(mock_sdk)
        assert mount_path == "/mnt/filestore"
        assert mounts[0].from_ == "node-nfs:filestore"
        assert mounts[0].path == "/shared"

    def test_no_volumes(self):
        """Returns None when no volumes available."""
        mock_sdk = MagicMock()
        mock_sdk.get_volumes.return_value = []
        mount_path, mounts = _auto_detect_mounts(mock_sdk)
        assert mount_path is None
        assert mounts is None

    def test_api_failure_returns_none(self):
        """Returns None when volume API fails."""
        mock_sdk = MagicMock()
        mock_sdk.get_volumes.side_effect = Exception("API error")
        mount_path, mounts = _auto_detect_mounts(mock_sdk)
        assert mount_path is None
        assert mounts is None

    def test_storage_permission_failure_uses_root(self):
        """Falls back to '/' when storage permission API fails."""
        mock_sdk = MagicMock()
        mock_sdk.get_volumes.return_value = [
            {"name": "lustre", "from_path": "/scratch/fsw", "type": "nfs"},
        ]
        mock_sdk._get_handler.side_effect = Exception("no handler")

        mount_path, mounts = _auto_detect_mounts(mock_sdk)
        assert mount_path == "/mnt/lustre"
        assert mounts[0].path == "/"

    @patch("tao_sdk.agent_runner._auto_detect_mounts")
    @patch("tao_sdk.agent_runner.TaoExecutionSDK")
    def test_mounts_passed_to_backend_details(self, MockSDK, mock_detect, cloud_env, tmp_path):
        """When volumes detected, mounts are in backend_details."""
        mock_mount = MagicMock()
        mock_mount.from_ = "lustre"
        mock_mount.mount_path = "/mnt/lustre"
        mock_detect.return_value = ("/mnt/lustre", [mock_mount])

        mock_sdk = MockSDK.return_value
        mock_sdk._creds = {"ACCESS_KEY": "ak", "SECRET_KEY": "sk"}
        mock_sdk._monitor._state_file = str(tmp_path / "state.json")
        mock_job = MagicMock()
        mock_job.id = "job-mount"
        mock_job.backend_job_id = "tao-job-mount"
        mock_job.status = "Pending"
        mock_sdk.create_job.return_value = mock_job

        plan = {
            "plan_id": "mt-001",
            "intent": "Eval with mount",
            "ready": True,
            "steps": [{
                "step_id": 1,
                "name": "Run Evaluate Job",
                "action": "evaluate",
                "params": {
                    "network_arch": "cosmos-rl",
                    "workspace_id": "ws-1",
                    "train_dataset_uri": "",
                    "image": "nvcr.io/nvidia/tao/cosmos-rl",
                    "specs": {},
                    "backend_details": {"backend_type": "lepton"},
                    "script_runner": {
                        "command": "eval --config {config_path}",
                        "config_format": "toml",
                        "inputs": {},
                        "outputs": {},
                    },
                },
            }],
        }

        execute_plan(plan)

        call_kwargs = mock_sdk.create_job.call_args.kwargs
        bd = call_kwargs["backend_details"]
        assert "mounts" in bd
        assert bd["mounts"][0].from_ == "lustre"  # mock object
        # mount_path should be in the entrypoint command
        assert "--mount-path '/mnt/lustre'" in bd["entrypoint"]["command"]
