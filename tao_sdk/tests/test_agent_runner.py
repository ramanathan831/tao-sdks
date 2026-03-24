"""Tests for tao_sdk.agent_runner."""

import json

import pytest
from unittest.mock import MagicMock, patch

from tao_sdk.agent_runner import execute_plan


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

        result = execute_plan(ready_plan)

        assert result["job_id"] == "job-123"
        assert result["backend_job_id"] == "tao-job-123"
        assert result["plan_id"] == "test-001"
        mock_sdk.create_job.assert_called_once()

        call_kwargs = mock_sdk.create_job.call_args.kwargs
        assert call_kwargs["network_arch"] == "clip"
        assert call_kwargs["image"] == "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt"
        assert call_kwargs["action"] == "train"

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

        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "ws",
            "LEPTON_AUTH_TOKEN": "tok",
        }))

        result = execute_plan(ready_plan, creds_file=str(creds_path))
        MockSDK.assert_called_once_with(creds_file=str(creds_path))
        assert result["job_id"] == "job-456"
