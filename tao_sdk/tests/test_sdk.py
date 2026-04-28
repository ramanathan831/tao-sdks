"""Tests for tao_sdk.sdk."""

import json
import os
from types import SimpleNamespace

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

from tao_sdk.models import CredentialError, Job, JobStatus
from tao_sdk.sdk import TaoExecutionSDK, _load_credentials, load_job_config
from tao_sdk.handlers.lepton import LeptonHandler
from tao_sdk.handlers.docker import DockerHandler


# ---------------------------------------------------------------------------
# LeptonHandler tests
# ---------------------------------------------------------------------------

class TestLeptonHandler:

    @patch("tao_sdk.handlers.lepton.APIClient")
    def test_update_job_status_captures_message(self, MockClient):
        handler = LeptonHandler("ws", "tok")
        handler.update_job_status("job-1", "RUNNING", "msg")
        assert handler.get_job_message("job-1") == "msg"

    @patch("tao_sdk.handlers.lepton.APIClient")
    def test_normalize_status_none_to_complete(self, MockClient):
        handler = LeptonHandler("ws", "tok")
        assert handler.normalize_status(None) == "Complete"

    @patch("tao_sdk.handlers.lepton.APIClient")
    def test_normalize_status_passthrough(self, MockClient):
        handler = LeptonHandler("ws", "tok")
        for status in ("Pending", "Running", "Error", "Paused", "Canceled"):
            assert handler.normalize_status(status) == status

    @patch("tao_sdk.handlers.lepton.APIClient")
    def test_get_tao_image_pull_secret_with_ngc_key(self, MockClient):
        handler = LeptonHandler("ws", "tok", creds={"NGC_KEY": "my-ngc-key"})
        handler.list_image_pull_secrets = MagicMock(return_value=[])
        handler.create_image_pull_secret = MagicMock(return_value="tao-image-pull-secret")

        result = handler.get_tao_image_pull_secret()
        handler.create_image_pull_secret.assert_called_once_with("my-ngc-key")
        assert result == "tao-image-pull-secret"

    @patch("tao_sdk.handlers.lepton.APIClient")
    def test_get_tao_image_pull_secret_without_ngc_key(self, MockClient):
        handler = LeptonHandler("ws", "tok", creds={})
        handler.list_image_pull_secrets = MagicMock(return_value=[])

        result = handler.get_tao_image_pull_secret()
        assert result is None

    @patch("tao_sdk.handlers.lepton.APIClient")
    def test_create_job_with_baked_entrypoint(self, MockClient):
        """Script_runner-baked entrypoint is passed through as-is."""
        handler = LeptonHandler("ws", "tok")
        handler.get_tao_image_pull_secret = MagicMock(return_value=None)
        entrypoint = {
            "command": "pip install fsspec\npython /tmp/script_runner.py --mode config --specs '{}'",
        }
        handler.create_job(
            image="test-image", network="test", action="train",
            job_id="j-1", entrypoint=entrypoint,
        )
        MockClient.return_value.job.create.assert_called_once()
        job_arg = MockClient.return_value.job.create.call_args[0][0]
        command = job_arg.spec.container.command
        assert "script_runner.py" in command[-1]

    @patch("tao_sdk.handlers.lepton.APIClient")
    def test_create_job_without_entrypoint_raises_error(self, MockClient):
        """Missing entrypoint should raise ValueError."""
        handler = LeptonHandler("ws", "tok")
        handler.get_tao_image_pull_secret = MagicMock(return_value=None)
        with pytest.raises(ValueError, match="entrypoint with 'command' key is required"):
            handler.create_job(
                image="test-image", network="cosmos-rl", action="train",
                job_id="j-1", specs={"train": {"num_epochs": 10}},
            )


# ---------------------------------------------------------------------------
# DockerHandler tests
# ---------------------------------------------------------------------------

class TestDockerHandler:

    class FakeNotFound(Exception):
        pass

    def _fake_docker(self):
        device_request = MagicMock(side_effect=lambda **kwargs: {"device_request": kwargs})
        return SimpleNamespace(
            errors=SimpleNamespace(NotFound=self.FakeNotFound),
            types=SimpleNamespace(DeviceRequest=device_request),
        )

    def _make_handler(self, client=None):
        client = client or MagicMock()
        client.ping.return_value = True
        return DockerHandler(
            creds={"NGC_KEY": "ngc-key"},
            client=client,
            docker_module=self._fake_docker(),
            validate=False,
        )

    def test_create_job_runs_named_container_with_entrypoint(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tao_sdk.handlers.docker.STATE_PATH", tmp_path / "docker_state.json")
        client = MagicMock()
        client.images.get.side_effect = self.FakeNotFound("missing")
        client.containers.get.side_effect = self.FakeNotFound("missing")
        container = MagicMock()
        container.id = "abc123"
        client.containers.run.return_value = container

        handler = self._make_handler(client)
        handler.create_job(
            image="nvcr.io/nvidia/tao:latest",
            network="dino",
            action="train",
            cloud_metadata={"aws": {}},
            specs={},
            job_id="j-1",
            docker_env_vars={"HF_TOKEN": "tok"},
            resource_shape="gpu.1",
            dedicated_node_group=None,
            num_nodes=1,
            entrypoint={"command": "python train.py"},
            mounts=["/host/data:/data:ro"],
        )

        client.login.assert_called_once()
        client.images.pull.assert_called_once_with("nvcr.io/nvidia/tao", tag="latest")
        run_kwargs = client.containers.run.call_args.kwargs
        assert run_kwargs["name"] == "tao-job-j-1"
        assert run_kwargs["command"] == ["/bin/bash", "-c", "python train.py"]
        assert "BACKEND" not in run_kwargs["environment"]
        assert "HOST_PLATFORM" not in run_kwargs["environment"]
        assert "DOCKER_HOST" not in run_kwargs["environment"]
        assert "DOCKER_NETWORK" not in run_kwargs["environment"]
        assert run_kwargs["environment"]["HF_TOKEN"] == "tok"
        assert run_kwargs["environment"]["CLOUD_METADATA"] == '{"aws":{}}'
        assert run_kwargs["volumes"] == {"/host/data": {"bind": "/data", "mode": "ro"}}
        assert run_kwargs["labels"]["tao-sdk-backend"] == "local-docker"
        assert run_kwargs["labels"]["tao-sdk-job-id"] == "j-1"
        assert run_kwargs["device_requests"][0]["device_request"]["count"] == 1

    def test_create_job_requires_entrypoint(self):
        handler = self._make_handler()
        with pytest.raises(ValueError, match="entrypoint with 'command' key is required"):
            handler.create_job(
                image="image", network="dino", action="train",
                job_id="j-1", resource_shape="gpu.0",
            )

    def test_status_exited_zero_maps_to_complete(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tao_sdk.handlers.docker.STATE_PATH", tmp_path / "docker_state.json")
        client = MagicMock()
        container = MagicMock()
        container.status = "exited"
        container.attrs = {"State": {"ExitCode": 0}}
        client.containers.get.return_value = container

        handler = self._make_handler(client)
        assert handler.get_tao_job_status("j-1") is None
        assert handler.normalize_status(None) == "Complete"
        assert "exited successfully" in handler.get_job_message("j-1")

    def test_status_nonzero_maps_to_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tao_sdk.handlers.docker.STATE_PATH", tmp_path / "docker_state.json")
        client = MagicMock()
        container = MagicMock()
        container.status = "dead"
        container.attrs = {"State": {"ExitCode": 137}}
        client.containers.get.return_value = container

        handler = self._make_handler(client)
        assert handler.get_tao_job_status("j-1") == "Error"
        assert "137" in handler.get_job_message("j-1")

    def test_get_job_logs_decodes_bytes(self):
        client = MagicMock()
        container = MagicMock()
        container.logs.return_value = b"line1\nline2"
        client.containers.get.return_value = container

        handler = self._make_handler(client)
        assert handler.get_job_logs("j-1", tail_lines=2) == "line1\nline2"
        container.logs.assert_called_once_with(
            stdout=True, stderr=True, timestamps=False, tail=2,
        )

    def test_cancel_stops_and_removes_container(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tao_sdk.handlers.docker.STATE_PATH", tmp_path / "docker_state.json")
        client = MagicMock()
        container = MagicMock()
        container.status = "running"
        client.containers.get.return_value = container

        handler = self._make_handler(client)
        assert handler.cancel_job("j-1") is True
        container.stop.assert_called_once_with(timeout=10)
        container.remove.assert_called_once_with(force=True)


# ---------------------------------------------------------------------------
# TaoExecutionSDK credential validation
# ---------------------------------------------------------------------------

class TestSDKCredentials:

    def test_missing_workspace_id_lazy(self, tmp_path, monkeypatch):
        """Credential validation is lazy — no error at construction."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("LEPTON_WORKSPACE_ID", raising=False)
        monkeypatch.delenv("LEPTON_AUTH_TOKEN", raising=False)
        monkeypatch.delenv("TAONEXT_CREDS_FILE", raising=False)
        sdk = TaoExecutionSDK(state_file=str(tmp_path / "state.json"))
        # Error happens when handler is first used
        with pytest.raises(CredentialError, match="LEPTON_WORKSPACE_ID"):
            sdk._get_handler("lepton")
        sdk._monitor.stop()

    def test_missing_auth_token_lazy(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("LEPTON_WORKSPACE_ID", "ws")
        monkeypatch.delenv("LEPTON_AUTH_TOKEN", raising=False)
        monkeypatch.delenv("TAONEXT_CREDS_FILE", raising=False)
        sdk = TaoExecutionSDK(state_file=str(tmp_path / "state.json"))
        with pytest.raises(CredentialError, match="LEPTON_AUTH_TOKEN"):
            sdk._get_handler("lepton")
        sdk._monitor.stop()

    @patch("tao_sdk.handlers.lepton.APIClient")
    def test_valid_credentials(self, MockClient, lepton_env):
        sdk = TaoExecutionSDK(state_file=lepton_env)
        assert sdk._workspace_id == "test-workspace"
        # Handler constructed lazily on first use
        handler = sdk._get_handler("lepton")
        assert handler.workspace_id == "test-workspace"
        sdk._monitor.stop()

    def test_state_file_db_path_is_not_double_suffixed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LEPTON_WORKSPACE_ID", "ws")
        monkeypatch.setenv("LEPTON_AUTH_TOKEN", "tok")
        db_path = tmp_path / "state.db"
        sdk = TaoExecutionSDK(state_file=str(db_path))
        assert sdk._store._db_path == str(db_path)
        sdk._monitor.stop()


# ---------------------------------------------------------------------------
# TaoExecutionSDK._get_handler
# ---------------------------------------------------------------------------

class TestGetHandler:

    @patch("tao_sdk.sdk.get_handler_class")
    def test_lepton_returns_handler(self, MockGetClass, lepton_env):
        mock_handler = MagicMock()
        MockGetClass.return_value.from_credentials.return_value = mock_handler

        sdk = TaoExecutionSDK(state_file=lepton_env)
        handler = sdk._get_handler("lepton")
        assert handler is mock_handler
        # Second call returns cached handler
        handler2 = sdk._get_handler("lepton")
        assert handler2 is handler
        sdk._monitor.stop()

    def test_unknown_backend_raises(self, lepton_env):
        sdk = TaoExecutionSDK(state_file=lepton_env)
        with pytest.raises(NotImplementedError, match="definitely-unknown-backend"):
            sdk._get_handler("definitely-unknown-backend")
        sdk._monitor.stop()

    def test_docker_aliases_resolve_to_handler(self):
        from tao_sdk.handlers.registry import clear_cache, get_handler_class

        clear_cache()
        assert get_handler_class("docker") is DockerHandler
        clear_cache()
        assert get_handler_class("local-docker") is DockerHandler


# get_default_specs removed — planner reads from skill defaults JSON files


# ---------------------------------------------------------------------------
# TaoExecutionSDK.create_job
# ---------------------------------------------------------------------------

class TestCreateJob:

    @patch("tao_sdk.sdk.get_handler_class")
    def test_create_job_success(self, MockHandler, cloud_env):
        mock_handler = MagicMock()
        MockHandler.return_value.from_credentials.return_value = mock_handler
        mock_handler.get_job_name.return_value = "tao-job-abcde"
        mock_handler.create_job.return_value = MagicMock()
        mock_handler.resolve_resource_shape.return_value = (None, None)
        mock_handler.resolve_cpu_shape.return_value = (None, None)
        mock_handler.get_mount_objects.return_value = (None, None)

        sdk = TaoExecutionSDK(state_file=cloud_env)
        job = sdk.create_job(
            network_arch="nvdinov2",
            workspace_id="ws-1",
            train_dataset_uri="s3://data/train",
            eval_dataset_uri="s3://data/eval",
            action="train",
            specs={"train": {"num_epochs": 10}},
            image="nvcr.io/nvidia/tao:6.0.0-pyt",
            script_runner={"command": "train -e {config_path}", "inputs": {}, "outputs": {}},
        )

        assert isinstance(job, Job)
        assert job.network_arch == "nvdinov2"
        assert job.action == "train"
        assert job.backend_type == "lepton"
        assert job.backend_job_id == "tao-job-abcde"
        assert job.id in sdk._jobs
        mock_handler.create_job.assert_called_once()
        sdk._monitor.stop()

    @patch("tao_sdk.sdk.get_handler_class")
    def test_create_job_registers_hooks(self, MockHandler, cloud_env):
        mock_handler = MagicMock()
        MockHandler.return_value.from_credentials.return_value = mock_handler
        mock_handler.get_job_name.return_value = "tao-job-xyz"
        mock_handler.create_job.return_value = MagicMock()
        mock_handler.resolve_resource_shape.return_value = (None, None)
        mock_handler.get_mount_objects.return_value = (None, None)

        sdk = TaoExecutionSDK(state_file=cloud_env)
        hooks = {"on_complete": lambda j: None}
        job = sdk.create_job(
            network_arch="nvdinov2", workspace_id="ws-1",
            train_dataset_uri="s3://t", action="train", hooks=hooks,
            image="nvcr.io/nvidia/tao:6.0.0-pyt",
            script_runner={"command": "train -e {config_path}", "inputs": {}, "outputs": {}},
        )

        assert job.id in sdk._monitor._watched
        sdk._monitor.stop()

    @patch("tao_sdk.sdk.get_handler_class")
    def test_create_job_passes_backend_details(self, MockHandler, cloud_env):
        mock_handler = MagicMock()
        MockHandler.return_value.from_credentials.return_value = mock_handler
        mock_handler.get_job_name.return_value = "tao-job-xyz"
        mock_handler.create_job.return_value = MagicMock()

        mock_handler.get_mount_objects.return_value = (None, None)

        sdk = TaoExecutionSDK(state_file=cloud_env)
        job = sdk.create_job(
            network_arch="nvdinov2", workspace_id="ws-1",
            train_dataset_uri="s3://t", action="train",
            image="nvcr.io/nvidia/tao:6.0.0-pyt",
            script_runner={"command": "train -e {config_path}", "inputs": {}, "outputs": {}},
            backend_details={
                "backend_type": "lepton",
                "resource_shape": "gpu.a100.8",
                "dedicated_node_group": "dgx-pool",
                "num_nodes": 2,
            },
        )

        call_kwargs = mock_handler.create_job.call_args.kwargs
        assert call_kwargs["resource_shape"] == "gpu.a100.8"
        assert call_kwargs["dedicated_node_group"] == "dgx-pool"
        assert call_kwargs["num_nodes"] == 2
        sdk._monitor.stop()

    @patch("tao_sdk.sdk.get_handler_class")
    def test_create_job_without_image_raises(self, MockHandler, cloud_env):
        sdk = TaoExecutionSDK(state_file=cloud_env)
        with pytest.raises(ValueError, match="No image provided"):
            sdk.create_job(
                network_arch="unknown", workspace_id="ws-1",
                train_dataset_uri="s3://t", action="train",
            )
        sdk._monitor.stop()


# ---------------------------------------------------------------------------
# TaoExecutionSDK.get_job_status
# ---------------------------------------------------------------------------

class TestGetJobStatus:

    @patch("tao_sdk.sdk.get_handler_class")
    def test_known_job(self, MockHandler, lepton_env):
        mock_handler = MagicMock()
        MockHandler.return_value.from_credentials.return_value = mock_handler
        mock_handler.get_tao_job_status.return_value = "Running"
        mock_handler.normalize_status.side_effect = lambda r: r

        sdk = TaoExecutionSDK(state_file=lepton_env)
        job = Job(id="j-1", network_arch="n", action="a", workspace_id="w", backend_type="lepton")
        sdk._jobs["j-1"] = job

        status = sdk.get_job_status("j-1")
        assert status.status == "Running"
        assert job.status == "Running"
        sdk._monitor.stop()

    @patch("tao_sdk.sdk.get_handler_class")
    def test_unknown_job(self, MockHandler, lepton_env):
        sdk = TaoExecutionSDK(state_file=lepton_env)
        status = sdk.get_job_status("nonexistent")
        assert status.status == "Unknown"
        sdk._monitor.stop()


# ---------------------------------------------------------------------------
# TaoExecutionSDK.get_job_logs
# ---------------------------------------------------------------------------

class TestGetJobLogs:

    @patch("tao_sdk.sdk.get_handler_class")
    def test_returns_logs(self, MockHandler, lepton_env):
        mock_handler = MagicMock()
        MockHandler.return_value.from_credentials.return_value = mock_handler
        mock_handler.get_job_logs.return_value = "line1\nline2"

        sdk = TaoExecutionSDK(state_file=lepton_env)
        job = Job(id="j-1", network_arch="n", action="a", workspace_id="w", backend_type="lepton")
        sdk._jobs["j-1"] = job

        logs = sdk.get_job_logs("j-1", tail=10)
        assert logs == "line1\nline2"
        mock_handler.get_job_logs.assert_called_once_with("j-1", tail_lines=10)
        sdk._monitor.stop()

    @patch("tao_sdk.sdk.get_handler_class")
    def test_unknown_job_returns_empty(self, MockHandler, lepton_env):
        sdk = TaoExecutionSDK(state_file=lepton_env)
        assert sdk.get_job_logs("nonexistent") == ""
        sdk._monitor.stop()

    @patch("tao_sdk.sdk.get_handler_class")
    def test_none_logs_returns_empty(self, MockHandler, lepton_env):
        mock_handler = MagicMock()
        MockHandler.return_value.from_credentials.return_value = mock_handler
        mock_handler.get_job_logs.return_value = None

        sdk = TaoExecutionSDK(state_file=lepton_env)
        job = Job(id="j-1", network_arch="n", action="a", workspace_id="w", backend_type="lepton")
        sdk._jobs["j-1"] = job

        assert sdk.get_job_logs("j-1") == ""
        sdk._monitor.stop()


# ---------------------------------------------------------------------------
# TaoExecutionSDK.cancel_job
# ---------------------------------------------------------------------------

class TestCancelJob:

    @patch("tao_sdk.sdk.get_handler_class")
    def test_cancel_success(self, MockHandler, lepton_env):
        mock_handler = MagicMock()
        MockHandler.return_value.from_credentials.return_value = mock_handler
        mock_handler.cancel_job.return_value = True

        sdk = TaoExecutionSDK(state_file=lepton_env)
        job = Job(id="j-1", network_arch="n", action="a", workspace_id="w", backend_type="lepton")
        sdk._jobs["j-1"] = job

        # Watch so we can verify unwatch
        sdk._monitor.watch(job, {}, mock_handler)

        result = sdk.cancel_job("j-1")
        assert result is True
        assert job.status == "Canceled"
        assert "j-1" not in sdk._monitor._watched
        sdk._monitor.stop()

    @patch("tao_sdk.sdk.get_handler_class")
    def test_cancel_unknown_job(self, MockHandler, lepton_env):
        sdk = TaoExecutionSDK(state_file=lepton_env)
        assert sdk.cancel_job("nonexistent") is False
        sdk._monitor.stop()


# ---------------------------------------------------------------------------
# TaoExecutionSDK.get_checkpoints (v1 stub)
# ---------------------------------------------------------------------------

class TestGetCheckpoints:

    @patch("tao_sdk.sdk.get_handler_class")
    def test_returns_empty_list(self, MockHandler, lepton_env):
        sdk = TaoExecutionSDK(state_file=lepton_env)
        assert sdk.get_checkpoints("j-1") == []
        sdk._monitor.stop()


# ---------------------------------------------------------------------------
# TaoExecutionSDK._resolve_image
# ---------------------------------------------------------------------------

# _resolve_image removed — planner reads container_image from skill config


# ---------------------------------------------------------------------------
# TaoExecutionSDK._resolve_resource_shape
# ---------------------------------------------------------------------------

class TestResolveResourceShape:
    """Tests for LeptonHandler.resolve_resource_shape (moved from SDK)."""

    def _make_handler(self, instances):
        from tao_sdk.handlers.lepton import LeptonHandler
        handler = MagicMock(spec=LeptonHandler)
        handler.get_available_instances.return_value = instances
        # Use the real method
        handler.resolve_resource_shape = LeptonHandler.resolve_resource_shape.__get__(handler)
        return handler

    def _make_instances(self):
        return {
            "id-1gpu": {
                "cluster": "pool-a", "gpu_type": "gpu.a100.1",
                "instance_type": "A100", "gpu_count": 1,
            },
            "id-4gpu": {
                "cluster": "pool-a", "gpu_type": "gpu.a100.4",
                "instance_type": "A100", "gpu_count": 4,
            },
            "id-8gpu-a": {
                "cluster": "pool-a", "gpu_type": "gpu.a100.8",
                "instance_type": "A100", "gpu_count": 8,
            },
            "id-8gpu-b": {
                "cluster": "pool-b", "gpu_type": "gpu.h100.8",
                "instance_type": "H100", "gpu_count": 8,
            },
        }

    def test_exact_match(self):
        handler = self._make_handler(self._make_instances())
        shape, node_group = handler.resolve_resource_shape(4)
        assert shape == "gpu.a100.4"
        assert node_group == "pool-a"

    def test_prefers_requested_node_group(self):
        handler = self._make_handler(self._make_instances())
        shape, node_group = handler.resolve_resource_shape(8, preferred_node_group="pool-b")
        assert shape == "gpu.h100.8"
        assert node_group == "pool-b"

    def test_falls_back_to_larger(self):
        """If no exact match, pick the smallest shape with >= requested GPUs."""
        handler = self._make_handler(self._make_instances())
        shape, node_group = handler.resolve_resource_shape(2)
        assert shape == "gpu.a100.4"  # smallest >= 2

    def test_no_match_returns_none(self):
        handler = self._make_handler(self._make_instances())
        shape, node_group = handler.resolve_resource_shape(16)
        assert shape is None

    def test_empty_instances_returns_none(self):
        handler = self._make_handler({})
        shape, node_group = handler.resolve_resource_shape(1)
        assert shape is None

    def test_api_error_returns_none(self):
        handler = self._make_handler({})
        handler.get_available_instances.side_effect = ConnectionError("network down")
        shape, node_group = handler.resolve_resource_shape(1)
        assert shape is None


# ---------------------------------------------------------------------------
# TaoExecutionSDK._build_cloud_metadata
# ---------------------------------------------------------------------------

class TestBuildCloudMetadata:

    def test_nested_structure(self):
        """CLOUD_METADATA must be nested: {cloud_type: {bucket: {creds}}}."""
        creds = {
            "ACCESS_KEY": "ak",
            "SECRET_KEY": "sk",
            "S3_ENDPOINT_URL": "https://s3.test",
            "S3_BUCKET_NAME": "mybucket",
            "CLOUD_REGION": "us-east-1",
        }
        meta = TaoExecutionSDK._build_cloud_metadata(
            "ws-1", "lepton://mybucket/train", "lepton://mybucket/eval", "", creds
        )

        assert "lepton" in meta
        assert "mybucket" in meta["lepton"]
        assert meta["lepton"]["mybucket"]["access_key"] == "ak"
        assert meta["lepton"]["mybucket"]["secret_key"] == "sk"
        assert meta["lepton"]["mybucket"]["endpoint_url"] == "https://s3.test"
        assert meta["lepton"]["mybucket"]["cloud_region"] == "us-east-1"

    def test_aws_cloud_type(self):
        """aws:// URIs set cloud_type to 'aws'."""
        creds = {"S3_BUCKET_NAME": "bucket", "ACCESS_KEY": "ak", "SECRET_KEY": "sk"}
        meta = TaoExecutionSDK._build_cloud_metadata(
            "ws-1", "aws://bucket/train", "", "", creds
        )
        assert "aws" in meta
        assert "bucket" in meta["aws"]

    def test_no_creds_empty_metadata(self):
        """No bucket name → empty cloud_metadata."""
        meta = TaoExecutionSDK._build_cloud_metadata("ws-1", "s3://t", "", "")
        assert meta == {}


# ---------------------------------------------------------------------------
# _load_credentials
# ---------------------------------------------------------------------------

class TestLoadCredentials:

    def test_from_file(self, tmp_path, monkeypatch):
        """Credentials file is loaded correctly."""
        # Clear env vars so only the file is used
        for key in ("LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN", "NGC_KEY",
                     "ACCESS_KEY", "SECRET_KEY",
                     "S3_ENDPOINT_URL", "S3_BUCKET_NAME"):
            monkeypatch.delenv(key, raising=False)

        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "file-ws",
            "LEPTON_AUTH_TOKEN": "file-token",
            "NGC_KEY": "file-ngc",
            "ACCESS_KEY": "file-ak",
        }))

        creds = _load_credentials(str(creds_path))
        assert creds["LEPTON_WORKSPACE_ID"] == "file-ws"
        assert creds["LEPTON_AUTH_TOKEN"] == "file-token"
        assert creds["NGC_KEY"] == "file-ngc"
        assert creds["ACCESS_KEY"] == "file-ak"
        assert "S3_ENDPOINT_URL" not in creds  # not in file, not in env

    def test_env_overrides_file(self, tmp_path, monkeypatch):
        """Env vars take priority over file values."""
        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "file-ws",
            "LEPTON_AUTH_TOKEN": "file-token",
        }))
        monkeypatch.setenv("LEPTON_AUTH_TOKEN", "env-token")

        creds = _load_credentials(str(creds_path))
        assert creds["LEPTON_WORKSPACE_ID"] == "file-ws"       # from file
        assert creds["LEPTON_AUTH_TOKEN"] == "env-token"        # env wins

    def test_taonext_creds_file_env_var(self, tmp_path, monkeypatch):
        """TAONEXT_CREDS_FILE env var is used when no explicit path given."""
        for key in ("LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN"):
            monkeypatch.delenv(key, raising=False)

        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "envfile-ws",
            "LEPTON_AUTH_TOKEN": "envfile-token",
        }))
        monkeypatch.setenv("TAONEXT_CREDS_FILE", str(creds_path))

        creds = _load_credentials()
        assert creds["LEPTON_WORKSPACE_ID"] == "envfile-ws"

    def test_missing_file_raises(self):
        with pytest.raises(CredentialError, match="not found"):
            _load_credentials("/nonexistent/secrets.json")

    def test_invalid_json_raises(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        with pytest.raises(CredentialError, match="Invalid JSON"):
            _load_credentials(str(bad))

    def test_no_file_env_only(self, monkeypatch):
        """When no file is provided, only env vars are used."""
        monkeypatch.delenv("TAONEXT_CREDS_FILE", raising=False)
        monkeypatch.setenv("LEPTON_WORKSPACE_ID", "env-ws")
        monkeypatch.setenv("LEPTON_AUTH_TOKEN", "env-token")

        creds = _load_credentials()
        assert creds["LEPTON_WORKSPACE_ID"] == "env-ws"
        assert creds["LEPTON_AUTH_TOKEN"] == "env-token"

    def test_auto_discover_secrets_json(self, tmp_path, monkeypatch):
        """secrets.json in cwd is auto-discovered when no explicit path given."""
        for key in ("LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv("TAONEXT_CREDS_FILE", raising=False)

        secrets = tmp_path / "secrets.json"
        secrets.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "auto-ws",
            "LEPTON_AUTH_TOKEN": "auto-tok",
        }))
        monkeypatch.chdir(tmp_path)

        creds = _load_credentials()
        assert creds["LEPTON_WORKSPACE_ID"] == "auto-ws"

    def test_loads_all_keys_from_file(self, tmp_path, monkeypatch):
        """All string keys in the credentials file are loaded (for model-specific creds)."""
        for key in ("LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN"):
            monkeypatch.delenv(key, raising=False)

        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "ws",
            "LEPTON_AUTH_TOKEN": "tok",
            "HF_TOKEN": "hf-test-token",
        }))

        creds = _load_credentials(str(creds_path))
        assert creds["HF_TOKEN"] == "hf-test-token"

    def test_empty_values_in_file_skipped(self, tmp_path, monkeypatch):
        """Empty string values in the file are not loaded."""
        monkeypatch.delenv("LEPTON_WORKSPACE_ID", raising=False)
        monkeypatch.delenv("NGC_KEY", raising=False)

        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "ws",
            "LEPTON_AUTH_TOKEN": "tok",
            "NGC_KEY": "",
        }))

        creds = _load_credentials(str(creds_path))
        assert "NGC_KEY" not in creds


# ---------------------------------------------------------------------------
# TaoExecutionSDK with creds_file
# ---------------------------------------------------------------------------

class TestSDKCredsFile:

    @patch("tao_sdk.sdk.get_handler_class")
    def test_init_from_creds_file(self, MockHandler, tmp_path, monkeypatch):
        """SDK initializes successfully from a credentials file."""
        for key in ("LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN"):
            monkeypatch.delenv(key, raising=False)

        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "file-ws",
            "LEPTON_AUTH_TOKEN": "file-tok",
            "NGC_KEY": "file-ngc",
        }))

        state_file = str(tmp_path / "state.json")
        sdk = TaoExecutionSDK(creds_file=str(creds_path), state_file=state_file)

        assert sdk._workspace_id == "file-ws"
        assert sdk._creds["LEPTON_AUTH_TOKEN"] == "file-tok"
        assert sdk._creds["NGC_KEY"] == "file-ngc"
        sdk._monitor.stop()

    @patch("tao_sdk.sdk.get_handler_class")
    def test_constructor_args_override_file(self, MockHandler, tmp_path, monkeypatch):
        """Constructor args take priority over file values."""
        for key in ("LEPTON_WORKSPACE_ID", "LEPTON_AUTH_TOKEN"):
            monkeypatch.delenv(key, raising=False)

        creds_path = tmp_path / "secrets.json"
        creds_path.write_text(json.dumps({
            "LEPTON_WORKSPACE_ID": "file-ws",
            "LEPTON_AUTH_TOKEN": "file-tok",
        }))

        state_file = str(tmp_path / "state.json")
        sdk = TaoExecutionSDK(
            workspace_id="arg-ws", auth_token="arg-tok",
            creds_file=str(creds_path), state_file=state_file,
        )

        assert sdk._workspace_id == "arg-ws"
        assert sdk._creds["LEPTON_AUTH_TOKEN"] == "arg-tok"
        sdk._monitor.stop()


# ---------------------------------------------------------------------------
# SDK — list_skills
# ---------------------------------------------------------------------------

class TestSDKListSkills:

    def test_list_skills_returns_catalog(self):
        """sdk.list_skills() returns the skill catalog without needing credentials."""
        sdk = TaoExecutionSDK.__new__(TaoExecutionSDK)
        catalog = sdk.list_skills()
        assert len(catalog) >= 10
        names = {s["name"] for s in catalog}
        assert "cosmos-rl" in names
        assert "lepton" in names

    def test_list_skills_entries_have_paths(self):
        import os
        sdk = TaoExecutionSDK.__new__(TaoExecutionSDK)
        catalog = sdk.list_skills()
        for entry in catalog:
            assert os.path.isdir(entry["path"])


# ---------------------------------------------------------------------------
# load_job_config
# ---------------------------------------------------------------------------

class TestLoadJobConfig:

    def test_load_valid_config(self, tmp_path):
        config_path = tmp_path / "job_config.json"
        config_path.write_text(json.dumps({
            "network_arch": "clip",
            "action": "train",
            "image": "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt",
            "train_dataset_uri": "s3://bucket/train",
            "eval_dataset_uri": "s3://bucket/val",
        }))

        config = load_job_config(str(config_path))
        assert config["network_arch"] == "clip"
        assert config["image"] == "nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt"
        assert config["train_dataset_uri"] == "s3://bucket/train"

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_job_config("/nonexistent/config.json")

    def test_invalid_json_raises(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("{broken")
        with pytest.raises(ValueError, match="Invalid JSON"):
            load_job_config(str(bad))


# ---------------------------------------------------------------------------
# create_job with image override
# _resolve_image removed — image always comes from skill config via planner


class TestJobMetadata:
    """Tests for public job metadata methods."""

    @pytest.fixture
    def sdk_with_jobs(self, cloud_env, mock_lepton_handler, tmp_path, monkeypatch):
        """SDK with some jobs in the store."""
        monkeypatch.chdir(tmp_path)
        sdk = TaoExecutionSDK()
        sdk._store.create_job(
            job_id="eval-001", network_arch="cosmos-rl", action="evaluate",
            workspace_id="ws-1", backend_type="lepton",
            results_dir="s3://bucket/results/eval-001",
            local_results_dir="/results/eval-001",
        )
        sdk._store.update_job_status("eval-001", "Complete")
        sdk._store.create_job(
            job_id="train-001", network_arch="cosmos-rl", action="train",
            workspace_id="ws-1", backend_type="lepton",
            results_dir="s3://bucket/results/train-001",
            local_results_dir="/results/train-001",
        )
        sdk._store.update_job_status("train-001", "Running")
        sdk._store.create_job(
            job_id="eval-002", network_arch="clip", action="evaluate",
            workspace_id="ws-1", backend_type="lepton",
            results_dir="s3://bucket/results/eval-002",
            local_results_dir="/results/eval-002",
        )
        sdk._store.update_job_status("eval-002", "Complete")
        return sdk

    def test_get_job(self, sdk_with_jobs):
        job = sdk_with_jobs.get_job("eval-001")
        assert job is not None
        assert job["network_arch"] == "cosmos-rl"
        assert job["action"] == "evaluate"
        assert job["results_dir"] == "s3://bucket/results/eval-001"
        assert job["status"] == "Complete"

    def test_get_job_not_found(self, sdk_with_jobs):
        assert sdk_with_jobs.get_job("nonexistent") is None

    def test_get_job_results_dir(self, sdk_with_jobs):
        assert sdk_with_jobs.get_job_results_dir("eval-001") == "s3://bucket/results/eval-001"

    def test_get_job_results_dir_not_found(self, sdk_with_jobs):
        assert sdk_with_jobs.get_job_results_dir("nonexistent") == ""

    def test_get_model_results_path_lists_nested_checkpoint(self, cloud_env, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        sdk = TaoExecutionSDK()
        sdk._store.create_job(
            job_id="train-001", network_arch="dino", action="train",
            workspace_id="ws-1", backend_type="lepton",
            results_dir="s3://test-bucket/results/train-001",
        )
        fake_fs = MagicMock()
        fake_fs.find.return_value = [
            "test-bucket/results/train-001/results_dir/train/events.out",
            "test-bucket/results/train-001/results_dir/train/dino_model_latest.pth",
        ]
        sdk._get_fs = MagicMock(return_value=fake_fs)

        assert sdk.get_model_results_path("train-001", network_arch="dino") == (
            "s3://test-bucket/results/train-001/results_dir/train/dino_model_latest.pth"
        )
        fake_fs.find.assert_called_once_with("test-bucket/results/train-001")

    def test_get_model_results_path_prefers_epoch_checkpoint(self, cloud_env, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        sdk = TaoExecutionSDK()
        sdk._store.create_job(
            job_id="train-001", network_arch="dino", action="train",
            workspace_id="ws-1", backend_type="lepton",
            results_dir="s3://test-bucket/results/train-001",
        )
        fake_fs = MagicMock()
        fake_fs.find.return_value = [
            "test-bucket/results/train-001/results_dir/train/dino_model_002.pth",
            "test-bucket/results/train-001/results_dir/train/dino_model_latest.pth",
            "test-bucket/results/train-001/results_dir/train/dino_model_010.pth",
        ]
        sdk._get_fs = MagicMock(return_value=fake_fs)

        assert sdk.get_model_results_path("train-001", network_arch="dino") == (
            "s3://test-bucket/results/train-001/results_dir/train/dino_model_010.pth"
        )

    def test_resolve_spec_param_parent_model_lists_parent_results(self, cloud_env, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        sdk = TaoExecutionSDK()
        sdk._store.create_job(
            job_id="train-001", network_arch="dino", action="train",
            workspace_id="ws-1", backend_type="lepton",
            results_dir="s3://test-bucket/results/train-001",
        )
        sdk._store.create_job(
            job_id="eval-001", network_arch="dino", action="evaluate",
            workspace_id="ws-1", backend_type="lepton",
            parent_job_id="train-001",
        )
        fake_fs = MagicMock()
        fake_fs.find.return_value = [
            "test-bucket/results/train-001/results_dir/train/dino_model_latest.pth",
        ]
        sdk._get_fs = MagicMock(return_value=fake_fs)

        assert sdk.resolve_spec_param("eval-001", "parent_model", network_arch="dino") == (
            "s3://test-bucket/results/train-001/results_dir/train/dino_model_latest.pth"
        )

    def test_list_jobs_all(self, sdk_with_jobs):
        jobs = sdk_with_jobs.list_jobs()
        assert len(jobs) == 3

    def test_list_jobs_by_action(self, sdk_with_jobs):
        jobs = sdk_with_jobs.list_jobs(action="evaluate")
        assert len(jobs) == 2
        assert all(j["action"] == "evaluate" for j in jobs)

    def test_list_jobs_by_network_arch(self, sdk_with_jobs):
        jobs = sdk_with_jobs.list_jobs(network_arch="cosmos-rl")
        assert len(jobs) == 2

    def test_list_jobs_by_status(self, sdk_with_jobs):
        jobs = sdk_with_jobs.list_jobs(status="Complete")
        assert len(jobs) == 2

    def test_list_jobs_combined_filters(self, sdk_with_jobs):
        jobs = sdk_with_jobs.list_jobs(network_arch="cosmos-rl", action="evaluate", status="Complete")
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == "eval-001"

    def test_list_jobs_with_limit(self, sdk_with_jobs):
        jobs = sdk_with_jobs.list_jobs(limit=1)
        assert len(jobs) == 1

    def test_list_jobs_newest_first(self, sdk_with_jobs):
        jobs = sdk_with_jobs.list_jobs()
        # Last created should be first
        assert jobs[0]["job_id"] == "eval-002"
