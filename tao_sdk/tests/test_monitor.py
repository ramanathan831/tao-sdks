"""Tests for tao_sdk.monitor."""

import json
import time

import pytest
from unittest.mock import MagicMock, call

from tao_sdk.models import Job
from tao_sdk.monitor import JobMonitor, _WatchEntry


@pytest.fixture
def state_file(tmp_path):
    return str(tmp_path / "state.json")


@pytest.fixture
def monitor(state_file):
    m = JobMonitor(poll_interval=1, epoch_milestone_interval=10, state_file=state_file)
    yield m
    m.stop()


@pytest.fixture
def sample_job():
    return Job(id="j-1", network_arch="nvdinov2", action="train", workspace_id="ws-1",
               backend_type="lepton", backend_job_id="tao-job-j-1")


class TestJobMonitor:

    def test_watch_and_unwatch(self, monitor, sample_job, mock_lepton_handler):
        monitor.watch(sample_job, {}, mock_lepton_handler)
        assert "j-1" in monitor._watched
        monitor.unwatch("j-1")
        assert "j-1" not in monitor._watched

    def test_state_file_written_on_watch(self, monitor, sample_job, mock_lepton_handler, state_file):
        monitor.watch(sample_job, {}, mock_lepton_handler)
        with open(state_file) as f:
            state = json.load(f)
        assert len(state["active_jobs"]) == 1
        assert state["active_jobs"][0]["job_id"] == "j-1"

    def test_start_stop(self, monitor):
        monitor.start()
        assert monitor._thread is not None
        assert monitor._thread.is_alive()
        monitor.stop()
        assert not monitor._thread.is_alive()

    def test_status_transition_fires_on_complete(self, monitor, sample_job, mock_lepton_handler, state_file):
        on_complete = MagicMock()
        mock_lepton_handler.get_tao_job_status.return_value = None  # Lepton: Completed
        mock_lepton_handler.normalize_status.side_effect = lambda raw: "Complete" if raw is None else raw

        monitor.watch(sample_job, {"on_complete": on_complete}, mock_lepton_handler)

        # Manually trigger a poll cycle
        entry = monitor._watched["j-1"]
        monitor._check_one("j-1", entry)

        on_complete.assert_called_once_with(sample_job)
        assert sample_job.status == "Complete"

    def test_status_transition_fires_on_error(self, monitor, sample_job, mock_lepton_handler):
        on_error = MagicMock()
        mock_lepton_handler.get_tao_job_status.return_value = "Error"
        mock_lepton_handler.normalize_status.side_effect = lambda raw: raw

        monitor.watch(sample_job, {"on_error": on_error}, mock_lepton_handler)

        entry = monitor._watched["j-1"]
        monitor._check_one("j-1", entry)

        on_error.assert_called_once_with(sample_job)
        assert sample_job.status == "Error"

    def test_terminal_status_unwatches(self, monitor, sample_job, mock_lepton_handler):
        mock_lepton_handler.get_tao_job_status.return_value = None
        mock_lepton_handler.normalize_status.side_effect = lambda raw: "Complete" if raw is None else raw

        monitor.watch(sample_job, {}, mock_lepton_handler)
        entry = monitor._watched["j-1"]
        monitor._check_one("j-1", entry)

        assert "j-1" not in monitor._watched

    def test_no_transition_no_hook(self, monitor, sample_job, mock_lepton_handler):
        on_complete = MagicMock()
        mock_lepton_handler.get_tao_job_status.return_value = "Pending"
        mock_lepton_handler.normalize_status.side_effect = lambda raw: raw

        monitor.watch(sample_job, {"on_complete": on_complete}, mock_lepton_handler)
        entry = monitor._watched["j-1"]
        monitor._check_one("j-1", entry)

        on_complete.assert_not_called()
        assert sample_job.status == "Pending"

    def test_epoch_milestone_detection(self, monitor, sample_job, mock_lepton_handler):
        on_milestone = MagicMock()
        mock_lepton_handler.get_tao_job_status.return_value = "Running"
        mock_lepton_handler.normalize_status.side_effect = lambda raw: raw
        mock_lepton_handler.get_job_logs.return_value = "Epoch 10/50 - loss: 0.3"

        monitor.watch(sample_job, {"on_epoch_milestone": on_milestone}, mock_lepton_handler)
        entry = monitor._watched["j-1"]

        # First poll: transition Pending -> Running
        monitor._check_one("j-1", entry)
        # Second poll: stays Running, should check epoch
        monitor._check_one("j-1", entry)

        on_milestone.assert_called_once_with(sample_job, 10, 50)

    def test_epoch_milestone_not_fired_twice(self, monitor, sample_job, mock_lepton_handler):
        on_milestone = MagicMock()
        mock_lepton_handler.get_tao_job_status.return_value = "Running"
        mock_lepton_handler.normalize_status.side_effect = lambda raw: raw
        mock_lepton_handler.get_job_logs.return_value = "Epoch 10/50 - loss: 0.3"

        monitor.watch(sample_job, {"on_epoch_milestone": on_milestone}, mock_lepton_handler)
        entry = monitor._watched["j-1"]

        # Transition to Running
        monitor._check_one("j-1", entry)
        # First milestone
        monitor._check_one("j-1", entry)
        # Same epoch again — should not fire
        monitor._check_one("j-1", entry)

        assert on_milestone.call_count == 1

    def test_bad_hook_does_not_crash(self, monitor, sample_job, mock_lepton_handler):
        def bad_hook(job):
            raise ValueError("hook exploded")

        mock_lepton_handler.get_tao_job_status.return_value = None
        mock_lepton_handler.normalize_status.side_effect = lambda raw: "Complete" if raw is None else raw

        monitor.watch(sample_job, {"on_complete": bad_hook}, mock_lepton_handler)
        entry = monitor._watched["j-1"]

        # Should not raise
        monitor._check_one("j-1", entry)
        assert sample_job.status == "Complete"

    def test_handler_exception_does_not_crash(self, monitor, sample_job, mock_lepton_handler):
        mock_lepton_handler.get_tao_job_status.side_effect = ConnectionError("network down")

        monitor.watch(sample_job, {}, mock_lepton_handler)
        entry = monitor._watched["j-1"]

        # Should not raise
        monitor._check_one("j-1", entry)
        assert sample_job.status == "Pending"  # unchanged

    def test_poll_loop_integration(self, monitor, sample_job, mock_lepton_handler):
        """Verify the background thread actually polls."""
        call_count = {"n": 0}

        def counting_status(job_id):
            call_count["n"] += 1
            return "Pending"

        mock_lepton_handler.get_tao_job_status.side_effect = counting_status
        mock_lepton_handler.normalize_status.side_effect = lambda raw: raw

        monitor.watch(sample_job, {}, mock_lepton_handler)
        monitor.start()
        time.sleep(2.5)  # poll_interval=1, should get ~2 polls
        monitor.stop()

        assert call_count["n"] >= 2

    def test_state_file_updated_on_transition(self, monitor, sample_job, mock_lepton_handler, state_file):
        mock_lepton_handler.get_tao_job_status.return_value = "Running"
        mock_lepton_handler.normalize_status.side_effect = lambda raw: raw

        monitor.watch(sample_job, {}, mock_lepton_handler)
        entry = monitor._watched["j-1"]
        monitor._check_one("j-1", entry)

        with open(state_file) as f:
            state = json.load(f)
        assert state["active_jobs"][0]["status"] == "Running"
