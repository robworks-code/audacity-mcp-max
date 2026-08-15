"""auto_loudness_target: move toward a target LUFS without crossing a
true-peak ceiling. See issue #22.
"""
import asyncio

import pytest

from audacity_mcp.measurement import LOUDNESS_AVAILABLE
from audacity_mcp.tools import cleanup_tools
from audacity_mcp.tools.cleanup_tools import _achievable_gain_db
from tests.conftest import register_tools
from tests.measurement_signals import db_to_amplitude, sine, write_signal


class TestAchievableGainDb:
    """Pure math - no Audacity, no measurement extra required."""

    def test_reduction_always_passes_through(self):
        assert _achievable_gain_db(
            current_lufs=-10.0, current_true_peak_dbtp=-6.0,
            target_lufs=-16.0, ceiling_dbtp=-1.0,
        ) == pytest.approx(-6.0)

    def test_boost_within_headroom_passes_through(self):
        assert _achievable_gain_db(
            current_lufs=-20.0, current_true_peak_dbtp=-8.0,
            target_lufs=-16.0, ceiling_dbtp=-1.0,
        ) == pytest.approx(4.0)

    def test_boost_clamped_by_ceiling(self):
        assert _achievable_gain_db(
            current_lufs=-20.0, current_true_peak_dbtp=-3.0,
            target_lufs=-16.0, ceiling_dbtp=-1.0,
        ) == pytest.approx(2.0)

    def test_ceiling_forces_extra_reduction_beyond_the_lufs_target(self):
        """Peak is already over ceiling (a clipped source). Closing that gap
        needs a bigger cut than the LUFS target alone would ask for - the
        ceiling wins, because it is the inviolable constraint."""
        assert _achievable_gain_db(
            current_lufs=-14.0, current_true_peak_dbtp=2.0,
            target_lufs=-16.0, ceiling_dbtp=-1.0,
        ) == pytest.approx(-3.0)

    def test_already_at_target_is_zero(self):
        assert _achievable_gain_db(
            current_lufs=-16.0, current_true_peak_dbtp=-6.0,
            target_lufs=-16.0, ceiling_dbtp=-1.0,
        ) == pytest.approx(0.0)


class TestPresetValidation:
    @pytest.fixture(autouse=True)
    def empty_job_store(self):
        cleanup_tools._jobs.clear()
        yield
        cleanup_tools._jobs.clear()

    @pytest.fixture
    def tools(self, mock_client):
        return register_tools("cleanup_tools", mock_client)

    def test_rejects_lufs_target_out_of_range(self, tools):
        with pytest.raises(Exception):
            asyncio.run(tools["auto_loudness_target"].fn(lufs_target=-4.0))
        assert cleanup_tools._jobs == {}

    def test_rejects_ceiling_out_of_range(self, tools):
        with pytest.raises(Exception):
            asyncio.run(tools["auto_loudness_target"].fn(true_peak_ceiling_dbtp=0.0))
        assert cleanup_tools._jobs == {}


class TestRefusesWithoutMeasurement:
    @pytest.fixture(autouse=True)
    def empty_job_store(self):
        cleanup_tools._jobs.clear()
        yield
        cleanup_tools._jobs.clear()

    @pytest.fixture
    def tools(self, mock_client, tmp_path, monkeypatch):
        async def _long(command, extra_params=None, **params):
            if command == "Export2":
                write_signal(params["Filename"], [sine(1000, 0.2), sine(1000, 0.2)])
            return {"success": True, "raw": "", "message": "", "data": {}}
        mock_client.execute_long.side_effect = _long
        registered = register_tools("cleanup_tools", mock_client)
        monkeypatch.setattr(cleanup_tools, "measure_file", lambda path: {
            "peak_db": -6.0, "lufs": None, "true_peak_dbtp": None,
            "unavailable": {"lufs": "no extra", "true_peak": "no extra"},
        })
        return registered

    def run_to_completion(self, tools, **kwargs):
        async def _go():
            started = await tools["auto_loudness_target"].fn(**kwargs)
            job = cleanup_tools._jobs[started["job_id"]]
            await job["_task"]
            return await tools["check_pipeline_status"].fn(job_id=started["job_id"])
        return asyncio.run(_go())

    def test_no_effect_is_applied(self, tools, mock_client):
        self.run_to_completion(tools, lufs_target=-16.0)
        calls = [
            c for c in mock_client.execute_long.call_args_list
            if c.args and c.args[0] == "LoudnessNormalization"
        ]
        assert calls == [], "applied an unguarded boost with no true-peak reading"

    def test_reports_failure_with_a_named_reason(self, tools):
        status = self.run_to_completion(tools, lufs_target=-16.0)
        assert status["result"]["success"] is False
        assert any("no extra" in w for w in status["result"]["warnings"])


@pytest.mark.skipif(not LOUDNESS_AVAILABLE, reason="needs the measurement extra")
class TestFullPipeline:
    """End to end against real synthesized audio, so the numbers asserted on
    are ground truth rather than a mock's opinion of itself."""

    @pytest.fixture(autouse=True)
    def empty_job_store(self):
        cleanup_tools._jobs.clear()
        yield
        cleanup_tools._jobs.clear()

    @staticmethod
    def _stereo_sine_at(db, seconds=2.0, rate=48000, freq=1000.0):
        amp = db_to_amplitude(db)
        ch = sine(freq, seconds, rate=rate, amplitude=amp)
        return [ch, list(ch)]

    @pytest.fixture
    def gain_applying_client(self, mock_client):
        """Export2 writes a sine at state['db']. LoudnessNormalization moves
        state['db'] by exactly the requested absolute level, the same way one
        uniform-gain pass would move both LUFS and true peak together."""
        state = {"db": -20.0}

        async def _long(command, extra_params=None, **params):
            if command == "Export2":
                write_signal(
                    params["Filename"], self._stereo_sine_at(state["db"]), rate=48000
                )
            elif command == "LoudnessNormalization":
                state["db"] = params["LUFSLevel"]
            return {"success": True, "raw": "", "message": "", "data": {}}

        mock_client.execute_long.side_effect = _long
        mock_client.state = state
        return mock_client

    @pytest.fixture
    def tools(self, gain_applying_client):
        return register_tools("cleanup_tools", gain_applying_client)

    def run_to_completion(self, tools, **kwargs):
        async def _go():
            started = await tools["auto_loudness_target"].fn(**kwargs)
            job = cleanup_tools._jobs[started["job_id"]]
            await job["_task"]
            return await tools["check_pipeline_status"].fn(job_id=started["job_id"])
        return asyncio.run(_go())

    def test_boost_within_headroom_hits_the_target(self, tools):
        # starts at -20 LUFS; default target -16, default ceiling -1 -> plenty of headroom
        status = self.run_to_completion(tools, lufs_target=-16.0)
        after = status["measurement"]["after"]
        assert after["lufs"] == pytest.approx(-16.0, abs=0.3)
        assert status["result"]["targets"]["ceiling_bound"] is False

    def test_boost_clamped_by_ceiling_stops_short_and_says_so(
        self, tools, gain_applying_client
    ):
        gain_applying_client.state["db"] = -20.0
        status = self.run_to_completion(
            tools, lufs_target=-5.0, true_peak_ceiling_dbtp=-18.0
        )
        targets = status["result"]["targets"]
        assert targets["ceiling_bound"] is True
        assert targets["shortfall_db"] > 0
        after = status["measurement"]["after"]
        assert after["true_peak_dbtp"] <= -18.0 + 0.3, (
            "the ceiling must never be crossed, even to chase the requested target"
        )
        assert after["lufs"] < -5.0 + 0.3, "landed short of the unreachable target"

    def test_reduces_when_too_loud(self, tools, gain_applying_client):
        gain_applying_client.state["db"] = -5.0
        status = self.run_to_completion(tools, lufs_target=-16.0)
        after = status["measurement"]["after"]
        assert after["lufs"] == pytest.approx(-16.0, abs=0.3)

    def test_no_effect_call_when_already_at_target(self, tools, gain_applying_client):
        gain_applying_client.state["db"] = -16.0
        self.run_to_completion(tools, lufs_target=-16.0)
        calls = [
            c for c in gain_applying_client.execute_long.call_args_list
            if c.args and c.args[0] == "LoudnessNormalization"
        ]
        assert calls == [], "re-applied a change too small to matter"
