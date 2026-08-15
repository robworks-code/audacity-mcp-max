"""auto_noise_reduction_tuned: derive noise reduction from the measured noise
floor instead of a fixed per-pipeline preset. See issue #24.
"""
import asyncio

import pytest

from audacity_mcp.tools import cleanup_tools
from audacity_mcp.tools.cleanup_tools import _tuned_reduction_db
from tests.conftest import register_tools
from tests.measurement_signals import db_to_amplitude, sine, silence, write_signal


class TestTunedReductionDb:
    """Pure math - no Audacity, no measurement extra required."""

    def test_a_clean_floor_needs_no_reduction(self):
        assert _tuned_reduction_db(-60.0) == pytest.approx(0.0)

    def test_a_floor_cleaner_than_the_anchor_still_reads_zero(self):
        assert _tuned_reduction_db(-80.0) == pytest.approx(0.0)

    def test_the_midpoint_matches_the_existing_preset_defaults(self):
        """-40 dB is roughly what every hardcoded pipeline preset (8-12 dB)
        already assumes. The formula should land near there without being
        told to, or it is not actually anchored to anything real."""
        assert _tuned_reduction_db(-40.0) == pytest.approx(10.0)

    def test_very_noisy_hits_the_default_ceiling(self):
        assert _tuned_reduction_db(-20.0) == pytest.approx(20.0)

    def test_beyond_very_noisy_stays_at_the_default_ceiling(self):
        """The mapping does not silently exceed the 20dB artifact-risk line
        noise_reduction's own docstring warns about, without being told to."""
        assert _tuned_reduction_db(-5.0) == pytest.approx(20.0)

    def test_an_explicit_higher_ceiling_is_honored(self):
        # unclamped: (-5 - -60) / 40 * 20 = 27.5, under the raised 30 dB ceiling
        assert _tuned_reduction_db(-5.0, max_reduction_db=30.0) == pytest.approx(27.5)

    def test_an_explicit_lower_ceiling_is_honored(self):
        assert _tuned_reduction_db(-40.0, max_reduction_db=5.0) == pytest.approx(5.0)


class TestPresetValidation:
    @pytest.fixture(autouse=True)
    def empty_job_store(self):
        cleanup_tools._jobs.clear()
        yield
        cleanup_tools._jobs.clear()

    @pytest.fixture
    def tools(self, mock_client):
        return register_tools("cleanup_tools", mock_client)

    def test_rejects_a_max_reduction_below_zero(self, tools):
        with pytest.raises(Exception):
            asyncio.run(tools["auto_noise_reduction_tuned"].fn(max_reduction_db=-1.0))
        assert cleanup_tools._jobs == {}

    def test_rejects_a_max_reduction_above_48(self, tools):
        with pytest.raises(Exception):
            asyncio.run(tools["auto_noise_reduction_tuned"].fn(max_reduction_db=49.0))
        assert cleanup_tools._jobs == {}


class TestRefusesWithoutMeasurement:
    @pytest.fixture(autouse=True)
    def empty_job_store(self):
        cleanup_tools._jobs.clear()
        yield
        cleanup_tools._jobs.clear()

    @pytest.fixture
    def tools(self, mock_client, monkeypatch):
        async def _long(command, extra_params=None, **params):
            if command == "Export2":
                write_signal(params["Filename"], [sine(1000, 0.2), sine(1000, 0.2)])
            return {"success": True, "raw": "", "message": "", "data": {}}
        mock_client.execute_long.side_effect = _long
        registered = register_tools("cleanup_tools", mock_client)
        monkeypatch.setattr(cleanup_tools, "measure_file", lambda path: {
            "peak_db": -6.0, "noise_floor_db": None, "lufs": None,
            "true_peak_dbtp": None, "unavailable": {},
        })
        return registered

    def run_to_completion(self, tools, **kwargs):
        async def _go():
            started = await tools["auto_noise_reduction_tuned"].fn(**kwargs)
            job = cleanup_tools._jobs[started["job_id"]]
            await job["_task"]
            return await tools["check_pipeline_status"].fn(job_id=started["job_id"])
        return asyncio.run(_go())

    def test_no_effect_is_applied(self, tools, mock_client):
        self.run_to_completion(tools)
        calls = [
            c for c in mock_client.execute_long.call_args_list
            if c.args and c.args[0] == "NoiseReduction"
        ]
        assert calls == [], "applied noise reduction with no noise-floor reading"

    def test_reports_failure_with_a_named_reason(self, tools):
        status = self.run_to_completion(tools)
        assert status["result"]["success"] is False
        assert any("noise floor was not measured" in w for w in status["result"]["warnings"])


class TestFullPipeline:
    """End to end against real synthesized audio - noise_floor_db needs no
    extra, so this runs unconditionally, unlike the loudness tool's tests."""

    @pytest.fixture(autouse=True)
    def empty_job_store(self):
        cleanup_tools._jobs.clear()
        yield
        cleanup_tools._jobs.clear()

    @pytest.fixture
    def noisy_client(self, mock_client):
        """Export2 writes a loud tone segment followed by a quiet segment at
        state['noise_db'] - distinct time segments, not a simultaneous mix,
        because noise_floor_db is a percentile over per-block RMS and needs an
        actual quiet block to find (see test_measurement_metrics.py's own
        TestNoiseFloor fixtures). The second NoiseReduction call (the one
        carrying Reduction=) replaces the quiet segment with true silence, the
        way a working reduction pass would."""
        state = {"noise_db": -25.0, "captured": False}

        def _signal(rate=44100, seconds=2.0):
            tone = sine(1000, seconds, rate=rate, amplitude=0.7)
            if state["captured"]:
                noise = silence(seconds, rate=rate)
            else:
                noise = sine(60, seconds, rate=rate, amplitude=db_to_amplitude(state["noise_db"]))
            ch = tone + noise
            return [ch, list(ch)]

        async def _long(command, extra_params=None, **params):
            if command == "Export2":
                write_signal(params["Filename"], _signal(), rate=44100)
            elif command == "NoiseReduction" and "Reduction" in params:
                state["captured"] = True
            return {"success": True, "raw": "", "message": "", "data": {}}

        mock_client.execute_long.side_effect = _long
        mock_client.state = state
        return mock_client

    @pytest.fixture
    def tools(self, noisy_client):
        return register_tools("cleanup_tools", noisy_client)

    def run_to_completion(self, tools, **kwargs):
        async def _go():
            started = await tools["auto_noise_reduction_tuned"].fn(**kwargs)
            job = cleanup_tools._jobs[started["job_id"]]
            await job["_task"]
            return await tools["check_pipeline_status"].fn(job_id=started["job_id"])
        return asyncio.run(_go())

    def test_the_capture_then_apply_protocol_runs_and_the_report_reflects_it(
        self, tools
    ):
        """The fixture swaps the quiet segment for true silence the moment any
        Reduction is applied, so this proves the two-call capture/apply
        protocol fires in order and the after-measurement lands in the report
        - not the magnitude of the reduction, which the fixture cannot vary."""
        status = self.run_to_completion(tools)
        before = status["measurement"]["before"]["noise_floor_db"]
        after = status["measurement"]["after"]["noise_floor_db"]
        assert after < before - 10, "the noise floor did not measurably improve"

    def test_reports_the_chosen_reduction(self, tools):
        """Ties the reported choice to the reported measurement - not just
        that both numbers landed somewhere in the noisy half of the range,
        which would hold even if the mapping ignored the measurement."""
        status = self.run_to_completion(tools)
        details = status["result"]["targets"]
        expected = _tuned_reduction_db(details["measured_noise_floor_db"])
        assert details["chosen_reduction_db"] == pytest.approx(expected, abs=0.1)
        assert details["chosen_reduction_db"] > 0

    def test_a_clean_file_applies_no_reduction(self, tools, noisy_client):
        noisy_client.state["noise_db"] = -70.0
        status = self.run_to_completion(tools)
        calls = [
            c for c in noisy_client.execute_long.call_args_list
            if c.args and c.args[0] == "NoiseReduction" and "Reduction" in c.kwargs
        ]
        assert calls == [], "reduced a file that was already clean"
        assert status["result"]["targets"]["chosen_reduction_db"] == 0.0

    def test_an_explicit_ceiling_is_respected(self, tools):
        status = self.run_to_completion(tools, max_reduction_db=3.0)
        details = status["result"]["targets"]
        assert details["chosen_reduction_db"] <= 3.0
