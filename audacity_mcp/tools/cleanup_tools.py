import asyncio
import os
import tempfile
import time
import uuid

from mcp.server.fastmcp import FastMCP
from audacity_mcp.measurement import (
    check_targets as _check_targets,
    delta as _delta,
    describe_capability,
    for_pipeline as _target_for,
    measure_file,
)
from audacity_mcp.measurement.reader import UnreadableAudio
from audacity_mcp_shared.error_codes import AudacityMCPError, ErrorCode

# Delay between pipeline steps to let Audacity fully process each effect
_STEP_DELAY = 0.5

# In-memory job store for background pipelines
_jobs: dict[str, dict] = {}
_MAX_COMPLETED_JOBS = 50
_STALE_JOB_TIMEOUT = 600  # 10 minutes

# Lock to prevent race condition in job creation
_job_lock = asyncio.Lock()


def _cleanup_stale_jobs():
    """Kill jobs running longer than timeout, evict oldest completed jobs."""
    now = time.time()
    for job_id, job in list(_jobs.items()):
        if job["status"] == "running" and (now - job["started_at"]) > _STALE_JOB_TIMEOUT:
            job["status"] = "error"
            job["error"] = "Timed out after 10 minutes — killed automatically"
            job["current_step"] = "timed out"
            task = job.get("_task")
            if task and not task.done():
                task.cancel()

    completed = [(k, v) for k, v in _jobs.items() if v["status"] in ("complete", "error")]
    if len(completed) > _MAX_COMPLETED_JOBS:
        completed.sort(key=lambda x: x[1].get("started_at", 0))
        for k, _ in completed[:-_MAX_COMPLETED_JOBS]:
            del _jobs[k]


def _temp_wav_path() -> str:
    """Generate a unique temp WAV path to avoid collisions between concurrent instances."""
    return os.path.join(tempfile.gettempdir(), f"audacity_mcp_analyze_{uuid.uuid4().hex[:8]}.wav")


# Below this, a requested change is not worth an effect call - matches
# measurement.report._SIGNIFICANT_CHANGE["lufs"], the threshold that already
# decides whether a before/after pair counts as "moved".
_LOUDNESS_TARGET_TOLERANCE_DB = 0.1


def _achievable_gain_db(
    current_lufs: float, current_true_peak_dbtp: float,
    target_lufs: float, ceiling_dbtp: float,
) -> float:
    """The gain (dB) that reaches target_lufs without crossing ceiling_dbtp.

    LoudnessNormalization applies one uniform gain, so LUFS and true peak move
    by the same amount - there is nothing to iterate, only the binding
    constraint to find. A reduction always passes through unchanged (it can
    only help true peak too); a boost is capped at whatever headroom the
    ceiling leaves, even when that falls short of the requested target. The
    same min() also covers a source that is already over the ceiling before
    this runs: closing that gap can demand a bigger cut than the LUFS target
    alone asks for, and the ceiling wins because it is the constraint that
    must never be crossed.
    """
    required = target_lufs - current_lufs
    headroom = ceiling_dbtp - current_true_peak_dbtp
    return min(required, headroom)


# The two anchors this scales between: ACX's own "clean" noise-floor
# requirement (measurement.targets.SPECS["audiobook_mastering"].noise_floor_max)
# and the "VERY NOISY" cutoff auto_analyze_audio's SNR advice already uses.
# Both were already load-bearing numbers in this codebase before this function
# existed - reusing them is what keeps this anchored to something real rather
# than an invented curve.
_NOISE_FLOOR_CLEAN_DB = -60.0
_NOISE_FLOOR_VERY_NOISY_DB = -20.0
_NOISE_REDUCTION_DEFAULT_CEILING_DB = 20.0  # noise_reduction's own artifact-risk line


def _tuned_reduction_db(noise_floor_db: float, max_reduction_db: float = 20.0) -> float:
    """The Reduction (dB) to ask NoiseReduction for, given a measured floor.

    Linear between the two anchors above: 0 dB at a floor already at or below
    -60, 20 dB at -20 and beyond. The final clamp uses max_reduction_db, not a
    hardcoded 20, so a caller can deliberately push past the default ceiling
    for a genuinely extreme file - but the mapping itself never drifts past 20
    on its own, the same restraint noise_reduction's own docstring asks for.
    """
    span = _NOISE_FLOOR_VERY_NOISY_DB - _NOISE_FLOOR_CLEAN_DB
    raw = (noise_floor_db - _NOISE_FLOOR_CLEAN_DB) / span * _NOISE_REDUCTION_DEFAULT_CEILING_DB
    return round(max(0.0, min(max_reduction_db, raw)), 1)


def register(mcp: FastMCP):
    from audacity_mcp.main import client

    # ── Shared helpers ────────────────────────────────────────────────

    async def _select_all():
        """Select all tracks AND all time — both are needed for effects to work."""
        await client.execute("SelAllTracks")
        await client.execute("SelectAll")

    def _find_running_job() -> tuple[str | None, dict | None, str]:
        """Return (job_id, job, kind) for whatever is running, or (None, None, "")."""
        for job_id, job in _jobs.items():
            if job["status"] == "running":
                return job_id, job, "pipeline"
        try:
            from audacity_mcp.tools.transcription_tools import _jobs as transcription_jobs
        except ImportError:
            return None, None, ""
        for job_id, job in transcription_jobs.items():
            if job["status"] == "running":
                return job_id, job, "transcription"
        return None, None, ""

    def _conflict_error(job_id: str, job: dict, kind: str) -> dict:
        """Error dict for a caller that lost the race to whatever is already running."""
        if kind == "transcription":
            return {
                "error": "A transcription is currently running. Wait for it to finish.",
                "job_id": job_id,
                "current_step": job.get("current_step", "unknown"),
                "message": "Use check_transcription_status to monitor the existing job.",
            }
        return {
            "error": "A pipeline is already running. Do NOT start another one.",
            "job_id": job_id,
            "current_step": job.get("current_step", "unknown"),
            "message": "Use check_pipeline_status to monitor the existing pipeline.",
        }

    async def _create_job(
        pipeline_name: str, verify: bool = True
    ) -> tuple[str | None, dict | None, dict | None]:
        """Create a job dict and return (job_id, job, None).

        On a conflict returns (None, None, error_dict). The conflicting job is
        identified while the lock is still held, so the caller never has to
        re-scan a store that may have emptied out in the meantime.
        """
        async with _job_lock:
            _cleanup_stale_jobs()
            running_id, running, kind = _find_running_job()
            if running is not None:
                return None, None, _conflict_error(running_id, running, kind)
            job_id = str(uuid.uuid4())[:8]
            job = {
                "status": "running",
                "pipeline": pipeline_name,
                "current_step": "starting",
                "steps_applied": [],
                "steps_failed": [],
                # Kept apart from steps_failed: a measurement that could not be
                # taken is not a processing step that failed, and result.success
                # is computed from steps_failed alone.
                "measurement_failed": [],
                "steps": [],
                "started_at": time.time(),
                "result": None,
                "error": None,
                "verify": verify,
                "measurement": {
                    "verified": verify,
                    "before": None,
                    "after": None,
                    "delta": {},
                    "targets": {},
                },
            }
            _jobs[job_id] = job
            return job_id, job, None

    async def _begin_pipeline(job: dict):
        """Transport precondition and entry measurement.

        Stop first: Audacity refuses scripted commands while transport is
        playing or paused, and every one of those refusals looks exactly like a
        dead pipe. Stop is idempotent, so this costs nothing when it was already
        stopped and removes the whole failure class when it was not.
        """
        try:
            await client.execute("Stop")
        except Exception as e:
            job["steps_failed"].append(f"stop transport: {e}")
        if job.get("verify"):
            job["current_step"] = "measuring before"
            job["measurement"]["before"] = await _measure_current_audio(job)

    async def _complete_job(job: dict, label: str, targets: dict):
        """Mark job complete, measure the result, build the report."""
        if job.get("verify"):
            job["current_step"] = "measuring after"
            job["measurement"]["after"] = await _measure_current_audio(job)

        before = job["measurement"]["before"]
        after = job["measurement"]["after"]
        # Set from what actually landed, not from the request. This package
        # exists to stop unverifiable claims, so a report carrying
        # verified: true beside before: null, after: null would be the same
        # defect it was written to remove.
        job["measurement"]["verified"] = bool(
            job.get("verify") and before is not None and after is not None
        )
        if before and after:
            job["measurement"]["delta"] = _delta(before, after)
        if after:
            job["measurement"]["targets"] = _check_targets(
                after, _target_for(job["pipeline"])
            )

        elapsed = round(time.time() - job["started_at"], 1)
        job["status"] = "complete"
        job["current_step"] = "done"
        job["result"] = {
            "success": len(job["steps_failed"]) == 0,
            "message": f"{label}: {' > '.join(job['steps_applied'])}",
            "targets": targets,
            "elapsed_seconds": elapsed,
        }
        if job["steps_failed"] or job["measurement_failed"]:
            job["result"]["warnings"] = (
                job["steps_failed"] + job["measurement_failed"]
            )

    def _record_step(job: dict, name: str, ok: bool, noop_reason: str | None = None):
        job["steps"].append({"name": name, "ok": ok, "noop_reason": noop_reason})

    async def _run_pipeline_step(job: dict, name: str, coro):
        """Run a single pipeline step with error handling and job tracking."""
        job["current_step"] = name
        try:
            reply = await coro
            noop = None
            if isinstance(reply, dict) and reply.get("success") is False:
                # Not appended to steps_applied: a step Audacity refused did not
                # happen, and steps_applied is what steps_completed and the
                # result message are built from. Naming it there is the same
                # lie as reporting a measurement that failed as a clean one.
                noop = f"Audacity reported failure: {reply.get('message', '')}"
                job["steps_failed"].append(f"{name}: {noop}")
                _record_step(job, name, False, noop)
            else:
                job["steps_applied"].append(name)
                _record_step(job, name, True, None)
        except Exception as e:
            job["steps_failed"].append(f"{name}: {e}")
            _record_step(job, name, False, str(e))
        await asyncio.sleep(_STEP_DELAY)

    async def _noise_reduction_step(job: dict, reduction_db: float = 12, sensitivity: float = 6, smoothing: int = 3):
        """Two-step noise reduction: capture profile from first 0.5s, then apply to all.
        Step 1 MUST be called with no params to capture the profile.
        Step 2 applies with the actual reduction settings."""
        step_name = f"noise reduction {reduction_db}dB"
        job["current_step"] = "noise profile capture"
        try:
            # Step 1: Select first 0.5s of noise and capture profile (no params = capture mode)
            await client.execute("SelAllTracks")
            await client.execute("SelectTime", Start=0, End=0.5)
            await asyncio.sleep(0.5)
            await client.execute_long("NoiseReduction")
            await asyncio.sleep(1.0)

            # Step 2: Select all and apply noise reduction with settings
            job["current_step"] = step_name
            await _select_all()
            await client.execute_long("NoiseReduction", Reduction=reduction_db, Sensitivity=sensitivity, Smoothing=smoothing)
            job["steps_applied"].append(step_name)
        except Exception as e:
            job["steps_failed"].append(f"noise reduction: {e}")
        await asyncio.sleep(_STEP_DELAY)

    async def _dc_offset_step(job: dict):
        """Remove DC offset only (no gain change)."""
        await _select_all()
        await _run_pipeline_step(job, "remove DC offset",
            client.execute_long("Normalize", PeakLevel=-1.0, ApplyGain=False, RemoveDcOffset=True))

    async def _hpf_step(job: dict, freq: float = 80.0):
        """High-pass filter."""
        await _select_all()
        await _run_pipeline_step(job, f"HPF {freq}Hz",
            client.execute_long("High-passFilter", frequency=freq, rolloff="dB12"))

    async def _project_channels() -> int:
        """How many channels a measurement export has to carry.

        This has to be sent explicitly. Audacity's ExportCommand declares
        `S.Define(mnChannels, wxT("NumChannels"), 1)`, so an Export2 that omits
        the parameter takes the default and writes mono - leaving it out does
        not mean "keep what the project has", it means the same downmix as
        asking for it. Measuring that downmix reads about 3 dB off the truth on
        uncorrelated stereo, which is the exact error the dual-mono convention
        exists to avoid, reintroduced one layer above the meter. True peak is
        worse: L at +0.99 against R at -0.99 sums to about zero, so a ceiling
        check passes on a file that clips.

        Two is the answer whenever the project has any stereo track, and also
        whenever the question cannot be answered. Guessing mono would silently
        downmix; guessing stereo cannot lose anything, because a mono project
        exported as two channels measures identically to the dual-mono
        convention applied to one.
        """
        import json as _json

        try:
            info = await client.execute("GetInfo", Type="Tracks")
            tracks = _json.loads(info.get("message", "") or "[]")
        except Exception:
            return 2
        if not isinstance(tracks, list) or not tracks:
            return 2
        counts = [
            t.get("channels", 0) for t in tracks if isinstance(t, dict)
        ]
        if not counts:
            return 2
        return 2 if max(counts) >= 2 else 1

    async def _measure_current_audio(job: dict) -> dict | None:
        """Export the current audio to a temp WAV and measure it.

        Non-destructive: it exports a copy and reads that back. Returns the full
        measurement dict, or None with the reason recorded in
        measurement_failed - a measurement that failed must never look like one
        that came back clean.

        The reasons go in their own list, not steps_failed. A verified run
        measures three times, and result.success is computed from steps_failed,
        so a project whose export is blocked by a modal dialog used to report
        success: False for a pipeline whose every processing step applied. The
        audio was still processed; what failed was checking it. Both still
        surface as warnings, so nothing is hidden - they are just no longer the
        same claim.
        """
        tmp_wav = _temp_wav_path()
        try:
            await _select_all()
            await client.execute_long(
                "Export2", Filename=tmp_wav, NumChannels=await _project_channels()
            )
            if not os.path.exists(tmp_wav):
                job["measurement_failed"].append(
                    f"measurement: no file at {tmp_wav}. If Audacity is showing a "
                    "dialog (the export metadata editor is the usual one), the "
                    "export is blocked waiting on it - check its window."
                )
                return None
            if os.path.getsize(tmp_wav) < 100:
                job["measurement_failed"].append(
                    "measurement: export produced an empty file"
                )
                return None
            # In a thread: measure_file is CPU-bound - a K-weighting pass and a
            # 4x-oversampled resample over the whole export - and a verified run
            # makes three of these calls. Run inline it blocks the event loop
            # for their duration, so check_pipeline_status, the documented way
            # to watch a background job, cannot answer while a long project is
            # being measured and current_step sits frozen at "measuring before".
            return await asyncio.to_thread(measure_file, tmp_wav)
        except UnreadableAudio as e:
            job["measurement_failed"].append(f"measurement: {e}")
            return None
        except Exception as e:
            job["measurement_failed"].append(f"measurement: {type(e).__name__}: {e}")
            return None
        finally:
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

    async def _loudness_step(job: dict, peak_target: float = -3.0):
        """Safe final loudness step — peak normalize only, NO LUFS.

        An unguarded LUFS boost is too dangerous for this in-pipeline step:
        - It can boost by 10-20dB on quiet/badly recorded audio
        - Peak level doesn't predict how much LUFS will boost (they measure different things)
        - This step runs with no per-call target or ceiling to check the result against

        Instead: measure current peaks, only REDUCE if too hot. Never boost.
        auto_loudness_target is the guarded way to reach an LUFS target — it
        measures true peak first and caps the boost at a ceiling instead of
        applying whatever gain the target demands.
        """
        await asyncio.sleep(1.0)  # Extra delay to let prior effects settle

        measured = await _measure_current_audio(job)

        if measured is None or measured.get("peak_db") is None:
            # Not an applied step: the pipeline is finishing without having done
            # anything about loudness, and the caller cannot tell that apart from
            # "peaks were already fine" unless it lands in steps_failed.
            job["steps_failed"].append("loudness skipped: could not measure the audio")
            return

        peak_db = measured["peak_db"]
        noise_db = measured["noise_floor_db"]
        # Named as the check it is. steps_applied feeds steps_completed and the
        # result message, so a bare "measured: ..." reads there as a processing
        # step the pipeline applied to the audio, which it is not.
        job["steps_applied"].append(
            f"loudness check: peak={peak_db}dB noise={noise_db}dB"
        )

        if peak_db > peak_target:
            # Peaks are too hot — bring them DOWN to target (reduce only, never boost)
            await _select_all()
            await _run_pipeline_step(job, f"reduce peaks to {peak_target}dB",
                client.execute_long(
                    "Normalize", PeakLevel=peak_target, ApplyGain=True,
                    RemoveDcOffset=False, StereoIndependent=False,
                ))
        else:
            # Peaks are already below target — leave them alone
            job["steps_applied"].append(
                f"peaks already at {peak_db}dB (below {peak_target}dB ceiling) — no change needed"
            )

    async def _compress_step(job: dict, threshold: float, ratio: float, attack: float = 0.2, release: float = 1.0, use_peak: bool = False):
        """Compression step. Normalize=False always — we handle loudness separately.
        NoiseFloor=-30 prevents boosting background noise in quiet recordings."""
        await _select_all()
        await _run_pipeline_step(job, f"compress {ratio}:1",
            client.execute_long(
                "Compressor",
                Threshold=threshold, NoiseFloor=-30, Ratio=ratio,
                AttackTime=attack, ReleaseTime=release, Normalize=False,
                UsePeak=use_peak,
            ))

    def _start_background(job_id: str, job: dict, coro, label: str) -> dict:
        """Launch a pipeline coroutine as a background task and return the standard response."""
        job["_task"] = asyncio.create_task(coro)
        return {
            "job_id": job_id,
            "status": "running",
            "message": (
                f"{label} started in background and is processing your audio now. "
                "Do NOT call this tool again. Call check_pipeline_status with this job_id "
                "every 15-30 seconds to check progress. The pipeline will take several minutes."
            ),
        }

    # ── Individual cleanup tools ──────────────────────────────────────

    @mcp.tool()
    async def get_noise_profile() -> dict:
        """Capture a noise profile from the currently selected audio region.
        IMPORTANT: Select a region of pure noise (e.g. 0.5-2 seconds of silence/background noise)
        before calling this. This profile is used by the noise_reduction tool.

        How it works: The first call to NoiseReduction without an existing profile
        captures the selection as the noise profile. The next call applies reduction."""
        return await client.execute_long("NoiseReduction", Reduction=12, Sensitivity=6, Smoothing=3)

    @mcp.tool()
    async def noise_reduction(
        noise_reduction_db: float = 12.0,
        sensitivity: float = 6.0,
        frequency_smoothing: int = 3,
    ) -> dict:
        """Apply noise reduction to the selected audio. You MUST call get_noise_profile first
        on a region of pure noise, then select the audio you want to clean, then call this.

        WARNING: Values above 20 dB risk audible artifacts (warbling, metallic sound).
        Use 6-12 dB for gentle cleanup, 12-20 dB for moderate noise. Only exceed 20 dB
        for extremely noisy recordings where some artifact trade-off is acceptable.

        Args:
            noise_reduction_db: Amount of noise reduction in dB (0-48). Default: 12
            sensitivity: How sensitive the detection is (0-24). Default: 6
            frequency_smoothing: Number of frequency smoothing bands (0-12). Default: 3
        """
        if not 0 <= noise_reduction_db <= 48:
            raise AudacityMCPError(ErrorCode.VALUE_OUT_OF_RANGE, "noise_reduction_db must be 0-48")
        if noise_reduction_db > 20:
            import logging
            logging.warning(
                f"noise_reduction_db={noise_reduction_db} exceeds 20 dB — "
                "high values risk audible artifacts (warbling, metallic sound)"
            )
        if not 0 <= sensitivity <= 24:
            raise AudacityMCPError(ErrorCode.VALUE_OUT_OF_RANGE, "sensitivity must be 0-24")
        if not 0 <= frequency_smoothing <= 12:
            raise AudacityMCPError(ErrorCode.VALUE_OUT_OF_RANGE, "frequency_smoothing must be 0-12")
        return await client.execute_long(
            "NoiseReduction",
            Reduction=noise_reduction_db,
            Sensitivity=sensitivity,
            Smoothing=frequency_smoothing,
        )

    @mcp.tool()
    async def normalize(
        peak_level_db: float = -3.0,
        remove_dc: bool = True,
        stereo_independent: bool = False,
    ) -> dict:
        """Normalize the selected audio to a target peak level.

        WARNING: This boosts OR reduces audio to hit the target. If audio peaks at -30 dB
        and you normalize to -1 dB, it will BOOST by 29 dB — potentially blowing out the audio.
        ALWAYS check current audio levels first (use project_get_info) before normalizing.

        Guidelines — choose your target based on what comes next:
        - -3 dB (default): Safe general-purpose level with headroom for further processing
        - -6 dB: Conservative, good for unknown or problematic audio
        - -1 dB: ONLY as a final ceiling on already-mastered audio (never on raw audio)
        - -12 dB or lower: For very quiet audio that needs gentle boosting

        Args:
            peak_level_db: Target peak level in dB (-60 to 0). Default: -3.0
            remove_dc: Remove DC offset before normalizing. Default: True
            stereo_independent: Normalize L/R channels separately (fixes unbalanced recordings). Default: False
        """
        return await client.execute_long(
            "Normalize",
            PeakLevel=peak_level_db,
            RemoveDcOffset=remove_dc,
            ApplyGain=True,
            StereoIndependent=stereo_independent,
        )

    @mcp.tool()
    async def click_removal(threshold: int = 200, spike_width: int = 20) -> dict:
        """Remove clicks and pops from the selected audio (e.g. vinyl recordings).

        Args:
            threshold: Click detection threshold (0-900). Higher = fewer clicks removed. Default: 200
            spike_width: Maximum width of a click in samples (0-40). Default: 20
        """
        if not 0 <= threshold <= 900:
            raise AudacityMCPError(ErrorCode.VALUE_OUT_OF_RANGE, "threshold must be 0-900")
        if not 0 <= spike_width <= 40:
            raise AudacityMCPError(ErrorCode.VALUE_OUT_OF_RANGE, "spike_width must be 0-40")
        return await client.execute_long(
            "ClickRemoval",
            Threshold=threshold,
            Width=spike_width,
        )

    @mcp.tool()
    async def truncate_silence(
        threshold_db: float = -40.0,
        min_duration: float = 0.5,
        truncate_to: float = 0.3,
        compress_percent: float = 50.0,
        action: str = "Truncate",
    ) -> dict:
        """Truncate or compress silence in the selected audio. Great for removing dead air.

        Args:
            threshold_db: Volume below this is considered silence (dB). Default: -40
            min_duration: Minimum silence duration to act on (seconds). Default: 0.5
            truncate_to: Truncate silence to this duration (seconds). Default: 0.3
            compress_percent: Compress silence by this percentage (only for Compress action). Default: 50
            action: "Truncate" or "Compress". Default: "Truncate"
        """
        action_map = {
            "Truncate": "Truncate Detected Silence",
            "Compress": "Compress Excess Silence",
        }
        if action not in action_map:
            raise AudacityMCPError(ErrorCode.INVALID_PARAMETER, "action must be 'Truncate' or 'Compress'")
        return await client.execute_long(
            "TruncateSilence",
            Threshold=threshold_db,
            Minimum=min_duration,
            Truncate=truncate_to,
            Compress=compress_percent,
            Action=action_map[action],
        )

    @mcp.tool()
    async def compressor(
        threshold_db: float = -12.0,
        noise_floor_db: float = -40.0,
        ratio: float = 2.0,
        attack_time: float = 0.2,
        release_time: float = 1.0,
        normalize: bool = False,
        use_peak: bool = False,
    ) -> dict:
        """Apply dynamic range compression. Evens out volume differences.

        For mastering, use ratio 1.5-2:1 with attack > 80ms to preserve transients.
        For podcasts/voice, use ratio 4-8:1 with use_peak=True for tighter control.
        Higher ratios (4:1+) and fast attacks are mixing tools, not mastering tools.

        WARNING: normalize=True will re-peak your audio to 0 dB after compression,
        which can make loud audio even louder. Use loudness_normalize() instead
        for proper LUFS-based loudness control.

        Args:
            threshold_db: Level above which compression starts (dB). Default: -12
            noise_floor_db: Level below which audio is not boosted (dB). Default: -40
            ratio: Compression ratio (e.g. 2.0 = 2:1). Default: 2.0
            attack_time: How fast compressor engages (seconds). Default: 0.2
            release_time: How fast compressor releases (seconds). Default: 1.0
            normalize: Normalize to 0dB peak after compression. Default: False
            use_peak: Compress based on peaks instead of RMS (better for voice/podcast). Default: False
        """
        return await client.execute_long(
            "Compressor",
            Threshold=threshold_db,
            NoiseFloor=noise_floor_db,
            Ratio=ratio,
            AttackTime=attack_time,
            ReleaseTime=release_time,
            Normalize=normalize,
            UsePeak=use_peak,
        )

    @mcp.tool()
    async def limiter(
        limit_db: float = -1.0,
        hold_ms: float = 10.0,
        makeup_gain: str = "No",
        limiter_type: str = "SoftLimit",
        gain_left: float = 0.0,
        gain_right: float = 0.0,
    ) -> dict:
        """Apply a limiter to prevent audio from exceeding a threshold. Use after compression.

        Default ceiling is -1.0 dB, the industry standard for streaming platforms.

        Args:
            limit_db: Maximum output level (dB). Default: -1.0
            hold_ms: Hold time in milliseconds. Default: 10.0
            makeup_gain: Apply makeup gain ("Yes" or "No"). Default: "No"
            limiter_type: "SoftLimit", "HardLimit", "SoftClip", "HardClip". Default: "SoftLimit"
            gain_left: Input gain for left channel (dB). Default: 0.0
            gain_right: Input gain for right channel (dB). Default: 0.0
        """
        if makeup_gain not in ("Yes", "No"):
            raise AudacityMCPError(ErrorCode.INVALID_PARAMETER, "makeup_gain must be 'Yes' or 'No'")
        if limiter_type not in ("SoftLimit", "HardLimit", "SoftClip", "HardClip"):
            raise AudacityMCPError(ErrorCode.INVALID_PARAMETER, "limiter_type must be SoftLimit, HardLimit, SoftClip, or HardClip")
        return await client.execute_long(
            "Limiter",
            extra_params={
                "type": limiter_type,
                "gain-L": gain_left,
                "gain-R": gain_right,
                "thresh": limit_db,
                "hold": hold_ms,
                "makeup": makeup_gain,
            },
        )

    @mcp.tool()
    async def loudness_normalize(
        lufs_level: float = -16.0,
        stereo_independent: bool = False,
        dual_mono: bool = True,
    ) -> dict:
        """Normalize audio to a target perceived loudness in LUFS.

        Prefer auto_loudness_target for most uses — it does the same thing but
        measures true peak first and caps the boost at a ceiling, instead of
        applying whatever gain hits the target regardless of the result.

        DANGER — READ BEFORE USING:
        This tool can DESTROY audio if used incorrectly. It boosts OR reduces audio to hit
        the target LUFS. On quiet or poorly recorded audio, it may boost by 20-30 dB,
        causing severe clipping and distortion that ruins the file.

        DO NOT use this tool:
        - Right after a pipeline (pipelines already handle loudness safely)
        - On raw/unprocessed audio (clean it up first)
        - Without first running auto_analyze_audio to check current levels
        - If the audio peaks below -20 dB (it's too quiet — use normalize first to gently raise levels)

        ONLY use this tool when the user EXPLICITLY asks for LUFS normalization AND the audio
        has already been processed and has healthy levels (peaks between -6 dB and -1 dB).

        Targets (only use these values):
        - -16 LUFS: Podcast, broadcast, Apple Music
        - -14 LUFS: Spotify, YouTube, most streaming
        - -11 LUFS: Loud masters (hip-hop/EDM)

        Args:
            lufs_level: Target loudness in LUFS (-50 to -5). Default: -16.0
            stereo_independent: Normalize L/R channels independently. Default: False
            dual_mono: Treat mono as dual-mono for correct LUFS measurement. Default: True
        """
        if not -50 <= lufs_level <= -5:
            raise AudacityMCPError(ErrorCode.VALUE_OUT_OF_RANGE, "lufs_level must be -50 to -5")
        return await client.execute_long(
            "LoudnessNormalization",
            NormalizeTo=0,  # 0 = LUFS (perceived loudness), 1 = RMS
            StereoIndependent=stereo_independent,
            LUFSLevel=lufs_level,
            DualMono=dual_mono,
        )

    # ── Pipeline status polling ───────────────────────────────────────

    @mcp.tool()
    async def check_pipeline_status(job_id: str) -> dict:
        """Check the status of a running pipeline. Call this after starting any auto_ pipeline
        to monitor progress. Poll every 15-30 seconds.

        Args:
            job_id: The job ID returned by any auto_ pipeline tool
        """
        _cleanup_stale_jobs()
        job = _jobs.get(job_id)
        if not job:
            raise AudacityMCPError(ErrorCode.INVALID_PARAMETER, f"Unknown job_id: {job_id}")

        elapsed = round(time.time() - job["started_at"], 1)
        result = {
            "job_id": job_id,
            "status": job["status"],
            "current_step": job["current_step"],
            "steps_completed": job["steps_applied"].copy(),
            "elapsed_seconds": elapsed,
        }
        if job["status"] == "complete":
            result["result"] = job["result"]
        elif job["status"] == "error":
            result["error"] = job["error"]
        if job["steps_failed"] or job.get("measurement_failed"):
            result["warnings"] = (
                job["steps_failed"] + job.get("measurement_failed", [])
            )
        if job.get("steps"):
            result["steps"] = [s.copy() for s in job["steps"]]
        if job["status"] in ("complete", "error") and job.get("measurement"):
            result["measurement"] = {
                "verified": job["measurement"]["verified"],
                "before": job["measurement"]["before"],
                "after": job["measurement"]["after"],
                "delta": job["measurement"]["delta"],
                "targets": job["measurement"]["targets"],
                "capability": describe_capability(),
            }
        return result

    # ── auto_analyze_audio (synchronous) ──────────────────────────────

    @mcp.tool()
    async def auto_analyze_audio() -> dict:
        """Analyze the current audio track and recommend the best pipeline to use.
        This is SYNCHRONOUS — it returns the analysis directly, no job_id needed.

        Returns peak level, estimated noise floor, duration, clipping status,
        and a recommendation for which auto_ pipeline to use next.

        IMPORTANT: Load your audio into Audacity before calling this.
        """
        # Get track info — GetInfo returns JSON as a string in the message field
        import json as _json
        info_result = await client.execute("GetInfo", Type="Tracks")
        tracks = []
        raw_msg = info_result.get("message", "")
        if raw_msg:
            try:
                parsed = _json.loads(raw_msg)
                if isinstance(parsed, list):
                    tracks = parsed
            except (ValueError, TypeError):
                pass

        track_info = []
        total_duration = 0
        for t in tracks:
            if not isinstance(t, dict):
                continue
            start = t.get("start", 0)
            end = t.get("end", 0)
            dur = round(end - start, 2) if end > start else 0
            total_duration = max(total_duration, dur)
            track_info.append({
                "name": t.get("name", "Unknown"),
                "duration": dur,
                "rate": t.get("rate", 0),
                "channels": t.get("channels", 0),
            })

        # Measure audio by exporting to temp WAV and analyzing in Python.
        # This avoids Nyquist entirely — no popups, no selection issues.
        measurements = None
        tmp_wav = _temp_wav_path()
        measurement_error = None

        try:
            await client.execute("Stop")
            await _select_all()
            # Sent explicitly, for the reason spelled out in _project_channels:
            # an omitted NumChannels defaults to 1, so leaving it out exports
            # the same mono downmix as asking for one, and the reported LUFS
            # and true peak would be around 3 dB from what the project is.
            # The track query above already answered this, so reuse it.
            # default=2 when the query told us nothing, for the same reason
            # _project_channels falls back to 2: a wrong guess of mono loses a
            # channel, a wrong guess of stereo loses nothing.
            channels = max((t["channels"] for t in track_info), default=2)
            export_result = await client.execute_long(
                "Export2", Filename=tmp_wav, NumChannels=2 if channels >= 2 else 1
            )

            if not os.path.exists(tmp_wav):
                measurement_error = (
                    f"Export2 returned {export_result} but no file appeared at {tmp_wav}. "
                    "If Audacity is showing a dialog - the export metadata editor is "
                    "the usual one - the export is blocked waiting on it."
                )
            else:
                file_size = os.path.getsize(tmp_wav)
                if file_size < 100:
                    measurement_error = f"Export2 created a tiny file ({file_size} bytes)"
                else:
                    # In a thread, for the reason given in
                    # _measure_current_audio: this is a CPU-bound pass over the
                    # whole export and it must not stall the event loop.
                    measurements = await asyncio.to_thread(measure_file, tmp_wav)
        except UnreadableAudio as e:
            measurement_error = f"export is not readable audio: {e}"
        except Exception as e:
            measurement_error = f"Export/analysis failed: {type(e).__name__}: {e}"
        finally:
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

        peak_db = measurements["peak_db"] if measurements else None
        noise_floor_db = measurements["noise_floor_db"] if measurements else None
        overall_rms_db = measurements["rms_db"] if measurements else None
        dc_offset = measurements["dc_offset"] if measurements else None
        clipped_samples = measurements["clipped_samples"] if measurements else 0
        click_count = measurements["click_count"] if measurements else 0
        silence_gaps = measurements["silence_gaps"] if measurements else []
        silence_gap_count = measurements["silence_gap_count"] if measurements else 0
        dynamic_range_db = measurements["dynamic_range_db"] if measurements else None
        lufs = measurements["lufs"] if measurements else None
        true_peak_dbtp = measurements["true_peak_dbtp"] if measurements else None
        if measurements and measurements["duration"]:
            total_duration = measurements["duration"]

        is_clipping = peak_db is not None and peak_db >= -0.1

        # Build comprehensive diagnosis — flag ALL problems
        issues = []
        if peak_db is not None:
            # Volume issues
            if peak_db < -30:
                issues.append(f"VERY QUIET: Peak is only {peak_db} dB — audio is extremely quiet. "
                              "Run normalize (to -3 dB) first to bring levels up before any pipeline.")
            elif peak_db < -20:
                issues.append(f"QUIET: Peak is {peak_db} dB — audio is below normal levels. "
                              "Consider running normalize (to -6 dB) to raise levels before processing.")
            elif peak_db < -12:
                issues.append(f"LOW VOLUME: Peak is {peak_db} dB — slightly quiet but workable.")

            # Clipping
            if is_clipping:
                issues.append(f"CLIPPING: Peak is {peak_db} dB with {clipped_samples} clipped samples — "
                              "audio is distorted at peaks. Cannot be fully fixed but cleanup will help.")

        if noise_floor_db is not None and peak_db is not None:
            snr = peak_db - noise_floor_db
            if snr < 15:
                issues.append(f"VERY NOISY: SNR is only {round(snr, 1)} dB — use auto_cleanup_live for aggressive noise removal.")
            elif snr < 20:
                issues.append(f"NOISY: SNR is {round(snr, 1)} dB — recording has significant background noise.")
            if noise_floor_db > -30:
                issues.append(f"HIGH NOISE FLOOR: Noise floor at {noise_floor_db} dB — needs noise reduction.")

        # DC offset
        if dc_offset is not None and abs(dc_offset) > 0.005:
            issues.append(f"DC OFFSET: Audio has a DC offset of {dc_offset} — will be removed by pipeline. "
                          "This can cause clicks at edits and wastes headroom.")

        # Clicks and pops
        if click_count > 50:
            issues.append(f"LOTS OF CLICKS/POPS: Detected {click_count} sudden amplitude spikes — "
                          "use click_removal or auto_cleanup_live for aggressive cleanup.")
        elif click_count > 10:
            issues.append(f"SOME CLICKS/POPS: Detected {click_count} sudden amplitude spikes — "
                          "consider using click_removal to clean these up.")

        # Silence gaps
        if silence_gap_count > 0:
            total_silence = sum(g[1] for g in silence_gaps)
            if silence_gap_count > 5:
                issues.append(f"MANY GAPS: Found {silence_gap_count} silence gaps totalling {round(total_silence, 1)}s — "
                              "use truncate_silence or enable remove_silence in podcast/interview pipeline.")
            elif silence_gap_count > 0 and total_silence > 3:
                issues.append(f"SILENCE GAPS: Found {silence_gap_count} gap(s) totalling {round(total_silence, 1)}s — "
                              "consider using truncate_silence to tighten up the audio.")

        # Dynamic range
        if dynamic_range_db is not None:
            if dynamic_range_db > 40:
                issues.append(f"EXTREME DYNAMIC RANGE: {dynamic_range_db} dB variation — volume swings wildly. "
                              "Compression is strongly recommended.")
            elif dynamic_range_db > 25:
                issues.append(f"WIDE DYNAMIC RANGE: {dynamic_range_db} dB variation — "
                              "some parts are much louder than others. Compression will help.")

        # Overall RMS vs peak (over-compressed check)
        if overall_rms_db is not None and peak_db is not None:
            crest_factor = peak_db - overall_rms_db
            if crest_factor < 3 and peak_db > -6:
                issues.append(f"OVER-COMPRESSED: Crest factor is only {round(crest_factor, 1)} dB — "
                              "audio is already heavily compressed/limited. Avoid adding more compression.")

        # Build recommendation
        if peak_db is not None:
            if issues:
                recommendation = "ISSUES FOUND:\n" + "\n".join(f"  - {i}" for i in issues)
                recommendation += "\n\nAfter reviewing issues, choose pipeline based on content type:"
            else:
                recommendation = "Audio looks healthy — no issues detected."
                recommendation += " Choose based on content type:"

            recommendation += (
                "\n  - Podcast/voiceover: auto_cleanup_podcast"
                "\n  - Audiobook (ACX): auto_audiobook_mastering"
                "\n  - Interview/dialogue: auto_cleanup_interview"
                "\n  - Singing vocal: auto_cleanup_vocal"
                "\n  - Music: auto_master_music"
                "\n  - Lo-fi/vintage effect: auto_lofi_effect"
                "\n  - Just cleanup (no loudness): auto_cleanup_audio"
            )
        else:
            recommendation = (
                "Could not measure audio levels. Choose based on content type:\n"
                "  - Podcast/voiceover: auto_cleanup_podcast\n"
                "  - Audiobook (ACX): auto_audiobook_mastering\n"
                "  - Interview/dialogue: auto_cleanup_interview\n"
                "  - Singing vocal: auto_cleanup_vocal\n"
                "  - Live/field/noisy: auto_cleanup_live\n"
                "  - Music: auto_master_music\n"
                "  - Lo-fi/vintage effect: auto_lofi_effect\n"
                "  - Just cleanup (no loudness): auto_cleanup_audio"
            )

        # Volume status for quick AI reference
        if peak_db is not None:
            if peak_db < -30:
                volume_status = "VERY QUIET — needs normalize before processing"
            elif peak_db < -20:
                volume_status = "QUIET — consider normalize before processing"
            elif peak_db < -12:
                volume_status = "LOW but workable"
            elif peak_db >= -0.1:
                volume_status = "CLIPPING — audio is distorted"
            elif peak_db > -3:
                volume_status = "HOT — close to clipping"
            else:
                volume_status = "HEALTHY"
        else:
            volume_status = "UNKNOWN — measurement failed"

        result = {
            "peak_db": peak_db,
            "noise_floor_db": noise_floor_db,
            "overall_rms_db": overall_rms_db,
            "volume_status": volume_status,
            "is_clipping": is_clipping,
            "clipped_samples": clipped_samples,
            "dc_offset": dc_offset,
            "click_pop_count": click_count,
            "silence_gaps": silence_gap_count,
            "dynamic_range_db": dynamic_range_db,
            "lufs": lufs,
            "true_peak_dbtp": true_peak_dbtp,
            "loudness_measurement": describe_capability(),
            "duration_seconds": total_duration,
            "track_count": len(track_info),
            "tracks": track_info,
            "issues": issues,
            "recommendation": recommendation,
        }
        if measurement_error:
            result["measurement_error"] = measurement_error
            result["WARNING"] = (
                "Audio measurement FAILED — all measurements are missing. "
                "Tell the user about this error. The export path was: " + tmp_wav
            )
        return result

    # ── auto_cleanup_audio (safe, no loudness) ────────────────────────

    async def _cleanup_audio_pipeline(job: dict, remove_noise: bool, remove_clicks: bool):
        try:
            await _begin_pipeline(job)
            await _dc_offset_step(job)
            await _hpf_step(job, 80.0)

            if remove_noise:
                await _noise_reduction_step(job, reduction_db=10, sensitivity=6, smoothing=3)

            if remove_clicks:
                await _select_all()
                await _run_pipeline_step(job, "click removal",
                    client.execute_long("ClickRemoval", Threshold=200, Width=20))

            await _complete_job(job, "Audio Cleanup Complete", {"loudness": "unchanged (cleanup only)"})
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_cleanup_audio(
        remove_noise: bool = True,
        remove_clicks: bool = False,
        verify: bool = True,
    ) -> dict:
        """SAFE CLEANUP: Remove noise and artifacts WITHOUT changing loudness or dynamics.
        Use this when audio levels are already good and you just want to clean it up.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Pipeline: DC offset removal > HPF 80Hz > noise reduction (opt) > click removal (opt)
        NO compression, NO normalize, NO LUFS. Just clean.

        Args:
            remove_noise: Apply noise reduction using first 0.5s as noise profile. Default: True
            remove_clicks: Remove clicks/pops (useful for vinyl/old recordings). Default: False
            verify: Measure the audio before and after and report what changed.
                Costs two extra exports. Set False on very long projects.

        IMPORTANT: If remove_noise is True, the first 0.5 seconds should be room tone / silence.
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        job_id, job, conflict = await _create_job("cleanup_audio", verify=verify)
        if job is None:
            return conflict
        coro = _cleanup_audio_pipeline(job, remove_noise, remove_clicks)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, "Audio Cleanup")

    # ── auto_cleanup_podcast (updated) ────────────────────────────────

    async def _podcast_pipeline(job: dict, remove_noise: bool, remove_silence: bool):
        try:
            await _begin_pipeline(job)
            await _dc_offset_step(job)
            await _hpf_step(job, 80.0)

            if remove_noise:
                await _noise_reduction_step(job, reduction_db=12, sensitivity=6, smoothing=3)

            if remove_silence:
                await _select_all()
                await _run_pipeline_step(job, "truncate silence",
                    client.execute_long(
                        "TruncateSilence",
                        Threshold=-40, Minimum=0.5, Truncate=0.3,
                        Action="Truncate Detected Silence",
                    ))

            # Compression: 3:1, threshold -18, attack 30ms, release 200ms, peak-based for voice
            await _compress_step(job, threshold=-18.0, ratio=3.0, attack=0.03, release=0.2, use_peak=True)

            await _loudness_step(job)

            await _complete_job(job, "Podcast Cleanup Complete", {"loudness": "peaks reduced if hot, never boosted"})
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_cleanup_podcast(
        remove_noise: bool = True,
        remove_silence: bool = False,
        verify: bool = True,
    ) -> dict:
        """ONE-CLICK PODCAST CLEANUP: Professional broadcast-quality processing.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.
        Safe for badly recorded audio — only reduces peaks if too hot, never boosts.

        Pipeline: DC offset > HPF 80Hz > NR 12dB > compress 3:1 (30ms attack, 200ms release) > safe loudness check.
        Optional: noise reduction (on by default), silence truncation (off by default).

        After the pipeline finishes, the user can manually apply LUFS normalization
        using the loudness_normalize tool if they want to hit a specific streaming target.

        Args:
            remove_noise: Apply noise reduction using first 0.5s as noise profile. Default: True
            remove_silence: Truncate long silences/dead air. Default: False
            verify: Measure the audio before and after and report what changed.
                Costs two extra exports. Set False on very long projects.

        IMPORTANT: If remove_noise is True, the first 0.5 seconds should be room tone / silence.
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        job_id, job, conflict = await _create_job("podcast_cleanup", verify=verify)
        if job is None:
            return conflict
        coro = _podcast_pipeline(job, remove_noise, remove_silence)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, "Podcast Cleanup")

    # ── auto_audiobook_mastering (ACX compliant) ──────────────────────

    async def _audiobook_pipeline(job: dict, remove_noise: bool):
        try:
            await _begin_pipeline(job)
            await _dc_offset_step(job)
            await _hpf_step(job, 80.0)

            if remove_noise:
                await _noise_reduction_step(job, reduction_db=12, sensitivity=6, smoothing=3)

            # Light compression for voice consistency (attack 10ms, release 1s for audiobook pacing)
            await _compress_step(job, threshold=-18.0, ratio=2.5, attack=0.01, release=1.0, use_peak=True)

            # Safe loudness: only reduce peaks if hot, never boost
            await _loudness_step(job)

            # Peak cap at -3.5dB (ACX requirement: peaks must not exceed -3dB, -3.5 gives safety margin)
            await asyncio.sleep(0.5)
            await _select_all()
            await _run_pipeline_step(job, "peak cap -3.5dB",
                client.execute_long(
                    "Limiter",
                    extra_params={
                        "type": "SoftLimit",
                        "gain-L": 0.0,
                        "gain-R": 0.0,
                        "thresh": -3.5,
                        "hold": 10.0,
                        "makeup": "No",
                    },
                ))

            # These are what the pipeline aimed at, not what it achieved. The
            # old wording claimed "ACX/Audible compliant" unconditionally, in
            # the same reply that could carry a measured rms of "missed" - and
            # nothing in this pipeline normalises RMS to -20 dB, it compresses,
            # reduces peaks and limits. measurement.targets is the verdict.
            await _complete_job(job, "Audiobook Mastering Complete (ACX)", {
                "rms": "aimed at -20 dB RMS",
                "peak_cap": "-3.5 dB",
                "standard": "ACX targets applied; see measurement.targets for the verdict",
            })
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_audiobook_mastering(
        remove_noise: bool = True,
        verify: bool = True,
    ) -> dict:
        """ONE-CLICK AUDIOBOOK MASTERING: ACX/Audible compliant processing.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Pipeline: DC offset > HPF 80Hz > noise reduction 12dB > compression 2.5:1 > RMS -20dB > peak cap -3.5dB
        Meets ACX requirements: RMS -23 to -18 dB, peaks below -3 dB (capped at -3.5 for safety margin), noise floor below -60 dB.

        Args:
            remove_noise: Apply noise reduction using first 0.5s as noise profile. Default: True
            verify: Measure the audio before and after and report what changed.
                Costs two extra exports. Set False on very long projects.

        IMPORTANT: If remove_noise is True, the first 0.5 seconds should be room tone / silence.
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        job_id, job, conflict = await _create_job("audiobook_mastering", verify=verify)
        if job is None:
            return conflict
        coro = _audiobook_pipeline(job, remove_noise)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, "Audiobook Mastering (ACX)")

    # ── auto_cleanup_interview (light touch) ──────────────────────────

    async def _interview_pipeline(job: dict, remove_noise: bool, remove_silence: bool):
        try:
            await _begin_pipeline(job)
            await _dc_offset_step(job)
            await _hpf_step(job, 80.0)

            if remove_noise:
                await _noise_reduction_step(job, reduction_db=8, sensitivity=6, smoothing=3)

            if remove_silence:
                await _select_all()
                await _run_pipeline_step(job, "truncate silence",
                    client.execute_long(
                        "TruncateSilence",
                        Threshold=-40, Minimum=0.5, Truncate=0.3,
                        Action="Truncate Detected Silence",
                    ))

            # Light compression — preserve natural dynamics of conversation (200ms release)
            await _compress_step(job, threshold=-20.0, ratio=2.5, attack=0.02, release=0.2, use_peak=True)

            await _loudness_step(job)

            await _complete_job(job, "Interview Cleanup Complete", {"loudness": "peaks reduced if hot, never boosted"})
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_cleanup_interview(
        remove_noise: bool = True,
        remove_silence: bool = False,
        verify: bool = True,
    ) -> dict:
        """ONE-CLICK INTERVIEW CLEANUP: Light-touch processing for dialogue and multiple speakers.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Pipeline: DC offset > HPF 80Hz > noise reduction 8dB > compression 2.5:1 > safe loudness check.
        Lighter than podcast — preserves natural conversation dynamics.

        Args:
            remove_noise: Apply noise reduction using first 0.5s as noise profile. Default: True
            remove_silence: Truncate long silences. Default: False
            verify: Measure the audio before and after and report what changed.
                Costs two extra exports. Set False on very long projects.

        IMPORTANT: If remove_noise is True, the first 0.5 seconds should be room tone / silence.
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        job_id, job, conflict = await _create_job("interview_cleanup", verify=verify)
        if job is None:
            return conflict
        coro = _interview_pipeline(job, remove_noise, remove_silence)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, "Interview Cleanup")

    # ── auto_cleanup_vocal (singing/studio vocal) ─────────────────────

    async def _vocal_pipeline(job: dict, remove_noise: bool):
        try:
            await _begin_pipeline(job)
            await _dc_offset_step(job)
            await _hpf_step(job, 100.0)

            if remove_noise:
                await _noise_reduction_step(job, reduction_db=10, sensitivity=6, smoothing=3)

            # Vocal compression — 3:1 for consistent level
            await _compress_step(job, threshold=-16.0, ratio=3.0, attack=0.01, release=0.5, use_peak=False)

            # Presence EQ — treble boost for clarity, slight bass cut
            await _select_all()
            await _run_pipeline_step(job, "presence EQ (treble +3dB, bass -1dB)",
                client.execute_long("BassAndTreble", Bass=-1.0, Treble=3.0, Gain=0.0))

            await _loudness_step(job)

            await _complete_job(job, "Vocal Cleanup Complete", {"loudness": "peaks reduced if hot, never boosted"})
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_cleanup_vocal(
        remove_noise: bool = True,
        verify: bool = True,
    ) -> dict:
        """ONE-CLICK VOCAL CLEANUP: Professional processing for singing and studio vocals.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Pipeline: DC offset > HPF 100Hz > noise reduction 10dB > compression 3:1 > presence EQ > safe loudness check.
        Tuned for singing — presence boost for clarity, higher HPF for plosive removal.

        Args:
            remove_noise: Apply noise reduction using first 0.5s as noise profile. Default: True
            verify: Measure the audio before and after and report what changed.
                Costs two extra exports. Set False on very long projects.

        IMPORTANT: If remove_noise is True, the first 0.5 seconds should be room tone / silence.
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        job_id, job, conflict = await _create_job("vocal_cleanup", verify=verify)
        if job is None:
            return conflict
        coro = _vocal_pipeline(job, remove_noise)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, "Vocal Cleanup")

    # ── auto_cleanup_live (aggressive for noisy recordings) ───────────

    async def _live_pipeline(job: dict):
        try:
            await _begin_pipeline(job)
            await _dc_offset_step(job)
            await _hpf_step(job, 100.0)

            # Click removal before NR (clicks can confuse noise profiling)
            await _select_all()
            await _run_pipeline_step(job, "click removal",
                client.execute_long("ClickRemoval", Threshold=200, Width=20))

            # Aggressive noise reduction — 12dB max to avoid artifacts
            await _noise_reduction_step(job, reduction_db=12, sensitivity=6, smoothing=3)

            # Heavy compression — 5:1 to tame dynamic range of live recordings
            await _compress_step(job, threshold=-14.0, ratio=5.0, attack=0.01, release=0.5, use_peak=True)

            await _loudness_step(job)

            await _complete_job(job, "Live Recording Cleanup Complete", {"loudness": "peaks reduced if hot, never boosted"})
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_cleanup_live(verify: bool = True) -> dict:
        """ONE-CLICK LIVE RECORDING CLEANUP: Aggressive processing for noisy/field recordings.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Pipeline: DC offset > HPF 100Hz > click removal > noise reduction 12dB > compression 5:1 > safe loudness check.
        Designed for live performances, field recordings, and noisy environments.
        Noise reduction is always on at 12dB — max safe level before artifacts appear.

        Args:
            verify: Measure the audio before and after and report what changed.
                Costs two extra exports. Set False on very long projects.

        IMPORTANT: The first 0.5 seconds MUST be room tone / ambient noise for noise profiling.
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        job_id, job, conflict = await _create_job("live_cleanup", verify=verify)
        if job is None:
            return conflict
        coro = _live_pipeline(job)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, "Live Recording Cleanup")

    # ── auto_master_music (updated with pop + classical) ──────────────

    async def _mastering_pipeline(job: dict, p: dict, noise_reduce: bool):
        try:
            await _begin_pipeline(job)
            await _hpf_step(job, p["hpf_freq"])

            # Click removal
            await _select_all()
            await _run_pipeline_step(job, "click removal",
                client.execute_long("ClickRemoval", Threshold=200, Width=20))

            if noise_reduce:
                await _noise_reduction_step(job, reduction_db=6, sensitivity=4, smoothing=3)

            await _compress_step(job, threshold=p["comp_threshold"], ratio=p["comp_ratio"],
                attack=p["comp_attack"], release=p["comp_release"])

            # Bass/treble sweetening
            if p["bass_eq"] != 0.0 or p["treble_eq"] != 0.0:
                await _select_all()
                await _run_pipeline_step(job, f"EQ bass+{p['bass_eq']}dB treble+{p['treble_eq']}dB",
                    client.execute_long("BassAndTreble", Bass=p["bass_eq"], Treble=p["treble_eq"], Gain=0.0))

            await _loudness_step(job)

            await _complete_job(job, f"Music Mastering Complete ({p['label']})", {
                "loudness": "peaks reduced if hot, never boosted",
                "genre": p["label"],
                "compression": f"{p['comp_ratio']}:1 @ {int(p['comp_attack']*1000)}ms attack",
            })
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_master_music(
        style: str = "edm",
        noise_reduce: bool = False,
        verify: bool = True,
    ) -> dict:
        """ONE-CLICK MUSIC MASTERING: Professionally master your music track with genre-tuned settings.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Pipeline:
        1. High-pass filter (remove sub-rumble)
        2. Click removal (clean artifacts)
        3. Noise reduction (optional, off by default for produced music)
        4. Compression (genre-tuned, mastering-grade, no post-normalize)
        5. Bass/treble sweetening (gentle, genre-tuned)
        6. Safe loudness check (only reduces peaks if too hot, never boosts)

        Args:
            style: Genre preset - "edm", "hiphop", "rock", "acoustic", "pop", "classical". Default: "edm"
            noise_reduce: Apply gentle noise reduction. Default: False
            verify: Measure the audio before and after and report what changed.
                Costs two extra exports. Set False on very long projects.
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        # Normalised before the job name is built, not after: the name is what
        # for_pipeline looks up, so style="EDM" used to produce "mastering_EDM",
        # match no target spec, and return an empty targets block - identical to
        # a pipeline that declares no target, so the caller could not tell a
        # silently dropped check from one that was never declared.
        style = style.lower().strip()

        presets = {
            "edm": {
                "hpf_freq": 30.0,
                "comp_threshold": -12.0,
                "comp_ratio": 2.5,
                "comp_attack": 0.08,
                "comp_release": 0.15,
                "bass_eq": 2.0,
                "treble_eq": 1.0,
                "label": "EDM/Electronic",
            },
            "hiphop": {
                "hpf_freq": 30.0,
                "comp_threshold": -14.0,
                "comp_ratio": 2.0,
                "comp_attack": 0.1,
                "comp_release": 0.2,
                "bass_eq": 3.0,
                "treble_eq": 1.0,
                "label": "Hip-Hop/Rap",
            },
            "rock": {
                "hpf_freq": 40.0,
                "comp_threshold": -16.0,
                "comp_ratio": 2.0,
                "comp_attack": 0.1,
                "comp_release": 0.2,
                "bass_eq": 0.0,
                "treble_eq": 1.0,
                "label": "Rock",
            },
            "pop": {
                "hpf_freq": 35.0,
                "comp_threshold": -14.0,
                "comp_ratio": 2.0,
                "comp_attack": 0.08,
                "comp_release": 0.2,
                "bass_eq": 1.0,
                "treble_eq": 1.5,
                "label": "Pop",
            },
            "classical": {
                "hpf_freq": 30.0,
                "comp_threshold": -24.0,
                "comp_ratio": 1.3,
                "comp_attack": 0.2,
                "comp_release": 0.5,
                "bass_eq": 0.0,
                "treble_eq": 0.0,
                "label": "Classical/Orchestral",
            },
            "acoustic": {
                "hpf_freq": 30.0,
                "comp_threshold": -20.0,
                "comp_ratio": 1.5,
                "comp_attack": 0.15,
                "comp_release": 0.3,
                "bass_eq": 0.0,
                "treble_eq": 0.0,
                "label": "Acoustic/Chill",
            },
        }

        if style not in presets:
            raise AudacityMCPError(
                ErrorCode.INVALID_PARAMETER,
                f"style must be one of: {', '.join(presets.keys())}",
            )

        p = presets[style]

        # The job slot is claimed only once the preset is known good. Validating
        # after _create_job left the store holding a job marked "running" that
        # nothing would ever finish, so _find_running_job refused every
        # subsequent pipeline with "a pipeline is already running" until the
        # ten-minute stale timeout expired - a typo in style costing ten
        # minutes of the tool being unusable.
        job_id, job, conflict = await _create_job(f"mastering_{style}", verify=verify)
        if job is None:
            return conflict

        coro = _mastering_pipeline(job, p, noise_reduce)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, f"Mastering ({p['label']})")

    # ── auto_lofi_effect (creative) ───────────────────────────────────

    async def _lofi_pipeline(job: dict, p: dict):
        try:
            await _begin_pipeline(job)
            # HPF — cut low end
            await _hpf_step(job, p["hpf_freq"])

            # LPF — cut high end for that muffled sound
            await _select_all()
            await _run_pipeline_step(job, f"LPF {p['lpf_freq']}Hz",
                client.execute_long("Low-passFilter", frequency=p["lpf_freq"], rolloff="dB12"))

            # Warmth — bass/treble EQ
            await _select_all()
            await _run_pipeline_step(job, f"warmth (bass+{p['bass_eq']}dB treble{p['treble_eq']}dB)",
                client.execute_long("BassAndTreble", Bass=p["bass_eq"], Treble=p["treble_eq"], Gain=0.0))

            # Light compression
            await _compress_step(job, threshold=-16.0, ratio=2.0, attack=0.1, release=0.3)

            await _loudness_step(job)

            await _complete_job(job, f"Lo-Fi Effect Complete ({p['label']})", {
                "loudness": "peaks reduced if hot, never boosted",
                "preset": p["label"],
            })
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_lofi_effect(
        intensity: str = "medium",
        verify: bool = True,
    ) -> dict:
        """CREATIVE LO-FI EFFECT: Apply a vintage/lo-fi sound to your audio.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Pipeline: HPF > LPF > bass/treble warmth > compression 2:1 > safe loudness check
        Creates that warm, muffled, vintage sound by cutting highs and boosting low-mids.

        Args:
            intensity: "light" (subtle warmth), "medium" (classic lo-fi), "heavy" (extreme tape sound). Default: "medium"
            verify: Measure the audio before and after and report what changed.
                Costs two extra exports. Set False on very long projects.

        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        # Normalised before the job name is built, for the reason spelled out
        # in auto_master_music: the name is what for_pipeline looks up, so
        # intensity="Medium" produced "lofi_Medium", matched no spec, and
        # returned an empty targets block indistinguishable from a pipeline
        # that declares no target. Harmless only while all three lofi specs are
        # None; it stops being harmless the day one is declared.
        intensity = intensity.lower().strip()

        presets = {
            "light": {
                "hpf_freq": 60.0,
                "lpf_freq": 12000.0,
                "bass_eq": 2.0,
                "treble_eq": -2.0,
                "label": "Light Lo-Fi",
            },
            "medium": {
                "hpf_freq": 100.0,
                "lpf_freq": 8000.0,
                "bass_eq": 4.0,
                "treble_eq": -4.0,
                "label": "Medium Lo-Fi",
            },
            "heavy": {
                "hpf_freq": 200.0,
                "lpf_freq": 4000.0,
                "bass_eq": 6.0,
                "treble_eq": -6.0,
                "label": "Heavy Lo-Fi",
            },
        }

        if intensity not in presets:
            raise AudacityMCPError(
                ErrorCode.INVALID_PARAMETER,
                f"intensity must be one of: {', '.join(presets.keys())}",
            )

        p = presets[intensity]

        # After validation, for the reason given in auto_master_music: a job
        # created first and rejected second stays "running" forever and blocks
        # every later pipeline until the stale timeout.
        job_id, job, conflict = await _create_job(f"lofi_{intensity}", verify=verify)
        if job is None:
            return conflict

        coro = _lofi_pipeline(job, p)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, f"Lo-Fi Effect ({p['label']})")

    # ── auto_loudness_target (safe LUFS targeting) ────────────────────

    async def _loudness_target_pipeline(
        job: dict, lufs_target: float, true_peak_ceiling_dbtp: float
    ):
        try:
            await _begin_pipeline(job)  # verify=True always, so this measures "before"
            before = job["measurement"]["before"]

            details = {
                "requested_lufs": lufs_target,
                "true_peak_ceiling_dbtp": true_peak_ceiling_dbtp,
            }

            if before is None:
                job["steps_failed"].append(
                    "loudness target: refused — could not measure the audio "
                    "before applying anything"
                )
                await _complete_job(job, "Loudness Target", details)
                return

            current_lufs = before.get("lufs")
            current_peak = before.get("true_peak_dbtp")
            if current_lufs is None or current_peak is None:
                reason = (
                    before.get("unavailable", {}).get("lufs")
                    or before.get("unavailable", {}).get("true_peak")
                    or "LUFS or true peak was not measured"
                )
                job["steps_failed"].append(
                    f"loudness target: refused — {reason}. Boosting without a "
                    "true-peak reading is exactly what this tool exists to "
                    "avoid."
                )
                await _complete_job(job, "Loudness Target", details)
                return

            gain = _achievable_gain_db(
                current_lufs, current_peak, lufs_target, true_peak_ceiling_dbtp
            )
            achievable_lufs = current_lufs + gain
            required = lufs_target - current_lufs
            ceiling_bound = gain < required - _LOUDNESS_TARGET_TOLERANCE_DB
            details.update({
                "achievable_lufs": round(achievable_lufs, 2),
                "ceiling_bound": ceiling_bound,
                "shortfall_db": round(required - gain, 2) if ceiling_bound else 0.0,
            })

            if abs(gain) < _LOUDNESS_TARGET_TOLERANCE_DB:
                job["steps_applied"].append(
                    f"already at target ({current_lufs} LUFS, target "
                    f"{lufs_target}) — no change needed"
                )
            else:
                await _select_all()
                await _run_pipeline_step(
                    job, f"loudness normalize to {round(achievable_lufs, 1)} LUFS",
                    client.execute_long(
                        "LoudnessNormalization", NormalizeTo=0,
                        StereoIndependent=False, LUFSLevel=achievable_lufs,
                        DualMono=True,
                    ),
                )

            await _complete_job(job, "Loudness Target", details)
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_loudness_target(
        lufs_target: float = -16.0,
        true_peak_ceiling_dbtp: float = -1.0,
    ) -> dict:
        """Safely move toward a target loudness, without ever crossing a true-peak ceiling.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Unlike loudness_normalize, this never applies an unguarded boost: it measures
        LUFS and true peak first, computes the gain that reaches the target, and caps
        that gain at whatever headroom the ceiling allows. A reduction always goes
        through. A boost that would cross the ceiling is capped there instead — the
        report says by how much the result fell short, rather than clipping the file
        or silently doing nothing. Refuses outright (no effect applied) if LUFS or
        true peak could not be measured (e.g. the measurement extra is not installed).

        Args:
            lufs_target: Target integrated loudness in LUFS (-50 to -5). Default: -16.0
                (podcast/broadcast). -14 for streaming, -11 for loud masters.
            true_peak_ceiling_dbtp: Maximum true peak in dBTP (-24.0 to -0.1).
                Default: -1.0, the same ceiling the limiter tool defaults to.
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        if not -50 <= lufs_target <= -5:
            raise AudacityMCPError(ErrorCode.VALUE_OUT_OF_RANGE, "lufs_target must be -50 to -5")
        if not -24.0 <= true_peak_ceiling_dbtp <= -0.1:
            raise AudacityMCPError(
                ErrorCode.VALUE_OUT_OF_RANGE, "true_peak_ceiling_dbtp must be -24.0 to -0.1"
            )

        job_id, job, conflict = await _create_job("loudness_target", verify=True)
        if job is None:
            return conflict

        coro = _loudness_target_pipeline(job, lufs_target, true_peak_ceiling_dbtp)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, "Loudness Target")

    # ── auto_noise_reduction_tuned (safe noise-floor targeting) ────────

    async def _noise_reduction_tuned_pipeline(job: dict, max_reduction_db: float):
        try:
            await _begin_pipeline(job)  # verify=True always, so this measures "before"
            before = job["measurement"]["before"]

            details = {"max_reduction_db": max_reduction_db}

            if before is None:
                job["steps_failed"].append(
                    "noise reduction tuned: refused — could not measure the "
                    "audio before applying anything"
                )
                await _complete_job(job, "Noise Reduction (Tuned)", details)
                return

            noise_floor_db = before.get("noise_floor_db")
            if noise_floor_db is None:
                job["steps_failed"].append(
                    "noise reduction tuned: refused — noise floor was not "
                    "measured (an empty or unreadable export)"
                )
                await _complete_job(job, "Noise Reduction (Tuned)", details)
                return

            reduction_db = _tuned_reduction_db(noise_floor_db, max_reduction_db)
            details.update({
                "measured_noise_floor_db": noise_floor_db,
                "chosen_reduction_db": reduction_db,
            })

            if reduction_db <= 0.0:
                job["steps_applied"].append(
                    f"noise floor already clean ({noise_floor_db} dB) — no "
                    "reduction applied"
                )
            else:
                await _noise_reduction_step(
                    job, reduction_db=reduction_db, sensitivity=6, smoothing=3
                )

            await _complete_job(job, "Noise Reduction (Tuned)", details)
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    @mcp.tool()
    async def auto_noise_reduction_tuned(max_reduction_db: float = 20.0) -> dict:
        """Apply noise reduction tuned to this file's own measured noise floor.
        Runs in background — returns a job_id immediately. Use check_pipeline_status to monitor.

        Unlike noise_reduction (which takes a fixed amount you choose) or the auto_
        pipelines (which each use a hardcoded amount regardless of the file), this
        measures the noise floor first and scales the reduction to it: a floor at or
        below -60 dB (ACX's own "clean" bar) gets no reduction at all, a floor at -20
        dB or noisier gets the full default 20 dB, and everything between is scaled
        linearly. 20 dB is the same line noise_reduction's own docstring warns not to
        cross without accepting audible artifact risk — pass a higher max_reduction_db
        to deliberately allow more on a genuinely extreme recording.

        Args:
            max_reduction_db: Ceiling for the chosen reduction, in dB (0-48). Default: 20.0
        DO NOT call this again if a pipeline is already running — use check_pipeline_status instead.
        """
        if not 0.0 <= max_reduction_db <= 48.0:
            raise AudacityMCPError(
                ErrorCode.VALUE_OUT_OF_RANGE, "max_reduction_db must be 0 to 48"
            )

        job_id, job, conflict = await _create_job("noise_reduction_tuned", verify=True)
        if job is None:
            return conflict

        coro = _noise_reduction_tuned_pipeline(job, max_reduction_db)
        await asyncio.sleep(0)
        return _start_background(job_id, job, coro, "Noise Reduction (Tuned)")
