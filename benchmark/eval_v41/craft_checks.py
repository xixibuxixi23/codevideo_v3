"""Universal Craft Checks (METRICS_V4_PROPOSAL §2.3) — core guard requirement on all 162 tasks.

Grouped under a single requirement budget W_CRAFT = 2.0 (split equally across applicable checks)
so every task has a well-defined Guard score P in [0, 1] and static/black/flickering/clipped
outputs are cleanly penalized without inflating P.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .media_utils import extract_audio_mono, measure_ebur128
from .schema import CheckResult, ramp_higher_better, ramp_lower_better

# Tasks whose prompt expects legitimate hard shot cuts (cut-invariant flicker detector allows these)
EXPECTED_CUT_ALLOWANCE = {
    "A14": 4, "A15": 4, "A16": 4,
    "B09": 4, "B12": 3,
    "D16": 4,
    "G01": 2, "G02": 2, "G03": 2, "G04": 2, "G05": 2, "G06": 2,
    "H01": 2, "H03": 3, "H04": 6, "H05": 16, "H07": 2,
    "H12": 12, "H16": 12, "H17": 30, "H18": 40,
}

# Tasks whose prompt intentionally contains dramatic silence or speech pause windows
SILENCE_ALLOWED_TASKS = {"F13", "F14", "F15", "F17", "H18"}


def evaluate_universal_craft_checks(
    task: dict[str, Any],
    mp4_path: Path,
    frames_rgb: list[np.ndarray],
    fps: float,
) -> dict[str, CheckResult]:
    """Run P-channel Universal Craft Checks (core guards, req_group='CRAFT')."""
    tid = task["id"]
    has_audio = bool((task.get("output_spec") or {}).get("has_audio"))
    out: dict[str, CheckResult] = {}

    # ------------------------------------------------------------------
    # 1. CRAFT_NOT_FROZEN: rejects black screens, static images, frozen renders
    # ------------------------------------------------------------------
    if len(frames_rgb) < 4:
        out["CRAFT_NOT_FROZEN"] = CheckResult(
            cid="CRAFT_NOT_FROZEN", role="guard", level="core", channel="P", req_group="CRAFT",
            z=0.0, declared_tier="L1_Directly_Verifiable", actual_backend="craft_not_frozen_p",
            metrics={"n_frames": len(frames_rgb)}, note="fewer than 4 decoded frames",
        )
    else:
        # Spatial content check (reject blank/black/constant canvas)
        sample_stds = [float(np.std(frames_rgb[i])) for i in np.linspace(0, len(frames_rgb) - 1, min(12, len(frames_rgb))).round().astype(int)]
        p90_std = float(np.percentile(sample_stds, 90))
        diffs = [
            float(np.mean(np.abs(frames_rgb[i].astype(np.float32) - frames_rgb[i - 1].astype(np.float32))))
            for i in range(1, len(frames_rgb))
        ]
        # Dynamic span across video (defeats tiny 1-pixel noise or 1-frame twitch)
        q_idxs = np.linspace(0, len(frames_rgb) - 1, min(8, len(frames_rgb))).round().astype(int)
        span_diffs = [
            float(np.mean(np.abs(frames_rgb[q_idxs[k]].astype(np.float32) - frames_rgb[q_idxs[0]].astype(np.float32))))
            for k in range(1, len(q_idxs))
        ]
        max_span = max(span_diffs) if span_diffs else 0.0
        frozen_frac = sum(1 for d in diffs if d < 0.03) / max(1, len(diffs))
        max_frozen_allowed = 0.72 if tid == "A17" else 0.78  # A17 stop-motion on-twos holds ~50% of pairs

        if p90_std < 2.0:
            z_nf = 0.0
            note_nf = f"blank_or_constant_frame(p90_std={p90_std:.2f})"
        elif max_span < 0.25 or frozen_frac > max_frozen_allowed:
            z_nf = 0.0
            note_nf = f"frozen_video(max_span={max_span:.3f},frozen_frac={frozen_frac:.2f})"
        else:
            z_nf = 1.0
            note_nf = f"active(p90_std={p90_std:.1f},max_span={max_span:.2f},frozen_frac={frozen_frac:.2f})"

        out["CRAFT_NOT_FROZEN"] = CheckResult(
            cid="CRAFT_NOT_FROZEN", role="guard", level="core", channel="P", req_group="CRAFT",
            z=z_nf, declared_tier="L1_Directly_Verifiable", actual_backend="craft_not_frozen_p",
            metrics={"p90_std": round(p90_std, 2), "max_span": round(max_span, 3), "frozen_frac": round(frozen_frac, 3)},
            note=note_nf,
        )

    # ------------------------------------------------------------------
    # 2. CRAFT_NO_SEVERE_FLICKER: cut-invariant single-frame spike/flicker detector
    #    A true flicker spike at frame i has large d(i-1,i) AND d(i,i+1), while d(i-1,i+1) is small!
    #    A legitimate hard cut has large d(i-1,i) AND large d(i-1,i+1), while d(i,i+1) is small!
    # ------------------------------------------------------------------
    if len(frames_rgb) >= 6:
        adj_diffs = [
            float(np.mean(np.abs(frames_rgb[i].astype(np.float32) - frames_rgb[i - 1].astype(np.float32))))
            for i in range(1, len(frames_rgb))
        ]
        med_adj = float(np.median(adj_diffs))
        spike_scores = []
        spike_frames = []
        for i in range(1, len(frames_rgb) - 1):
            d_prev = adj_diffs[i - 1]
            d_next = adj_diffs[i]
            d_skip = float(np.mean(np.abs(frames_rgb[i + 1].astype(np.float32) - frames_rgb[i - 1].astype(np.float32))))
            # Isolated spike excess over skip-frame continuity
            spike = min(d_prev, d_next) - max(1.5 * d_skip, 4.0)
            spike_scores.append(spike)
            # Flag severe isolated frame flash/corruption (allow F05 single lightning flash!)
            thresh = max(18.0, 5.0 * max(med_adj, 1.0))
            if spike > thresh and min(d_prev, d_next) > 22.0:
                spike_frames.append((i, round(spike, 2)))

        # Allow 1 genuine flash event on F05 (lightning flash) and 2 on heavy-cut reels
        max_spikes_allowed = 2 if tid == "F05" else 0
        n_spikes = len(spike_frames)
        # Also detect global luminance oscillation (alternating up-down flicker > 12 gray levels)
        y_means = [float(np.mean(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY))) for fr in frames_rgb]
        y_d1 = np.diff(y_means)
        # Alternating sign changes with large amplitude
        alt_big = sum(
            1 for k in range(1, len(y_d1))
            if (y_d1[k] * y_d1[k - 1] < 0) and min(abs(y_d1[k]), abs(y_d1[k - 1])) > 10.0
        )
        alt_frac = alt_big / max(1, len(y_d1) - 1)

        passed_fl = (n_spikes <= max_spikes_allowed) and (alt_frac < 0.15)
        max_sp = max(spike_scores) if spike_scores else 0.0
        out["CRAFT_NO_SEVERE_FLICKER"] = CheckResult(
            cid="CRAFT_NO_SEVERE_FLICKER", role="guard", level="core", channel="P", req_group="CRAFT",
            z=1.0 if passed_fl else 0.0,
            declared_tier="L1_Directly_Verifiable", actual_backend="craft_no_severe_flicker_p",
            metrics={
                "n_isolated_spikes": n_spikes,
                "spike_frames": spike_frames[:5],
                "max_spike_excess": round(max_sp, 2),
                "alt_luma_flicker_frac": round(alt_frac, 3),
                "med_adj_diff": round(med_adj, 2),
            },
            note=f"spikes={n_spikes}(allow<={max_spikes_allowed}),alt_luma_frac={alt_frac:.3f}",
        )
    else:
        out["CRAFT_NO_SEVERE_FLICKER"] = CheckResult(
            cid="CRAFT_NO_SEVERE_FLICKER", role="guard", level="core", channel="P", req_group="CRAFT",
            z=0.0, declared_tier="L1_Directly_Verifiable", actual_backend="craft_no_severe_flicker_p",
            metrics={}, note="too_few_frames",
        )

    # ------------------------------------------------------------------
    # 3. CRAFT_AUDIO_CLEAN (only for audio-bearing tasks, 26/162)
    # ------------------------------------------------------------------
    if has_audio:
        y = extract_audio_mono(mp4_path, sr=48000)
        if y is None or len(y) < 4800:
            out["CRAFT_AUDIO_CLEAN"] = CheckResult(
                cid="CRAFT_AUDIO_CLEAN", role="guard", level="core", channel="P", req_group="CRAFT",
                z=0.0, declared_tier="L1_Directly_Verifiable", actual_backend="craft_audio_clean_p",
                metrics={"decoded": False}, note="audio_decode_failed_or_empty",
            )
        else:
            rms = float(np.sqrt(np.mean(y ** 2)))
            rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
            clip_frac = float(np.mean(np.abs(y) >= 0.995))
            lufs, tp = measure_ebur128(mp4_path)
            non_silent = rms_dbfs > -55.0
            # Allow modest AAC inter-sample true peak up to +1.5 dBTP when zero hard sample clipping occurs
            non_clipping = (clip_frac < 0.01) and (tp is None or tp <= 1.5)
            ok_aud = non_silent and non_clipping
            out["CRAFT_AUDIO_CLEAN"] = CheckResult(
                cid="CRAFT_AUDIO_CLEAN", role="guard", level="core", channel="P", req_group="CRAFT",
                z=1.0 if ok_aud else 0.0,
                declared_tier="L1_Directly_Verifiable", actual_backend="craft_audio_clean_p",
                metrics={
                    "rms_dbfs": round(rms_dbfs, 2),
                    "clip_frac": round(clip_frac, 5),
                    "lufs": lufs,
                    "true_peak_dbtp": tp,
                },
                note=f"rms={rms_dbfs:.1f}dBFS,clip={clip_frac:.4f},tp={tp}",
            )

    return out
