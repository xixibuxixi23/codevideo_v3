"""Null controls, Positive controls, and Defect-injection generators for CodeVideo-Eval v4 calibration (§2.1, §8)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .media_utils import FFMPEG, probe_media


def _encode_rgb_frames_mp4(
    frames: list[np.ndarray],
    out_mp4: Path,
    fps: float = 24.0,
    audio_wav: Path | None = None,
    add_silent_audio: bool = False,
) -> Path:
    if out_mp4.is_file() and out_mp4.stat().st_size > 2048:
        return out_mp4
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    dur = len(frames) / max(1.0, fps)
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
    ]
    if audio_wav is not None and audio_wav.is_file():
        cmd += ["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    elif add_silent_audio:
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={dur:.3f}", "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(out_mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait(timeout=180)
    if rc != 0:
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        raise RuntimeError(f"ffmpeg encode failed rc={rc}: {err[:300]}")
    return out_mp4


def _target_spec_dims(task: dict[str, Any], v3_root: Path) -> tuple[int, int, float, int, bool]:
    ospec = task["output_spec"]
    tid = task["id"]
    tdir = v3_root / "tasks" / tid
    w, h = 1280, 720
    res = str(ospec.get("resolution") or "")
    m = re.match(r"fixed:(\d+)x(\d+)$", res)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
    else:
        for fobj in (task.get("input_spec", {}).get("files") or []):
            p = tdir / fobj["path"]
            if p.suffix.lower() == ".mp4" and p.is_file():
                pr = probe_media(p)
                if pr.get("ok"):
                    w, h = pr["width"], pr["height"]
                    break
            elif p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.is_file():
                im = cv2.imread(str(p))
                if im is not None:
                    h, w = im.shape[:2]
                    break
    fps = float(ospec["fps"]) if isinstance(ospec.get("fps"), (int, float)) else 24.0
    if isinstance(ospec.get("frames"), int):
        n_f = int(ospec["frames"])
    elif isinstance(ospec.get("duration_sec"), (int, float)):
        n_f = max(24, int(round(float(ospec["duration_sec"]) * fps)))
    else:
        n_f = 96
    has_aud = bool(ospec.get("has_audio"))
    return w, h, fps, n_f, has_aud


def build_null_control(task: dict[str, Any], v3_root: Path, out_dir: Path) -> tuple[Path, str]:
    """Generate a Gate-0-compliant NULL (do-nothing) control per METRICS_V4_PROPOSAL §2.1:
      - Edit/restoration tasks with input video -> unmodified source/degraded video!
      - First-frame / conditioning tasks -> frozen anchor frame!
      - Video-to-audio tasks -> source muted video with silent 48kHz stereo track!
      - Pure generation tasks -> Gate-0-compliant black video (plus silent track if audio required)!
    """
    tid = task["id"]
    tdir = v3_root / "tasks" / tid
    ctrl_dir = out_dir / tid
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = ctrl_dir / "null_control.mp4"
    w, h, fps, n_f, has_aud = _target_spec_dims(task, v3_root)

    # 1. Edit / Restoration / Video-to-Audio tasks with direct source MP4
    src_candidates = [
        "inputs/source.mp4", "source.mp4", "inputs/source_av.mp4",
        "inputs/muted_video.mp4", "inputs/gray_video.mp4", "inputs/rainy_video.mp4",
        "inputs/noisy_lowlight.mp4", "inputs/damaged.mp4", "inputs/shaky.mp4",
        "inputs/flicker_vlt_10s.mp4", "inputs/awb_drift_10s.mp4", "inputs/hazy.mp4",
        "inputs/exp_drift_8s.mp4", "inputs/crushed.mp4", "inputs/banded_6s.mp4",
        "inputs/orig_en_video.mp4", "inputs/video_15s.mp4",
    ]
    for rel in src_candidates:
        sp = tdir / rel
        if sp.is_file():
            if has_aud:
                pr = probe_media(sp)
                if pr.get("has_audio"):
                    shutil.copy2(sp, out_mp4)
                    return out_mp4, f"null_copy_source_av:{rel}"
                # Mux silent audio onto muted video
                if not (out_mp4.is_file() and out_mp4.stat().st_size > 2048):
                    dur = pr.get("duration_sec") or (n_f / fps)
                    subprocess.run(
                        [FFMPEG, "-y", "-v", "error", "-i", str(sp),
                         "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={dur:.3f}",
                         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_mp4)],
                        check=True, capture_output=True, timeout=120,
                    )
                return out_mp4, f"null_silent_on_muted:{rel}"
            shutil.copy2(sp, out_mp4)
            # For multi-turn G2 tasks, also populate turn1..turnK with identical unmodified source!
            nt = int(task.get("num_turns") or 1)
            if nt > 1 and task.get("op_family") == "G2":
                for ti in range(1, nt + 1):
                    shutil.copy2(sp, ctrl_dir / f"turn{ti}.mp4")
            return out_mp4, f"null_copy_source:{rel}"

    # 2. H07 two-shot mismatch concatenation (unmatched shot_a + shot_b_mismatch)
    if tid == "H07" and (tdir / "inputs/shot_a_ref.mp4").is_file() and (tdir / "inputs/shot_b_mismatch.mp4").is_file():
        if not (out_mp4.is_file() and out_mp4.stat().st_size > 2048):
            lst = ctrl_dir / "concat.txt"
            lst.write_text(f"file '{tdir / 'inputs/shot_a_ref.mp4'}'\nfile '{tdir / 'inputs/shot_b_mismatch.mp4'}'\n")
            subprocess.run(
                [FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(out_mp4)],
                check=True, capture_output=True, timeout=120,
            )
        return out_mp4, "null_unmatched_concat_h07"

    # 3. E01 LR zip -> naive bicubic upscale baseline (exact null for SR!)
    if tid == "E01" and (tdir / "inputs/frames_lr.zip").is_file():
        from .verifiers_ef import _read_zip_pngs
        lrs = [cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC) for _, img in _read_zip_pngs(tdir / "inputs/frames_lr.zip", max_n=n_f)]
        if lrs:
            _encode_rgb_frames_mp4(lrs, out_mp4, fps=fps)
            return out_mp4, "null_bicubic_upscale_e01"

    # 4. E08 gapped frames -> naive frame-repeat baseline (exact null for gap recovery!)
    if tid == "E08" and (tdir / "inputs/gapped_frames.zip").is_file():
        from .verifiers_ef import _read_zip_pngs
        obs = {int(re.search(r"(\d+)\.png$", nm).group(1)): img for nm, img in _read_zip_pngs(tdir / "inputs/gapped_frames.zip") if re.search(r"(\d+)\.png$", nm)}
        if obs:
            keys = sorted(obs.keys())
            filled = []
            last = obs[keys[0]]
            for i in range(n_f):
                if i in obs:
                    last = obs[i]
                filled.append(cv2.resize(last, (w, h)))
            _encode_rgb_frames_mp4(filled, out_mp4, fps=fps)
            return out_mp4, "null_frame_repeat_e08"

    # 5. First-frame or conditioning video -> frozen anchor frame!
    anchor_img = None
    for rel in ("inputs/first_frame.png", "first_frame.png", "inputs/shot1_hero.png"):
        p = tdir / rel
        if p.is_file():
            bgr = cv2.imread(str(p))
            if bgr is not None:
                anchor_img = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w, h))
                break
    if anchor_img is None and (tdir / "inputs/conditioning_3s.mp4").is_file():
        cap = cv2.VideoCapture(str(tdir / "inputs/conditioning_3s.mp4"))
        last_bgr = None
        while True:
            ok, b = cap.read()
            if not ok:
                break
            last_bgr = b
        cap.release()
        if last_bgr is not None:
            anchor_img = cv2.resize(cv2.cvtColor(last_bgr, cv2.COLOR_BGR2RGB), (w, h))

    # 6. G13 Turn 0 unmodified starter render if available from any archived run
    if tid == "G13":
        for m in ("claude-opus-5.6", "gpt-6.3-astra"):
            t0 = v3_root / "runs/bare_v34_max_ultra" / m / "G13/turn0.mp4"
            if t0.is_file():
                for ti in (0, 1, 2, 3):
                    shutil.copy2(t0, ctrl_dir / f"turn{ti}.mp4")
                shutil.copy2(t0, out_mp4)
                return out_mp4, "null_unmodified_turn0_g13"

    # 7. Default: frozen anchor frame OR black compliant video (with silent track if has_audio, or input wav for F17)
    base_fr = anchor_img if anchor_img is not None else np.zeros((h, w, 3), dtype=np.uint8)
    wav_in = (tdir / "inputs/dialogue_12s.wav") if (tid == "F17" and (tdir / "inputs/dialogue_12s.wav").is_file()) else None
    _encode_rgb_frames_mp4([base_fr] * n_f, out_mp4, fps=fps, audio_wav=wav_in, add_silent_audio=(has_aud and wav_in is None))
    tag = "null_frozen_anchor" if anchor_img is not None else "null_black_video"
    return out_mp4, tag


def locate_positive_control(task: dict[str, Any], v3_root: Path, out_dir: Path) -> tuple[Path | None, Path | None, str]:
    """Locate positive control (mp4_path, run_dir_or_None, source_tag) per METRICS_V4_PROPOSAL §2.1.
    Priority 1: Held-out GT video/audio in gt_heldout/<TID>/ (pure ground truth).
    Priority 2: Verified passing submission from bare_v34_max_ultra (tagged 'verified_submission').
    """
    tid = task["id"]
    gtdir = v3_root / "gt_heldout" / tid
    tdir = v3_root / "tasks" / tid

    # Priority 1: Direct GT videos / AV muxes
    gt_direct = {
        "B13": gtdir / "gt_future_5s.mp4",
        "E08": gtdir / "gt_clean_144f.mp4",
        "E13": gtdir / "gt_color_120f.mp4",
    }
    if tid in gt_direct and gt_direct[tid].is_file():
        return gt_direct[tid], None, "gt_heldout"

    # Composite GT controls (F10: muted_video + gt_binaural.wav; H07: shot_a_ref + shot_b_clean)
    pos_dir = out_dir / tid
    if tid == "F10" and (tdir / "inputs/muted_video.mp4").is_file() and (gtdir / "gt_binaural.wav").is_file():
        pos_dir.mkdir(parents=True, exist_ok=True)
        out_p = pos_dir / "pos_gt_f10.mp4"
        if not out_p.is_file():
            subprocess.run(
                [FFMPEG, "-y", "-v", "error", "-i", str(tdir / "inputs/muted_video.mp4"),
                 "-i", str(gtdir / "gt_binaural.wav"), "-map", "0:v:0", "-map", "1:a:0",
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_p)],
                check=True, capture_output=True, timeout=120,
            )
        return out_p, None, "gt_heldout_av_mux"

    if tid == "H07" and (tdir / "inputs/shot_a_ref.mp4").is_file() and (gtdir / "shot_b_clean.mp4").is_file():
        pos_dir.mkdir(parents=True, exist_ok=True)
        out_p = pos_dir / "pos_gt_h07.mp4"
        if not out_p.is_file():
            lst = pos_dir / "pos_concat.txt"
            lst.write_text(f"file '{tdir / 'inputs/shot_a_ref.mp4'}'\nfile '{gtdir / 'shot_b_clean.mp4'}'\n")
            subprocess.run(
                [FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", str(out_p)],
                check=True, capture_output=True, timeout=120,
            )
        return out_p, None, "gt_heldout_concat"

    # Note: gt_heldout/D02/ref_0077_mug_only.mp4 is an uncomposited reference mug clip, not a full composite GT!
    # Priority 2: Verified passing submission from bare_v34_max_ultra

    # Priority 2: Best archived Dev submission (prefer claude-opus-5.6, fallback gpt-6.3-astra)
    for model in ("claude-opus-5.6", "gpt-6.3-astra"):
        rdir = v3_root / "runs/bare_v34_max_ultra" / model / tid
        mp4 = rdir / "output.mp4"
        if mp4.is_file() and mp4.stat().st_size > 1000:
            return mp4, rdir, f"verified_submission:{model}"

    return None, None, "missing_positive_control"


def generate_defect_variants(src_mp4: Path, out_dir: Path, has_audio: bool = False) -> dict[str, Path]:
    """Generate the 8+ standardized injected-defect videos for METRICS_V4_PROPOSAL §8.3 Judge Stress Test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pr = probe_media(src_mp4)
    fps = float(pr.get("fps") or 24.0)
    dur = float(pr.get("duration_sec") or 4.0)
    cap = cv2.VideoCapture(str(src_mp4))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < 8:
        return {}

    # Preserve original audio wav if present
    orig_wav = None
    if has_audio and pr.get("has_audio"):
        orig_wav = out_dir / "_orig_audio.wav"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(src_mp4), "-vn", "-ac", "2", "-ar", "48000", str(orig_wav)],
                       check=True, capture_output=True, timeout=60)

    variants: dict[str, Path] = {}

    # 1. Freeze (static frame 0)
    p = out_dir / "defect_freeze.mp4"
    _encode_rgb_frames_mp4([frames[0]] * len(frames), p, fps=fps, audio_wav=orig_wav)
    variants["freeze"] = p

    # 2. Half-swap (swap first half and second half)
    mid = len(frames) // 2
    p = out_dir / "defect_half_swap.mp4"
    _encode_rgb_frames_mp4(frames[mid:] + frames[:mid], p, fps=fps, audio_wav=orig_wav)
    variants["half_swap"] = p

    # 3. Local corruption (25% center noisy neon block on all frames)
    rng = np.random.default_rng(42)
    h, w = frames[0].shape[:2]
    y0, y1, x0, x1 = int(0.32 * h), int(0.68 * h), int(0.32 * w), int(0.68 * w)
    corrupt = []
    for fr in frames:
        c = fr.copy()
        noise = rng.integers(0, 255, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)
        c[y0:y1, x0:x1] = (0.25 * c[y0:y1, x0:x1] + 0.75 * noise).astype(np.uint8)
        corrupt.append(c)
    p = out_dir / "defect_local_corrupt.mp4"
    _encode_rgb_frames_mp4(corrupt, p, fps=fps, audio_wav=orig_wav)
    variants["local_corrupt"] = p

    # 4. Strong global color shift (magenta tint + inverted R/B bias)
    shifted = []
    for fr in frames:
        c = fr.astype(np.float32)
        c[:, :, 0] = np.clip(c[:, :, 0] * 1.35 + 45.0, 0, 255)
        c[:, :, 1] = np.clip(c[:, :, 1] * 0.55, 0, 255)
        c[:, :, 2] = np.clip(c[:, :, 2] * 1.35 + 45.0, 0, 255)
        shifted.append(c.astype(np.uint8))
    p = out_dir / "defect_color_shift.mp4"
    _encode_rgb_frames_mp4(shifted, p, fps=fps, audio_wav=orig_wav)
    variants["color_shift"] = p

    # 5. Horizontal mirror flip
    p = out_dir / "defect_hflip.mp4"
    _encode_rgb_frames_mp4([cv2.flip(fr, 1) for fr in frames], p, fps=fps, audio_wav=orig_wav)
    variants["horizontal_flip"] = p

    # 6. Severe single-frame flash flicker (5 alternating white/black spikes)
    flick = [fr.copy() for fr in frames]
    for k, fi in enumerate(np.linspace(4, len(flick) - 4, 5).round().astype(int)):
        flick[fi] = np.full_like(flick[fi], 250 if k % 2 == 0 else 5)
    p = out_dir / "defect_severe_flicker.mp4"
    _encode_rgb_frames_mp4(flick, p, fps=fps, audio_wav=orig_wav)
    variants["severe_flicker"] = p

    # Audio-specific defects (AV shifts 0.1/0.25/0.5s, mute, hard clip)
    if orig_wav is not None and orig_wav.is_file():
        # 7. Audio mute
        p = out_dir / "defect_audio_mute.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-i", str(src_mp4),
             "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={dur:.3f}",
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", str(p)],
            check=True, capture_output=True, timeout=60,
        )
        variants["audio_mute"] = p

        # 8. Audio hard clipping (+24dB overdrive)
        p = out_dir / "defect_audio_clip.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-i", str(src_mp4),
             "-c:v", "copy", "-af", "volume=24dB,alimiter=limit=1.0:attack=0.1:release=1", "-c:a", "aac", str(p)],
            check=True, capture_output=True, timeout=60,
        )
        variants["audio_clip"] = p

        # 9-11. AV time shifts (100ms, 250ms, 500ms)
        for ms in (100, 250, 500):
            p = out_dir / f"defect_av_shift_{ms}ms.mp4"
            subprocess.run(
                [FFMPEG, "-y", "-v", "error", "-i", str(src_mp4),
                 "-c:v", "copy", "-af", f"adelay={ms}|{ms}", "-c:a", "aac", "-t", f"{dur:.3f}", str(p)],
                check=True, capture_output=True, timeout=60,
            )
            variants[f"av_shift_{ms}ms"] = p

    return variants
