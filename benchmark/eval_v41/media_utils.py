"""Streaming video/audio decoding, signal/image metrics, OCR/ASR wrappers, and version-isolated aux lookup."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import signal as sp_signal

RENV_DEFAULT = Path(os.environ.get("CV_RENDER_ENV", "<RENDER_ENV>"))
FFMPEG = str(RENV_DEFAULT / "bin" / "ffmpeg") if (RENV_DEFAULT / "bin" / "ffmpeg").exists() else (shutil.which("ffmpeg") or "ffmpeg")
FFPROBE = str(RENV_DEFAULT / "bin" / "ffprobe") if (RENV_DEFAULT / "bin" / "ffprobe").exists() else (shutil.which("ffprobe") or "ffprobe")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_json(dst: Path, obj: Any) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, dst)


def probe_media(path: Path) -> dict[str, Any]:
    """Exact ffprobe metadata for video & audio streams (counting actual video frames)."""
    if not path.is_file() or path.stat().st_size < 100:
        return {"ok": False, "error": "missing_or_empty"}
    try:
        cmd = [
            FFPROBE, "-v", "error", "-count_frames",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_frames,nb_frames,sample_rate,channels,duration",
            "-of", "json", str(path),
        ]
        out = subprocess.check_output(cmd, text=True, timeout=180)
        data = json.loads(out)
    except Exception as exc:
        return {"ok": False, "error": f"ffprobe_err:{exc}"}

    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        return {"ok": False, "error": "no_video_stream"}

    def _parse_fps(rate_str: str | None) -> float:
        if not rate_str or rate_str in ("0/0", "N/A"):
            return 0.0
        if "/" in rate_str:
            a, b = rate_str.split("/", 1)
            return float(a) / float(b) if float(b) != 0 else 0.0
        return float(rate_str)

    fps = _parse_fps(v_stream.get("avg_frame_rate")) or _parse_fps(v_stream.get("r_frame_rate"))
    nb_frames = int(v_stream.get("nb_read_frames") or v_stream.get("nb_frames") or 0)
    dur = float((data.get("format") or {}).get("duration") or v_stream.get("duration") or (nb_frames / fps if fps > 0 else 0.0))
    return {
        "ok": True,
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": round(fps, 3),
        "nb_frames": nb_frames,
        "duration_sec": round(dur, 4),
        "video_codec": str(v_stream.get("codec_name") or ""),
        "has_audio": a_stream is not None,
        "audio_sample_rate": int(a_stream.get("sample_rate") or 0) if a_stream else 0,
        "audio_channels": int(a_stream.get("channels") or 0) if a_stream else 0,
    }


def decode_video_rgb_indexed(
    mp4_path: Path,
    max_frames: int | None = None,
    extra_indices: list[int] | None = None,
) -> tuple[list[np.ndarray], list[int], float, int]:
    """Decode video frames returning (frames, exact_orig_0based_indices, fps, total_frames).
    Guarantees every frame carries its true source index & timestamp, and always includes extra_indices.
    """
    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    orig_indices: list[int] = []

    if max_frames and total > max_frames > 0:
        picks = set(np.linspace(0, total - 1, max_frames).round().astype(int).tolist())
        for ei in (extra_indices or []):
            if 0 <= ei < total:
                picks.add(int(ei))
        fi = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if fi in picks:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                orig_indices.append(fi)
            fi += 1
        total = max(total, fi)
    else:
        fi = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            orig_indices.append(fi)
            fi += 1
        total = max(total, fi)
    cap.release()

    if not frames and mp4_path.is_file():
        pr = probe_media(mp4_path)
        if pr.get("ok"):
            w, h, fps = int(pr["width"]), int(pr["height"]), float(pr["fps"] or 24.0)
            p = subprocess.run(
                [FFMPEG, "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, timeout=120,
            )
            fbytes = w * h * 3
            n_dec = len(p.stdout) // max(1, fbytes)
            if n_dec > 0:
                total = n_dec
                arr = np.frombuffer(p.stdout[: n_dec * fbytes], dtype=np.uint8).reshape(n_dec, h, w, 3)
                if max_frames and n_dec > max_frames > 0:
                    picks_s = set(np.linspace(0, n_dec - 1, max_frames).round().astype(int).tolist())
                    for ei in (extra_indices or []):
                        if 0 <= ei < n_dec:
                            picks_s.add(int(ei))
                    orig_indices = sorted(picks_s)
                    frames = [arr[i].copy() for i in orig_indices]
                else:
                    orig_indices = list(range(n_dec))
                    frames = [arr[i].copy() for i in orig_indices]
    return frames, orig_indices, fps, total


def decode_video_rgb(mp4_path: Path, max_frames: int | None = None, step: int = 1) -> tuple[list[np.ndarray], float]:
    """Decode video frames to RGB uint8 with optional uniform subsampling (constant-memory safe)."""
    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    if max_frames and total > max_frames > 0:
        idxs = set(np.linspace(0, total - 1, max_frames).round().astype(int).tolist())
        fi = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if fi in idxs:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            fi += 1
    else:
        fi = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if step <= 1 or (fi % step == 0):
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            fi += 1
    cap.release()
    if not frames and mp4_path.is_file():
        pr = probe_media(mp4_path)
        if pr.get("ok"):
            w, h, fps = int(pr["width"]), int(pr["height"]), float(pr["fps"] or 24.0)
            p = subprocess.run(
                [FFMPEG, "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, timeout=120,
            )
            fbytes = w * h * 3
            n_dec = len(p.stdout) // max(1, fbytes)
            if n_dec > 0:
                arr = np.frombuffer(p.stdout[: n_dec * fbytes], dtype=np.uint8).reshape(n_dec, h, w, 3)
                if max_frames and n_dec > max_frames > 0:
                    picks = np.linspace(0, n_dec - 1, max_frames).round().astype(int).tolist()
                    frames = [arr[i].copy() for i in picks]
                else:
                    frames = [arr[i].copy() for i in range(0, n_dec, max(1, step))]
    return frames, fps


def read_video_indices(mp4_path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    """Read specific 0-based frame indices sequentially in one pass (avoids cv2 seek inaccuracy)."""
    want = sorted(set(i for i in indices if i >= 0))
    if not want:
        return {}
    max_i = want[-1]
    want_set = set(want)
    cap = cv2.VideoCapture(str(mp4_path))
    out: dict[int, np.ndarray] = {}
    fi = 0
    while fi <= max_i:
        ok, bgr = cap.read()
        if not ok:
            break
        if fi in want_set:
            out[fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fi += 1
    cap.release()
    return out


def psnr_rgb(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse)


def psnr_y(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    if a_rgb.shape != b_rgb.shape:
        b_rgb = cv2.resize(b_rgb, (a_rgb.shape[1], a_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    ya = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
    yb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
    mse = float(np.mean((ya - yb) ** 2))
    return 60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse)


def ssim_gray(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    if a_rgb.shape != b_rgb.shape:
        b_rgb = cv2.resize(b_rgb, (a_rgb.shape[1], a_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    ga = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    c1, c2 = 6.5025, 58.5225
    mu1 = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gb, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-6)))


def lab_delta_e(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    if a_rgb.shape != b_rgb.shape:
        b_rgb = cv2.resize(b_rgb, (a_rgb.shape[1], a_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    la = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = (la[:, :, 0] - lb[:, :, 0]) * (100.0 / 255.0)
    da = la[:, :, 1] - lb[:, :, 1]
    db = la[:, :, 2] - lb[:, :, 2]
    return float(np.mean(np.sqrt(dl * dl + da * da + db * db)))


def ciede2000_rgb(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    """True CIEDE2000 perceptual color difference (Sharma et al. 2005) on RGB uint8 images."""
    if a_rgb.shape != b_rgb.shape:
        b_rgb = cv2.resize(b_rgb, (a_rgb.shape[1], a_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    # Downsample mildly if > 640px for fast exact vectorized evaluation
    if a_rgb.shape[1] > 640:
        a_rgb = cv2.resize(a_rgb, (640, int(a_rgb.shape[0] * 640 / a_rgb.shape[1])), interpolation=cv2.INTER_AREA)
        b_rgb = cv2.resize(b_rgb, (a_rgb.shape[1], a_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    la = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    lb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    L1, a1, b1 = la[:, :, 0] * (100.0 / 255.0), la[:, :, 1] - 128.0, la[:, :, 2] - 128.0
    L2, a2, b2 = lb[:, :, 0] * (100.0 / 255.0), lb[:, :, 1] - 128.0, lb[:, :, 2] - 128.0
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7 + 1e-12)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dhp = np.where(C1p * C2p == 0.0, 0.0, np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0)))
    dHp = 2.0 * np.sqrt(np.maximum(0.0, C1p * C2p)) * np.sin(np.radians(0.5 * dhp))
    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hbp = np.where(C1p * C2p == 0.0, hsum, np.where(np.abs(h1p - h2p) <= 180.0, 0.5 * hsum, np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0))))
    T = (1.0 - 0.17 * np.cos(np.radians(hbp - 30.0)) + 0.24 * np.cos(np.radians(2.0 * hbp))
         + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0)) - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0)))
    dtheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    Cbp7 = Cbp ** 7
    RC = 2.0 * np.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7 + 1e-12))
    SL = 1.0 + (0.015 * ((Lbp - 50.0) ** 2)) / np.sqrt(20.0 + ((Lbp - 50.0) ** 2))
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    de00 = np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))
    return float(np.mean(de00))


def streaming_video_psnr_ssim(
    cand_mp4: Path,
    ref_mp4: Path,
    step: int = 1,
    mask_fn: Any = None,
    y_only: bool = False,
) -> dict[str, float]:
    """Stream-decode cand and ref in lockstep and compute mean PSNR, SSIM, and Lab deltaE."""
    c1 = cv2.VideoCapture(str(cand_mp4))
    c2 = cv2.VideoCapture(str(ref_mp4))
    psnrs, ssims, des = [], [], []
    fi = 0
    while True:
        ok1, b1 = c1.read()
        ok2, b2 = c2.read()
        if not ok1 or not ok2:
            break
        if fi % max(1, step) == 0:
            r1 = cv2.cvtColor(b1, cv2.COLOR_BGR2RGB)
            r2 = cv2.cvtColor(b2, cv2.COLOR_BGR2RGB)
            if r1.shape != r2.shape:
                r2 = cv2.resize(r2, (r1.shape[1], r1.shape[0]), interpolation=cv2.INTER_AREA)
            if mask_fn is not None:
                m = mask_fn(fi, r1.shape[:2])
                if m is not None and np.any(m):
                    if y_only:
                        y1 = cv2.cvtColor(r1, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
                        y2 = cv2.cvtColor(r2, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
                        mse = float(np.mean((y1[m] - y2[m]) ** 2))
                    else:
                        mse = float(np.mean((r1[m].astype(np.float32) - r2[m].astype(np.float32)) ** 2))
                    psnrs.append(60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse))
                    # bounding box SSIM on masked patch
                    ys, xs = np.where(m)
                    if len(ys) > 16:
                        y0, y1b, x0, x1b = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                        if (y1b - y0) >= 12 and (x1b - x0) >= 12:
                            ssims.append(ssim_gray(r1[y0:y1b, x0:x1b], r2[y0:y1b, x0:x1b]))
            else:
                psnrs.append(psnr_y(r1, r2) if y_only else psnr_rgb(r1, r2))
                ssims.append(ssim_gray(r1, r2))
                des.append(lab_delta_e(r1, r2))
        fi += 1
    c1.release()
    c2.release()
    return {
        "n_frames": len(psnrs),
        "psnr_db": float(np.mean(psnrs)) if psnrs else 0.0,
        "ssim": float(np.mean(ssims)) if ssims else 0.0,
        "delta_e": float(np.mean(des)) if des else 0.0,
    }


def extract_audio_stereo(media_path: Path, sr: int = 48000) -> tuple[np.ndarray | None, int]:
    """Decode audio to float32 stereo array shape (N, 2) at sr Hz."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_p = Path(tf.name)
    try:
        p = subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-i", str(media_path), "-vn", "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", str(wav_p)],
            capture_output=True, timeout=60,
        )
        if p.returncode != 0 or not wav_p.is_file() or wav_p.stat().st_size < 100:
            return None, sr
        with wave.open(str(wav_p), "rb") as wf:
            nch = wf.getnchannels()
            nfr = wf.getnframes()
            raw = wf.readframes(nfr)
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if nch == 2:
            return arr.reshape(-1, 2), sr
        return np.stack([arr, arr], axis=-1), sr
    except Exception:
        return None, sr
    finally:
        wav_p.unlink(missing_ok=True)


def extract_audio_mono(media_path: Path, sr: int = 48000) -> np.ndarray | None:
    st, _ = extract_audio_stereo(media_path, sr=sr)
    if st is None or len(st) == 0:
        return None
    return np.mean(st, axis=1)


def measure_ebur128(mp4_path: Path) -> tuple[float | None, float | None]:
    try:
        p = subprocess.run(
            [FFMPEG, "-nostats", "-i", str(mp4_path), "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60,
        )
        txt = p.stderr
        m_i = re.findall(r"I:\s*([-\d.]+)\s*LUFS", txt)
        m_tp = re.findall(r"Peak:\s*([-\d.]+)\s*dBFS", txt)
        lufs = float(m_i[-1]) if m_i else None
        tp = float(m_tp[-1]) if m_tp else None
        return lufs, tp
    except Exception:
        return None, None


def detect_audio_onsets(y: np.ndarray, sr: int = 48000, min_gap_s: float = 0.18, rel_prom: float = 0.18) -> list[float]:
    hop = int(0.010 * sr)
    win = int(0.025 * sr)
    if y is None or len(y) < win * 3:
        return []
    n_hops = (len(y) - win) // hop
    env = np.array([float(np.sqrt(np.mean(y[i * hop: i * hop + win] ** 2))) for i in range(n_hops)], dtype=np.float32)
    onset_flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
    pk_max = float(np.max(onset_flux)) if len(onset_flux) else 0.0
    if pk_max < 1e-4:
        return []
    min_dist = max(1, int(min_gap_s / 0.010))
    peaks, _ = sp_signal.find_peaks(onset_flux, height=pk_max * rel_prom, distance=min_dist, prominence=pk_max * (rel_prom * 0.65))
    return [round(float(p * 0.010), 3) for p in peaks]


def onset_f1(gt_onsets: list[float], cand_onsets: list[float], tol_s: float = 0.065) -> tuple[float, int, float, float]:
    if not gt_onsets:
        return (1.0 if not cand_onsets else 0.0), 0, 0.0, 0.0
    used: set[int] = set()
    tp = 0
    for g in gt_onsets:
        best = min(((abs(c - g), idx) for idx, c in enumerate(cand_onsets) if idx not in used), default=(999.0, -1))
        if best[0] <= tol_s:
            tp += 1
            used.add(best[1])
    prec = tp / max(1, len(cand_onsets))
    rec = tp / max(1, len(gt_onsets))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1, tp, prec, rec


def find_aux_file(
    run_dir: Path | None,
    filename: str,
    mp4_path: Path | None = None,
    strict_version_isolation: bool = False,
) -> bytes | None:
    """Locate auxiliary deliverable file (with optional strict P0-5 version isolation)."""
    search_paths: list[Path] = []
    if mp4_path is not None:
        search_paths.append(mp4_path.parent / filename)
        search_paths.append(mp4_path.parent / "aux_deliverables" / filename)
    if run_dir is not None and not strict_version_isolation:
        search_paths.extend([run_dir / "aux_deliverables" / filename, run_dir / filename])
    for cand in search_paths:
        if cand.is_file():
            return cand.read_bytes()
    if run_dir is not None and not strict_version_isolation:
        ct = run_dir / "code.tar.gz"
        if ct.is_file():
            try:
                with tarfile.open(ct, "r:gz") as tf:
                    for m in tf.getmembers():
                        if m.isfile() and (m.name == filename or Path(m.name).name == filename):
                            f = tf.extractfile(m)
                            if f:
                                return f.read()
            except Exception:
                pass
    return None


def read_code_sources(run_dir: Path | None) -> dict[str, str]:
    """Read submitted .py/.js/.mjs/.glsl source files from code.tar.gz or run_dir."""
    sources: dict[str, str] = {}
    if run_dir is None:
        return sources
    ct = run_dir / "code.tar.gz"
    if ct.is_file():
        try:
            with tarfile.open(ct, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.endswith((".py", ".js", ".mjs", ".ts", ".glsl", ".frag", ".vert")):
                        f = tf.extractfile(m)
                        if f:
                            sources[m.name] = f.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
    return sources


def decode_video_rgb_cached(
    ctx: dict[str, Any],
    mp4_path: Path,
    max_frames: int | None = None,
    step: int = 1,
) -> tuple[list[np.ndarray], float]:
    """Per-task memoized decode so multi-clause verifiers never decode the same source/GT MP4 repeatedly."""
    cache = ctx.setdefault("_vid_decode_cache", {})
    key = (str(mp4_path), max_frames, step)
    if key not in cache:
        cache[key] = decode_video_rgb(mp4_path, max_frames=max_frames, step=step)
    return cache[key]


def get_rapidocr(shared_cache: dict[str, Any] | None = None):
    if shared_cache is not None and "_rapidocr" in shared_cache:
        return shared_cache["_rapidocr"]
    try:
        import onnxruntime as ort  # type: ignore
        ort.set_default_logger_severity(3)
    except Exception:
        pass
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        try:
            ocr = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)
        except TypeError:
            ocr = RapidOCR()
    except Exception:
        ocr = None
    if shared_cache is not None:
        shared_cache["_rapidocr"] = ocr
    return ocr


def ocr_image_texts(rgb: np.ndarray, shared_cache: dict[str, Any] | None = None) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Return list of (text, (x0_frac, y0_frac, x1_frac, y1_frac)) via RapidOCR if installed."""
    ocr = get_rapidocr(shared_cache)
    if ocr is None:
        return []
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    res, _ = ocr(bgr)
    out = []
    if res:
        for item in res:
            box, txt = item[0], str(item[1])
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            out.append((txt, (min(xs) / max(1, w), min(ys) / max(1, h), max(xs) / max(1, w), max(ys) / max(1, h))))
    return out
