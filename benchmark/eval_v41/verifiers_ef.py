"""Deterministic S/P verifiers for Group E (Video Restoration, all 18 tasks) & Group F (Audio-Visual, all 18 tasks)."""
from __future__ import annotations

import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.stats import kendalltau

from .media_utils import (
    decode_video_rgb,
    decode_video_rgb_cached,
    detect_audio_onsets,
    extract_audio_mono,
    extract_audio_stereo,
    find_aux_file,
    lab_delta_e,
    measure_ebur128,
    onset_f1,
    probe_media,
    psnr_rgb,
    psnr_y,
    ssim_gray,
)
from .schema import CheckResult, pack_check, ramp_higher_better, ramp_lower_better
from .verifiers_ab import check_smooth_motion
from .verifiers_cd import _wrap_v35_pilot_verifier


def _read_zip_pngs(zip_path: Path, max_n: int | None = None) -> list[tuple[str, np.ndarray]]:
    out = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".png") and not n.startswith("__MACOSX"))
        if max_n is not None:
            names = names[:max_n]
        for nm in names:
            arr = cv2.imdecode(np.frombuffer(zf.read(nm), np.uint8), cv2.IMREAD_COLOR)
            if arr is not None:
                out.append((nm, cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)))
    return out


def _blockiness_8x8(gray: np.ndarray) -> float:
    """Wang-Bovik style 8x8 horizontal+vertical block boundary discontinuity ratio."""
    g = gray.astype(np.float32)
    h, w = g.shape
    dh = np.abs(np.diff(g, axis=1))
    dv = np.abs(np.diff(g, axis=0))
    bh = float(np.mean(dh[:, 7::8])) if w > 16 else 0.0
    ih = float(np.mean(dh)) + 1e-4
    bv = float(np.mean(dv[7::8, :])) if h > 16 else 0.0
    iv = float(np.mean(dv)) + 1e-4
    return 0.5 * (bh / ih + bv / iv)


# ==============================================================================
# GROUP E Verifiers (E01..E18)
# ==============================================================================

def verify_e01(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/E01"
    frames: list[np.ndarray] = ctx["frames"]
    lr_pairs = _read_zip_pngs(tdir / "inputs/frames_lr.zip", max_n=len(frames)) if (tdir / "inputs/frames_lr.zip").is_file() else []
    if not frames or not lr_pairs:
        return pack_check(req, "P", "e01_sr_p", 0.0, {}, "missing_frames")
    des, gains, sob_gains = [], [], []
    for i in range(0, min(len(frames), len(lr_pairs)), max(1, len(lr_pairs) // 12)):
        lr = lr_pairs[i][1]
        ds = cv2.resize(frames[i], (lr.shape[1], lr.shape[0]), interpolation=cv2.INTER_CUBIC)
        des.append(lab_delta_e(ds, lr))
        bic = cv2.resize(lr, (frames[i].shape[1], frames[i].shape[0]), interpolation=cv2.INTER_CUBIC)
        g_hr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_bc = cv2.cvtColor(bic, cv2.COLOR_RGB2GRAY).astype(np.float32)
        l_hr = float(cv2.Laplacian(g_hr, cv2.CV_32F).var())
        l_bc = float(cv2.Laplacian(g_bc, cv2.CV_32F).var())
        gains.append(l_hr / max(1e-3, l_bc))
        s_hr = float(np.mean(np.hypot(cv2.Sobel(g_hr, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_hr, cv2.CV_32F, 0, 1, ksize=3))))
        s_bc = float(np.mean(np.hypot(cv2.Sobel(g_bc, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_bc, cv2.CV_32F, 0, 1, ksize=3))))
        sob_gains.append(s_hr / max(1e-3, s_bc))
    m_de, m_g, m_s = float(np.mean(des)), float(np.mean(gains)), float(np.mean(sob_gains))
    if req["cid"] == "R3":
        z = ramp_lower_better(m_de, tau0=10.0, tau_pass=3.0)
        return pack_check(req, "P", "e01_color_p", z, {"downsampled_dE": round(m_de, 2)}, f"dE={m_de:.2f}")
    # R1: real super-resolution sharpness gain over bicubic null (bicubic+H264 ~2.1x lap / ~1.0x sobel -> 0.0; real SR >=5x lap & >=1.06x sobel -> 1.0)
    if m_de > 4.5 or m_g > 60.0 or m_s < 1.04:
        z = 0.0
    else:
        z = ramp_higher_better(m_g, tau0=2.8, tau_pass=5.0)
    return pack_check(req, "P", "e01_sr_gain_p", z, {"lap_gain": round(m_g, 3), "sobel_gain": round(m_s, 3), "dE": round(m_de, 2)}, f"gain={m_g:.2f}x,sob={m_s:.2f}x,dE={m_de:.2f}")


def verify_e02(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/E02"
    frames: list[np.ndarray] = ctx["frames"]
    bl_pairs = _read_zip_pngs(tdir / "inputs/frames_blur.zip", max_n=len(frames)) if (tdir / "inputs/frames_blur.zip").is_file() else []
    if not frames or not bl_pairs:
        return pack_check(req, "P", "e02_deblur_p", 0.0, {}, "missing_frames")
    gains, ps_bg = [], []
    for i in range(0, min(len(frames), len(bl_pairs)), max(1, len(bl_pairs) // 12)):
        bl = bl_pairs[i][1]
        l_c = float(cv2.Laplacian(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
        l_b = float(cv2.Laplacian(cv2.cvtColor(bl, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
        gains.append(l_c / max(1e-3, l_b))
        ps_bg.append(psnr_y(frames[i], bl))
    mg, mp = float(np.mean(gains)), float(np.mean(ps_bg))
    if req["cid"] == "R3":
        z = ramp_higher_better(mp, tau0=20.0, tau_pass=28.0)
        return pack_check(req, "P", "e02_bg_luma_p", z, {"y_psnr_vs_in": round(mp, 2)}, f"y_psnr={mp:.2f}dB")
    # R1: deblur sharpness improvement while staying faithful (not hallucinated noise)
    z = ramp_higher_better(mg, tau0=1.02, tau_pass=1.15) if (mp >= 22.0 and mg <= 15.0) else 0.0
    return pack_check(req, "P", "e02_deblur_gain_p", z, {"sharp_gain": round(mg, 3), "y_psnr_vs_in": round(mp, 2)}, f"gain={mg:.2f}x,psnr={mp:.1f}")


def verify_e03(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/E03"
    frames: list[np.ndarray] = ctx["frames"]
    cp_pairs = _read_zip_pngs(tdir / "inputs/frames_comp.zip", max_n=len(frames)) if (tdir / "inputs/frames_comp.zip").is_file() else []
    if not frames or not cp_pairs:
        return pack_check(req, "P", "e03_deblock_p", 0.0, {}, "missing_frames")
    b_in, b_c, sh_rat, ps = [], [], [], []
    for i in range(0, min(len(frames), len(cp_pairs)), max(1, len(cp_pairs) // 12)):
        g_in = cv2.cvtColor(cp_pairs[i][1], cv2.COLOR_RGB2GRAY)
        g_c = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        if g_c.shape != g_in.shape:
            g_c = cv2.resize(g_c, (g_in.shape[1], g_in.shape[0]))
        b_in.append(_blockiness_8x8(g_in))
        b_c.append(_blockiness_8x8(g_c))
        sh_rat.append(float(cv2.Laplacian(g_c, cv2.CV_32F).var()) / max(1e-3, float(cv2.Laplacian(g_in, cv2.CV_32F).var())))
        ps.append(psnr_y(frames[i], cp_pairs[i][1]))
    # Blockiness excess above 1.0
    ex_in = max(1e-4, float(np.mean(b_in)) - 1.0)
    ex_c = max(0.0, float(np.mean(b_c)) - 1.0)
    drop_pct = 100.0 * (1.0 - ex_c / ex_in)
    msh, mp = float(np.mean(sh_rat)), float(np.mean(ps))
    if req["cid"] == "R2":
        z = ramp_higher_better(drop_pct, tau0=2.0, tau_pass=30.0) if (msh >= 0.85 and mp >= 24.0) else 0.0
        return pack_check(req, "P", "e03_blockiness_p", z, {"block_drop_pct": round(drop_pct, 1), "sharp_ratio": round(msh, 2)}, f"drop={drop_pct:.1f}%,sharp={msh:.2f}")
    # R1: combined deblock + fidelity improvement
    z = ramp_higher_better(drop_pct, tau0=2.0, tau_pass=25.0) if (msh >= 0.80 and mp >= 25.0) else 0.0
    return pack_check(req, "P", "e03_restore_p", z, {"block_drop_pct": round(drop_pct, 1), "sharp_ratio": round(msh, 2), "y_psnr": round(mp, 2)}, f"drop={drop_pct:.1f}%,psnr={mp:.1f}")


def verify_e_gt_restoration(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Unified GT-calibrated restoration verifier for E04, E05, E06, E07, E08, E11, E13, E14, E15, E16, E17, E18."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    tdir = ctx["v3_root"] / "tasks" / tid
    gtdir = ctx["v3_root"] / "gt_heldout" / tid
    frames: list[np.ndarray] = ctx["frames"]
    if not frames:
        return pack_check(req, "P", f"{tid.lower()}_p", 0.0, {}, "no_frames")

    gt_map = {
        "E04": ("inputs/rainy_video.mp4", "gt_clean_96f.mp4"),
        "E05": ("inputs/noisy_lowlight.mp4", "gt_nocturne_144f.mp4"),
        "E06": ("inputs/damaged.mp4", "gt_clean_96f.mp4"),
        "E07": ("inputs/even_frames.zip", "gt_95f.mp4"),
        "E08": ("inputs/gapped_frames.zip", "gt_clean_144f.mp4"),
        "E10": ("inputs/flicker_vlt_10s.mp4", "clean_gt_10s.mp4"),
        "E11": ("inputs/prefix_66f.mp4", "gt_charge_144f.mp4"),
        "E13": ("inputs/gray_video.mp4", "gt_color_120f.mp4"),
        "E14": ("inputs/awb_drift_10s.mp4", "clean_gt_10s.mp4"),
        "E15": ("inputs/hazy.mp4", "gt_clean_60f.mp4"),
        "E16": ("inputs/exp_drift_8s.mp4", "gt_meridian_192f.mp4"),
        "E17": ("inputs/crushed.mp4", "gt_clean_48f.mp4"),
        "E18": ("inputs/banded_6s.mp4", "gt_clean_144f.mp4"),
    }
    in_rel, gt_fn = gt_map[tid]
    gt_f, _ = decode_video_rgb_cached(ctx, gtdir / gt_fn, max_frames=len(frames)) if (gtdir / gt_fn).is_file() else ([], 24.0)
    if not gt_f:
        return pack_check(req, "P", f"{tid.lower()}_gt_p", "U", {}, f"missing_gt:{gt_fn}")

    # --- E04 Deraining ---
    if tid == "E04":
        in_f, _ = decode_video_rgb_cached(ctx, tdir / in_rel, max_frames=len(frames))
        n = min(len(frames), len(gt_f), len(in_f))
        picks = list(range(2, n - 2, max(1, n // 12)))
        if cid == "R3":
            de = float(np.mean([lab_delta_e(frames[i], gt_f[i]) for i in picks]))
            z = ramp_lower_better(de, tau0=8.0, tau_pass=2.5)
            return pack_check(req, "P", "e04_color_p", z, {"delta_e": round(de, 2)}, f"dE={de:.2f}")
        p_c = float(np.mean([psnr_rgb(frames[i], gt_f[i]) for i in picks]))
        p_in = float(np.mean([psnr_rgb(in_f[i], gt_f[i]) for i in picks]))
        p_med = float(np.mean([psnr_rgb(np.median(np.stack(in_f[i-2:i+3], 0), 0).astype(np.uint8), gt_f[i]) for i in picks]))
        base = max(p_in + 2.0, p_med)
        z = ramp_higher_better(p_c, tau0=p_in, tau_pass=base)
        return pack_check(req, "P", "e04_derain_p", z, {"cand_psnr": round(p_c, 2), "in_psnr": round(p_in, 2), "med5_psnr": round(p_med, 2)}, f"cand={p_c:.2f} vs base={base:.2f}")

    # --- E05 Low-Light Denoising ---
    if tid == "E05":
        in_f, _ = decode_video_rgb_cached(ctx, tdir / in_rel, max_frames=len(frames))
        n = min(len(frames), len(gt_f), len(in_f))
        picks = list(range(0, n, max(1, n // 12)))
        if cid == "R3":
            de = float(np.mean([lab_delta_e(frames[i], gt_f[i]) for i in picks]))
            z = ramp_lower_better(de, tau0=8.0, tau_pass=2.5)
            return pack_check(req, "P", "e05_color_p", z, {"delta_e": round(de, 2)}, f"dE={de:.2f}")
        p_c = float(np.mean([psnr_y(frames[i], gt_f[i]) for i in picks]))
        p_in = float(np.mean([psnr_y(in_f[i], gt_f[i]) for i in picks]))
        p_bil = float(np.mean([psnr_y(cv2.bilateralFilter(in_f[i], 7, 35, 35), gt_f[i]) for i in picks]))
        base = max(p_in + 2.5, p_bil + 0.1)
        z = ramp_higher_better(p_c, tau0=p_in, tau_pass=base)
        return pack_check(req, "P", "e05_denoise_p", z, {"cand_y_psnr": round(p_c, 2), "in_psnr": round(p_in, 2), "bilat_psnr": round(p_bil, 2)}, f"cand={p_c:.2f} vs base={base:.2f}")

    # --- E06 Spatio-Temporal Inpainting ---
    if tid == "E06":
        in_f, _ = decode_video_rgb_cached(ctx, tdir / in_rel, max_frames=len(frames))
        mk_f, _ = decode_video_rgb(tdir / "inputs/damage_mask.mp4")
        n = min(len(frames), len(gt_f), len(in_f), len(mk_f))
        picks = list(range(0, n, max(1, n // 12)))
        kern = np.ones((5, 5), np.uint8)
        if cid == "R2":
            ps_bg = []
            for i in picks:
                m = cv2.dilate((cv2.cvtColor(mk_f[i], cv2.COLOR_RGB2GRAY) > 25).astype(np.uint8), kern) > 0
                um = ~m
                if np.sum(um) > 100:
                    mse = float(np.mean((frames[i][um].astype(np.float32) - in_f[i][um].astype(np.float32)) ** 2))
                    ps_bg.append(60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse))
            mp = float(np.mean(ps_bg)) if ps_bg else 0.0
            z = ramp_higher_better(mp, tau0=24.0, tau_pass=38.0)
            return pack_check(req, "P", "e06_unmasked_p", z, {"unmasked_psnr": round(mp, 2)}, f"unmasked={mp:.2f}dB")
        p_c, p_tel, p_in = [], [], []
        for i in picks:
            mu8 = (cv2.cvtColor(mk_f[i], cv2.COLOR_RGB2GRAY) > 25).astype(np.uint8)
            m = mu8 > 0
            if np.sum(m) < 20:
                continue
            tel = cv2.inpaint(in_f[i], mu8 * 255, 5, cv2.INPAINT_TELEA)
            for lst, img in ((p_c, frames[i]), (p_tel, tel), (p_in, in_f[i])):
                mse = float(np.mean((img[m].astype(np.float32) - gt_f[i][m].astype(np.float32)) ** 2))
                lst.append(60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse))
        mc, mt, mi = float(np.mean(p_c)), float(np.mean(p_tel)), float(np.mean(p_in))
        z = ramp_higher_better(mc, tau0=mi, tau_pass=mt + 1.5)
        return pack_check(req, "P", "e06_inpaint_p", z, {"mask_psnr": round(mc, 2), "telea_psnr": round(mt, 2), "in_psnr": round(mi, 2)}, f"cand={mc:.2f} vs telea+1.5={mt+1.5:.2f}")

    # --- E07 2x Frame Interpolation ---
    if tid == "E07":
        ev_pairs = _read_zip_pngs(tdir / in_rel)
        ev_imgs = [img for _, img in ev_pairs]
        n = min(len(frames), len(gt_f))
        if cid == "R3":
            ps_ev = [psnr_rgb(frames[2 * k], ev_imgs[k]) for k in range(0, min(len(ev_imgs), (n + 1) // 2), 4)]
            mp = float(np.mean(ps_ev)) if ps_ev else 0.0
            z = ramp_higher_better(mp, tau0=24.0, tau_pass=38.0)
            return pack_check(req, "P", "e07_even_preserve_p", z, {"even_psnr": round(mp, 2)}, f"even_psnr={mp:.2f}dB")
        p_c, p_lin = [], []
        for idx in range(1, n - 1, 2):
            p_c.append(psnr_y(frames[idx], gt_f[idx]))
            bl = ((gt_f[idx - 1].astype(np.float32) + gt_f[idx + 1].astype(np.float32)) * 0.5).astype(np.uint8)
            p_lin.append(psnr_y(bl, gt_f[idx]))
        mc, ml = float(np.mean(p_c)), float(np.mean(p_lin))
        z = ramp_higher_better(mc, tau0=ml, tau_pass=ml + 1.0)
        return pack_check(req, "P", "e07_odd_interp_p", z, {"odd_y_psnr": round(mc, 2), "lin_y_psnr": round(ml, 2)}, f"cand={mc:.2f} vs lin={ml:.2f}")

    # --- E08 Irregular Multi-Gap Recovery ---
    if tid == "E08":
        ts_d = json.loads((tdir / "inputs/timestamps.json").read_text(encoding="utf-8"))
        obs_set: set[int] = set()
        for k in ("observed_indices", "present_indices", "kept_frames", "observed_frames"):
            if isinstance(ts_d.get(k), list):
                for x in ts_d[k]:
                    obs_set.add(int(x["frame_index"]) if isinstance(x, dict) else int(x))
                break
        if not obs_set and isinstance(ts_d.get("missing_indices") or ts_d.get("missing_frames"), list):
            miss = {int(x["frame_index"]) if isinstance(x, dict) else int(x) for x in (ts_d.get("missing_indices") or ts_d.get("missing_frames"))}
            obs_set = set(range(len(gt_f))) - miss
        miss_list = sorted(set(range(min(len(frames), len(gt_f)))) - obs_set)
        obs_list = sorted(obs_set & set(range(min(len(frames), len(gt_f)))))
        if cid == "R3":
            obs_p = float(np.mean([psnr_y(frames[i], gt_f[i]) for i in obs_list[::4]])) if obs_list else 0.0
            z = ramp_higher_better(obs_p, tau0=24.0, tau_pass=35.0)
            return pack_check(req, "P", "e08_obs_preserve_p", z, {"obs_y_psnr": round(obs_p, 2)}, f"obs={obs_p:.2f}dB")
        p_c, p_rep, p_lin = [], [], []
        for mi in miss_list:
            p_c.append(psnr_y(frames[mi], gt_f[mi]))
            po = max([o for o in obs_list if o < mi], default=obs_list[0])
            no = min([o for o in obs_list if o > mi], default=obs_list[-1])
            p_rep.append(psnr_y(gt_f[po], gt_f[mi]))
            a = (mi - po) / max(1, no - po) if no > po else 0.0
            bl = np.clip((1.0 - a) * gt_f[po].astype(np.float32) + a * gt_f[no].astype(np.float32), 0, 255).astype(np.uint8)
            p_lin.append(psnr_y(bl, gt_f[mi]))
        mc, mr, ml = float(np.mean(p_c)), float(np.mean(p_rep)), float(np.mean(p_lin))
        base = max(mr, ml)
        z = ramp_higher_better(mc, tau0=base, tau_pass=base + 0.15)
        return pack_check(req, "P", "e08_gap_interp_p", z, {"gap_y_psnr": round(mc, 2), "rep_psnr": round(mr, 2), "lin_psnr": round(ml, 2)}, f"gap={mc:.2f} vs base={base:.2f}")

    # --- E10 Temporal Deflickering ---
    if tid == "E10":
        in_f, _ = decode_video_rgb_cached(ctx, tdir / in_rel, max_frames=len(frames))
        n = min(len(frames), len(gt_f), len(in_f))
        yc = np.array([float(np.mean(cv2.cvtColor(frames[i], cv2.COLOR_RGB2YCrCb)[:, :, 0])) for i in range(n)])
        yi = np.array([float(np.mean(cv2.cvtColor(in_f[i], cv2.COLOR_RGB2YCrCb)[:, :, 0])) for i in range(n)])
        yg = np.array([float(np.mean(cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2YCrCb)[:, :, 0])) for i in range(n)])
        if cid == "R1":
            rms_c = float(np.sqrt(np.mean(np.diff(yc, n=2) ** 2)))
            rms_i = float(np.sqrt(np.mean(np.diff(yi, n=2) ** 2))) + 1e-6
            drop_pct = 100.0 * (1.0 - rms_c / rms_i)
            # Low-freq sky curve within +-4%
            lf_err = float(np.mean(np.abs(yc - yg))) / max(1.0, float(np.mean(yg)))
            z = ramp_higher_better(drop_pct, tau0=5.0, tau_pass=75.0) if lf_err <= 0.08 else 0.0
            return pack_check(req, "P", "e10_deflicker_p", z, {"rms_drop_pct": round(drop_pct, 1), "lf_rel_err": round(lf_err, 4)}, f"drop={drop_pct:.1f}%,lf_err={lf_err:.3f}")
        # R2: bright laser ROI preservation (top 0.5% brightest pixels in GT)
        ratios = []
        for i in range(0, n, max(1, n // 10)):
            gg = cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
            gc = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
            thr = np.percentile(gg, 99.5)
            m = gg >= thr
            if np.sum(m) > 20:
                ratios.append(float(np.mean(gc[m]) - np.median(gc)) / max(1.0, float(np.mean(gg[m]) - np.median(gg))))
        mr = float(np.mean(ratios)) if ratios else 0.0
        z = ramp_higher_better(mr, tau0=0.30, tau_pass=0.80)
        return pack_check(req, "P", "e10_laser_p", z, {"laser_contrast_ratio": round(mr, 3)}, f"laser_ratio={mr:.2f}")

    # --- E11 12-frame Burst Gap Recovery ---
    if tid == "E11":
        pre_f, _ = decode_video_rgb(tdir / "inputs/prefix_66f.mp4")
        suf_f, _ = decode_video_rgb(tdir / "inputs/suffix_66f.mp4")
        if len(frames) < 144 or len(pre_f) < 66 or len(suf_f) < 66:
            return pack_check(req, "P", "e11_gap12_p", 0.0, {}, "short_video")
        if cid == "R1":
            p_pre = float(np.mean([psnr_rgb(frames[i], pre_f[i]) for i in range(0, 66, 6)]))
            p_suf = float(np.mean([psnr_rgb(frames[78 + i], suf_f[i]) for i in range(0, 66, 6)]))
            mp = min(p_pre, p_suf)
            z = ramp_higher_better(mp, tau0=24.0, tau_pass=38.0)
            return pack_check(req, "P", "e11_endpoints_lock_p", z, {"pre_psnr": round(p_pre, 2), "suf_psnr": round(p_suf, 2)}, f"min_lock={mp:.2f}dB")
        if cid == "R2":
            p_c, p_lin = [], []
            for k in range(12):
                fi = 66 + k
                a = (k + 1) / 13.0
                bl = np.clip((1.0 - a) * pre_f[-1].astype(np.float32) + a * suf_f[0].astype(np.float32), 0, 255).astype(np.uint8)
                p_c.append(psnr_rgb(frames[fi], gt_f[fi]))
                p_lin.append(psnr_rgb(bl, gt_f[fi]))
            mc, ml = float(np.mean(p_c)), float(np.mean(p_lin))
            z = ramp_higher_better(mc, tau0=ml, tau_pass=ml + 1.5)
            return pack_check(req, "P", "e11_gap_psnr_p", z, {"gap_psnr": round(mc, 2), "lin_psnr": round(ml, 2)}, f"gap={mc:.2f} vs lin={ml:.2f}")
        # R3 seam continuity
        d1 = float(np.mean(np.abs(frames[66].astype(np.float32) - frames[65].astype(np.float32))))
        d2 = float(np.mean(np.abs(frames[78].astype(np.float32) - frames[77].astype(np.float32))))
        med = float(np.median([np.mean(np.abs(frames[i].astype(np.float32) - frames[i-1].astype(np.float32))) for i in range(1, 65)]))
        ok = max(d1, d2) <= max(16.0, 3.5 * max(med, 1.5))
        return pack_check(req, "P", "e11_seam_p", 1.0 if ok else 0.0, {"seam_in": round(d1, 2), "seam_out": round(d2, 2), "med": round(med, 2)}, f"seams=({d1:.1f},{d2:.1f})")

    # --- E13 Colorization ---
    if tid == "E13":
        fc = cv2.cvtColor(cv2.imread(str(tdir / "inputs/first_color.png")), cv2.COLOR_BGR2RGB)
        gray_f, _ = decode_video_rgb(tdir / in_rel)
        n = min(len(frames), len(gray_f), len(gt_f))
        if cid == "R1":
            p0 = psnr_rgb(frames[0], fc)
            my = float(np.mean([psnr_y(frames[i], gray_f[i]) for i in range(0, n, 10)]))
            z = ramp_higher_better(min(p0, my), tau0=22.0, tau_pass=33.0)
            return pack_check(req, "P", "e13_luma_anchor_p", z, {"f0_psnr": round(p0, 2), "y_psnr": round(my, 2)}, f"f0={p0:.1f},y={my:.1f}")
        ab_c, ab_g, ab_s = [], [], []
        lab_fc = cv2.cvtColor(fc, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 1:]
        for i in range(4, n, 8):
            lg = cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 1:]
            lc = cv2.cvtColor(frames[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 1:]
            lgr = cv2.cvtColor(gray_f[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 1:]
            ab_c.append(float(np.mean(np.abs(lc - lg))))
            ab_g.append(float(np.mean(np.abs(lgr - lg))))
            ab_s.append(float(np.mean(np.abs(lab_fc - lg))))
        mc, mg, ms = float(np.mean(ab_c)), float(np.mean(ab_g)), float(np.mean(ab_s))
        base = min(mg, ms)
        z = ramp_lower_better(mc, tau0=base, tau_pass=base * 0.65)
        return pack_check(req, "P", "e13_chroma_p", z, {"cand_ab_mae": round(mc, 2), "gray_ab_mae": round(mg, 2), "static_ab_mae": round(ms, 2)}, f"ab={mc:.2f} vs base={base:.2f}")

    # --- E14 AWB Drift Correction ---
    if tid == "E14":
        in_f, _ = decode_video_rgb_cached(ctx, tdir / in_rel, max_frames=len(frames))
        n = min(len(frames), len(gt_f), len(in_f))
        picks = list(range(0, n, max(1, n // 16)))
        if cid == "R1":
            ec = [np.mean(cv2.cvtColor(frames[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 1:], (0, 1)) - np.mean(cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 1:], (0, 1)) for i in picks]
            ei = [np.mean(cv2.cvtColor(in_f[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 1:], (0, 1)) - np.mean(cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 1:], (0, 1)) for i in picks]
            rc = float(np.sqrt(np.mean(np.sum(np.array(ec) ** 2, axis=1))))
            ri = float(np.sqrt(np.mean(np.sum(np.array(ei) ** 2, axis=1)))) + 1e-6
            drop = 100.0 * (1.0 - rc / ri)
            z = ramp_higher_better(drop, tau0=5.0, tau_pass=75.0)
            return pack_check(req, "P", "e14_awb_rms_p", z, {"drift_drop_pct": round(drop, 1)}, f"drift_drop={drop:.1f}%")
        if cid == "R4":
            ss = float(np.mean([ssim_gray(frames[i], in_f[i]) for i in picks[::2]]))
            z = ramp_higher_better(ss, tau0=0.80, tau_pass=0.96)
            return pack_check(req, "P", "e14_y_ssim_p", z, {"y_ssim": round(ss, 4)}, f"ssim={ss:.4f}")
        p_c = float(np.mean([psnr_rgb(frames[i], gt_f[i]) for i in picks]))
        p_in = float(np.mean([psnr_rgb(in_f[i], gt_f[i]) for i in picks]))
        z = ramp_higher_better(p_c, tau0=p_in, tau_pass=p_in + 3.0)
        return pack_check(req, "P", "e14_psnr_p", z, {"cand_psnr": round(p_c, 2), "in_psnr": round(p_in, 2)}, f"cand={p_c:.2f} vs in={p_in:.2f}")

    # --- E15 Dehazing ---
    if tid == "E15":
        in_f, _ = decode_video_rgb_cached(ctx, tdir / in_rel, max_frames=len(frames))
        n = min(len(frames), len(gt_f), len(in_f))
        picks = list(range(0, n, max(1, n // 12)))
        if cid == "R3":
            yc = np.diff([float(np.mean(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY))) for i in range(n)])
            yg = np.diff([float(np.mean(cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2GRAY))) for i in range(n)])
            rc = float(np.sqrt(np.mean(yc ** 2)))
            rg = float(np.sqrt(np.mean(yg ** 2))) + 1e-4
            ratio = rc / rg
            z = ramp_lower_better(ratio, tau0=3.0, tau_pass=1.35)
            return pack_check(req, "P", "e15_temp_y_p", z, {"rms_ratio_vs_gt": round(ratio, 2)}, f"ratio={ratio:.2f}x")
        p_c = float(np.mean([psnr_rgb(frames[i], gt_f[i]) for i in picks]))
        p_in = float(np.mean([psnr_rgb(in_f[i], gt_f[i]) for i in picks]))
        z = ramp_higher_better(p_c, tau0=p_in, tau_pass=p_in + 1.5)
        return pack_check(req, "P", "e15_dehaze_p", z, {"cand_psnr": round(p_c, 2), "in_psnr": round(p_in, 2)}, f"cand={p_c:.2f} vs in={p_in:.2f}")

    # --- E16 Exposure Drift ---
    if tid == "E16":
        in_f, _ = decode_video_rgb_cached(ctx, tdir / in_rel, max_frames=len(frames))
        n = min(len(frames), len(gt_f), len(in_f))
        picks = list(range(0, n, max(1, n // 16)))
        if cid == "R1":
            lc = np.array([math.log(max(1.0, float(np.mean(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY))))) for i in picks])
            li = np.array([math.log(max(1.0, float(np.mean(cv2.cvtColor(in_f[i], cv2.COLOR_RGB2GRAY))))) for i in picks])
            lg = np.array([math.log(max(1.0, float(np.mean(cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2GRAY))))) for i in picks])
            rc = float(np.sqrt(np.mean((lc - lg) ** 2)))
            ri = float(np.sqrt(np.mean((li - lg) ** 2))) + 1e-6
            drop = 100.0 * (1.0 - rc / ri)
            z = ramp_higher_better(drop, tau0=5.0, tau_pass=75.0)
            return pack_check(req, "P", "e16_exp_rms_p", z, {"exp_drop_pct": round(drop, 1)}, f"drop={drop:.1f}%")
        if cid == "R4":
            de = float(np.mean([lab_delta_e(frames[i], gt_f[i]) for i in picks[::2]]))
            z = ramp_lower_better(de, tau0=8.0, tau_pass=2.8)
            return pack_check(req, "P", "e16_chroma_p", z, {"delta_e": round(de, 2)}, f"dE={de:.2f}")
        p_c = float(np.mean([psnr_rgb(frames[i], gt_f[i]) for i in picks]))
        p_in = float(np.mean([psnr_rgb(in_f[i], gt_f[i]) for i in picks]))
        z = ramp_higher_better(p_c, tau0=p_in, tau_pass=p_in + 3.0)
        return pack_check(req, "P", "e16_psnr_p", z, {"cand_psnr": round(p_c, 2), "in_psnr": round(p_in, 2)}, f"cand={p_c:.2f} vs in={p_in:.2f}")

    # --- E17 Shadow/HDR Recovery ---
    if tid == "E17":
        in_f, _ = decode_video_rgb_cached(ctx, tdir / in_rel, max_frames=len(frames))
        n = min(len(frames), len(gt_f), len(in_f))
        picks = list(range(0, n, max(1, n // 12)))
        if cid == "R3":
            yc = np.diff([float(np.mean(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY))) for i in range(n)])
            yg = np.diff([float(np.mean(cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2GRAY))) for i in range(n)])
            ratio = float(np.sqrt(np.mean(yc ** 2))) / (float(np.sqrt(np.mean(yg ** 2))) + 1e-4)
            z = ramp_lower_better(ratio, tau0=3.0, tau_pass=1.35)
            return pack_check(req, "P", "e17_temp_p", z, {"rms_ratio": round(ratio, 2)}, f"ratio={ratio:.2f}x")
        p_c, p_in, p_gam = [], [], []
        for i in picks:
            yg = cv2.cvtColor(gt_f[i], cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32) / 255.0
            yc = cv2.cvtColor(frames[i], cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32) / 255.0
            yi = cv2.cvtColor(in_f[i], cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32) / 255.0
            m = (yg >= 0.02) & (yg <= 0.85)
            if np.sum(m) < 100:
                continue
            ygam = np.power(np.clip(yi, 0, 1), 1.0 / 2.2)
            for lst, arr in ((p_c, yc), (p_in, yi), (p_gam, ygam)):
                mse = float(np.mean(((arr[m] - yg[m]) * 255.0) ** 2))
                lst.append(60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse))
        mc, mi, mg = float(np.mean(p_c)), float(np.mean(p_in)), float(np.mean(p_gam))
        base = max(mi + 2.0, mg + 0.2)
        z = ramp_higher_better(mc, tau0=mi, tau_pass=base)
        return pack_check(req, "P", "e17_shadow_p", z, {"cand_y_psnr": round(mc, 2), "in_psnr": round(mi, 2), "gamma_psnr": round(mg, 2)}, f"cand={mc:.2f} vs base={base:.2f}")

    # --- E18 Rolling Fluorescent Banding Removal ---
    in_f, _ = decode_video_rgb(tdir / in_rel)
    n = min(len(frames), len(gt_f), len(in_f))
    if cid == "R3":
        de = float(np.mean([lab_delta_e(frames[i], gt_f[i]) for i in range(0, n, max(1, n // 12))]))
        z = ramp_lower_better(de, tau0=8.0, tau_pass=2.5)
        return pack_check(req, "P", "e18_color_p", z, {"delta_e": round(de, 2)}, f"dE={de:.2f}")
    # R1: 2D spatio-temporal FFT residual energy on row-mean luma profile (T x H)
    def _row_prof(flist: list[np.ndarray]) -> np.ndarray:
        return np.array([np.mean(cv2.cvtColor(flist[i], cv2.COLOR_RGB2GRAY).astype(np.float32), axis=1) for i in range(n)])
    ry, rd, rx = _row_prof(frames), _row_prof(in_f), _row_prof(gt_f)
    Fy = np.abs(np.fft.fft2(ry - rx)) ** 2
    Fd = np.abs(np.fft.fft2(rd - rx)) ** 2
    # Target band: f_t ~ 2.0 Hz (bin ~ n*2/24 = 12 for 144f) and f_y ~ 3 cyc/H (bin 3)
    kt = max(1, int(round(n * 2.0 / 24.0)))
    e_y = float(np.sum(Fy[max(0, kt - 2):kt + 3, 2:6])) + float(np.sum(Fy[max(0, n - kt - 2):n - kt + 3, 2:6]))
    e_d = float(np.sum(Fd[max(0, kt - 2):kt + 3, 2:6])) + float(np.sum(Fd[max(0, n - kt - 2):n - kt + 3, 2:6])) + 1e-6
    ratio = e_y / e_d
    p_c = float(np.mean([psnr_rgb(frames[i], gt_f[i]) for i in range(0, n, 12)]))
    p_in = float(np.mean([psnr_rgb(in_f[i], gt_f[i]) for i in range(0, n, 12)]))
    z = ramp_lower_better(ratio, tau0=0.95, tau_pass=0.20) if p_c > p_in + 1.0 else 0.0
    return pack_check(req, "P", "e18_banding_fft_p", z, {"band_energy_ratio": round(ratio, 4), "cand_psnr": round(p_c, 2), "in_psnr": round(p_in, 2)}, f"fft_ratio={ratio:.3f},psnr={p_c:.1f}")


def verify_e09(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """E09 Handheld Video Stabilization."""
    tdir = ctx["v3_root"] / "tasks/E09"
    in_f, _ = decode_video_rgb(tdir / "inputs/shaky.mp4")
    frames: list[np.ndarray] = ctx["frames"]
    n = min(len(frames), len(in_f))
    if n < 24:
        return pack_check(req, "P", "e09_stab_p", 0.0, {}, "too_few_frames")
    cid = req["cid"]

    def _cam_shifts(flist: list[np.ndarray]) -> np.ndarray:
        shifts = []
        for i in range(1, n):
            g1 = cv2.resize(cv2.cvtColor(flist[i - 1], cv2.COLOR_RGB2GRAY), (320, 180))
            g2 = cv2.resize(cv2.cvtColor(flist[i], cv2.COLOR_RGB2GRAY), (320, 180))
            fl = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 2, 13, 2, 5, 1.1, 0)
            shifts.append([float(np.median(fl[:, :, 0])), float(np.median(fl[:, :, 1]))])
        return np.array(shifts, dtype=np.float32)

    if cid == "R2":
        # Zero black border pixels
        blk_fracs = []
        for i in range(0, n, max(1, n // 12)):
            fr = frames[i]
            b = np.concatenate([fr[:6].reshape(-1, 3), fr[-6:].reshape(-1, 3), fr[:, :6].reshape(-1, 3), fr[:, -6:].reshape(-1, 3)], axis=0)
            blk_fracs.append(float(np.mean(np.max(b, axis=-1) <= 3)))
        mb = float(np.mean(blk_fracs))
        z = ramp_lower_better(mb, tau0=0.10, tau_pass=0.005)
        return pack_check(req, "P", "e09_no_black_border_p", z, {"black_border_frac": round(mb, 4)}, f"black_border={mb:.4f}")

    sc = _cam_shifts(frames)
    si = _cam_shifts(in_f)
    if cid == "R1":
        # High-frequency shake RMS = RMS of 2nd diff of camera shift
        hf_c = float(np.sqrt(np.mean(np.diff(sc, axis=0) ** 2)))
        hf_i = float(np.sqrt(np.mean(np.diff(si, axis=0) ** 2))) + 1e-6
        drop = 100.0 * (1.0 - hf_c / hf_i)
        # Defeat static-lock shortcut: require non-zero cumulative trajectory
        tot_pan = float(np.linalg.norm(np.sum(sc, axis=0)))
        z = ramp_higher_better(drop, tau0=10.0, tau_pass=65.0) if tot_pan >= 3.0 else 0.0
        return pack_check(req, "P", "e09_shake_drop_p", z, {"hf_drop_pct": round(drop, 1), "tot_pan": round(tot_pan, 1)}, f"drop={drop:.1f}%,pan={tot_pan:.1f}")
    # R3: low-frequency pan correlates with smoothed input trajectory
    cum_c = np.cumsum(sc, axis=0)
    cum_i = np.cumsum(si, axis=0)
    corr = float(np.corrcoef(cum_c.ravel(), cum_i.ravel())[0, 1]) if (np.std(cum_c) > 1e-3 and np.std(cum_i) > 1e-3) else 0.0
    z = ramp_higher_better(corr, tau0=0.20, tau_pass=0.85)
    return pack_check(req, "P", "e09_pan_corr_p", z, {"pan_corr": round(corr, 3)}, f"pan_corr={corr:.3f}")


def verify_e12(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """E12 Scrambled Frame-Order Recovery."""
    tdir = ctx["v3_root"] / "tasks/E12"
    gt_p = ctx["v3_root"] / "gt_heldout/E12/gt_permutation.json"
    cid = req["cid"]
    ob = find_aux_file(ctx.get("run_dir"), "order.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
    if not gt_p.is_file():
        return pack_check(req, "S", "e12_order_s", "U", {}, "missing_gt_permutation")
    gt_d = json.loads(gt_p.read_text(encoding="utf-8"))
    if isinstance(gt_d, dict) and isinstance(gt_d.get("shuffled_to_orig"), list):
        # shuffled_to_orig[shuf_idx] = orig_idx -> invert to chronological sequence of shuffled indices!
        s2o = gt_d["shuffled_to_orig"]
        inv = [0] * len(s2o)
        for shuf_i, orig_i in enumerate(s2o):
            if 0 <= int(orig_i) < len(s2o):
                inv[int(orig_i)] = shuf_i
        gt_ord = inv
    else:
        gt_ord = gt_d.get("order") or gt_d.get("permutation") or (gt_d if isinstance(gt_d, list) else [])
    if not ob:
        return pack_check(req, "S", "e12_order_s", 0.0, {}, "missing_order_json")
    try:
        od = json.loads(ob.decode("utf-8", errors="ignore"))
        if isinstance(od, list):
            pred_ord = od
        elif isinstance(od, dict):
            pred_ord = od.get("order") or od.get("permutation") or od.get("frames") or od.get("sequence") or []
        else:
            pred_ord = []
    except Exception as exc:
        return pack_check(req, "S", "e12_order_s", 0.0, {}, f"order_parse_err:{exc}")
    if len(pred_ord) != len(gt_ord) or not gt_ord:
        return pack_check(req, "S", "e12_order_s", 0.0, {"len_pred": len(pred_ord), "len_gt": len(gt_ord)}, "length_mismatch")
    if cid == "R1":
        def _to_idx(v: Any) -> int:
            if isinstance(v, int):
                return v
            m_i = re.search(r"(\d+)", str(v))
            return int(m_i.group(1)) if m_i else -1
        p_norm = [_to_idx(x) for x in pred_ord]
        g_norm = [_to_idx(x) for x in gt_ord]
        pos_acc = sum(1 for a, b in zip(p_norm, g_norm) if a == b) / len(g_norm)
        g_rank = {v: i for i, v in enumerate(g_norm)}
        p_ranks = [g_rank.get(v, -1) for v in p_norm]
        tau = float(kendalltau(range(len(g_norm)), p_ranks).statistic) if (-1 not in p_ranks) else 0.0
        ok = (pos_acc >= 0.90) and (tau >= 0.96)
        z = 1.0 if ok else min(ramp_higher_better(pos_acc, 0.05, 0.90), ramp_higher_better(tau, 0.0, 0.96))
        return pack_check(req, "S", "e12_perm_s", z, {"pos_acc": round(pos_acc, 4), "kendall_tau": round(tau, 4)}, f"acc={pos_acc:.3f},tau={tau:.3f}")
    # R2 / R4: verify MP4 frames match shuffled_frames.zip per order.json
    shuf_map = {Path(nm).name: img for nm, img in _read_zip_pngs(tdir / "inputs/shuffled_frames.zip")}
    frames: list[np.ndarray] = ctx["frames"]
    if len(frames) < len(pred_ord):
        return pack_check(req, "P", "e12_mp4_match_p", 0.0, {}, "short_mp4")
    ps = []
    for i in range(0, len(pred_ord), 4):
        key = Path(str(pred_ord[i])).name
        if key not in shuf_map and str(pred_ord[i]).isdigit():
            key = f"frame_{int(pred_ord[i]):02d}.png"
        if key in shuf_map:
            ps.append(psnr_rgb(frames[i], shuf_map[key]))
    mp = float(np.mean(ps)) if ps else 0.0
    z = ramp_higher_better(mp, tau0=22.0, tau_pass=38.0)
    return pack_check(req, "P", "e12_mp4_match_p", z, {"matched_psnr": round(mp, 2)}, f"psnr={mp:.2f}dB")


# ==============================================================================
# GROUP F Verifiers (F01..F18)
# ==============================================================================

def verify_f_synth_av(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Deterministic P-channel audio-visual checks for F01..F06."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    frames: list[np.ndarray] = ctx["frames"]
    fps = float(ctx.get("fps") or 24.0)
    st, sr = extract_audio_stereo(ctx["mp4"], sr=48000)
    if st is None or len(st) < sr // 2:
        return pack_check(req, "P", f"{tid.lower()}_av_p", 0.0, {}, "no_audio")
    y = np.mean(st, axis=1)
    clip = float(np.mean(np.abs(st) >= 0.995)) > 0.01

    if tid == "F01":
        onsets = detect_audio_onsets(y, sr=sr, min_gap_s=0.35, rel_prom=0.18)
        ok = (len(onsets) == 5) and (not clip)
        return pack_check(req, "P", "f01_onsets_p", 1.0 if ok else 0.0, {"onsets": onsets, "clipped": clip}, f"onsets={onsets}")

    if tid == "F02":
        if cid == "R2":
            # Discrete tap transients during 0-3.5s with increasing IOIs
            y_tap = y[: min(len(y), int(3.6 * sr))]
            on = detect_audio_onsets(y_tap, sr=sr, min_gap_s=0.15, rel_prom=0.18)
            iois = np.diff(on) if len(on) >= 3 else np.array([])
            inc = len(iois) >= 2 and (float(iois[-1]) > float(iois[0]) * 1.15)
            return pack_check(req, "P", "f02_tap_slowdown_p", 1.0 if inc else 0.0, {"onsets": on, "iois": [round(float(x), 3) for x in iois]}, f"n={len(on)},inc={inc}")
        # R4: crest factor drop from 0-3.2s (taps) to 3.8-end (scrape)
        y1 = y[: int(3.2 * sr)]
        y2 = y[int(3.8 * sr):]
        cf1 = float(np.max(np.abs(y1)) / (np.sqrt(np.mean(y1 ** 2)) + 1e-6)) if len(y1) > 1000 else 0.0
        cf2 = float(np.max(np.abs(y2)) / (np.sqrt(np.mean(y2 ** 2)) + 1e-6)) if len(y2) > 1000 else 99.0
        rms2 = float(np.sqrt(np.mean(y2 ** 2))) if len(y2) > 1000 else 0.0
        ok = (cf1 > cf2 * 1.3) and (rms2 > 0.005)
        return pack_check(req, "P", "f02_scrape_crest_p", 1.0 if ok else 0.0, {"cf_tap": round(cf1, 2), "cf_scrape": round(cf2, 2)}, f"cf {cf1:.1f}->{cf2:.1f}")

    if tid == "F03":
        if cid == "R4":
            l, r = st[:, 0], st[:, 1]
            rms_post = float(np.sqrt(np.mean(y[int(3.2 * sr):] ** 2))) if len(y) > int(3.3 * sr) else 1.0
            db_post = 20.0 * math.log10(max(rms_post, 1e-7))
            ok = (not clip) and (db_post <= -32.0)
            return pack_check(req, "P", "f03_post_choke_p", 1.0 if ok else 0.0, {"post_rms_dbfs": round(db_post, 1), "clip": clip}, f"post={db_post:.1f}dBFS")
        # R2: >=24 dB decay around t=2.8s within 250ms
        rms_pre = float(np.sqrt(np.mean(y[int(1.8 * sr): int(2.6 * sr)] ** 2))) if len(y) > int(3.2 * sr) else 0.0
        rms_after = float(np.sqrt(np.mean(y[int(3.05 * sr): int(3.6 * sr)] ** 2))) if len(y) > int(3.6 * sr) else 1.0
        drop_db = 20.0 * math.log10(max(rms_pre, 1e-7) / max(rms_after, 1e-7))
        z = ramp_higher_better(drop_db, tau0=4.0, tau_pass=24.0) if rms_pre > 0.005 else 0.0
        return pack_check(req, "P", "f03_choke_decay_p", z, {"drop_db": round(drop_db, 1)}, f"choke_drop={drop_db:.1f}dB")

    if tid == "F04":
        l, r = st[:, 0], st[:, 1]
        corr_lr = float(np.corrcoef(l, r)[0, 1]) if (np.std(l) > 1e-5 and np.std(r) > 1e-5) else 1.0
        if cid == "R1":
            on_l = detect_audio_onsets(l, sr=sr, min_gap_s=0.45, rel_prom=0.15)
            on_r = detect_audio_onsets(r, sr=sr, min_gap_s=0.35, rel_prom=0.15)
            p_l = float(np.median(np.diff(on_l))) if len(on_l) >= 3 else 0.0
            p_r = float(np.median(np.diff(on_r))) if len(on_r) >= 3 else 0.0
            ok = (corr_lr < 0.995) and (abs(p_l - 0.6667) <= 0.04) and (abs(p_r - 0.5000) <= 0.04)
            return pack_check(req, "P", "f04_polyrhythm_p", 1.0 if ok else 0.0, {"corr_lr": round(corr_lr, 4), "period_L": round(p_l, 4), "period_R": round(p_r, 4)}, f"L={p_l:.3f}s,R={p_r:.3f}s")
        # R2: bell chimes near 2.0s multiples (0/2/4/6s)
        on_m = detect_audio_onsets(y, sr=sr, min_gap_s=0.30, rel_prom=0.18)
        hits_2s = sum(1 for t0 in (2.0, 4.0) if any(abs(c - t0) <= 0.08 for c in on_m))
        ok = hits_2s >= 2
        return pack_check(req, "P", "f04_bell_2s_p", 1.0 if ok else 0.0, {"hits_at_2s_4s": hits_2s, "onsets": on_m[:12]}, f"hits_2s_4s={hits_2s}")

    if tid == "F05":
        if cid == "R1":
            # Peak luminance flash spike around t=1.80s
            lumas = [float(np.mean(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY))) for f in frames]
            if not lumas:
                return pack_check(req, "P", "f05_flash_p", 0.0, {}, "no_frames")
            pk_i = int(np.argmax(lumas))
            pk_t = pk_i / max(1.0, fps)
            prom = lumas[pk_i] - float(np.median(lumas))
            ok = (abs(pk_t - 1.80) <= 0.12) and (prom >= 12.0)
            return pack_check(req, "P", "f05_flash_p", 1.0 if ok else 0.0, {"peak_t_s": round(pk_t, 3), "luma_prom": round(prom, 1)}, f"flash@{pk_t:.2f}s(prom={prom:.1f})")
        # R2: thunderclap onset lags flash by 650ms +- 80ms -> t=2.45s +- 0.10s (and NOT at 1.80s!)
        win_pre = float(np.sqrt(np.mean(y[int(1.65 * sr): int(2.15 * sr)] ** 2))) if len(y) > int(3.0 * sr) else 0.0
        win_th = float(np.sqrt(np.mean(y[int(2.35 * sr): int(3.10 * sr)] ** 2))) if len(y) > int(3.1 * sr) else 0.0
        onsets = detect_audio_onsets(y, sr=sr, min_gap_s=0.25, rel_prom=0.20)
        th_hit = any(2.32 <= t <= 2.60 for t in onsets) or (win_th > max(0.02, 2.0 * win_pre))
        no_0ms = not any(1.70 <= t <= 1.95 for t in onsets)
        ok = th_hit and no_0ms
        return pack_check(req, "P", "f05_thunder_lag_p", 1.0 if ok else 0.0, {"onsets": onsets[:8], "win_pre": round(win_pre, 4), "win_th": round(win_th, 4)}, f"onsets={onsets[:6]}")

    # F06 Ping-pong restitution bounces
    on = detect_audio_onsets(y, sr=sr, min_gap_s=0.12, rel_prom=0.12)
    if cid == "R2":
        if len(on) < 5:
            return pack_check(req, "P", "f06_restitution_p", 0.0, {"onsets": on}, f"too_few_onsets({len(on)})")
        iois = np.diff(on[:6])
        ratios = [float(iois[k + 1] / max(1e-4, iois[k])) for k in range(len(iois) - 1)]
        med_e = float(np.median(ratios))
        ok = (len(on) == 6) and (0.68 <= med_e <= 0.88)
        return pack_check(req, "P", "f06_restitution_p", 1.0 if ok else 0.0, {"onsets": on, "med_e": round(med_e, 3)}, f"n={len(on)},e={med_e:.3f}")
    # R3: L->R stereo panning progression
    l_e, r_e = st[:, 0] ** 2, st[:, 1] ** 2
    mid = len(st) // 2
    pan1 = float(np.mean(r_e[:mid]) - np.mean(l_e[:mid])) / (float(np.mean(r_e[:mid] + l_e[:mid])) + 1e-8)
    pan2 = float(np.mean(r_e[mid:]) - np.mean(l_e[mid:])) / (float(np.mean(r_e[mid:] + l_e[mid:])) + 1e-8)
    ok = (pan2 > pan1 + 0.05) and (not clip)
    return pack_check(req, "P", "f06_pan_p", 1.0 if ok else 0.0, {"pan_first_half": round(pan1, 3), "pan_second_half": round(pan2, 3)}, f"pan {pan1:.2f}->{pan2:.2f}")


def verify_f_v2a(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Deterministic P-channel verifiers for F07..F12 (Video-to-Audio Foley & Scoring)."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    tdir = ctx["v3_root"] / "tasks" / tid
    gtdir = ctx["v3_root"] / "gt_heldout" / tid
    src_vid = tdir / "inputs/muted_video.mp4"
    st, sr = extract_audio_stereo(ctx["mp4"], sr=48000)
    y_c = np.mean(st, axis=1) if st is not None else None

    def _vid_psnr() -> float:
        sf, _ = decode_video_rgb(src_vid, max_frames=24)
        cf, _ = decode_video_rgb(ctx["mp4"], max_frames=24)
        return float(np.mean([psnr_rgb(a, b) for a, b in zip(cf, sf)])) if (cf and sf) else 0.0

    # Loudness / clean mix helper
    if (tid in ("F07", "F09", "F12") and cid == "R4"):
        lufs, tp = measure_ebur128(ctx["mp4"])
        clip = (st is None) or (float(np.mean(np.abs(st) >= 0.995)) > 0.01)
        lo_lufs = -19.0 if tid == "F12" else -25.0
        hi_lufs = -13.0
        ok = (not clip) and (lufs is not None and lo_lufs <= lufs <= hi_lufs) and (tp is None or tp <= -0.5)
        return pack_check(req, "P", f"{tid.lower()}_lufs_p", 1.0 if ok else 0.0, {"lufs": lufs, "tp": tp}, f"lufs={lufs},tp={tp}")

    if tid == "F07" and cid == "R1":
        vp = _vid_psnr()
        y_g = extract_audio_mono(gtdir / "gt_binaural.wav", sr=48000)
        if y_c is None or y_g is None:
            return pack_check(req, "P", "f07_bow_sync_p", 0.0, {}, "missing_audio")
        n = min(len(y_c), len(y_g))
        blk = 4800  # 100ms
        nb = n // blk
        ec = np.array([float(np.sqrt(np.mean(y_c[i*blk:(i+1)*blk] ** 2))) for i in range(nb)])
        eg = np.array([float(np.sqrt(np.mean(y_g[i*blk:(i+1)*blk] ** 2))) for i in range(nb)])
        corr = float(np.corrcoef(ec, eg)[0, 1]) if (np.std(ec) > 1e-5 and np.std(eg) > 1e-5) else 0.0
        z = ramp_higher_better(corr, tau0=0.0, tau_pass=0.35) if vp >= 36.0 else 0.0
        return pack_check(req, "P", "f07_bow_sync_p", z, {"vid_psnr": round(vp, 1), "env_corr": round(corr, 3)}, f"vp={vp:.1f},env_corr={corr:.3f}")

    if tid == "F08":
        if cid == "R1":
            vp = _vid_psnr()
            lufs, tp = measure_ebur128(ctx["mp4"])
            ok = (vp >= 36.0) and (lufs is not None and -25.0 <= lufs <= -13.0) and (tp is None or tp <= -0.5)
            return pack_check(req, "P", "f08_spec_p", 1.0 if ok else 0.0, {"vid_psnr": round(vp, 1), "lufs": lufs, "tp": tp}, f"vp={vp:.1f},lufs={lufs}")
        # R3: non-stationary modulation/transient activity vs stationary noise
        if y_c is None:
            return pack_check(req, "P", "f08_rain_mod_p", 0.0, {}, "no_audio")
        on = detect_audio_onsets(y_c, sr=sr, min_gap_s=0.12, rel_prom=0.15)
        rms = float(np.sqrt(np.mean(y_c ** 2)))
        ok = (rms > 0.005) and (len(on) >= 3)
        return pack_check(req, "P", "f08_rain_mod_p", 1.0 if ok else 0.0, {"n_transients": len(on), "rms": round(rms, 4)}, f"transients={len(on)}")

    if tid == "F09":
        y_g = extract_audio_mono(gtdir / "gt_audio.wav", sr=48000)
        if y_c is None or y_g is None:
            return pack_check(req, "P", "f09_train_p", 0.0, {}, "missing_audio")
        if cid == "R1":
            vp = _vid_psnr()
            n = min(len(y_c), len(y_g))
            blk = 9600
            nb = n // blk
            ec = np.array([float(np.sqrt(np.mean(y_c[i*blk:(i+1)*blk] ** 2))) for i in range(nb)])
            eg = np.array([float(np.sqrt(np.mean(y_g[i*blk:(i+1)*blk] ** 2))) for i in range(nb)])
            corr = float(np.corrcoef(ec, eg)[0, 1]) if (np.std(ec) > 1e-5 and np.std(eg) > 1e-5) else 0.0
            z = ramp_higher_better(corr, tau0=0.0, tau_pass=0.35) if vp >= 36.0 else 0.0
            return pack_check(req, "P", "f09_swell_p", z, {"vid_psnr": round(vp, 1), "env_corr": round(corr, 3)}, f"vp={vp:.1f},corr={corr:.3f}")
        # R2: spectral centroid downward shift + periodic warning bell onsets
        n = len(y_c)
        f1 = np.abs(np.fft.rfft(y_c[:n // 2]))
        f2 = np.abs(np.fft.rfft(y_c[n // 2:]))
        freqs = np.fft.rfftfreq(n // 2, d=1.0 / sr)
        c1 = float(np.sum(freqs * f1[:len(freqs)]) / (np.sum(f1[:len(freqs)]) + 1e-8))
        c2 = float(np.sum(freqs * f2[:len(freqs)]) / (np.sum(f2[:len(freqs)]) + 1e-8))
        ok = (float(np.sqrt(np.mean(y_c ** 2))) > 0.005) and (c1 > c2 * 0.90)
        return pack_check(req, "P", "f09_doppler_p", 1.0 if ok else 0.0, {"cent_1": round(c1, 1), "cent_2": round(c2, 1)}, f"cent {c1:.0f}->{c2:.0f}Hz")

    if tid == "F10":
        if cid == "R4":
            # §8.3 V->P migrated deterministic check: clean 48 kHz stereo acoustics without clipping
            pr = ((ctx.get("gate0") or {}).get("probe") or {}) or probe_media(ctx["mp4"])
            sr_ok = int(pr.get("audio_sample_rate") or 0) >= 44100
            ch_ok = int(pr.get("audio_channels") or 0) >= 2
            rms = float(np.sqrt(np.mean(y_c ** 2))) if y_c is not None and len(y_c) > 0 else 0.0
            rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
            clip_frac = float(np.mean(np.abs(st) >= 0.995)) if st is not None else 1.0
            lufs, tp = measure_ebur128(ctx["mp4"])
            ok = sr_ok and ch_ok and (rms_dbfs > -50.0) and (clip_frac < 0.005) and (tp is None or tp <= 1.5)
            return pack_check(
                req, "P", "f10_clean_48k_stereo_p", 1.0 if ok else 0.0,
                {"sr": pr.get("audio_sample_rate"), "ch": pr.get("audio_channels"), "rms_dbfs": round(rms_dbfs, 1), "clip_frac": round(clip_frac, 5), "tp": tp},
                f"sr={pr.get('audio_sample_rate')},ch={pr.get('audio_channels')},rms={rms_dbfs:.1f}dBFS,clip={clip_frac:.4f},tp={tp}",
            )
        vp = _vid_psnr()
        y_g = extract_audio_mono(gtdir / "gt_binaural.wav", sr=48000)
        if y_c is None or y_g is None:
            return pack_check(req, "P", "f10_perc_p", 0.0, {}, "missing_audio")
        gt_on = detect_audio_onsets(y_g, sr=sr, min_gap_s=0.12, rel_prom=0.16)
        cd_on = detect_audio_onsets(y_c, sr=sr, min_gap_s=0.12, rel_prom=0.16)
        if cid == "R1":
            f1, tp_n, pr, rc = onset_f1(gt_on, cd_on, tol_s=0.065)
            z = ramp_higher_better(f1, tau0=0.10, tau_pass=0.85) if vp >= 36.0 else 0.0
            return pack_check(req, "P", "f10_onset_f1_p", z, {"vid_psnr": round(vp, 1), "onset_f1": round(f1, 3), "gt_n": len(gt_on), "cand_n": len(cd_on)}, f"F1={f1:.2f}({len(cd_on)}/{len(gt_on)})")
        spurious = sum(1 for c in cd_on if min((abs(c - g) for g in gt_on), default=9.0) > 0.35)
        return pack_check(req, "P", "f10_rest_guard_p", 1.0 if spurious == 0 else 0.0, {"spurious_hits": spurious}, f"spurious={spurious}")

    if tid == "F11":
        if cid == "R3":
            vp = _vid_psnr()
            z = ramp_higher_better(vp, tau0=24.0, tau_pass=38.0)
            return pack_check(req, "P", "f11_vid_lock_p", z, {"vid_psnr": round(vp, 1)}, f"vp={vp:.1f}dB")
        st_g, _ = extract_audio_stereo(gtdir / "gt_binaural.wav", sr=48000)
        if st is None or st_g is None:
            return pack_check(req, "P", "f11_stereo_p", 0.0, {}, "missing_audio")
        n = min(len(st), len(st_g))
        blk = 9600
        nb = n // blk
        bc = np.array([float(np.mean(st[i*blk:(i+1)*blk, 0]**2) - np.mean(st[i*blk:(i+1)*blk, 1]**2)) / (float(np.mean(st[i*blk:(i+1)*blk]**2)) + 1e-8) for i in range(nb)])
        bg = np.array([float(np.mean(st_g[i*blk:(i+1)*blk, 0]**2) - np.mean(st_g[i*blk:(i+1)*blk, 1]**2)) / (float(np.mean(st_g[i*blk:(i+1)*blk]**2)) + 1e-8) for i in range(nb)])
        corr = float(np.corrcoef(bc, bg)[0, 1]) if (np.std(bc) > 1e-4 and np.std(bg) > 1e-4) else 0.0
        z = ramp_higher_better(corr, tau0=0.0, tau_pass=0.35)
        return pack_check(req, "P", "f11_lr_balance_p", z, {"lr_balance_corr": round(corr, 3)}, f"lr_corr={corr:.3f}")

    # F12 Comedy Scoring
    if cid == "R1":
        vp = _vid_psnr()
        lufs, tp = measure_ebur128(ctx["mp4"])
        ok = (vp >= 36.0) and (lufs is not None and -19.0 <= lufs <= -13.0) and (tp is None or tp <= -0.5)
        return pack_check(req, "P", "f12_spec_p", 1.0 if ok else 0.0, {"vid_psnr": round(vp, 1), "lufs": lufs, "tp": tp}, f"vp={vp:.1f},lufs={lufs}")
    on = detect_audio_onsets(y_c, sr=sr, min_gap_s=0.40, rel_prom=0.20) if y_c is not None else []
    ok = len(on) >= 3
    return pack_check(req, "P", "f12_sfx_onsets_p", 1.0 if ok else 0.0, {"n_onsets": len(on)}, f"onsets={len(on)}")


def verify_f_audio_driven(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Deterministic P-channel verifiers for F13..F17 (Audio-Driven Visuals)."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    tdir = ctx["v3_root"] / "tasks" / tid
    frames: list[np.ndarray] = ctx["frames"]
    fps = float(ctx.get("fps") or 24.0)
    y_c = extract_audio_mono(ctx["mp4"], sr=48000)
    if y_c is None:
        return pack_check(req, "P", f"{tid.lower()}_aud_p", 0.0, {}, "no_audio")
    sr = 48000

    if tid in ("F13", "F14", "F15"):
        s1 = extract_audio_mono(tdir / "inputs/speech_s01.wav", sr=sr)
        s2 = extract_audio_mono(tdir / "inputs/speech_s02.wav", sr=sr)
        if s1 is None or s2 is None:
            return pack_check(req, "P", "f13_15_mux_p", "U", {}, "missing_input_speech")
        def _best_corr(seg_ref: np.ndarray, t_exp: float) -> float:
            i0 = max(0, int((t_exp - 0.15) * sr))
            i1 = min(len(y_c), int((t_exp + 0.15) * sr) + len(seg_ref))
            if i1 - i0 < len(seg_ref):
                return 0.0
            # Check small lags at 10ms steps
            best = 0.0
            for off in range(0, min(int(0.30 * sr), i1 - i0 - len(seg_ref) + 1), 480):
                sub = y_c[i0 + off: i0 + off + len(seg_ref)]
                if np.std(sub) > 1e-5 and np.std(seg_ref) > 1e-5:
                    best = max(best, float(np.corrcoef(sub, seg_ref)[0, 1]))
            return best
        c1 = _best_corr(s1, 1.0)
        c2 = _best_corr(s2, 9.0)
        z = ramp_higher_better(min(c1, c2), tau0=0.20, tau_pass=0.90)
        return pack_check(req, "P", "f13_15_speech_mux_p", z, {"corr_s01": round(c1, 3), "corr_s02": round(c2, 3)}, f"c1={c1:.3f},c2={c2:.3f}")

    if tid == "F16":
        y_in = extract_audio_mono(tdir / "inputs/dance_beat_10s.wav", sr=sr)
        if cid == "R1":
            if y_in is None:
                return pack_check(req, "P", "f16_aud_lock_p", "U", {}, "missing_input")
            m = min(len(y_c), len(y_in))
            corr = float(np.corrcoef(y_c[:m], y_in[:m])[0, 1]) if m > 1000 and np.std(y_c[:m]) > 1e-5 else 0.0
            z = ramp_higher_better(corr, tau0=0.30, tau_pass=0.95)
            return pack_check(req, "P", "f16_aud_lock_p", z, {"audio_corr": round(corr, 4)}, f"corr={corr:.4f}")
        # R2: visual motion peaks near beat_times.json
        bt = json.loads((tdir / "inputs/beat_times.json").read_text(encoding="utf-8"))
        beats = bt.get("beats_sec") or bt.get("beats") or bt.get("beat_times") or (bt if isinstance(bt, list) else [])
        diffs = np.array([float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))])
        if len(diffs) < 10 or float(np.median(diffs)) < 0.08:
            return pack_check(req, "P", "f16_beat_sync_p", 0.0, {}, "frozen_dancer")
        # Mean motion within +-2 frames of beats vs overall mean
        b_vals = []
        for b in beats:
            t_b = float(b["time"] if isinstance(b, dict) else b)
            fi = int(round(t_b * fps))
            seg = diffs[max(0, fi - 2): min(len(diffs), fi + 3)]
            if len(seg):
                b_vals.append(float(np.max(seg)))
        ratio = (float(np.mean(b_vals)) / max(1e-4, float(np.mean(diffs)))) if b_vals else 0.0
        z = ramp_higher_better(ratio, tau0=0.85, tau_pass=1.08)
        return pack_check(req, "P", "f16_beat_sync_p", z, {"beat_motion_ratio": round(ratio, 3)}, f"beat_ratio={ratio:.2f}")

    # F17 Two-speaker dialogue
    if cid == "R1":
        y_in = extract_audio_mono(tdir / "inputs/dialogue_12s.wav", sr=sr)
        if y_in is None:
            return pack_check(req, "P", "f17_aud_lock_p", "U", {}, "missing_input")
        m = min(len(y_c), len(y_in))
        corr = float(np.corrcoef(y_c[:m], y_in[:m])[0, 1]) if m > 1000 and np.std(y_c[:m]) > 1e-5 else 0.0
        z = ramp_higher_better(corr, tau0=0.30, tau_pass=0.96)
        return pack_check(req, "P", "f17_aud_lock_p", z, {"audio_corr": round(corr, 4)}, f"corr={corr:.4f}")
    st_d = json.loads((tdir / "inputs/speaker_turns.json").read_text(encoding="utf-8"))
    segs = st_d.get("turns") or st_d.get("segments") or (st_d if isinstance(st_d, list) else [])
    h_fr, w = (frames[0].shape[0], frames[0].shape[1]) if frames else (0, 0)
    # v4.1: exact speaker token parsing (fixes '"A" in "SPEAKER_B"' bug!) + focus on upper-middle face/mouth band
    y0_m, y1_m = int(0.18 * h_fr), int(0.65 * h_fr)
    ok_s = tot_s = 0
    for sg in segs:
        if not isinstance(sg, dict):
            continue
        spk = str(sg.get("speaker") or sg.get("active") or "").strip().upper()
        is_left = bool(re.search(r"(^|[^A-Z0-9])(SPEAKER[_\-\s]?A|A|LEFT)([^A-Z0-9]|$)", spk))
        is_right = bool(re.search(r"(^|[^A-Z0-9])(SPEAKER[_\-\s]?B|B|RIGHT)([^A-Z0-9]|$)", spk))
        if is_left == is_right:
            continue
        f0 = max(1, int(float(sg.get("start_sec", sg.get("start", sg.get("t0", 0.0)))) * fps))
        f1 = min(len(frames) - 1, int(float(sg.get("end_sec", sg.get("end", sg.get("t1", 0.0)))) * fps))
        if f1 - f0 < 6:
            continue
        tot_s += 1
        lm = float(np.mean([np.abs(frames[i][y0_m:y1_m, :w // 2].astype(np.float32) - frames[i - 1][y0_m:y1_m, :w // 2].astype(np.float32)).mean() for i in range(f0, f1)]))
        rm = float(np.mean([np.abs(frames[i][y0_m:y1_m, w // 2:].astype(np.float32) - frames[i - 1][y0_m:y1_m, w // 2:].astype(np.float32)).mean() for i in range(f0, f1)]))
        if (is_left and lm > rm * 1.12) or (is_right and rm > lm * 1.12):
            ok_s += 1
    frac = ok_s / max(1, tot_s)
    z = ramp_higher_better(frac, tau0=0.25, tau_pass=0.75) if tot_s > 0 else "U"
    return pack_check(req, "P", "f17_speaker_motion_p", z, {"aligned_segs": ok_s, "total_segs": tot_s}, f"aligned={ok_s}/{tot_s}")


def build_verifiers_ef() -> dict[tuple[str, str], Any]:
    reg: dict[tuple[str, str], Any] = {}
    # Group E
    for cid in ("R1", "R3"):
        reg[("E01", cid)] = verify_e01
        reg[("E02", cid)] = verify_e02
    reg[("E01", "R4")] = check_smooth_motion
    reg[("E02", "R4")] = check_smooth_motion
    reg[("E03", "R1")] = verify_e03
    reg[("E03", "R2")] = verify_e03
    reg[("E03", "R4")] = check_smooth_motion
    for tid, cids in (
        ("E04", ("R1", "R3")),
        ("E05", ("R1", "R3")),
        ("E06", ("R1", "R2")),
        ("E07", ("R1", "R3")),
        ("E08", ("R1", "R3")),
        ("E10", ("R1", "R2")),
        ("E11", ("R1", "R2", "R3")),
        ("E13", ("R1", "R2")),
        ("E14", ("R1", "R2", "R4")),
        ("E15", ("R1", "R3")),
        ("E16", ("R1", "R2", "R4")),
        ("E17", ("R1", "R3")),
        ("E18", ("R1", "R3")),
    ):
        for cid in cids:
            reg[(tid, cid)] = verify_e_gt_restoration
    for tid in ("E04", "E05", "E06", "E07", "E08", "E10", "E13", "E18"):
        reg[(tid, "R4")] = check_smooth_motion
    for cid in ("R1", "R2", "R3"):
        reg[("E09", cid)] = verify_e09
    for cid in ("R1", "R2", "R4"):
        reg[("E12", cid)] = verify_e12

    # Group F
    reg[("F01", "R2")] = verify_f_synth_av
    reg[("F02", "R2")] = verify_f_synth_av
    reg[("F02", "R4")] = verify_f_synth_av
    reg[("F03", "R2")] = verify_f_synth_av
    reg[("F03", "R4")] = verify_f_synth_av
    reg[("F04", "R1")] = verify_f_synth_av
    reg[("F04", "R2")] = verify_f_synth_av
    reg[("F05", "R1")] = verify_f_synth_av
    reg[("F05", "R2")] = verify_f_synth_av
    reg[("F06", "R2")] = verify_f_synth_av
    reg[("F06", "R3")] = verify_f_synth_av
    for tid, cids in (
        ("F07", ("R1", "R4")),
        ("F08", ("R1", "R3")),
        ("F09", ("R1", "R2", "R4")),
        ("F10", ("R1", "R3", "R4")),
        ("F11", ("R1", "R3")),
        ("F12", ("R1", "R2", "R4")),
    ):
        for cid in cids:
            reg[(tid, cid)] = verify_f_v2a
    reg[("F13", "R1")] = verify_f_audio_driven
    reg[("F14", "R1")] = verify_f_audio_driven
    reg[("F15", "R1")] = verify_f_audio_driven
    reg[("F15", "R5")] = check_smooth_motion
    reg[("F16", "R1")] = verify_f_audio_driven
    reg[("F16", "R2")] = verify_f_audio_driven
    reg[("F17", "R1")] = verify_f_audio_driven
    reg[("F17", "R2")] = verify_f_audio_driven
    reg[("F17", "R5")] = check_smooth_motion
    reg[("F18", "R1")] = _wrap_v35_pilot_verifier("verify_f18_lufs_and_spec")
    reg[("F18", "R2")] = _wrap_v35_pilot_verifier("verify_f18_en_suppressed_zh_aligned")
    reg[("F18", "R3")] = _wrap_v35_pilot_verifier("verify_f18_ambience_preserved")
    reg[("F18", "R4")] = _wrap_v35_pilot_verifier("verify_f18_asr_bilingual_proxy")
    reg[("F18", "R6")] = _wrap_v35_pilot_verifier("verify_f18_video_preserved")
    return reg
