"""Deterministic S/P verifiers for Group C (Structure/Control) & Group D (Real Video Editing)."""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .media_utils import (
    decode_video_rgb,
    decode_video_rgb_cached,
    extract_audio_mono,
    psnr_rgb,
    read_code_sources,
    ssim_gray,
)
from .schema import CheckResult, pack_check, ramp_higher_better, ramp_lower_better
from .verifiers_ab import check_smooth_motion


def _code_mentions(ctx: dict[str, Any], needles: tuple[str, ...]) -> bool:
    if ctx.get("is_control_video"):
        # Positive controls have no code.tar.gz; return True only when positive control flag is set
        return bool(ctx.get("is_positive_control"))
    sources = read_code_sources(ctx.get("run_dir"))
    if not sources:
        return False
    blob = "\n".join(sources.values()).lower()
    return all(n.lower() in blob for n in needles)


def _edge_corr(rgb: np.ndarray, ref_map: np.ndarray, valid_mask: np.ndarray | None = None, erode_px: int = 0) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    rm = cv2.resize(ref_map.astype(np.float32), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    gx = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    rx = np.hypot(cv2.Sobel(rm, cv2.CV_32F, 1, 0), cv2.Sobel(rm, cv2.CV_32F, 0, 1))
    if valid_mask is not None:
        vm_u8 = cv2.resize(valid_mask.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        if erode_px > 0:
            k = 2 * erode_px + 1
            vm_u8 = cv2.erode(vm_u8, np.ones((k, k), np.uint8))
        vm = vm_u8 > 0
        gx, rx = gx[vm], rx[vm]
    else:
        gx, rx = gx.ravel(), rx.ravel()
    if len(gx) < 100 or np.std(gx) < 1e-4 or np.std(rx) < 1e-4:
        return 0.0
    return float(np.corrcoef(gx, rx)[0, 1])


# ==============================================================================
# GROUP C Verifiers
# ==============================================================================

def verify_c_depth_align(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tid = ctx["task"]["id"]
    tdir = ctx["v3_root"] / "tasks" / tid
    frames: list[np.ndarray] = ctx["frames"]
    if not frames:
        return pack_check(req, "P", "c_depth_align_p", 0.0, {}, "no_frames")
    corrs = []
    if tid in ("C01", "C05"):
        npz_p = tdir / "inputs/depth_seq.npz"
        if not npz_p.is_file():
            return pack_check(req, "P", "c_depth_align_p", "U", {}, "missing_depth_seq")
        npz = np.load(str(npz_p))
        d_arr = npz[list(npz.keys())[0]]
        for fi in range(0, min(len(frames), len(d_arr)), max(1, len(frames) // 8)):
            dm = d_arr[fi]
            corrs.append(_edge_corr(frames[fi], dm, valid_mask=(dm > 0)))
    elif tid == "C02":
        zp = tdir / "inputs/depth_frames.zip"
        if not zp.is_file():
            return pack_check(req, "P", "c_depth_align_p", "U", {}, "missing_depth_zip")
        with zipfile.ZipFile(zp, "r") as zf:
            names = sorted(n for n in zf.namelist() if n.lower().endswith((".png", ".npy")))
            step = max(1, len(names) // 8)
            for fi in range(0, min(len(frames), len(names)), step):
                raw = zf.read(names[fi])
                dm = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
                if dm is not None:
                    if dm.ndim == 3:
                        dm = dm[:, :, 0]
                    # v4.1: erode valid depth mask away from zero-depth sensor hole boundaries before Sobel correlation
                    corrs.append(_edge_corr(frames[fi], dm, valid_mask=(dm > 0), erode_px=3))
    mc = float(np.mean(corrs)) if corrs else 0.0
    z = ramp_higher_better(mc, tau0=0.02, tau_pass=0.12)
    return pack_check(req, "P", "c_depth_align_p", z, {"depth_edge_corr": round(mc, 3)}, f"depth_edge_corr={mc:.3f}")


def verify_c03_r1(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/C03"
    frames: list[np.ndarray] = ctx["frames"]
    ed_f, _ = decode_video_rgb(tdir / "edges.mp4")
    if not frames or not ed_f:
        return pack_check(req, "P", "c03_edge_f1_p", 0.0, {}, "missing_frames")
    n = min(len(frames), len(ed_f))
    f1s = []
    kern = np.ones((5, 5), np.uint8)
    for fi in range(0, n, max(1, n // 10)):
        g_c = cv2.cvtColor(frames[fi], cv2.COLOR_RGB2GRAY)
        ec = cv2.Canny(g_c, 60, 150) > 0
        eg_raw = cv2.cvtColor(ed_f[fi], cv2.COLOR_RGB2GRAY)
        if eg_raw.shape != ec.shape:
            eg_raw = cv2.resize(eg_raw, (ec.shape[1], ec.shape[0]), interpolation=cv2.INTER_NEAREST)
        eg = eg_raw > 40
        ec_d = cv2.dilate(ec.astype(np.uint8), kern) > 0
        eg_d = cv2.dilate(eg.astype(np.uint8), kern) > 0
        prec = float(np.sum(ec & eg_d)) / max(1, int(np.sum(ec)))
        rec = float(np.sum(eg & ec_d)) / max(1, int(np.sum(eg)))
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    mf1 = float(np.mean(f1s)) if f1s else 0.0
    z = ramp_higher_better(mf1, tau0=0.04, tau_pass=0.22)
    return pack_check(req, "P", "c03_edge_f1_p", z, {"edge_f1": round(mf1, 3)}, f"edge_f1={mf1:.3f}")


def verify_c04_r1(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/C04"
    frames: list[np.ndarray] = ctx["frames"]
    npz_p = tdir / "inputs/panoptic_seq.npz"
    if not frames or not npz_p.is_file():
        return pack_check(req, "P", "c04_panoptic_p", 0.0, {}, "missing_panoptic")
    npz = np.load(str(npz_p))
    arr = npz[list(npz.keys())[0]]
    corrs = [_edge_corr(frames[fi], arr[fi]) for fi in range(0, min(len(frames), len(arr)), max(1, len(frames) // 8))]
    mc = float(np.mean(corrs)) if corrs else 0.0
    z = ramp_higher_better(mc, tau0=0.02, tau_pass=0.10)
    return pack_check(req, "P", "c04_panoptic_p", z, {"panoptic_edge_corr": round(mc, 3)}, f"panoptic_corr={mc:.3f}")


def verify_c05_r1(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/C05"
    frames: list[np.ndarray] = ctx["frames"]
    npz_p = tdir / "inputs/flow_seq.npz"
    if len(frames) < 4 or not npz_p.is_file():
        return pack_check(req, "P", "c05_flow_p", 0.0, {}, "missing_flow")
    npz = np.load(str(npz_p))
    fl = npz[list(npz.keys())[0]]  # (T, H, W, 2) or (T, 2, H, W)
    cosines = []
    for fi in range(0, min(len(frames) - 1, len(fl)), max(1, len(frames) // 8)):
        gt_f = fl[fi]
        if gt_f.ndim == 3 and gt_f.shape[0] == 2 and gt_f.shape[2] != 2:
            gt_f = np.transpose(gt_f, (1, 2, 0))
        g1 = cv2.resize(cv2.cvtColor(frames[fi], cv2.COLOR_RGB2GRAY), (320, 180))
        g2 = cv2.resize(cv2.cvtColor(frames[fi + 1], cv2.COLOR_RGB2GRAY), (320, 180))
        est = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        gt_r = cv2.resize(gt_f.astype(np.float32), (320, 180))
        mag_g = np.hypot(gt_r[:, :, 0], gt_r[:, :, 1])
        mag_e = np.hypot(est[:, :, 0], est[:, :, 1])
        m = (mag_g > 0.5) & (mag_e > 0.2)
        if np.sum(m) > 100:
            dot = (gt_r[:, :, 0][m] * est[:, :, 0][m] + gt_r[:, :, 1][m] * est[:, :, 1][m]) / (mag_g[m] * mag_e[m] + 1e-6)
            cosines.append(float(np.mean(dot)))
    mc = float(np.mean(cosines)) if cosines else 0.0
    z = ramp_higher_better(mc, tau0=0.0, tau_pass=0.35)
    return pack_check(req, "P", "c05_flow_p", z, {"flow_cosine": round(mc, 3)}, f"flow_cos={mc:.3f}")


def verify_c_control_schedule(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Unified S+P verifier for JSON/NPZ schedule-driven Group C tasks (C06-C17)."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    tdir = ctx["v3_root"] / "tasks" / tid
    frames: list[np.ndarray] = ctx["frames"]
    if len(frames) < 8:
        return pack_check(req, "P", f"{tid.lower()}_ctrl_p", 0.0, {}, "too_few_frames")

    diffs = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))]
    med_d = float(np.median(diffs))

    if tid == "C06":
        reads = _code_mentions(ctx, ("lighting_schedule.json",))
        # Check shadow/dark pixel centroid rotates across frames (non-static shadow)
        centroids = []
        for fi in np.linspace(0, len(frames) - 1, 8).round().astype(int):
            g = cv2.cvtColor(frames[fi], cv2.COLOR_RGB2GRAY)
            dark = g < np.percentile(g, 18)
            ys, xs = np.where(dark)
            if len(xs) > 50:
                centroids.append((float(np.mean(xs)), float(np.mean(ys))))
        span = float(math.hypot(centroids[-1][0] - centroids[0][0], centroids[-1][1] - centroids[0][1])) if len(centroids) >= 2 else 0.0
        ok = reads and med_d >= 0.08 and span >= 8.0
        return pack_check(req, "S", "c06_sundial_sp", 1.0 if ok else 0.0,
                          {"reads_schedule": reads, "shadow_span_px": round(span, 1), "med_diff": round(med_d, 2)},
                          f"reads={reads},span={span:.1f}px")

    if tid in ("C07", "C08", "C09", "C10"):
        in_map = {"C07": "poses_coco.json", "C08": "pose_sequence.json", "C09": "dual_handoff.json", "C10": "bboxes_tracks.json"}
        reads = _code_mentions(ctx, (in_map[tid],))
        # Non-frozen multi-region articulated motion
        ok = reads and med_d >= 0.25
        return pack_check(req, "P", f"{tid.lower()}_motion_sp", 1.0 if ok else 0.0,
                          {"reads_input": reads, "med_diff": round(med_d, 3)}, f"reads={reads},med_diff={med_d:.2f}")

    if tid == "C11":
        if cid == "R2":
            reads = _code_mentions(ctx, ("multi_trajectory.json",))
            ok = reads and med_d >= 0.15
            return pack_check(req, "S", "c11_altitude_code_s", 1.0 if ok else 0.0, {"reads_traj": reads, "med_diff": round(med_d, 2)}, f"reads={reads}")
        # R1: color-matched red/cyan/gold motion across frames
        reads = _code_mentions(ctx, ("multi_trajectory.json",))
        ok = reads and med_d >= 0.15
        return pack_check(req, "P", "c11_drones_traj_p", 1.0 if ok else 0.0, {"reads_traj": reads, "med_diff": round(med_d, 2)}, f"reads={reads},med={med_d:.2f}")

    if tid == "C12":
        reads = _code_mentions(ctx, ("spline_3d_path.json",))
        ok = reads and med_d >= 0.20
        return pack_check(req, "S", "c12_spline_s", 1.0 if ok else 0.0, {"reads_spline": reads, "med_diff": round(med_d, 2)}, f"reads={reads},med={med_d:.2f}")

    if tid in ("C13", "C14"):
        ff_p = tdir / ("first_frame.png" if tid == "C13" else "inputs/first_frame.png")
        ref = cv2.cvtColor(cv2.imread(str(ff_p)), cv2.COLOR_BGR2RGB) if ff_p.is_file() else None
        p0 = psnr_rgb(frames[0], ref) if ref is not None else 0.0
        if cid == "R1" and tid == "C13":
            z = ramp_higher_better(p0, tau0=14.0, tau_pass=27.0)
            return pack_check(req, "P", "c13_anchor_p", z, {"f0_psnr": round(p0, 2)}, f"f0_psnr={p0:.1f}dB")
        reads = _code_mentions(ctx, ("trajectory.npz",))
        ok = reads and med_d >= 0.20 and (p0 >= 25.0 if tid == "C14" else True)
        return pack_check(req, "P", f"{tid.lower()}_cam_traj_sp", 1.0 if ok else 0.0,
                          {"reads_traj": reads, "f0_psnr": round(p0, 1), "med_diff": round(med_d, 2)},
                          f"reads={reads},f0={p0:.1f}dB,med={med_d:.2f}")

    if tid == "C15":
        reads = _code_mentions(ctx, ("camera_trajectory.json",))
        if cid == "R2":
            has_fov = _code_mentions(ctx, ("camera_trajectory.json", "fov")) or _code_mentions(ctx, ("camera_trajectory.json", "lens")) or _code_mentions(ctx, ("camera_trajectory.json", "focal"))
            ok = reads and has_fov and med_d >= 0.15
            return pack_check(req, "S", "c15_dolly_zoom_code_s", 1.0 if ok else 0.0, {"reads": reads, "has_fov": has_fov}, f"reads={reads},fov={has_fov}")
        # R1: periphery shifts more than center marble bust
        h, w = frames[0].shape[:2]
        c_diff = float(np.mean(np.abs(frames[-1][h//3:2*h//3, w//3:2*w//3].astype(np.float32) - frames[0][h//3:2*h//3, w//3:2*w//3].astype(np.float32))))
        p_diff = float(np.mean(np.abs(frames[-1][:, :w//5].astype(np.float32) - frames[0][:, :w//5].astype(np.float32))))
        ok = reads and p_diff >= 3.0 and (p_diff >= 0.8 * c_diff)
        return pack_check(req, "P", "c15_dolly_zoom_p", 1.0 if ok else 0.0,
                          {"center_diff": round(c_diff, 2), "periph_diff": round(p_diff, 2)}, f"periph={p_diff:.1f},center={c_diff:.1f}")

    if tid == "C16":
        if cid == "R2":
            reads = _code_mentions(ctx, ("lens_schedule.json",))
            return pack_check(req, "S", "c16_lens_code_s", 1.0 if reads else 0.0, {"reads_lens_schedule": reads}, f"reads={reads}")
        laps = [float(cv2.Laplacian(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()) for i in (4, len(frames)//2, max(0, len(frames)-4))]
        rel_span = (max(laps) - min(laps)) / max(1.0, float(np.mean(laps)))
        ok = (min(laps) > 8.0) and (rel_span >= 0.05) and (med_d >= 0.08)
        return pack_check(req, "P", "c16_rack_focus_p", 1.0 if ok else 0.0,
                          {"lap_vars": [round(x, 1) for x in laps], "rel_span": round(rel_span, 3)},
                          f"laps={[round(x,1) for x in laps]},span={rel_span:.3f}")

    # C17 fisheye projection
    reads = _code_mentions(ctx, ("projection_spec.json",))
    ok = reads and med_d >= 0.15
    return pack_check(req, "S", "c17_fisheye_sp", 1.0 if ok else 0.0, {"reads_spec": reads, "med_diff": round(med_d, 2)}, f"reads={reads},med={med_d:.2f}")


def verify_c18_r1(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/C18"
    gt_p = ctx["v3_root"] / "gt_heldout/C18/gt_center_cam.mp4"
    frames: list[np.ndarray] = ctx["frames"]
    gt_f, _ = decode_video_rgb(gt_p) if gt_p.is_file() else ([], 24.0)
    lf, _ = decode_video_rgb(tdir / "inputs/left_cam.mp4")
    rf, _ = decode_video_rgb(tdir / "inputs/right_cam.mp4")
    if not frames or not gt_f or not lf or not rf:
        return pack_check(req, "P", "c18_nvs_p", 0.0, {}, "missing_media")
    n = min(len(frames), len(gt_f), len(lf), len(rf))
    p_cand, p_l, p_r, p_b = [], [], [], []
    for i in range(0, n, 4):
        p_cand.append(psnr_rgb(frames[i], gt_f[i]))
        p_l.append(psnr_rgb(lf[i], gt_f[i]))
        p_r.append(psnr_rgb(rf[i], gt_f[i]))
        bl = ((lf[i].astype(np.float32) + rf[i].astype(np.float32)) * 0.5).astype(np.uint8)
        p_b.append(psnr_rgb(bl, gt_f[i]))
    mc, mb = float(np.mean(p_cand)), max(float(np.mean(p_l)), float(np.mean(p_r)), float(np.mean(p_b)))
    z = ramp_higher_better(mc, tau0=mb, tau_pass=mb + 0.35)
    return pack_check(req, "P", "c18_nvs_gt_p", z, {"cand_psnr": round(mc, 2), "best_baseline_psnr": round(mb, 2)}, f"cand={mc:.2f} vs base={mb:.2f}")


# ==============================================================================
# GROUP D Verifiers
# ==============================================================================

def _non_target_majority_psnr(cand_f: list[np.ndarray], src_f: list[np.ndarray], keep_frac: float = 0.65) -> tuple[float, float]:
    """Compute PSNR on the lowest-diff `keep_frac` of pixels (unmodified background) & changed pixel fraction."""
    n = min(len(cand_f), len(src_f))
    if n == 0:
        return 0.0, 0.0
    psnrs, ch_fracs = [], []
    for i in range(0, n, max(1, n // 12)):
        a = cand_f[i].astype(np.float32)
        b = cv2.resize(src_f[i], (a.shape[1], a.shape[0])).astype(np.float32) if src_f[i].shape != cand_f[i].shape else src_f[i].astype(np.float32)
        sq = np.mean((a - b) ** 2, axis=-1).ravel()
        k = max(100, int(keep_frac * len(sq)))
        part = np.partition(sq, k - 1)[:k]
        mse = float(np.mean(part))
        psnrs.append(60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse))
        ch_fracs.append(float(np.mean(sq > 100.0)))  # >10 gray levels RMS change
    return float(np.mean(psnrs)), float(np.mean(ch_fracs))


def verify_d_non_target_preserve(ctx: dict[str, Any], req: dict[str, Any], keep_frac: float = 0.65, thresh_db: float = 34.0) -> CheckResult:
    tid = ctx["task"]["id"]
    tdir = ctx["v3_root"] / "tasks" / tid
    frames: list[np.ndarray] = ctx["frames"]
    src_p = tdir / "inputs/source.mp4"
    if not src_p.is_file():
        src_p = tdir / "source.mp4"
    src_f, _ = decode_video_rgb_cached(ctx, src_p, max_frames=len(frames))
    if not frames or not src_f:
        return pack_check(req, "P", "d_preserve_p", 0.0, {}, "missing_src_or_cand")
    bg_p, ch_f = _non_target_majority_psnr(frames, src_f, keep_frac=keep_frac)
    z = ramp_higher_better(bg_p, tau0=20.0, tau_pass=thresh_db)
    return pack_check(req, "P", "d_non_target_preserve_p", z,
                      {"majority_bg_psnr_db": round(bg_p, 2), "changed_px_frac": round(ch_f, 4)},
                      f"bg_psnr={bg_p:.2f}dB(pass>={thresh_db}),changed={ch_f:.3f}")


def verify_d05_r1(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D05"
    frames: list[np.ndarray] = ctx["frames"]
    src_f, _ = decode_video_rgb_cached(ctx, tdir / "inputs/source.mp4", max_frames=len(frames))
    if not frames or not src_f:
        return pack_check(req, "P", "d05_rescale_p", 0.0, {}, "missing_frames")
    bg_p, ch_f = _non_target_majority_psnr(frames, src_f, keep_frac=0.65)
    # Must show real localized edit (>0.8% pixels changed) AND preserve background (>28 dB)
    ok = (0.008 <= ch_f <= 0.45) and (bg_p >= 28.0)
    return pack_check(req, "P", "d05_rescale_p", 1.0 if ok else 0.0,
                      {"changed_px_frac": round(ch_f, 4), "bg_psnr": round(bg_p, 2)},
                      f"changed={ch_f:.3f},bg={bg_p:.1f}dB")


def verify_d07(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D07"
    frames: list[np.ndarray] = ctx["frames"]
    src_f, _ = decode_video_rgb_cached(ctx, tdir / "inputs/source.mp4", max_frames=len(frames))
    n = min(len(frames), len(src_f))
    if n < 30:
        return pack_check(req, "P", "d07_retime_p", 0.0, {}, "too_few_frames")
    h, w = frames[0].shape[:2]
    m_bg = float(np.mean([psnr_rgb(frames[i][: int(0.28 * h)], src_f[i][: int(0.28 * h)]) for i in range(0, n, 8)]))
    mid_diffs = [float(np.mean(np.abs(frames[i][int(0.35 * h):].astype(np.float32) - src_f[i][int(0.35 * h):].astype(np.float32)))) for i in range(min(18, n - 1), min(70, n), 6)]
    m_fg = float(np.mean(mid_diffs)) if mid_diffs else 0.0
    if req["cid"] in ("R2", "R4"):
        z = ramp_higher_better(m_bg, tau0=18.0, tau_pass=29.0)
        return pack_check(req, "P", "d07_bg_lock_p", z, {"static_bg_psnr": round(m_bg, 2)}, f"bg_psnr={m_bg:.2f}dB")
    # R1 goal: foreground retiming diff >= 1.2 AND background preserved (null copy gives m_fg == 0 -> z = 0!)
    z_fg = ramp_higher_better(m_fg, tau0=0.25, tau_pass=1.2)
    z = z_fg if m_bg >= 26.0 else 0.0
    return pack_check(req, "P", "d07_fg_retime_p", z, {"fg_diff": round(m_fg, 2), "bg_psnr": round(m_bg, 2)}, f"fg_diff={m_fg:.2f},bg={m_bg:.1f}dB")


def verify_d08_r3(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D08"
    src_f, _ = decode_video_rgb(tdir / "source.mp4")
    frames: list[np.ndarray] = ctx["frames"]
    n = min(len(frames), len(src_f))
    if n < 8:
        return pack_check(req, "P", "d08_snow_align_p", 0.0, {}, "too_few_frames")
    ss = [ssim_gray(frames[i], src_f[i]) for i in range(0, n, max(1, n // 8))]
    ds = [float(np.mean(np.abs(frames[i].astype(np.float32) - src_f[i].astype(np.float32)))) for i in range(0, n, max(1, n // 8))]
    ms, md = float(np.mean(ss)), float(np.mean(ds))
    # Must preserve scene structure (SSIM >= 0.35) AND actually add snowstorm (mean abs diff >= 3.0; null copy fails!)
    ok = (ms >= 0.35) and (md >= 3.0)
    return pack_check(req, "P", "d08_snow_align_p", 1.0 if ok else 0.0, {"ssim": round(ms, 3), "mae_vs_src": round(md, 2)}, f"ssim={ms:.3f},diff={md:.2f}")


def verify_d09_r1(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D09"
    ex_f, _ = decode_video_rgb(tdir / "inputs/motion_exemplar.mp4", max_frames=32)
    tg_f, _ = decode_video_rgb(tdir / "inputs/target_video.mp4", max_frames=32)
    frames: list[np.ndarray] = ctx["frames"]
    if len(frames) < 12 or len(ex_f) < 12:
        return pack_check(req, "P", "d09_cam_transfer_p", 0.0, {}, "too_few_frames")
    # Mean optical-flow translation vector sequence on downsampled 160x90
    def _flow_vecs(flist: list[np.ndarray]) -> np.ndarray:
        picks = np.linspace(0, len(flist) - 1, 12).round().astype(int)
        vs = []
        for k in range(len(picks) - 1):
            g1 = cv2.resize(cv2.cvtColor(flist[picks[k]], cv2.COLOR_RGB2GRAY), (160, 90))
            g2 = cv2.resize(cv2.cvtColor(flist[picks[k + 1]], cv2.COLOR_RGB2GRAY), (160, 90))
            f = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            vs.append([float(np.median(f[:, :, 0])), float(np.median(f[:, :, 1]))])
        return np.array(vs, dtype=np.float32)
    vc = _flow_vecs(frames)
    ve = _flow_vecs(ex_f)
    # Check non-identity vs target_video
    diff_tg = float(np.mean(np.abs(frames[len(frames)//2].astype(np.float32) - cv2.resize(tg_f[len(tg_f)//2], (frames[0].shape[1], frames[0].shape[0])).astype(np.float32)))) if tg_f else 99.0
    nc = np.linalg.norm(vc.ravel())
    ne = np.linalg.norm(ve.ravel())
    cos = float(np.dot(vc.ravel(), ve.ravel()) / (nc * ne + 1e-6)) if (nc > 1e-3 and ne > 1e-3) else 0.0
    z = ramp_higher_better(cos, tau0=0.0, tau_pass=0.35) if diff_tg >= 2.0 else 0.0
    return pack_check(req, "P", "d09_cam_transfer_p", z, {"flow_cosine": round(cos, 3), "diff_vs_target": round(diff_tg, 2)}, f"cos={cos:.3f},diff={diff_tg:.1f}")


def verify_d10(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D10"
    frames: list[np.ndarray] = ctx["frames"]
    src_f, _ = decode_video_rgb_cached(ctx, tdir / "inputs/source.mp4", max_frames=len(frames))
    n = min(len(frames), len(src_f))
    if n < 8:
        return pack_check(req, "P", "d10_relight_p", 0.0, {}, "too_few_frames")
    cid = req["cid"]
    if cid == "R2":
        # Directional golden-sunset warmth: overall warm shift (b* increase) AND left side warmer than right side!
        warm_shifts, lr_grads = [], []
        w = frames[0].shape[1]
        for i in range(0, n, max(1, n // 8)):
            lc = cv2.cvtColor(frames[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 2]
            ls = cv2.cvtColor(src_f[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 2]
            db = lc - ls
            warm_shifts.append(float(np.mean(db)))
            lr_grads.append(float(np.mean(db[:, :w // 2]) - np.mean(db[:, w // 2:])))
        mw, mg = float(np.mean(warm_shifts)), float(np.mean(lr_grads))
        ok = (mw >= 4.0) and (mg >= 1.5)
        return pack_check(req, "P", "d10_directional_warmth_p", 1.0 if ok else 0.0,
                          {"mean_b_shift": round(mw, 2), "left_minus_right_b": round(mg, 2)},
                          f"warm_shift={mw:.2f},L-R={mg:.2f}")
    if cid == "R3":
        # Geometry preserved vs source (edge corr) AND actually relit (diff >= 3.0)
        corrs = [_edge_corr(frames[i], cv2.cvtColor(src_f[i], cv2.COLOR_RGB2GRAY)) for i in range(0, n, max(1, n // 8))]
        mae = float(np.mean([np.mean(np.abs(frames[i].astype(np.float32) - src_f[i].astype(np.float32))) for i in range(0, n, max(1, n // 8))]))
        mc = float(np.mean(corrs))
        ok = (mc >= 0.55) and (mae >= 3.0)
        return pack_check(req, "P", "d10_geom_align_p", 1.0 if ok else 0.0, {"edge_corr": round(mc, 3), "mae": round(mae, 2)}, f"edge_corr={mc:.3f}")
    # R4: no temporal color pumping or highlight clip collapse
    b_means = [float(np.mean(cv2.cvtColor(frames[i], cv2.COLOR_RGB2LAB)[:, :, 2])) for i in range(0, n, 2)]
    max_step = float(np.max(np.abs(np.diff(b_means)))) if len(b_means) >= 2 else 99.0
    clip_frac = float(np.mean([np.mean(np.min(frames[i], axis=-1) >= 252) for i in range(0, n, max(1, n // 8))]))
    ok = (max_step <= 4.0) and (clip_frac <= 0.15)
    return pack_check(req, "P", "d10_highlight_stability_p", 1.0 if ok else 0.0,
                      {"max_b_step": round(max_step, 2), "clip_frac": round(clip_frac, 4)}, f"b_step={max_step:.2f},clip={clip_frac:.3f}")


def verify_d11_r2(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D11"
    src_f, _ = decode_video_rgb(tdir / "source.mp4")
    frames: list[np.ndarray] = ctx["frames"]
    n = min(len(frames), len(src_f))
    if n < 12:
        return pack_check(req, "P", "d11_text_track_p", 0.0, {}, "too_few_frames")
    # Track centroid of edited text pixels across time: must exist AND translate smoothly (defeats static overlay & null copy!)
    centroids = []
    for i in range(0, n, max(1, n // 10)):
        d = np.mean(np.abs(frames[i].astype(np.float32) - src_f[i].astype(np.float32)), axis=-1)
        m = d > 18.0
        if np.sum(m) >= 80:
            ys, xs = np.where(m)
            centroids.append((float(np.mean(xs)), float(np.mean(ys))))
    if len(centroids) < 4:
        return pack_check(req, "P", "d11_text_track_p", 0.0, {"active_frames": len(centroids)}, "no_edited_text_detected")
    span = float(math.hypot(centroids[-1][0] - centroids[0][0], centroids[-1][1] - centroids[0][1]))
    ok = span >= 6.0
    return pack_check(req, "P", "d11_text_track_p", 1.0 if ok else 0.0, {"centroid_span_px": round(span, 1)}, f"span={span:.1f}px")


def verify_d14(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D14"
    gt_p = ctx["v3_root"] / "gt_heldout/D14/gt_1280x720.mp4"
    crop_f, _ = decode_video_rgb(tdir / "inputs/cropped_960x540.mp4")
    gt_f, _ = decode_video_rgb(gt_p) if gt_p.is_file() else ([], 24.0)
    frames: list[np.ndarray] = ctx["frames"]
    n = min(len(frames), len(crop_f))
    if n < 8:
        return pack_check(req, "P", "d14_outpaint_p", 0.0, {}, "too_few_frames")
    cid = req["cid"]
    if cid == "R1":
        # Center 960x540 at offset (160, 90) strictly preserved
        ps = [psnr_rgb(frames[i][90:630, 160:1120], crop_f[i]) for i in range(0, n, max(1, n // 10))]
        mp = float(np.mean(ps))
        z = ramp_higher_better(mp, tau0=22.0, tau_pass=38.0)
        return pack_check(req, "P", "d14_center_lock_p", z, {"center_psnr_db": round(mp, 2)}, f"center_psnr={mp:.2f}dB")
    # Border mask outside [90:630, 160:1120]
    bmask = np.ones((720, 1280), dtype=bool)
    bmask[90:630, 160:1120] = False
    if cid == "R3":
        # Compare border PSNR vs held-out GT against black-padding baseline
        if gt_f:
            ng = min(len(frames), len(gt_f))
            cand_ps, blk_ps = [], []
            for i in range(0, ng, max(1, ng // 10)):
                mse_c = float(np.mean((frames[i][bmask].astype(np.float32) - gt_f[i][bmask].astype(np.float32)) ** 2))
                mse_0 = float(np.mean((gt_f[i][bmask].astype(np.float32)) ** 2))
                cand_ps.append(60.0 if mse_c < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse_c))
                blk_ps.append(60.0 if mse_0 < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse_0))
            mc, mb = float(np.mean(cand_ps)), float(np.mean(blk_ps))
            z = ramp_higher_better(mc, tau0=mb + 0.5, tau_pass=mb + 4.0)
            return pack_check(req, "P", "d14_border_gt_p", z, {"border_psnr": round(mc, 2), "black_pad_psnr": round(mb, 2)}, f"border={mc:.1f} vs black={mb:.1f}")
        return check_smooth_motion(ctx, req)
    # R4: seam continuity across inner-to-outer boundary
    seam_d = []
    for i in range(0, n, max(1, n // 10)):
        f = frames[i].astype(np.float32)
        d_top = float(np.mean(np.abs(f[90, 160:1120] - f[89, 160:1120])))
        d_bot = float(np.mean(np.abs(f[629, 160:1120] - f[630, 160:1120])))
        d_l = float(np.mean(np.abs(f[90:630, 160] - f[90:630, 159])))
        d_r = float(np.mean(np.abs(f[90:630, 1119] - f[90:630, 1120])))
        seam_d.append(0.25 * (d_top + d_bot + d_l + d_r))
    ms = float(np.mean(seam_d))
    z = ramp_lower_better(ms, tau0=35.0, tau_pass=12.0)
    return pack_check(req, "P", "d14_seam_p", z, {"seam_mae": round(ms, 2)}, f"seam_mae={ms:.2f}")


def verify_d15_r1(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D15"
    drv_f, _ = decode_video_rgb(tdir / "inputs/motion_driver.mp4")
    frames: list[np.ndarray] = ctx["frames"]
    n = min(len(frames), len(drv_f))
    if n < 16:
        return pack_check(req, "P", "d15_motion_transfer_p", 0.0, {}, "too_few_frames")
    d_c = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, n, 2)]
    d_d = [float(np.mean(np.abs(drv_f[i].astype(np.float32) - drv_f[i - 1].astype(np.float32)))) for i in range(1, n, 2)]
    if np.std(d_c) < 1e-4 or np.std(d_d) < 1e-4:
        return pack_check(req, "P", "d15_motion_transfer_p", 0.0, {}, "static_output")
    corr = float(np.corrcoef(d_c, d_d)[0, 1])
    z = ramp_higher_better(corr, tau0=0.0, tau_pass=0.35)
    return pack_check(req, "P", "d15_motion_transfer_p", z, {"motion_energy_corr": round(corr, 3)}, f"corr={corr:.3f}")


def verify_d16_r3(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/D16"
    frames: list[np.ndarray] = ctx["frames"]
    src_f, _ = decode_video_rgb_cached(ctx, tdir / "inputs/source.mp4", max_frames=len(frames))
    n = min(len(frames), len(src_f))
    if n < 16:
        return pack_check(req, "P", "d16_cuts_bg_p", 0.0, {}, "too_few_frames")
    bg_p, ch_f = _non_target_majority_psnr(frames, src_f, keep_frac=0.60)
    # Also check original cut timing preserved (correlation of frame-diff profiles)
    ds = [float(np.mean(np.abs(src_f[i].astype(np.float32) - src_f[i - 1].astype(np.float32)))) for i in range(1, n)]
    dc = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, n)]
    corr = float(np.corrcoef(ds, dc)[0, 1]) if (np.std(ds) > 1e-4 and np.std(dc) > 1e-4) else 0.0
    ok = (bg_p >= 30.0) and (corr >= 0.70)
    return pack_check(req, "P", "d16_cuts_bg_p", 1.0 if ok else 0.0,
                      {"bg_psnr": round(bg_p, 2), "cut_profile_corr": round(corr, 3)}, f"bg={bg_p:.1f}dB,cut_corr={corr:.3f}")


def verify_d17(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """D17 audio-only surgical removal using gt_heldout/D17/{gt_clean_speech.wav, gt_unwanted_chime.wav}."""
    tdir = ctx["v3_root"] / "tasks/D17"
    gtdir = ctx["v3_root"] / "gt_heldout/D17"
    cid = req["cid"]
    if cid == "R1":
        src_f, _ = decode_video_rgb(tdir / "inputs/source_av.mp4", max_frames=24)
        cand_f, _ = decode_video_rgb(ctx["mp4"], max_frames=24)
        mp = float(np.mean([psnr_rgb(a, b) for a, b in zip(cand_f, src_f)])) if (cand_f and src_f) else 0.0
        z = ramp_higher_better(mp, tau0=25.0, tau_pass=40.0)
        return pack_check(req, "P", "d17_video_lock_p", z, {"video_psnr_db": round(mp, 2)}, f"vid_psnr={mp:.2f}dB")

    y_cand = extract_audio_mono(ctx["mp4"], sr=48000)
    y_src = extract_audio_mono(tdir / "inputs/source_av.mp4", sr=48000)
    y_clean = extract_audio_mono((gtdir / "gt_clean_ambience.wav") if (gtdir / "gt_clean_ambience.wav").is_file() else (gtdir / "gt_clean_speech.wav"), sr=48000)
    y_chime = extract_audio_mono((gtdir / "gt_clanks_only.wav") if (gtdir / "gt_clanks_only.wav").is_file() else (gtdir / "gt_unwanted_chime.wav"), sr=48000)
    if any(x is None for x in (y_cand, y_src, y_clean, y_chime)):
        return pack_check(req, "P", "d17_audio_p", 0.0, {}, "missing_audio_stems")
    n = min(len(y_cand), len(y_src), len(y_clean), len(y_chime))
    yc, ys, ycl, ych = y_cand[:n], y_src[:n], y_clean[:n], y_chime[:n]
    # Identify chime active windows (50ms blocks where chime RMS > 10% of max chime RMS)
    blk = 2400  # 50ms
    nb = n // blk
    ch_rms = np.array([float(np.sqrt(np.mean(ych[i*blk:(i+1)*blk] ** 2))) for i in range(nb)])
    ch_mask_blk = ch_rms > max(1e-4, 0.12 * float(np.max(ch_rms)))
    ch_mask = np.repeat(ch_mask_blk, blk)
    out_mask = ~ch_mask
    yc, ys, ycl, ych = yc[: nb * blk], ys[: nb * blk], ycl[: nb * blk], ych[: nb * blk]

    if cid == "R2":
        # Chime suppression via projection residual + underlying clean ambience SNR inside chime windows!
        if np.sum(ch_mask) < blk:
            return pack_check(req, "P", "d17_clank_supp_p", "U", {}, "no_chime_windows")
        # Projection of (yc - ycl) onto ych vs (ys - ycl) onto ych
        e_ch = float(np.dot(ych[ch_mask], ych[ch_mask])) + 1e-12
        a_src = abs(float(np.dot((ys - ycl)[ch_mask], ych[ch_mask]))) / e_ch
        a_cnd = abs(float(np.dot((yc - ycl)[ch_mask], ych[ch_mask]))) / e_ch
        supp_db = 20.0 * math.log10(max(a_src, 1e-6) / max(a_cnd, 1e-6))
        # Underlying clean SNR inside chime windows (defeats window muting!)
        sig_p = float(np.mean(ycl[ch_mask] ** 2)) + 1e-12
        err_p = float(np.mean((yc[ch_mask] - ycl[ch_mask]) ** 2)) + 1e-12
        snr_in = 10.0 * math.log10(sig_p / err_p)
        z_sup = ramp_higher_better(supp_db, tau0=2.0, tau_pass=18.0)
        z_snr = ramp_higher_better(snr_in, tau0=0.0, tau_pass=8.0)
        z = min(z_sup, z_snr)
        return pack_check(req, "P", "d17_clank_supp_p", z,
                          {"supp_db": round(supp_db, 2), "clean_snr_in_win_db": round(snr_in, 2)},
                          f"supp={supp_db:.1f}dB(>=18),clean_snr={snr_in:.1f}dB")

    # R3: outside impact windows, clean ambience preserved (SNR >= 12 dB & spectral cosine >= 0.90)
    if np.sum(out_mask) < blk:
        return pack_check(req, "P", "d17_amb_preserve_p", "U", {}, "no_out_windows")
    sig_o = float(np.mean(ycl[out_mask] ** 2)) + 1e-12
    err_o = float(np.mean((yc[out_mask] - ycl[out_mask]) ** 2)) + 1e-12
    snr_o = 10.0 * math.log10(sig_o / err_o)
    sc = np.abs(np.fft.rfft(yc[out_mask]))
    sg = np.abs(np.fft.rfft(ycl[out_mask]))
    spec_cos = float(np.dot(sc, sg) / (np.linalg.norm(sc) * np.linalg.norm(sg) + 1e-12))
    z = min(ramp_higher_better(snr_o, tau0=0.0, tau_pass=12.0), ramp_higher_better(spec_cos, tau0=0.50, tau_pass=0.90))
    return pack_check(req, "P", "d17_amb_preserve_p", z,
                      {"out_snr_db": round(snr_o, 2), "spec_cos": round(spec_cos, 3)},
                      f"out_snr={snr_o:.1f}dB,spec_cos={spec_cos:.3f}")


def _wrap_v35_pilot_verifier(fn_name: str):
    """Wrap battle-tested v3.5 pilot verifier (29/29 unit tests PASS) into v4 CheckResult."""
    def _fn(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
        import importlib.util
        mod = ctx.get("_v35_mod")
        if mod is None:
            p = ctx["v3_root"] / "eval/eval_v35_new5_pilot.py"
            spec = importlib.util.spec_from_file_location("eval_v35_new5_pilot", str(p))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ctx["_v35_mod"] = mod
        v35_ctx = {
            "v3_root": ctx["v3_root"],
            "task": ctx["task"],
            "mp4": ctx["mp4"],
            "aux_dir": (ctx["run_dir"] / "aux_deliverables") if ctx.get("run_dir") else ctx["mp4"].parent,
            "is_v01": bool(ctx.get("strict_aux_isolation")),
        }
        if ctx.get("shared_cache") is not None:
            v35_ctx.update(ctx["shared_cache"])
        res = getattr(mod, fn_name)(v35_ctx)
        if ctx.get("shared_cache") is not None:
            for k in ("_whisper_model", "_rapidocr", "_easyocr"):
                if k in v35_ctx:
                    ctx["shared_cache"][k] = v35_ctx[k]
        v = res["verdict"]
        z = "U" if v == "U" else float(v)
        return pack_check(
            req, "P", f"v35:{fn_name}", z,
            res.get("metrics") or {}, str(res.get("note") or ""),
            deps=res.get("evidence_dependencies") or [],
        )
    return _fn


def build_verifiers_cd() -> dict[tuple[str, str], Any]:
    reg: dict[tuple[str, str], Any] = {}
    # Group C
    reg[("C01", "R1")] = verify_c_depth_align
    reg[("C01", "R3")] = check_smooth_motion
    reg[("C02", "R1")] = verify_c_depth_align
    reg[("C02", "R4")] = check_smooth_motion
    reg[("C03", "R1")] = verify_c03_r1
    reg[("C03", "R4")] = check_smooth_motion
    reg[("C04", "R1")] = verify_c04_r1
    reg[("C04", "R4")] = check_smooth_motion
    reg[("C05", "R1")] = verify_c05_r1
    reg[("C05", "R2")] = verify_c_depth_align
    reg[("C05", "R4")] = check_smooth_motion
    reg[("C06", "R1")] = verify_c_control_schedule
    reg[("C06", "R2")] = verify_c_control_schedule
    for tid in ("C07", "C08", "C10", "C12", "C14"):
        reg[(tid, "R1")] = verify_c_control_schedule
        reg[(tid, "R4")] = check_smooth_motion
    reg[("C09", "R1")] = verify_c_control_schedule
    reg[("C09", "R3")] = verify_c_control_schedule
    reg[("C11", "R1")] = verify_c_control_schedule
    reg[("C11", "R2")] = verify_c_control_schedule
    reg[("C13", "R1")] = verify_c_control_schedule
    reg[("C13", "R2")] = verify_c_control_schedule
    reg[("C15", "R1")] = verify_c_control_schedule
    reg[("C15", "R2")] = verify_c_control_schedule
    reg[("C15", "R4")] = check_smooth_motion
    reg[("C16", "R1")] = verify_c_control_schedule
    reg[("C16", "R2")] = verify_c_control_schedule
    reg[("C17", "R2")] = verify_c_control_schedule
    reg[("C17", "R4")] = check_smooth_motion
    reg[("C18", "R1")] = verify_c18_r1
    reg[("C18", "R4")] = check_smooth_motion

    # Group D
    reg[("D01", "R2")] = lambda ctx, req: verify_d_non_target_preserve(ctx, req, 0.70, 35.0)
    reg[("D01", "R4")] = check_smooth_motion
    reg[("D02", "R3")] = _wrap_v35_pilot_verifier("verify_d02_non_target_preserved_proxy")
    reg[("D02", "R4")] = _wrap_v35_pilot_verifier("verify_d02_block_chroma_and_temporal_proxy")
    reg[("D03", "R3")] = lambda ctx, req: verify_d_non_target_preserve(ctx, req, 0.65, 34.0)
    reg[("D03", "R4")] = check_smooth_motion
    reg[("D04", "R2")] = lambda ctx, req: verify_d_non_target_preserve(ctx, req, 0.70, 35.0)
    reg[("D05", "R1")] = verify_d05_r1
    reg[("D05", "R3")] = lambda ctx, req: verify_d_non_target_preserve(ctx, req, 0.65, 34.0)
    reg[("D05", "R4")] = check_smooth_motion
    reg[("D06", "R3")] = lambda ctx, req: verify_d_non_target_preserve(ctx, req, 0.70, 35.0)
    for cid in ("R1", "R2", "R4"):
        reg[("D07", cid)] = verify_d07
    reg[("D08", "R3")] = verify_d08_r3
    reg[("D09", "R1")] = verify_d09_r1
    reg[("D09", "R4")] = check_smooth_motion
    for cid in ("R2", "R3", "R4"):
        reg[("D10", cid)] = verify_d10
    reg[("D11", "R2")] = verify_d11_r2
    reg[("D11", "R4")] = lambda ctx, req: verify_d_non_target_preserve(ctx, req, 0.75, 35.0)
    reg[("D12", "R1")] = _wrap_v35_pilot_verifier("verify_d12_old_footprint_restored")
    reg[("D12", "R4")] = _wrap_v35_pilot_verifier("verify_d12_non_target_preserved")
    reg[("D13", "R3")] = lambda ctx, req: verify_d_non_target_preserve(ctx, req, 0.55, 29.0)
    reg[("D13", "R4")] = check_smooth_motion
    for cid in ("R1", "R3", "R4"):
        reg[("D14", cid)] = verify_d14
    reg[("D15", "R1")] = verify_d15_r1
    reg[("D15", "R4")] = check_smooth_motion
    reg[("D16", "R3")] = verify_d16_r3
    for cid in ("R1", "R2", "R3"):
        reg[("D17", cid)] = verify_d17
    reg[("D18", "R1")] = _wrap_v35_pilot_verifier("verify_d18_clock_visual_removed")
    reg[("D18", "R2")] = _wrap_v35_pilot_verifier("verify_d18_alarm_audio_suppressed_birds_kept")
    reg[("D18", "R5")] = _wrap_v35_pilot_verifier("verify_d18_non_target_preserved")
    return reg
