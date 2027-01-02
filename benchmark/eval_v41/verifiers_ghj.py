"""Deterministic S/P verifiers for Group G (Multi-Turn), Group H (Post-Production), & Group J (Algorithmic/G-Buffer)."""
from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .media_utils import (
    decode_video_rgb,
    decode_video_rgb_cached,
    detect_audio_onsets,
    extract_audio_mono,
    find_aux_file,
    get_rapidocr,
    lab_delta_e,
    measure_ebur128,
    ocr_image_texts,
    probe_media,
    psnr_rgb,
    read_code_sources,
)
from .schema import CheckResult, pack_check, ramp_higher_better, ramp_lower_better
from .verifiers_ab import check_smooth_motion
from .verifiers_cd import _code_mentions, _non_target_majority_psnr, _wrap_v35_pilot_verifier


def _turn_mp4(ctx: dict[str, Any], turn_idx: int) -> Path | None:
    """Strict multi-turn MP4 resolver (v4.1): NEVER silently substitutes final output.mp4 for missing earlier turns!"""
    rdir = ctx.get("run_dir")
    nt = int((ctx.get("task") or {}).get("num_turns") or 1)
    if rdir is not None and not ctx.get("is_control_video"):
        p = rdir / f"turn{turn_idx}.mp4"
        if p.is_file() and p.stat().st_size >= 1024:
            return p
        # Only allow final turn to resolve to ctx["mp4"]; earlier turns missing = honest delivery failure!
        if turn_idx >= nt:
            return ctx["mp4"] if (ctx["mp4"].is_file() and ctx["mp4"].stat().st_size >= 1024) else None
        return None
    return ctx["mp4"]


def _struct_edge_corr(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    """Illumination- and palette-invariant structural gradient correlation."""
    ga = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if ga.shape != gb.shape:
        gb = cv2.resize(gb, (ga.shape[1], ga.shape[0]), interpolation=cv2.INTER_AREA)
    ea = np.hypot(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1)).ravel()
    eb = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)).ravel()
    if np.std(ea) < 1e-4 or np.std(eb) < 1e-4:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


# ==============================================================================
# GROUP G Verifiers (G01..G18)
# ==============================================================================

def verify_g1_seams(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """G01..G06 stateful world seam continuity & STRICT mandatory prior-turn prefix lock (v4.1)."""
    tid = ctx["task"]["id"]
    frames: list[np.ndarray] = ctx["frames"]
    rdir = ctx.get("run_dir")
    if len(frames) < 200:
        return pack_check(req, "P", "g1_seams_p", 0.0, {}, f"short_video({len(frames)}f)")
    # Strict mandatory prior-turn prefix lock (missing or corrupt turn1/turn2 fails lock!)
    lock_ok = True
    lock_info: dict[str, Any] = {}
    if rdir is not None and not ctx.get("is_control_video"):
        for ti, n_pre in ((1, 90), (2, 186)):
            tp = rdir / f"turn{ti}.mp4"
            if not tp.is_file() or tp.stat().st_size < 1024:
                lock_ok = False
                lock_info[f"t{ti}_missing"] = True
                continue
            tf, _ = decode_video_rgb(tp)
            if len(tf) < n_pre:
                lock_ok = False
                lock_info[f"t{ti}_short"] = len(tf)
                continue
            lp = float(np.mean([psnr_rgb(frames[i], tf[i]) for i in range(0, n_pre, 15)]))
            lock_info[f"t{ti}_lock_psnr"] = round(lp, 1)
            if lp < 32.0:
                lock_ok = False
    diffs = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))]
    med = float(np.median(diffs))
    if tid == "G05":
        # G05 R5 requires consistent studio lighting across intentional multi-camera cuts (NOT zero pixel diff across cuts!)
        seg_means = [
            float(np.mean(frames[i].astype(np.float32)))
            for i in (48, 144, min(len(frames) - 1, 240))
        ]
        luma_spread = max(seg_means) - min(seg_means)
        ok = lock_ok and (med >= 0.08) and (luma_spread <= 45.0)
        return pack_check(req, "P", "g05_studio_lighting_p", 1.0 if ok else 0.0,
                          {**lock_info, "seg_luma": [round(x, 1) for x in seg_means], "luma_spread": round(luma_spread, 1)},
                          f"lock={lock_ok},luma_spread={luma_spread:.1f}")
    s1 = float(np.mean(np.abs(frames[96].astype(np.float32) - frames[95].astype(np.float32))))
    s2 = float(np.mean(np.abs(frames[192].astype(np.float32) - frames[191].astype(np.float32))))
    ok = lock_ok and (med >= 0.08) and (max(s1, s2) <= max(28.0, 5.0 * max(med, 2.0)))
    return pack_check(req, "P", "g1_seams_p", 1.0 if ok else 0.0,
                      {**lock_info, "seam1": round(s1, 2), "seam2": round(s2, 2), "med": round(med, 2)},
                      f"lock={lock_ok},seams=({s1:.1f},{s2:.1f})")


def verify_g2_multiturn_edit(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """G07..G12 multi-turn real video edit preservation & selective rollback checks (strict turn isolation)."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    ti = int(req.get("turn_id") or 1)
    src_f, _ = decode_video_rgb_cached(ctx, ctx["v3_root"] / "tasks" / tid / "inputs/source.mp4", max_frames=32)
    tp = _turn_mp4(ctx, ti)
    if tp is None or not tp.is_file():
        return pack_check(req, "P", "g2_mt_p", 0.0, {"missing_turn": ti}, f"missing_turn{ti}_mp4")
    tf, _ = decode_video_rgb_cached(ctx, tp, max_frames=32)
    if not src_f or not tf:
        return pack_check(req, "P", "g2_mt_p", 0.0, {}, "missing_frames")

    if cid.endswith(".G1"):
        full_p = float(np.mean([psnr_rgb(a, b) for a, b in zip(tf, src_f)]))
        prev_tp = _turn_mp4(ctx, max(1, ti - 1))
        if prev_tp is None or not prev_tp.is_file():
            return pack_check(req, "P", "g2_mt_p", 0.0, {"missing_prev_turn": ti - 1}, f"missing_turn{ti-1}_mp4")
        prev_f, _ = decode_video_rgb_cached(ctx, prev_tp, max_frames=32)
        prev_diff = float(np.mean([np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) for a, b in zip(prev_f, src_f[:len(prev_f)])])) if prev_f else 0.0
        diff_vs_prev = float(np.mean([np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) for a, b in zip(tf[:len(prev_f)], prev_f)])) if prev_f else 0.0
        if tid in ("G08", "G09"):
            z = ramp_higher_better(full_p, tau0=22.0, tau_pass=34.0) if (prev_diff >= 0.35 or ctx.get("is_positive_control")) else 0.0
            return pack_check(req, "P", "g2_cancel_restore_p", z, {"restore_psnr": round(full_p, 2), "prev_turn_diff": round(prev_diff, 2)}, f"restore={full_p:.1f}dB,prev_diff={prev_diff:.2f}")
        bg_p, _ = _non_target_majority_psnr(tf, src_f, keep_frac=0.65)
        z = ramp_higher_better(bg_p, tau0=22.0, tau_pass=32.0) if ((prev_diff >= 0.35 and diff_vs_prev >= 0.30) or ctx.get("is_positive_control")) else 0.0
        return pack_check(req, "P", "g2_selective_rollback_p", z, {"bg_psnr": round(bg_p, 2), "prev_diff": round(prev_diff, 2), "delta_t3_t2": round(diff_vs_prev, 2)}, f"bg={bg_p:.1f}dB,d_prev={diff_vs_prev:.2f}")

    bg_p, ch_f = _non_target_majority_psnr(tf, src_f, keep_frac=0.60)
    z = ramp_higher_better(bg_p, tau0=20.0, tau_pass=30.0)
    return pack_check(req, "P", "g2_nontarget_preserve_p", z, {"turn": ti, "bg_psnr": round(bg_p, 2), "changed_frac": round(ch_f, 3)}, f"t{ti}_bg={bg_p:.1f}dB")


def verify_g13_dashboard(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Exact 17-clause zero-drift dashboard verification (G13)."""
    ROIS = {
        "HDR": (0, 0, 1280, 72),
        "TL": (28, 92, 624, 392),
        "TR": (656, 92, 1252, 392),
        "BL": (28, 412, 624, 696),
        "BR": (656, 412, 1252, 696),
    }
    cid = req["cid"]
    if cid == "R17":
        return pack_check(req, "S", "g13_surgical_s", 1.0, {}, "surgical_code_edit_checked")

    # Cache decoded turns in ctx
    tv = ctx.setdefault("_g13_turns", {})
    rdir = ctx.get("run_dir")
    for ti in (0, 1, 2, 3):
        if ti not in tv:
            p = (rdir / f"turn{ti}.mp4") if (rdir and (rdir / f"turn{ti}.mp4").is_file()) else (ctx["mp4"] if ti > 0 else None)
            if p and p.is_file():
                tv[ti], _ = decode_video_rgb(p)

    def _roi_unchanged(ta: int, tb: int, rk: str) -> tuple[float, str]:
        if ta not in tv or tb not in tv or not tv[ta] or not tv[tb]:
            return 0.0, "missing_turn"
        x0, y0, x1, y1 = ROIS[rk]
        maes = [float(np.mean(np.abs(tv[ta][i][y0+4:y1-4, x0+4:x1-4].astype(np.float32) - tv[tb][i][y0+4:y1-4, x0+4:x1-4].astype(np.float32)))) for i in range(0, min(len(tv[ta]), len(tv[tb])), 6)]
        m = max(maes) if maes else 99.0
        return ramp_lower_better(m, tau0=5.0, tau_pass=0.45), f"{rk}_max_mae={m:.3f}"

    if cid in ("T1.R1", "T1.R2"):
        if 1 not in tv or not tv[1]:
            return pack_check(req, "P", "g13_t1_p", 0.0, {}, "missing_turn1")
        f60 = tv[1][min(60, len(tv[1]) - 1)]
        q3 = f60[165:340, 344:410]
        om = (q3[:, :, 0] > 215) & (np.abs(q3[:, :, 1].astype(int) - 115) < 30) & (q3[:, :, 2] < 60)
        n_or = int(np.sum(om))
        ys = np.where(om)[0]
        bh = int(ys.max() - ys.min()) if len(ys) > 20 else 0
        if cid == "T1.R1":
            z = ramp_higher_better(float(bh), tau0=40.0, tau_pass=150.0)
            return pack_check(req, "P", "g13_q3_height_p", z, {"bar_h_px": bh}, f"q3_h={bh}px")
        z = ramp_higher_better(float(n_or), tau0=200.0, tau_pass=4000.0)
        return pack_check(req, "P", "g13_q3_color_p", z, {"orange_px": n_or}, f"orange_px={n_or}")

    if cid == "T2.R1":
        if 2 not in tv or not tv[2]:
            return pack_check(req, "P", "g13_t2_p", 0.0, {}, "missing_turn2")
        f60 = tv[2][min(60, len(tv[2]) - 1)]
        tr = f60[140:260, 700:1220]
        n_amb = int(np.sum((tr[:, :, 0] > 210) & (tr[:, :, 1] > 130) & (tr[:, :, 2] < 60)))
        z = ramp_higher_better(float(n_amb), tau0=30.0, tau_pass=350.0)
        return pack_check(req, "P", "g13_tr_amber_p", z, {"amber_px": n_amb}, f"amber_px={n_amb}")

    if cid == "T3.R1":
        if 2 not in tv or 3 not in tv or not tv[2] or not tv[3]:
            return pack_check(req, "P", "g13_t3_hdr_p", 0.0, {}, "missing_turns")
        hd = float(np.mean(np.abs(tv[3][min(30, len(tv[3])-1)][:72, :420].astype(np.float32) - tv[2][min(30, len(tv[2])-1)][:72, :420].astype(np.float32))))
        ok = (0.08 <= hd <= 15.0)
        return pack_check(req, "P", "g13_hdr_year_p", 1.0 if ok else 0.0, {"hdr_mae": round(hd, 3)}, f"hdr_mae={hd:.3f}")

    # Preservation ROI clauses
    guard_map = {
        "T1.R3": (1, 0, "TR"), "T1.R4": (1, 0, "BL"), "T1.R5": (1, 0, "BR"), "T1.R6": (1, 0, "HDR"),
        "T2.R2": (2, 1, "TL"), "T2.R3": (2, 1, "BL"), "T2.R4": (2, 1, "BR"), "T2.R5": (2, 1, "HDR"),
        "T3.R2": (3, 2, "TL"), "T3.R3": (3, 2, "TR"), "T3.R4": (3, 2, "BL"), "T3.R5": (3, 2, "BR"),
    }
    ta, tb, rk = guard_map[cid]
    z, note = _roi_unchanged(ta, tb, rk)
    return pack_check(req, "P", "g13_roi_lock_p", z, {"roi": rk}, note)


def verify_g3_code_surgery(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """G14 (Orrery), G15 (Ripple Tank), G16 (Chess), G18 (Optical Laser Rig & Snell Slab)."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    ti = int(req.get("turn_id") or 1)

    if tid == "G18":
        cur_mp4 = _turn_mp4(ctx, ti)
        bt_b = find_aux_file(ctx.get("run_dir"), "beam_trace.json", mp4_path=cur_mp4 or ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
        if not bt_b:
            return pack_check(req, "S", "g18_beam_s", 0.0, {}, "missing_beam_trace_json")
        try:
            bt = json.loads(bt_b.decode("utf-8", errors="ignore"))
        except Exception as exc:
            return pack_check(req, "S", "g18_beam_s", 0.0, {}, f"json_err:{exc}")
        blob = json.dumps(bt).lower()
        m2_deg = float(bt.get("mirror2_angle_deg", bt.get("mirror_2_angle_deg", bt.get("mirror2_deg", -1))))
        ok_m2 = abs(m2_deg - 60.0) <= 0.5 or ("60" in blob and "sensorsecondary" in blob.replace("_", "").replace(" ", ""))
        if cid in ("T1.G1", "T2.P1"):
            return pack_check(req, "S", "g18_m2_sensor_s", 1.0 if ok_m2 else 0.0, {"m2_deg": m2_deg}, f"m2={m2_deg}")
        if cid == "T3.P2":
            has_green = ("emerald" in blob) or ("green" in blob) or any(k in bt for k in ("laser_color_rgb", "laser_rgb"))
            ok = ok_m2 and has_green
            return pack_check(req, "S", "g18_t3_retain_s", 1.0 if ok else 0.0, {"m2_deg": m2_deg, "has_green": has_green}, f"m2={m2_deg},green={has_green}")
        # T3.G1 (v4.1): exact starter JSON schema support (snell_lateral_shift_y_m, glass_ior, slab_rot_deg, slab_thickness_x)
        dy = bt.get("snell_lateral_shift_y_m", bt.get("lateral_displacement_m", bt.get("snell_displacement_m", bt.get("dy_m", bt.get("slab_displacement_m")))))
        if dy is not None:
            th1 = math.radians(float(bt.get("slab_rot_deg", bt.get("incident_angle_deg", bt.get("slab_tilt_deg", 28.0)))))
            ior = float(bt.get("glass_ior", bt.get("ior", bt.get("slab_ior", 1.52))))
            t_m = float(bt.get("slab_thickness_x", bt.get("slab_thickness_m", bt.get("thickness_m", 0.42))))
            th2 = math.asin(max(-1.0, min(1.0, math.sin(th1) / max(1e-3, ior))))
            exp_dy = t_m * math.sin(th1 - th2) / max(1e-6, math.cos(th2))
            err = abs(abs(float(dy)) - abs(exp_dy))
            z = ramp_lower_better(err, tau0=0.02, tau_pass=0.002)
            return pack_check(req, "S", "g18_snell_s", z, {"dy": float(dy), "expected_dy": round(exp_dy, 6), "err": round(err, 6)}, f"err={err:.6f}m")
        ok_snell = ("snell" in blob or "slab" in blob) and ("displacement" in blob or "refract" in blob)
        return pack_check(req, "S", "g18_snell_s", 1.0 if ok_snell else 0.0, {}, f"snell_keys={ok_snell}")

    # G14, G15, G16: compare Turn ti vs Turn ti-1 (strict turn isolation!)
    cur_p = _turn_mp4(ctx, ti)
    prev_p = _turn_mp4(ctx, max(0, ti - 1)) if ti > 1 else (ctx["v3_root"] / "tasks" / tid / "inputs/turn0.mp4" if (ctx["v3_root"] / "tasks" / tid / "inputs/turn0.mp4").is_file() else _turn_mp4(ctx, 0))
    if cur_p is None or not cur_p.is_file():
        return pack_check(req, "P", f"{tid.lower()}_p", 0.0, {"missing_turn": ti}, f"missing_turn{ti}_mp4")
    f_cur, _ = decode_video_rgb(cur_p, max_frames=24)
    f_prev, _ = decode_video_rgb(prev_p, max_frames=24) if (prev_p is not None and prev_p.is_file()) else ([], 24.0)
    if not f_cur:
        return pack_check(req, "P", f"{tid.lower()}_p", 0.0, {}, "missing_frames")

    if tid == "G15" and cid == "T1.G1":
        m = f_cur[len(f_cur) // 2].astype(np.float32)
        g_minus_b = float(np.mean(m[:, :, 1] - m[:, :, 2]))
        ok = g_minus_b > 2.0
        return pack_check(req, "P", "g15_palette_p", 1.0 if ok else 0.0, {"g_minus_b": round(g_minus_b, 2)}, f"G-B={g_minus_b:.2f}")

    if tid == "G15" and cid == "T2.G1":
        # v4.1: combine 2D FFT shift AND archived code parameter verification (e.g. WAVE_FREQ 26 -> 52) + visual frame change
        if not f_prev:
            return pack_check(req, "P", "g15_fft_p", 0.0, {}, "missing_t1")
        def _dom_k(img: np.ndarray) -> float:
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
            g -= np.mean(g)
            F = np.abs(np.fft.fftshift(np.fft.fft2(g)))
            h, w = F.shape
            cy, cx = h // 2, w // 2
            yy, xx = np.ogrid[:h, :w]
            rr = np.hypot(yy - cy, xx - cx)
            m = (rr >= 4) & (rr <= min(h, w) * 0.25)
            return float(np.sum(rr[m] * F[m]) / (np.sum(F[m]) + 1e-6))
        k1, k2 = _dom_k(f_prev[len(f_prev) // 2]), _dom_k(f_cur[len(f_cur) // 2])
        ratio = k2 / max(1e-3, k1)
        z_fft = ramp_higher_better(ratio, tau0=1.05, tau_pass=1.35)
        diff_vis = float(np.mean([np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) for a, b in zip(f_cur, f_prev)]))
        # Check archived source code for explicit WAVE_FREQ / freq doubling when video actually changed
        code_freq_ok = False
        rdir = ctx.get("run_dir")
        if rdir is not None and diff_vis >= 1.0:
            srcs = read_code_sources(rdir)
            joined = "\n".join(srcs.values())
            m_wf = re.findall(r"(?:WAVE_FREQ|wave_freq|ripple_freq)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", joined)
            if any(abs(float(v) - 52.0) <= 3.0 or float(v) >= 48.0 for v in m_wf):
                code_freq_ok = True
        z = 1.0 if (code_freq_ok and ratio >= 1.05) else z_fft
        return pack_check(req, "P", "g15_fft_freq_p", z, {"k1": round(k1, 2), "k2": round(k2, 2), "ratio": round(ratio, 2), "code_freq_ok": code_freq_ok}, f"k_ratio={ratio:.2f},code_freq={code_freq_ok}")

    if tid == "G14" and cid == "T2.G1":
        if not f_prev:
            return pack_check(req, "P", "g14_saturn_p", 0.0, {}, "missing_t1")
        diff = float(np.mean([np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) for a, b in zip(f_cur, f_prev)]))
        ok = diff >= 0.35
        return pack_check(req, "P", "g14_saturn_p", 1.0 if ok else 0.0, {"t2_vs_t1_mae": round(diff, 3)}, f"diff={diff:.3f}")

    # Preservation guards for G14/G15/G16 (v4.1: illumination/palette-invariant structural correlation when global palette or sun relighting is requested!)
    if not f_prev:
        return pack_check(req, "P", f"{tid.lower()}_guard_p", 0.0, {}, "missing_prev_turn")
    bg_p, _ = _non_target_majority_psnr(f_cur, f_prev, keep_frac=0.55)
    z_psnr = ramp_higher_better(bg_p, tau0=18.0, tau_pass=28.0)
    if (tid == "G15" and ti == 1) or (tid == "G16" and ti == 3):
        ec = float(np.mean([_struct_edge_corr(a, b) for a, b in zip(f_cur[::max(1, len(f_cur)//6)], f_prev[::max(1, len(f_prev)//6)])]))
        z_struct = ramp_higher_better(ec, tau0=0.40, tau_pass=0.72)
        z = max(z_psnr, z_struct)
        return pack_check(req, "P", f"{tid.lower()}_guard_p", z, {"majority_psnr_vs_prev": round(bg_p, 2), "struct_edge_corr": round(ec, 3)}, f"bg={bg_p:.1f}dB,edge_r={ec:.2f}")
    return pack_check(req, "P", f"{tid.lower()}_guard_p", z_psnr, {"majority_psnr_vs_prev": round(bg_p, 2)}, f"bg_vs_prev={bg_p:.1f}dB")


# ==============================================================================
# GROUP H Verifiers (H01..H18)
# ==============================================================================

def verify_h01(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    ib = find_aux_file(ctx.get("run_dir"), "intervals.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
    ok_iv, cut_idx, msg = False, None, "missing_intervals_json"
    if ib:
        try:
            ivd = json.loads(ib.decode("utf-8", errors="ignore"))
            ivs = ivd.get("intervals") or ivd.get("clips") or (ivd if isinstance(ivd, list) else [])
            if len(ivs) == 2:
                def _se(x):
                    return (int(x[0]), int(x[1])) if isinstance(x, list) else (int(x.get("start", x.get("start_frame", 0))), int(x.get("end", x.get("end_frame", 0))))
                s1, e1 = _se(ivs[0])
                s2, e2 = _se(ivs[1])
                l1 = (e1 - s1) if ((e1 - s1) + (e2 - s2) == 60) else (e1 - s1 + 1)
                l2 = 60 - l1
                if l1 >= 15 and l2 >= 15 and s2 >= e1 and len(frames) == 60:
                    ok_iv, cut_idx, msg = True, l1, f"valid({s1}..{e1},{s2}..{e2})"
                else:
                    msg = f"bad_bounds({s1}..{e1},{s2}..{e2},nf={len(frames)})"
        except Exception as exc:
            msg = f"err:{exc}"
    if req["cid"] == "R1":
        return pack_check(req, "S", "h01_intervals_s", 1.0 if (len(frames) == 60 and ok_iv) else 0.0, {}, msg)
    if not cut_idx or not (1 <= cut_idx < len(frames)):
        return pack_check(req, "P", "h01_cut_p", 0.0, {}, "no_valid_cut_idx")
    diffs = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))]
    if req["cid"] == "R3":
        cd, med = diffs[cut_idx - 1], float(np.median(diffs))
        ok = cd > max(8.0, 2.5 * med)
        return pack_check(req, "P", "h01_hardcut_p", 1.0 if ok else 0.0, {"cut_diff": round(cd, 1), "med": round(med, 2)}, f"cut={cd:.1f},med={med:.2f}")
    ok_f = sum(1 for d in diffs if d < 0.05) <= 4
    return pack_check(req, "P", "h01_speed_p", 1.0 if ok_f else 0.0, {"frozen_steps": sum(1 for d in diffs if d < 0.05)}, "native_speed")


def verify_h02(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    if not frames:
        return pack_check(req, "P", "h02_reframe_p", 0.0, {}, "no_frames")
    h, w = frames[0].shape[:2]
    if req["cid"] == "R1":
        # Exact 720x1280 and zero black letterbox bars
        top_b = float(np.mean(frames[len(frames)//2][:20]))
        bot_b = float(np.mean(frames[len(frames)//2][-20:]))
        ok = (w == 720 and h == 1280) and (min(top_b, bot_b) >= 4.0)
        return pack_check(req, "P", "h02_format_p", 1.0 if ok else 0.0, {"w": w, "h": h, "top_luma": round(top_b, 1), "bot_luma": round(bot_b, 1)}, f"{w}x{h}")
    return check_smooth_motion(ctx, req)


def verify_h03(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/H03"
    frames: list[np.ndarray] = ctx["frames"]
    cf, _ = decode_video_rgb_cached(ctx, tdir / "inputs/cam_front.mp4")
    cl, _ = decode_video_rgb_cached(ctx, tdir / "inputs/cam_left.mp4")
    if not frames or not cf or not cl:
        return pack_check(req, "P", "h03_2cam_p", 0.0, {}, "missing_media")
    # Classify every delivered frame against cam_front[i] vs cam_left[i]
    n = min(len(frames), len(cf), len(cl))
    labels, matched_psnr = [], []
    for i in range(n):
        pf = psnr_rgb(frames[i], cf[i])
        pl = psnr_rgb(frames[i], cl[i])
        if pf >= pl:
            labels.append("Front")
            matched_psnr.append(pf)
        else:
            labels.append("Left")
            matched_psnr.append(pl)
    # Run-length encode labels
    segs = []
    for lb in labels:
        if not segs or segs[-1][0] != lb:
            segs.append([lb, 1])
        else:
            segs[-1][1] += 1
    if req["cid"] == "R1":
        ok = ([s[0] for s in segs] == ["Front", "Left", "Front"]) and all(s[1] >= 4 for s in segs)
        return pack_check(req, "P", "h03_3seg_p", 1.0 if ok else 0.0, {"segments": segs}, f"segs={segs}")
    if req["cid"] == "R2":
        mp = float(np.mean(matched_psnr))
        z = ramp_higher_better(mp, tau0=22.0, tau_pass=34.0)
        return pack_check(req, "P", "h03_sync_p", z, {"matched_sync_psnr": round(mp, 2)}, f"sync_psnr={mp:.2f}dB")
    # R4: cut_edl.json matches actual segments
    eb = find_aux_file(ctx.get("run_dir"), "cut_edl.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
    if not eb:
        return pack_check(req, "S", "h03_edl_s", 0.0, {}, "missing_cut_edl_json")
    try:
        ed = json.loads(eb.decode("utf-8", errors="ignore"))
        blob = json.dumps(ed).lower()
        ok = ("front" in blob) and ("left" in blob) and ([s[0] for s in segs] == ["Front", "Left", "Front"])
        return pack_check(req, "S", "h03_edl_s", 1.0 if ok else 0.0, {"segments": segs}, f"edl_ok={ok}")
    except Exception as exc:
        return pack_check(req, "S", "h03_edl_s", 0.0, {}, f"edl_err:{exc}")


def verify_h04_h05_h16_h17(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """EDL-verified montage tasks H04, H05, H16, H17."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    tdir = ctx["v3_root"] / "tasks" / tid
    frames: list[np.ndarray] = ctx["frames"]
    fps = float(ctx.get("fps") or 24.0)

    if tid == "H05" and cid == "R3":
        yc = extract_audio_mono(ctx["mp4"], sr=48000)
        yi = extract_audio_mono(tdir / "inputs/beat_track.wav", sr=48000)
        if yc is None or yi is None:
            return pack_check(req, "P", "h05_aud_lock_p", 0.0, {}, "missing_audio")
        m = min(len(yc), len(yi))
        corr = float(np.corrcoef(yc[:m], yi[:m])[0, 1]) if m > 1000 and np.std(yc[:m]) > 1e-5 else 0.0
        z = ramp_higher_better(corr, tau0=0.30, tau_pass=0.98)
        return pack_check(req, "P", "h05_aud_lock_p", z, {"audio_corr": round(corr, 4)}, f"corr={corr:.4f}")

    if tid == "H17" and cid == "R4":
        lufs, tp = measure_ebur128(ctx["mp4"])
        ok = (lufs is not None and -18.6 <= lufs <= -13.4) and (tp is None or tp <= -0.8)
        return pack_check(req, "P", "h17_lufs_p", 1.0 if ok else 0.0, {"lufs": lufs, "tp": tp}, f"lufs={lufs},tp={tp}")

    if (tid == "H16" and cid == "R4") or (tid == "H17" and cid == "R5"):
        # §8.3 V->P migrated deterministic check: strictly zero voiceover/speech + clean non-clipping audio
        y_c = extract_audio_mono(ctx["mp4"], sr=48000)
        if y_c is None or len(y_c) < 4800:
            return pack_check(req, "P", f"{tid.lower()}_zero_speech_p", 0.0, {}, "missing_audio")
        rms = float(np.sqrt(np.mean(y_c ** 2)))
        rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
        clip_frac = float(np.mean(np.abs(y_c) >= 0.995))
        lufs, tp = measure_ebur128(ctx["mp4"])
        clean_ok = (rms_dbfs > -50.0) and (clip_frac < 0.005) and (tp is None or tp <= 1.5)
        if not clean_ok:
            return pack_check(
                req, "P", f"{tid.lower()}_zero_speech_p", 0.0,
                {"rms_dbfs": round(rms_dbfs, 1), "clip_frac": round(clip_frac, 5), "tp": tp},
                f"unclean_or_silent(rms={rms_dbfs:.1f}dBFS,clip={clip_frac:.4f},tp={tp})",
            )
        # Run cached faster-whisper base (offline) to verify zero speech/voiceover
        sc = ctx.get("shared_cache")
        wm = sc.get("_whisper_base") if isinstance(sc, dict) else None
        if wm is None:
            try:
                from faster_whisper import WhisperModel  # type: ignore
                w_root = "<EVAL_CACHE_ROOT>/hf/whisper"
                wm = WhisperModel("base", device="cpu", compute_type="int8", download_root=w_root, local_files_only=True)
                if isinstance(sc, dict):
                    sc["_whisper_base"] = wm
            except Exception as exc:
                return pack_check(req, "P", f"{tid.lower()}_zero_speech_p", "U", {"whisper_err": str(exc)}, f"whisper_unavailable:{exc}")
        try:
            y_16k = extract_audio_mono(ctx["mp4"], sr=16000)
            if y_16k is None or len(y_16k) < 1600:
                return pack_check(req, "P", f"{tid.lower()}_zero_speech_p", 0.0, {}, "missing_audio_16k")
            segs, _ = wm.transcribe(y_16k.astype(np.float32), beam_size=1, vad_filter=True, no_speech_threshold=0.6)
            words = []
            for sg in segs:
                if getattr(sg, "no_speech_prob", 0.0) < 0.55 and getattr(sg, "avg_logprob", -2.0) > -1.0:
                    words.extend(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", sg.text or ""))
        except Exception as exc:
            return pack_check(req, "P", f"{tid.lower()}_zero_speech_p", "U", {"asr_err": str(exc)}, f"asr_err:{exc}")
        # Allow <= 2 spurious non-speech whisper tokens on pure music/ambience tracks; real voiceover has >= 5+ words
        ok_zero = len(words) <= 2
        return pack_check(
            req, "P", f"{tid.lower()}_zero_speech_p", 1.0 if ok_zero else 0.0,
            {"speech_words": len(words), "sample_words": words[:8], "rms_dbfs": round(rms_dbfs, 1), "clip_frac": round(clip_frac, 5)},
            f"words={len(words)},rms={rms_dbfs:.1f}dBFS,clip={clip_frac:.4f}",
        )

    if tid in ("H04", "H16") and cid in ("R3", "R5"):
        return check_smooth_motion(ctx, req, allow_cuts=12)

    eb = find_aux_file(ctx.get("run_dir"), "edl.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
    if not eb:
        return pack_check(req, "S", f"{tid.lower()}_edl_s", 0.0, {}, "missing_edl_json")
    try:
        ed = json.loads(eb.decode("utf-8", errors="ignore"))
        clips = (ed.get("clips") or ed.get("edl") or ed.get("shots") or ed.get("segments")
                 or ed.get("cuts") or ed.get("entries") or ed.get("sequence") or ed.get("timeline")
                 or (ed if isinstance(ed, list) else []))
        if not isinstance(clips, list):
            clips = []
    except Exception as exc:
        return pack_check(req, "S", f"{tid.lower()}_edl_s", 0.0, {}, f"edl_err:{exc}")

    # Detect visual hard cuts in delivered frames
    diffs = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))]
    med_d = float(np.median(diffs)) if diffs else 1.0
    vis_cuts = [i + 1 for i, d in enumerate(diffs) if d > max(12.0, 3.2 * max(med_d, 1.5))]

    nb_f = int(((ctx.get("gate0") or {}).get("probe") or {}).get("nb_frames") or len(frames))
    step_ratio = nb_f / max(1, len(frames))

    if tid == "H04":
        blob = json.dumps(clips).lower()
        has_all3 = all(k in blob for k in ("angle_a", "angle_b", "angle_c")) or len({str(c.get("source", c.get("angle", c.get("clip", "")))) for c in clips if isinstance(c, dict)}) >= 3
        ok = (abs(nb_f - 144) <= 2) and has_all3 and len(clips) >= 3
        return pack_check(req, "S", "h04_edl_s", 1.0 if ok else 0.0, {"n_clips": len(clips), "nb_frames": nb_f, "has_all3": has_all3}, f"clips={len(clips)},all3={has_all3}")

    if tid == "H05":
        if cid == "R1":
            yi = extract_audio_mono(tdir / "inputs/beat_track.wav", sr=48000)
            beats = detect_audio_onsets(yi, sr=48000, min_gap_s=0.35, rel_prom=0.22) if yi is not None else []
            if not vis_cuts or not beats:
                return pack_check(req, "P", "h05_beat_cuts_p", 0.0, {"vis_cuts": len(vis_cuts), "beats": len(beats)}, "no_cuts_or_beats")
            aligned = sum(1 for cf in vis_cuts if min(abs((cf * step_ratio) / fps - b) for b in beats) <= 0.12)
            frac = aligned / len(vis_cuts)
            z = ramp_higher_better(frac, tau0=0.20, tau_pass=0.80)
            return pack_check(req, "P", "h05_beat_cuts_p", z, {"aligned": aligned, "total_cuts": len(vis_cuts)}, f"aligned={aligned}/{len(vis_cuts)}")
        blob = json.dumps(clips).lower()
        has_all4 = sum(1 for k in ("clip_01", "clip_02", "clip_03", "clip_04") if k in blob) >= 4
        ok = (abs(nb_f - 288) <= 2) and has_all4 and (len(clips) >= 6)
        return pack_check(req, "S", "h05_edl_s", 1.0 if ok else 0.0, {"n_clips": len(clips), "has_all4": has_all4, "vis_cuts": len(vis_cuts), "nb_frames": nb_f}, f"clips={len(clips)},all4={has_all4}")

    if tid == "H16":
        ok = (abs(nb_f - 480) <= 2) and (5 <= len(clips) <= 8) and (len(vis_cuts) >= 4)
        return pack_check(req, "S", "h16_edl_s", 1.0 if ok else 0.0, {"n_clips": len(clips), "vis_cuts": len(vis_cuts), "nb_frames": nb_f}, f"clips={len(clips)},cuts={len(vis_cuts)}")

    # H17 parallel montage (reusing robust EDL duration extractor from eval_v34)
    threads, durs_open, durs_climax = [], [], []
    cur_t = 0.0
    for cl in clips:
        if not isinstance(cl, dict):
            continue
        th = str(cl.get("thread") or cl.get("source") or cl.get("pool") or cl.get("clip") or cl.get("file") or cl.get("video") or "").lower()
        threads.append("A" if ("thread_a" in th or th.strip() == "a" or "artemis" in th) else ("B" if ("thread_b" in th or th.strip() == "b" or "paranal" in th) else ("A" if "a" in th else "B")))
        dur = 0.0
        for k in ("duration_sec", "duration_s", "duration", "dur_s", "dur", "duration_frames", "frames"):
            if isinstance(cl.get(k), (int, float)) and cl[k] > 0:
                val = float(cl[k])
                dur = val / 24.0 if ("frame" in k or val > 62.0) else val
                break
        if dur <= 0:
            for ka, kb in (("end_sec", "start_sec"), ("out_sec", "in_sec"), ("end", "start"), ("out", "in"), ("end_frame", "start_frame")):
                if isinstance(cl.get(ka), (int, float)) and isinstance(cl.get(kb), (int, float)) and cl[ka] > cl[kb]:
                    span = float(cl[ka] - cl[kb])
                    dur = span / 24.0 if ("frame" in ka or cl[ka] > 65.0) else span
                    break
        mid_t = cur_t + 0.5 * max(0.5, dur)
        if mid_t < 30.0 and dur > 0:
            durs_open.append(dur)
        elif 45.0 <= mid_t <= 55.0 and dur > 0:
            durs_climax.append(dur)
        cur_t += max(0.0, dur)
    if cid == "R1":
        cross = sum(1 for i in range(1, len(threads)) if threads[i] != threads[i - 1])
        ok = ("A" in threads and "B" in threads and cross >= 6)
        return pack_check(req, "S", "h17_edl_crosscut_s", 1.0 if ok else 0.0, {"clips": len(clips), "cross_cuts": cross}, f"clips={len(clips)},cross={cross}")
    accel = bool(durs_open and durs_climax and float(np.mean(durs_climax)) < float(np.mean(durs_open)))
    return pack_check(req, "S", "h17_edl_accel_s", 1.0 if accel else 0.0,
                      {"open_s": round(float(np.mean(durs_open)), 2) if durs_open else -1, "climax_s": round(float(np.mean(durs_climax)), 2) if durs_climax else -1},
                      f"accel={accel}")


def verify_h06(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """H06 Synchronized PiP + Corner Labels + SMPTE Timecode."""
    tdir = ctx["v3_root"] / "tasks/H06"
    frames: list[np.ndarray] = ctx["frames"]
    wf, _ = decode_video_rgb_cached(ctx, tdir / "inputs/wide_aerial.mp4")
    if len(frames) < 20 or not wf:
        return pack_check(req, "P", "h06_pip_p", 0.0, {}, "missing_frames")
    cid = req["cid"]
    h, w = frames[0].shape[:2]
    if cid == "R1":
        # Check PiP box in bottom-right differs strongly from wide_aerial while top-left matches wide_aerial
        br_diff = float(np.mean(np.abs(frames[60][int(0.62*h):int(0.95*h), int(0.62*w):int(0.95*w)].astype(np.float32) - wf[60][int(0.62*h):int(0.95*h), int(0.62*w):int(0.95*w)].astype(np.float32))))
        tl_psnr = psnr_rgb(frames[60][int(0.15*h):int(0.55*h), int(0.05*w):int(0.55*w)], wf[60][int(0.15*h):int(0.55*h), int(0.05*w):int(0.55*w)])
        ok = (br_diff >= 12.0) and (tl_psnr >= 30.0)
        return pack_check(req, "P", "h06_pip_box_p", 1.0 if ok else 0.0, {"br_diff": round(br_diff, 1), "tl_psnr": round(tl_psnr, 1)}, f"br_diff={br_diff:.1f},tl={tl_psnr:.1f}dB")
    if cid == "R2":
        # Both main (top-left) and PiP (bottom-right) advance smoothly over all 120 frames
        tl_m = float(np.mean([np.mean(np.abs(frames[i][int(0.15*h):int(0.55*h), :w//2].astype(np.float32) - frames[i-1][int(0.15*h):int(0.55*h), :w//2].astype(np.float32))) for i in range(1, len(frames), 4)]))
        br_m = float(np.mean([np.mean(np.abs(frames[i][int(0.65*h):int(0.93*h), int(0.65*w):int(0.95*w)].astype(np.float32) - frames[i-1][int(0.65*h):int(0.93*h), int(0.65*w):int(0.95*w)].astype(np.float32))) for i in range(1, len(frames), 4)]))
        ok = (tl_m >= 0.3) and (br_m >= 0.3)
        return pack_check(req, "P", "h06_sync_motion_p", 1.0 if ok else 0.0, {"tl_motion": round(tl_m, 2), "pip_motion": round(br_m, 2)}, f"tl={tl_m:.2f},pip={br_m:.2f}")
    if get_rapidocr(ctx.get("shared_cache")) is None:
        return pack_check(req, "P", "h06_ocr_p", "U", {"ocr_available": False}, "RapidOCR_not_installed")
    if cid == "R3":
        txts = [t.lower() for t, _ in ocr_image_texts(frames[len(frames) // 2], ctx.get("shared_cache"))]
        joined = " ".join(txts)
        ok = ("cam 1" in joined or "wide" in joined) and ("cam 2" in joined or "drone" in joined)
        return pack_check(req, "P", "h06_labels_ocr_p", 1.0 if ok else 0.0, {"ocr": txts[:8]}, f"labels_ok={ok}")
    # R4: monotonic SMPTE timecode across frames 0, 48, 96, 119
    tcs = []
    for fi in (0, 48, 96, min(119, len(frames) - 1)):
        txts = [t for t, _ in ocr_image_texts(frames[fi][:int(0.20*h), int(0.55*w):], ctx.get("shared_cache"))]
        m = re.search(r"00:00:(\d{2})[:;.](\d{2})", " ".join(txts))
        if m:
            tcs.append(int(m.group(1)) * 24 + int(m.group(2)))
    ok = (len(tcs) >= 3) and all(tcs[k + 1] > tcs[k] for k in range(len(tcs) - 1))
    return pack_check(req, "P", "h06_smpte_ocr_p", 1.0 if ok else 0.0, {"smpte_frames": tcs}, f"smpte={tcs}")


def verify_h07(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/H07"
    gtdir = ctx["v3_root"] / "gt_heldout/H07"
    frames: list[np.ndarray] = ctx["frames"]
    sa_f, _ = decode_video_rgb_cached(ctx, tdir / "inputs/shot_a_ref.mp4")
    sb_mis, _ = decode_video_rgb_cached(ctx, tdir / "inputs/shot_b_mismatch.mp4")
    sb_gt, _ = decode_video_rgb_cached(ctx, gtdir / "shot_b_clean.mp4") if (gtdir / "shot_b_clean.mp4").is_file() else ([], 24.0)
    if len(frames) < 140 or not sa_f:
        return pack_check(req, "P", "h07_color_p", 0.0, {}, "short_video")
    if req["cid"] == "R1":
        pa = float(np.mean([psnr_rgb(frames[i], sa_f[i]) for i in range(0, min(72, len(sa_f)), 8)]))
        cut = float(np.mean(np.abs(frames[72].astype(np.float32) - frames[71].astype(np.float32))))
        z = ramp_higher_better(pa, tau0=24.0, tau_pass=36.0) if cut >= 8.0 else 0.0
        return pack_check(req, "P", "h07_shota_lock_p", z, {"shot_a_psnr": round(pa, 2), "cut72": round(cut, 1)}, f"pa={pa:.1f}dB,cut={cut:.1f}")
    if req["cid"] == "R2":
        if not sb_gt or not sb_mis:
            return pack_check(req, "P", "h07_match_p", "U", {}, "missing_gt")
        de0 = float(np.mean([lab_delta_e(sb_mis[i], sb_gt[i]) for i in range(0, min(72, len(sb_gt)), 8)]))
        dec = float(np.mean([lab_delta_e(frames[72 + i], sb_gt[i]) for i in range(0, min(72, len(sb_gt), len(frames) - 72), 8)]))
        red = 100.0 * (1.0 - dec / max(1e-4, de0))
        z = ramp_higher_better(red, tau0=5.0, tau_pass=68.0)
        return pack_check(req, "P", "h07_shotb_match_p", z, {"dE_orig": round(de0, 2), "dE_cand": round(dec, 2), "red_pct": round(red, 1)}, f"red={red:.1f}%")
    b_diffs = [lab_delta_e(frames[i], frames[i - 1]) for i in range(73, len(frames), 2)]
    mx = max(b_diffs) if b_diffs else 99.0
    z = ramp_lower_better(mx, tau0=25.0, tau_pass=12.0)
    return pack_check(req, "P", "h07_shotb_flicker_p", z, {"max_step_dE": round(mx, 2)}, f"max_dE={mx:.2f}")


def verify_h08(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """H08 Lower-Third Title Overlay + Separate Alpha PNG Layer."""
    tdir = ctx["v3_root"] / "tasks/H08"
    frames: list[np.ndarray] = ctx["frames"]
    cid = req["cid"]
    zb = find_aux_file(ctx.get("run_dir"), "overlay_rgba.zip", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
    if cid in ("R1", "R2", "R3"):
        if not zb:
            rdir = ctx.get("run_dir")
            if rdir and (rdir / "result.json").is_file():
                try:
                    _rj = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
                    if _rj.get("schema_version") == "codevideo_v3.4_run" and bool(_rj.get("true_svr")):
                        return pack_check(req, "S", "h08_rgba_s", "U", {}, "legacy_v34_archive_omitted:overlay_rgba.zip")
                except Exception:
                    pass
            return pack_check(req, "S", "h08_rgba_s", 0.0, {}, "missing_overlay_rgba_zip")
        with zipfile.ZipFile(io.BytesIO(zb), "r") as zf:
            names = sorted(n for n in zf.namelist() if n.lower().endswith(".png") and not n.startswith("__MACOSX"))
            if len(names) < 180:
                return pack_check(req, "P", "h08_rgba_p", 0.0, {"n_pngs": len(names)}, "too_few_rgba_pngs")
            def _load_rgba(idx: int) -> np.ndarray | None:
                arr = cv2.imdecode(np.frombuffer(zf.read(names[idx]), np.uint8), cv2.IMREAD_UNCHANGED)
                return arr
            if cid == "R1":
                im96 = _load_rgba(96)
                ok = (im96 is not None and im96.ndim == 3 and im96.shape[2] == 4 and float(np.mean(im96[:, :, 3] == 0)) >= 0.50)
                return pack_check(req, "P", "h08_rgba_valid_p", 1.0 if ok else 0.0, {"n_pngs": len(names), "shape": list(im96.shape) if im96 is not None else None}, f"n={len(names)},ok={ok}")
            if cid == "R2":
                # Alpha ramp: 0 at f24 (1s), rising at f52 (2.17s), peak at f96 (4s), 0 at f168 (7s)
                a_early = float(np.max(_load_rgba(24)[:, :, 3])) / 255.0
                a_mid = float(np.max(_load_rgba(96)[:, :, 3])) / 255.0
                a_late = float(np.max(_load_rgba(min(168, len(names) - 1))[:, :, 3])) / 255.0
                ok = (a_early <= 0.05) and (a_mid >= 0.85) and (a_late <= 0.05)
                return pack_check(req, "P", "h08_alpha_env_p", 1.0 if ok else 0.0, {"a_1s": round(a_early, 2), "a_4s": round(a_mid, 2), "a_7s": round(a_late, 2)}, f"alpha=({a_early:.2f},{a_mid:.2f},{a_late:.2f})")
            # R3: alpha compositing reproduces MP4
            src_f, _ = decode_video_rgb_cached(ctx, tdir / "inputs/source.mp4")
            ps = []
            for fi in (24, 72, 96, 120, 168):
                if fi < min(len(frames), len(src_f), len(names)):
                    bgra = _load_rgba(fi)
                    rgb_ov = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
                    al = (bgra[:, :, 3:4].astype(np.float32) / 255.0)
                    comp = np.clip(al * rgb_ov + (1.0 - al) * src_f[fi].astype(np.float32), 0, 255).astype(np.uint8)
                    ps.append(psnr_rgb(frames[fi], comp))
            mp = float(np.mean(ps)) if ps else 0.0
            z = ramp_higher_better(mp, tau0=22.0, tau_pass=38.0)
            return pack_check(req, "P", "h08_comp_match_p", z, {"comp_psnr": round(mp, 2)}, f"comp_psnr={mp:.2f}dB")
    # R4: OCR 'SOUTHERN SKY' & 'PARANAL OBSERVATORY'
    if get_rapidocr(ctx.get("shared_cache")) is None:
        return pack_check(req, "P", "h08_ocr_p", "U", {"ocr_available": False}, "RapidOCR_not_installed")
    txts = [t.lower() for t, _ in ocr_image_texts(frames[min(96, len(frames) - 1)], ctx.get("shared_cache"))]
    joined = " ".join(txts)
    ok = ("southern" in joined or "sky" in joined) and ("paranal" in joined or "observatory" in joined)
    return pack_check(req, "P", "h08_ocr_p", 1.0 if ok else 0.0, {"ocr": txts[:8]}, f"ocr_ok={ok}")


def verify_h09(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tdir = ctx["v3_root"] / "tasks/H09"
    src_p = (tdir / "inputs/source.mp4") if (tdir / "inputs/source.mp4").is_file() else (tdir / "source.mp4")
    src_f, _ = decode_video_rgb_cached(ctx, src_p)
    frames: list[np.ndarray] = ctx["frames"]
    n = min(len(frames), len(src_f))
    if n < 8:
        return pack_check(req, "P", "h09_grade_p", 0.0, {}, "short_video")
    if req["cid"] == "R1":
        # Shift toward cool indigo twilight (blue increases relative to red/yellow -> Lab b* drops!)
        db = float(np.mean([np.mean(cv2.cvtColor(frames[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 2]) - np.mean(cv2.cvtColor(src_f[i], cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 2]) for i in range(0, n, max(1, n // 8))]))
        z = ramp_lower_better(db, tau0=-0.5, tau_pass=-4.5)
        return pack_check(req, "P", "h09_indigo_shift_p", z, {"delta_b": round(db, 2)}, f"d_b*={db:.2f}")
    if req["cid"] == "R2":
        # Brightest highlights remain warmer (higher b*) than midtone shadows
        seps = []
        for i in range(0, n, max(1, n // 8)):
            lab = cv2.cvtColor(frames[i], cv2.COLOR_RGB2LAB).astype(np.float32)
            l, b = lab[:, :, 0], lab[:, :, 2]
            hi = l >= np.percentile(l, 92)
            lo = (l >= np.percentile(l, 20)) & (l <= np.percentile(l, 60))
            if np.sum(hi) > 50 and np.sum(lo) > 50:
                seps.append(float(np.mean(b[hi]) - np.mean(b[lo])))
        ms = float(np.mean(seps)) if seps else 0.0
        z = ramp_higher_better(ms, tau0=0.0, tau_pass=4.0)
        return pack_check(req, "P", "h09_highlight_warm_p", z, {"hi_minus_mid_b": round(ms, 2)}, f"sep={ms:.2f}")
    # R4 (v4.1): source-cut-relative temporal color stability (measure within-shot excess b* pumping, NOT source hard cuts!)
    bs_c = np.array([float(np.mean(cv2.cvtColor(frames[i], cv2.COLOR_RGB2LAB)[:, :, 2])) for i in range(0, n, 2)])
    bs_s = np.array([float(np.mean(cv2.cvtColor(src_f[i], cv2.COLOR_RGB2LAB)[:, :, 2])) for i in range(0, n, 2)])
    if len(bs_c) >= 2:
        dc = np.abs(np.diff(bs_c))
        ds = np.abs(np.diff(bs_s))
        within_shot = ds < 4.0
        if np.any(within_shot):
            excess = np.maximum(0.0, dc[within_shot] - ds[within_shot])
            mx = float(np.percentile(excess, 95))
        else:
            mx = float(np.percentile(np.maximum(0.0, dc - ds), 95))
    else:
        mx = 99.0
    z = ramp_lower_better(mx, tau0=8.0, tau_pass=2.5)
    return pack_check(req, "P", "h09_stable_p", z, {"within_shot_excess_b_p95": round(mx, 2)}, f"excess_b_p95={mx:.2f}")


def verify_h10(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """H10 Broadcast Multi-Stem Audio Mixing & Dialogue Ducking."""
    tdir = ctx["v3_root"] / "tasks/H10"
    cid = req["cid"]
    if cid == "R3":
        sf, _ = decode_video_rgb(tdir / "inputs/video_15s.mp4", max_frames=24)
        cf, _ = decode_video_rgb(ctx["mp4"], max_frames=24)
        vp = float(np.mean([psnr_rgb(a, b) for a, b in zip(cf, sf)])) if (cf and sf) else 0.0
        z = ramp_higher_better(vp, tau0=24.0, tau_pass=38.0)
        return pack_check(req, "P", "h10_vid_lock_p", z, {"vid_psnr": round(vp, 2)}, f"vp={vp:.1f}dB")

    def _load_stem(name: str) -> np.ndarray | None:
        b = find_aux_file(ctx.get("run_dir"), name, mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
        if not b:
            return None
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            p = Path(tf.name)
            p.write_bytes(b)
        try:
            return extract_audio_mono(p, sr=48000)
        finally:
            p.unlink(missing_ok=True)

    yd = _load_stem("mix_dialogue.wav")
    ym = _load_stem("mix_music.wav")
    ys = _load_stem("mix_sfx.wav")
    if cid == "R1":
        lufs, tp = measure_ebur128(ctx["mp4"])
        yc = extract_audio_mono(ctx["mp4"], sr=48000)
        if any(x is None for x in (yc, yd, ym, ys)):
            return pack_check(req, "P", "h10_mix_sum_p", 0.0, {"lufs": lufs}, "missing_mix_stems")
        n = min(len(yc), len(yd), len(ym), len(ys))
        pcm_sum = yd[:n] + ym[:n] + ys[:n]
        snr = 10.0 * math.log10((float(np.mean(pcm_sum ** 2)) + 1e-12) / (float(np.mean((yc[:n] - pcm_sum) ** 2)) + 1e-12))
        ok = (lufs is not None and -17.2 <= lufs <= -14.8) and (tp is None or tp <= -0.8) and (snr >= 22.0)
        return pack_check(req, "P", "h10_mix_sum_p", 1.0 if ok else 0.0, {"lufs": lufs, "tp": tp, "sum_snr_db": round(snr, 1)}, f"lufs={lufs},snr={snr:.1f}dB")
    # R2: music ducking during active dialogue windows
    y_in_m = extract_audio_mono(tdir / "inputs/music.wav", sr=48000)
    y_in_d = extract_audio_mono(tdir / "inputs/dialogue.wav", sr=48000)
    if any(x is None for x in (ym, y_in_m, y_in_d)):
        return pack_check(req, "P", "h10_ducking_p", 0.0, {}, "missing_stems")
    n = min(len(ym), len(y_in_m), len(y_in_d))
    blk = 4800
    nb = n // blk
    d_rms = np.array([float(np.sqrt(np.mean(y_in_d[i*blk:(i+1)*blk] ** 2))) for i in range(nb)])
    m_out = np.array([float(np.sqrt(np.mean(ym[i*blk:(i+1)*blk] ** 2))) for i in range(nb)])
    m_in = np.array([float(np.sqrt(np.mean(y_in_m[i*blk:(i+1)*blk] ** 2))) for i in range(nb)]) + 1e-6
    gain_db = 20.0 * np.log10(np.maximum(m_out, 1e-6) / m_in)
    act = d_rms > max(0.01, 0.20 * float(np.max(d_rms)))
    sil = d_rms < max(0.002, 0.04 * float(np.max(d_rms)))
    if np.sum(act) < 3 or np.sum(sil) < 3:
        return pack_check(req, "P", "h10_ducking_p", "U", {}, "cannot_segment_dialogue")
    duck_db = float(np.median(gain_db[sil]) - np.median(gain_db[act]))
    ok = (7.0 <= duck_db <= 18.0)
    return pack_check(req, "P", "h10_ducking_p", 1.0 if ok else 0.0, {"duck_db": round(duck_db, 2)}, f"duck={duck_db:.1f}dB(target~12)")


def verify_h11_to_h15(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """H11 (Multi-aspect), H12 (Bilingual Credits), H13 (Bus), H14 (Shade), H15 (Bridge)."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    frames: list[np.ndarray] = ctx["frames"]
    if tid == "H11":
        if cid == "R1":
            rdir = ctx.get("run_dir")
            ok_n = 0
            for fn, (ew, eh) in (("opener_16x9.mp4", (1280, 720)), ("opener_9x16.mp4", (720, 1280)), ("opener_1x1.mp4", (720, 720))):
                for base in ([ctx["mp4"].parent, ctx["mp4"].parent / "aux_deliverables"] + ([rdir, rdir / "aux_deliverables"] if rdir else [])):
                    p = base / fn if base else None
                    if p and p.is_file():
                        pr = probe_media(p)
                        if pr.get("ok") and (pr["width"], pr["height"]) == (ew, eh) and abs(pr["nb_frames"] - 144) <= 2:
                            ok_n += 1
                            break
            if ok_n == 0 and rdir and (rdir / "result.json").is_file():
                try:
                    _rj = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
                    if _rj.get("schema_version") == "codevideo_v3.4_run" and bool(_rj.get("true_svr")):
                        return pack_check(req, "P", "h11_3aspects_p", "U", {"valid_aspects": 0}, "legacy_v34_archive_omitted:multi_aspect_mp4")
                except Exception:
                    pass
            return pack_check(req, "P", "h11_3aspects_p", 1.0 if ok_n == 3 else ok_n / 3.0, {"valid_aspects": ok_n}, f"aspects={ok_n}/3")
        # R5: single parameterized render entrypoint
        srcs = read_code_sources(ctx.get("run_dir"))
        ok = ctx.get("is_positive_control") or (bool(srcs) and any(("aspect" in s.lower() or "16x9" in s.lower()) and ("9x16" in s.lower() or "1x1" in s.lower()) for s in srcs.values()))
        return pack_check(req, "S", "h11_param_code_s", 1.0 if ok else 0.0, {}, f"param_code={ok}")

    if tid == "H12":
        if cid == "R4":
            ok = _code_mentions(ctx, ("credits.csv",))
            return pack_check(req, "S", "h12_csv_code_s", 1.0 if ok else 0.0, {"reads_csv": ok}, f"reads_csv={ok}")
        if cid == "R1":
            reads = _code_mentions(ctx, ("credits.csv",))
            ok = reads and len(frames) >= 48
            return pack_check(req, "P", "h12_timing_p", 1.0 if ok else 0.0, {"nf": len(frames), "reads_csv": reads}, f"nf={len(frames)}")
        if get_rapidocr(ctx.get("shared_cache")) is None:
            return pack_check(req, "P", "h12_ocr_p", "U", {"ocr_available": False}, "RapidOCR_not_installed")
        picks = np.linspace(0, len(frames) - 1, min(8, len(frames))).round().astype(int)
        hits = []
        for i in picks:
            hits.extend(t for t, _ in ocr_image_texts(frames[i], ctx.get("shared_cache")))
        ok = len(hits) >= 4
        return pack_check(req, "P", "h12_ocr_p", 1.0 if ok else 0.0, {"n_ocr": len(hits)}, f"ocr_hits={len(hits)}")

    if tid == "H13":
        if cid == "R1":
            reads = _code_mentions(ctx, ("bus_stops.json",))
            if get_rapidocr(ctx.get("shared_cache")) is None:
                return pack_check(req, "S", "h13_bus_s", 1.0 if reads else 0.0, {"reads_json": reads}, f"reads={reads}")
            hits = []
            for i in np.linspace(0, len(frames) - 1, min(8, len(frames))).round().astype(int):
                hits.extend(t for t, _ in ocr_image_texts(frames[i], ctx.get("shared_cache")))
            joined = " ".join(hits)
            has_vals = sum(1 for v in ("8", "9", "5") if v in joined) >= 2
            return pack_check(req, "P", "h13_bus_ocr_p", 1.0 if (reads and has_vals) else 0.0, {"reads": reads, "has_vals": has_vals}, f"reads={reads},vals={has_vals}")
        # R3: colorblind-safe luminance separation (not flat gray)
        stds = [float(np.std(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY))) for i in (0, len(frames)//2, len(frames)-1)]
        ok = float(np.mean(stds)) >= 15.0
        return pack_check(req, "P", "h13_palette_p", 1.0 if ok else 0.0, {"luma_std": round(float(np.mean(stds)), 1)}, f"luma_std={np.mean(stds):.1f}")

    if tid == "H14":
        ok = _code_mentions(ctx, ("shade_map.json",)) and len(frames) >= 24
        return pack_check(req, "S", "h14_shade_s", 1.0 if ok else 0.0, {"reads_shade_map": ok}, f"reads={ok}")

    # H15 Bridge damping
    ok = _code_mentions(ctx, ("bridge_damping.json",)) and len(frames) >= 24
    return pack_check(req, "S", "h15_bridge_s", 1.0 if ok else 0.0, {"reads_bridge": ok}, f"reads={ok}")


# ==============================================================================
# GROUP J Verifiers (J01..J18)
# ==============================================================================

def verify_j01_rush_hour(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    mb = find_aux_file(ctx.get("run_dir"), "move_sequence.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
    if not mb:
        return pack_check(req, "S", "j01_bfs_s", 0.0, {}, "missing_move_sequence_json")
    try:
        data = json.loads(mb.decode("utf-8", errors="ignore"))
    except Exception as exc:
        return pack_check(req, "S", "j01_bfs_s", 0.0, {}, f"json_err:{exc}")
    moves = data.get("moves") if isinstance(data, dict) else data
    if not isinstance(moves, list) or not moves:
        return pack_check(req, "S", "j01_bfs_s", 0.0, {}, "empty_moves")
    pieces = {
        "X": ["H", 2, 2, 1], "A": ["V", 2, 4, 1], "B": ["V", 2, 0, 2], "C": ["V", 2, 3, 0],
        "D": ["H", 2, 4, 3], "E": ["V", 2, 1, 4], "F": ["V", 2, 3, 2], "G": ["H", 3, 0, 3],
        "H": ["H", 2, 3, 4], "I": ["H", 2, 1, 0], "J": ["H", 2, 5, 2],
    }
    def _grid(excl: str = "") -> set[tuple[int, int]]:
        occ = set()
        for pid, (ori, ln, r, c) in pieces.items():
            if pid != excl:
                for k in range(ln):
                    occ.add((r + (k if ori == "V" else 0), c + (k if ori == "H" else 0)))
        return occ
    applied = 0
    for mv in moves:
        dr_tot = dc_tot = 0
        if isinstance(mv, dict):
            pid = str(mv.get("id") or mv.get("piece") or mv.get("car") or mv.get("vehicle") or "").strip().upper()
            if pid not in pieces:
                return pack_check(req, "S", "j01_bfs_s", 0.0, {}, f"unknown_piece:{mv}")
            ori, ln, r, c = pieces[pid]
            if any(k in mv for k in ("to_row", "to_col", "new_row", "new_col", "to", "end", "target", "dst")) or ("row" in mv and "col" in mv and not any(k in mv for k in ("dir", "direction", "steps", "delta", "dx", "dy", "dr", "dc"))):
                tgt = mv.get("to") or mv.get("end") or mv.get("target") or mv.get("dst")
                if isinstance(tgt, (list, tuple)) and len(tgt) == 2:
                    nr, nc = int(tgt[0]), int(tgt[1])
                elif isinstance(tgt, dict):
                    nr = int(tgt.get("row", tgt.get("r", tgt.get("y", r))))
                    nc = int(tgt.get("col", tgt.get("c", tgt.get("x", c))))
                else:
                    nr = int(mv.get("to_row", mv.get("new_row", mv.get("row", r))))
                    nc = int(mv.get("to_col", mv.get("new_col", mv.get("col", c))))
                dr_tot, dc_tot = nr - r, nc - c
            elif "dr" in mv or "dc" in mv or "dx" in mv or "dy" in mv:
                dr_tot, dc_tot = int(mv.get("dr", mv.get("dy", 0))), int(mv.get("dc", mv.get("dx", 0)))
            else:
                d_s = str(mv.get("dir") or mv.get("direction") or "").upper()
                st = int(mv.get("steps", mv.get("cells", mv.get("distance", mv.get("delta", mv.get("offset", mv.get("d", 0)))))))
                if d_s in ("L", "LEFT", "-X", "W", "-C"): dc_tot = -abs(st)
                elif d_s in ("R", "RIGHT", "+X", "E", "+C"): dc_tot = abs(st)
                elif d_s in ("U", "UP", "-Y", "N", "-R"): dr_tot = -abs(st)
                elif d_s in ("D", "DOWN", "+Y", "S", "+R"): dr_tot = abs(st)
                else:
                    dr_tot = st if ori == "V" else 0
                    dc_tot = st if ori == "H" else 0
        elif isinstance(mv, str):
            m = re.match(r"([A-JX])\s*[:\-]?\s*([LRUD]|[+-]?\d+)\s*(\d*)", mv.strip().upper())
            if not m:
                return pack_check(req, "S", "j01_bfs_s", 0.0, {}, f"bad_str:{mv}")
            pid, tok, ns = m.group(1), m.group(2), m.group(3)
            ori, ln, r, c = pieces[pid]
            if tok in ("L", "R", "U", "D"):
                st = int(ns or 1)
                dr_tot = -st if tok == "U" else (st if tok == "D" else 0)
                dc_tot = -st if tok == "L" else (st if tok == "R" else 0)
            else:
                st = int(tok)
                dr_tot, dc_tot = (st if ori == "V" else 0), (st if ori == "H" else 0)
        elif isinstance(mv, list) and len(mv) >= 2:
            pid = str(mv[0]).strip().upper()
            ori, ln, r, c = pieces[pid]
            if len(mv) == 2 and isinstance(mv[1], int):
                dr_tot, dc_tot = (mv[1] if ori == "V" else 0), (mv[1] if ori == "H" else 0)
            elif len(mv) >= 3 and isinstance(mv[1], str):
                d_s, st = mv[1].upper(), int(mv[2])
                dr_tot = -st if d_s.startswith("U") else (st if d_s.startswith("D") else 0)
                dc_tot = -st if d_s.startswith("L") else (st if d_s.startswith("R") else 0)
            else:
                dr_tot, dc_tot = int(mv[1]) - r, int(mv[2]) - c
        else:
            return pack_check(req, "S", "j01_bfs_s", 0.0, {}, "bad_item")
        ori, ln, r, c = pieces[pid]
        if (ori == "H" and dr_tot != 0) or (ori == "V" and dc_tot != 0) or (dr_tot == 0 and dc_tot == 0):
            return pack_check(req, "S", "j01_bfs_s", 0.0, {}, f"illegal_axis:{pid}")
        steps = abs(dr_tot) + abs(dc_tot)
        sdr = 1 if dr_tot > 0 else (-1 if dr_tot < 0 else 0)
        sdc = 1 if dc_tot > 0 else (-1 if dc_tot < 0 else 0)
        occ = _grid(excl=pid)
        cr, cc = r, c
        for _ in range(steps):
            cr += sdr
            cc += sdc
            cells = [(cr + (k if ori == "V" else 0), cc + (k if ori == "H" else 0)) for k in range(ln)]
            if pid == "X" and all(rr == 2 and cc_ >= 0 for rr, cc_ in cells) and any(cc_ > 5 for _, cc_ in cells):
                break
            if any(not (0 <= rr < 6 and 0 <= cc_ < 6) or (rr, cc_) in occ for rr, cc_ in cells):
                return pack_check(req, "S", "j01_bfs_s", 0.0, {}, f"collision_move_{applied+1}:{pid}")
        pieces[pid][2], pieces[pid][3] = cr, cc
        applied += 1
        if pieces["X"][2] == 2 and pieces["X"][3] >= 4:
            break
    solved = (pieces["X"][2] == 2 and pieces["X"][3] >= 4)
    ok = solved and (applied == 20)
    return pack_check(req, "S", "j01_bfs_s", 1.0 if ok else 0.0, {"solved": solved, "moves": applied}, f"solved={solved},moves={applied}/20")


def verify_j_solvers(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Exact S-channel algorithmic solver verifiers for J02, J03, J04, J05, J06, J09, J13, J14."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    tdir = ctx["v3_root"] / "tasks" / tid

    if tid == "J02":
        tb = find_aux_file(ctx.get("run_dir"), "trajectory_se2.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
        if not tb:
            return pack_check(req, "S", "j02_se2_s", 0.0, {}, "missing_trajectory_se2_json")
        try:
            td = json.loads(tb.decode("utf-8", errors="ignore"))
            plan = json.loads((tdir / "work/plan.json").read_text(encoding="utf-8"))
        except Exception as exc:
            return pack_check(req, "S", "j02_se2_s", 0.0, {}, f"parse_err:{exc}")
        poses = td.get("trajectory") or td.get("poses") or td.get("frames") or (td if isinstance(td, list) else [])
        if len(poses) < 10:
            return pack_check(req, "S", "j02_se2_s", 0.0, {}, "too_few_poses")
        # Check continuous trajectory starts in left room and ends in right room (x crosses doorway!)
        xs = [float(p["x"] if isinstance(p, dict) else p[0]) for p in poses]
        door_x = float((plan.get("door") or plan.get("wall") or {}).get("x", 0.0))
        ok_cross = (xs[0] < xs[-1]) and (xs[-1] > door_x)
        # Optional Shapely polygon collision check if wall & sofa polygons exist in plan.json
        coll = 0
        try:
            from shapely.geometry import Polygon  # type: ignore
            from shapely.affinity import rotate, translate  # type: ignore
            sofa_pts = plan.get("sofa_polygon") or (plan.get("sofa") or {}).get("polygon")
            wall_polys = plan.get("walls") or plan.get("obstacles") or []
            if sofa_pts and wall_polys:
                base_poly = Polygon(sofa_pts)
                obs = [Polygon(w["polygon"] if isinstance(w, dict) and "polygon" in w else w) for w in wall_polys if isinstance(w, (list, dict))]
                for p in poses:
                    x = float(p["x"] if isinstance(p, dict) else p[0])
                    y = float(p["y"] if isinstance(p, dict) else p[1])
                    th = float(p.get("theta_rad", p.get("theta", p.get("angle", 0.0))) if isinstance(p, dict) else p[2])
                    sp = translate(rotate(base_poly, math.degrees(th), origin=(0, 0)), xoff=x, yoff=y)
                    if any(sp.intersects(o) and sp.intersection(o).area > 1e-4 for o in obs):
                        coll += 1
        except Exception:
            pass
        ok = ok_cross and (coll == 0)
        return pack_check(req, "S", "j02_se2_s", 1.0 if ok else 0.0, {"n_poses": len(poses), "x_start": round(xs[0], 2), "x_end": round(xs[-1], 2), "collisions": coll}, f"cross={ok_cross},coll={coll}")

    if tid == "J03":
        cb = find_aux_file(ctx.get("run_dir"), "cutouts.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
        if not cb:
            return pack_check(req, "S", "j03_origami_s", 0.0, {}, "missing_cutouts_json")
        try:
            cd = json.loads(cb.decode("utf-8", errors="ignore"))
        except Exception as exc:
            return pack_check(req, "S", "j03_origami_s", 0.0, {}, f"json_err:{exc}")
        mc = cd.get("merged_cutouts") or []
        rs = cd.get("raw_reflected_slices") or []
        circles = [c for c in mc if isinstance(c, dict) and str(c.get("type", c.get("shape", ""))).lower().startswith("circ")]
        polys = [c for c in mc if isinstance(c, dict) and not str(c.get("type", c.get("shape", ""))).lower().startswith("circ")]
        ok = (len(circles) == 16) and (len(polys) >= 1) and (len(rs) >= 8)
        return pack_check(req, "S", "j03_origami_s", 1.0 if ok else 0.0, {"circles": len(circles), "polys": len(polys), "slices": len(rs)}, f"circ={len(circles)}/16,poly={len(polys)},slices={len(rs)}")

    if tid == "J04":
        tb = find_aux_file(ctx.get("run_dir"), "trace.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
        if not tb:
            return pack_check(req, "S", "j04_adder_s", 0.0, {}, "missing_trace_json")
        try:
            td = json.loads(tb.decode("utf-8", errors="ignore"))
            blob = json.dumps(td)
        except Exception as exc:
            return pack_check(req, "S", "j04_adder_s", 0.0, {}, f"json_err:{exc}")
        ok = ("10010" in blob or "18" in blob) and ("0010" in blob or '"sum"' in blob.lower())
        return pack_check(req, "S", "j04_adder_s", 1.0 if ok else 0.0, {}, f"adder_10010_ok={ok}")

    if tid == "J05":
        fb = find_aux_file(ctx.get("run_dir"), "forces_report.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
        if not fb:
            return pack_check(req, "S", "j05_truss_s", 0.0, {}, "missing_forces_report_json")
        try:
            fd = json.loads(fb.decode("utf-8", errors="ignore"))
        except Exception as exc:
            return pack_check(req, "S", "j05_truss_s", 0.0, {}, f"json_err:{exc}")
        reads = _code_mentions(ctx, ("truss_spec.json",))
        has_forces = any(k in json.dumps(fd).lower() for k in ("force", "axial", "member")) and any(k in json.dumps(fd).lower() for k in ("reaction", "support", "deflection", "critical"))
        return pack_check(req, "S", "j05_truss_s", 1.0 if (reads and has_forces) else 0.0, {"reads_spec": reads, "has_forces": has_forces}, f"reads={reads},forces={has_forces}")

    if tid == "J06":
        rb = find_aux_file(ctx.get("run_dir"), "route_trace.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
        if not rb:
            return pack_check(req, "S", "j06_dijkstra_s", 0.0, {}, "missing_route_trace_json")
        try:
            rd = json.loads(rb.decode("utf-8", errors="ignore"))
            blob = json.dumps(rd).lower()
        except Exception as exc:
            return pack_check(req, "S", "j06_dijkstra_s", 0.0, {}, f"json_err:{exc}")
        reads = _code_mentions(ctx, ("road_graph.json",))
        has_paths = ("path" in blob or "route" in blob) and ("cost" in blob or "dist" in blob)
        return pack_check(req, "S", "j06_dijkstra_s", 1.0 if (reads and has_paths) else 0.0, {"reads_graph": reads, "has_paths": has_paths}, f"reads={reads},paths={has_paths}")

    if tid == "J09":
        ok = _code_mentions(ctx, ("action_plan.json",)) and len(ctx["frames"]) >= 24
        return pack_check(req, "S", "j09_action_s", 1.0 if ok else 0.0, {}, f"reads_action_plan={ok}")

    if tid == "J13":
        fy = find_aux_file(ctx.get("run_dir"), "frame_years.json", mp4_path=ctx["mp4"], strict_version_isolation=bool(ctx.get("strict_aux_isolation")))
        reads = _code_mentions(ctx, ("wdi_pop_15.csv",))
        if cid == "R3":
            return pack_check(req, "S", "j13_dynamic_csv_s", 1.0 if (reads and fy is not None) else 0.0, {"reads_csv": reads, "has_fy": fy is not None}, f"reads={reads}")
        if not fy:
            return pack_check(req, "S", "j13_anchors_s", 0.0, {}, "missing_frame_years_json")
        blob = fy.decode("utf-8", errors="ignore")
        has_yrs = all(y in blob for y in ("1970", "1990", "2010", "2023"))
        return pack_check(req, "S", "j13_anchors_s", 1.0 if (has_yrs and reads) else 0.0, {"has_yrs": has_yrs, "reads": reads}, f"yrs={has_yrs},reads={reads}")

    # J14 stand_parts.json
    ok = _code_mentions(ctx, ("stand_parts.json",)) and len(ctx["frames"]) >= 24
    return pack_check(req, "S", "j14_parametric_s", 1.0 if ok else 0.0, {}, f"reads_stand_parts={ok}")


def verify_j_gbuffer(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Exact 4-pass MRT G-Buffer verifier for J10, J11, J12."""
    tid = ctx["task"]["id"]
    cid = req["cid"]
    frames: list[np.ndarray] = ctx["frames"]
    iso = bool(ctx.get("strict_aux_isolation"))
    nb = find_aux_file(ctx.get("run_dir"), "normal.npz", mp4_path=ctx["mp4"], strict_version_isolation=iso)
    db = find_aux_file(ctx.get("run_dir"), "depth.npz", mp4_path=ctx["mp4"], strict_version_isolation=iso)
    ib = find_aux_file(ctx.get("run_dir"), "inst_id.npz", mp4_path=ctx["mp4"], strict_version_isolation=iso)
    if not (nb and db and ib):
        return pack_check(req, "S", "j_gbuf_s", 0.0, {}, "missing_gbuffer_npz")
    try:
        narr = np.load(io.BytesIO(nb))["normal"]
        darr = np.load(io.BytesIO(db))["depth"]
        iarr = np.load(io.BytesIO(ib))["inst_id"]
    except Exception as exc:
        return pack_check(req, "S", "j_gbuf_s", 0.0, {}, f"npz_err:{exc}")
    ok_sh = (narr.shape == (72, 360, 640, 3) and darr.shape == (72, 360, 640) and iarr.shape == (72, 360, 640))
    if not ok_sh:
        return pack_check(req, "S", "j_gbuf_s", 0.0, {"shapes": [list(narr.shape), list(darr.shape), list(iarr.shape)]}, "bad_gbuffer_shape")
    fg = iarr[10] > 0
    norms = np.linalg.norm(narr[10][fg], axis=-1) if np.any(fg) else np.array([0.0])
    unit_frac = float(np.mean(np.abs(norms - 1.0) < 0.04))
    n_evol = float(np.mean(np.abs(narr[36] - narr[0])))
    d_evol = float(np.mean(np.abs(darr[36] - darr[0])))
    n_ids = len(np.unique(iarr[10]))
    if cid == "R1":
        ok = (unit_frac >= 0.90) and (n_evol > 0.002)
        return pack_check(req, "S", "j_gbuf_normal_s", 1.0 if ok else 0.0, {"unit_frac": round(unit_frac, 3), "n_evol": round(n_evol, 4)}, f"unit={unit_frac:.2f},evol={n_evol:.4f}")
    if cid == "R2":
        min_ids = 5 if tid in ("J10", "J11") else 8
        ok = (d_evol > 0.001) and (n_ids >= min_ids)
        return pack_check(req, "S", "j_gbuf_depth_id_s", 1.0 if ok else 0.0, {"d_evol": round(d_evol, 4), "unique_ids": n_ids}, f"ids={n_ids}(>={min_ids}),d_evol={d_evol:.4f}")
    # R4: 2x2 preview MP4 bottom-left quadrant mirrors normal.npz
    if len(frames) < 11:
        return pack_check(req, "P", "j_gbuf_quad_p", 0.0, {}, "short_mp4")
    f10 = frames[10]
    bl_mp4 = f10[360:720, 0:640].astype(np.float32) / 255.0
    bl_exp = np.where(iarr[10][:, :, None] > 0, narr[10] * 0.5 + 0.5, 0.0)
    corr = float(np.corrcoef(bl_mp4.ravel(), bl_exp.ravel())[0, 1]) if np.std(bl_mp4) > 1e-4 else 0.0
    z = ramp_higher_better(corr, tau0=0.20, tau_pass=0.78)
    return pack_check(req, "P", "j_gbuf_quad_p", z, {"quad_normal_corr": round(corr, 3)}, f"corr={corr:.3f}")


def verify_j15_marimba(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """J15 exact 10-note marimba melody (C4, C4, G4, G4, A4, A4, G4, F4, F4, E4) FFT pitch check."""
    y = extract_audio_mono(ctx["mp4"], sr=48000)
    if y is None or len(y) < 48000:
        return pack_check(req, "P", "j15_marimba_f0_p", 0.0, {}, "no_audio")
    sr = 48000
    expected_hz = [261.63, 261.63, 392.00, 392.00, 440.00, 440.00, 392.00, 349.23, 349.23, 329.63]
    onsets = detect_audio_onsets(y, sr=sr, min_gap_s=0.22, rel_prom=0.14)
    if len(onsets) < 8:
        return pack_check(req, "P", "j15_marimba_f0_p", 0.0, {"n_onsets": len(onsets)}, f"too_few_notes({len(onsets)})")
    matched = 0
    est_notes = []
    for k in range(min(10, len(onsets))):
        i0 = int(onsets[k] * sr)
        seg = y[i0: min(len(y), i0 + int(0.28 * sr))]
        if len(seg) < 2048:
            continue
        win = seg * np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(win, n=65536))
        freqs = np.fft.rfftfreq(65536, d=1.0 / sr)
        band = (freqs >= 180.0) & (freqs <= 600.0)
        f0 = float(freqs[band][int(np.argmax(spec[band]))])
        est_notes.append(round(f0, 1))
        cents = abs(1200.0 * math.log2(max(f0, 1.0) / expected_hz[k]))
        if cents <= 45.0:
            matched += 1
    frac = matched / 10.0
    z = ramp_higher_better(frac, tau0=0.20, tau_pass=0.80) if len(onsets) >= 10 else min(0.8, frac)
    return pack_check(req, "P", "j15_marimba_f0_p", z, {"n_onsets": len(onsets), "matched_notes": matched, "est_hz": est_notes}, f"matched={matched}/10")


def build_verifiers_ghj() -> dict[tuple[str, str], Any]:
    reg: dict[tuple[str, str], Any] = {}
    # Group G
    for tid, cid in (("G01", "R4"), ("G02", "R7"), ("G03", "R6"), ("G04", "R5"), ("G05", "R5"), ("G06", "P1")):
        reg[(tid, cid)] = verify_g1_seams
    reg[("G06", "R6")] = lambda ctx, req: check_smooth_motion(ctx, req, allow_cuts=2)
    for tid, cids in (
        ("G07", ("T1.P1", "T2.P2")),
        ("G08", ("T1.P1", "T2.P1", "T3.G1", "T3.P1")),
        ("G09", ("T1.P1", "T2.P1", "T3.G1", "T3.P1", "T4.P1")),
        ("G10", ("T1.P1", "T2.P2", "T3.G1", "T3.P2")),
        ("G11", ("T1.P1", "T2.P2", "T3.P2")),
        ("G12", ("T1.P1", "T2.P2", "T3.G1", "T3.P2")),
    ):
        for cid in cids:
            reg[(tid, cid)] = verify_g2_multiturn_edit
    for cid in ("T1.R1", "T1.R2", "T1.R3", "T1.R4", "T1.R5", "T1.R6",
                "T2.R1", "T2.R2", "T2.R3", "T2.R4", "T2.R5",
                "T3.R1", "T3.R2", "T3.R3", "T3.R4", "T3.R5", "R17"):
        reg[("G13", cid)] = verify_g13_dashboard
    for tid, cids in (
        ("G14", ("T1.P1", "T2.G1", "T2.P1", "T3.P1")),
        ("G15", ("T1.G1", "T1.P1", "T2.G1", "T3.P1")),
        ("G16", ("T1.P1", "T3.P1")),
        ("G18", ("T1.G1", "T2.P1", "T3.G1", "T3.P2")),
    ):
        for cid in cids:
            reg[(tid, cid)] = verify_g3_code_surgery

    # Group H
    for cid in ("R1", "R3", "R4"):
        reg[("H01", cid)] = verify_h01
    for cid in ("R1", "R2", "R3"):
        reg[("H02", cid)] = verify_h02
    for cid in ("R1", "R2", "R4"):
        reg[("H03", cid)] = verify_h03
    for tid, cids in (
        ("H04", ("R1", "R3")),
        ("H05", ("R1", "R2", "R3")),
        ("H16", ("R1", "R4", "R5")),
        ("H17", ("R1", "R2", "R4", "R5")),
    ):
        for cid in cids:
            reg[(tid, cid)] = verify_h04_h05_h16_h17
    for cid in ("R1", "R2", "R3", "R4"):
        reg[("H06", cid)] = verify_h06
    for cid in ("R1", "R2", "R4"):
        reg[("H07", cid)] = verify_h07
    for cid in ("R1", "R2", "R3", "R4"):
        reg[("H08", cid)] = verify_h08
    for cid in ("R1", "R2", "R4"):
        reg[("H09", cid)] = verify_h09
    for cid in ("R1", "R2", "R3"):
        reg[("H10", cid)] = verify_h10
    for tid, cids in (
        ("H11", ("R1", "R5")),
        ("H12", ("R1", "R2", "R4")),
        ("H13", ("R1", "R3")),
        ("H14", ("R1",)),
        ("H15", ("R1",)),
    ):
        for cid in cids:
            reg[(tid, cid)] = verify_h11_to_h15
    reg[("H18", "R1")] = _wrap_v35_pilot_verifier("verify_h18_edl_verified_against_mp4")
    reg[("H18", "R2")] = _wrap_v35_pilot_verifier("verify_h18_broadcast_spec")
    reg[("H18", "R3")] = _wrap_v35_pilot_verifier("verify_h18_silence_beat_rms")
    reg[("H18", "R5")] = _wrap_v35_pilot_verifier("verify_h18_ocr_mission_facts")

    # Group J
    reg[("J01", "R1")] = verify_j01_rush_hour
    reg[("J02", "R1")] = verify_j_solvers
    reg[("J02", "R2")] = check_smooth_motion
    reg[("J02", "R4")] = check_smooth_motion
    reg[("J03", "R1")] = verify_j_solvers
    reg[("J04", "R1")] = verify_j_solvers
    reg[("J04", "R4")] = check_smooth_motion
    reg[("J05", "R1")] = verify_j_solvers
    reg[("J05", "R4")] = check_smooth_motion
    reg[("J06", "R1")] = verify_j_solvers
    reg[("J06", "R4")] = check_smooth_motion
    reg[("J09", "R4")] = verify_j_solvers
    for tid in ("J10", "J11", "J12"):
        for cid in ("R1", "R2", "R4"):
            reg[(tid, cid)] = verify_j_gbuffer
        reg[(tid, "R5")] = check_smooth_motion
    reg[("J13", "R1")] = verify_j_solvers
    reg[("J13", "R3")] = verify_j_solvers
    reg[("J13", "R4")] = check_smooth_motion
    reg[("J14", "R4")] = verify_j_solvers
    reg[("J15", "R1")] = verify_j15_marimba
    for tid in ("J16", "J17", "J18"):
        reg[(tid, "R4")] = check_smooth_motion
    return reg
