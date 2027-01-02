"""Deterministic S/P verifiers for Group A (Text-to-Video) & Group B (Reference / Physics Continuation)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.stats import spearmanr

from .media_utils import decode_video_rgb, decode_video_rgb_cached, ocr_image_texts, psnr_rgb, ssim_gray
from .schema import CheckResult, pack_check, ramp_higher_better, ramp_lower_better


def check_smooth_motion(ctx: dict[str, Any], req: dict[str, Any], allow_cuts: int = 0) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    if len(frames) < 4:
        return pack_check(req, "P", "smooth_motion_p", 0.0, {}, "too_few_frames")
    diffs = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))]
    med = float(np.median(diffs))
    frozen_frac = sum(1 for d in diffs if d < 0.04) / max(1, len(diffs))
    if frozen_frac > 0.72:
        return pack_check(req, "P", "smooth_motion_p", 0.0, {"frozen_frac": round(frozen_frac, 3), "med_diff": round(med, 3)}, "mostly_frozen")
    # Cut-invariant spike check
    spikes = 0
    for i in range(1, len(frames) - 1):
        dp, dn = diffs[i - 1], diffs[i]
        ds = float(np.mean(np.abs(frames[i + 1].astype(np.float32) - frames[i - 1].astype(np.float32))))
        if min(dp, dn) - max(1.6 * ds, 4.0) > max(18.0, 5.0 * max(med, 1.0)):
            spikes += 1
    ok = (spikes <= allow_cuts) and (med >= 0.08)
    return pack_check(
        req, "P", "smooth_motion_p", 1.0 if ok else 0.0,
        {"med_diff": round(med, 3), "frozen_frac": round(frozen_frac, 3), "spikes": spikes},
        f"med={med:.2f},frozen={frozen_frac:.2f},spikes={spikes}",
    )


def _hsv_color_fracs(rgb: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sat_ok = (s >= 55) & (v >= 45)
    red = sat_ok & ((h <= 12) | (h >= 165))
    yellow = sat_ok & (h >= 16) & (h <= 36)
    green = sat_ok & (h >= 38) & (h <= 88)
    blue = sat_ok & (h >= 94) & (h <= 135)
    violet = sat_ok & (h >= 125) & (h <= 162)
    n = float(rgb.shape[0] * rgb.shape[1])
    return {
        "red": float(np.sum(red)) / n,
        "yellow": float(np.sum(yellow)) / n,
        "green": float(np.sum(green)) / n,
        "blue": float(np.sum(blue)) / n,
        "violet": float(np.sum(violet)) / n,
    }


# ==============================================================================
# GROUP A Verifiers
# ==============================================================================

def verify_a04(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    cid = req["cid"]
    n = len(frames)
    if n < 12:
        return pack_check(req, "P", "a04_color_p", 0.0, {}, "too_few_frames")
    early = frames[: max(2, n // 5)]
    late = frames[-max(2, n // 5):]
    if cid == "R1":
        e_r = float(np.mean([_hsv_color_fracs(f)["red"] for f in early]))
        e_g = float(np.mean([_hsv_color_fracs(f)["green"] for f in early]))
        l_r = float(np.mean([_hsv_color_fracs(f)["red"] for f in late]))
        l_g = float(np.mean([_hsv_color_fracs(f)["green"] for f in late]))
        # Require strong early red dominance AND major red-drop + green-surge by end (robust to reddish backgrounds)
        ok = (e_r > e_g * 1.5 and e_r >= 0.02) and (
            (l_g > l_r * 1.4 and l_g >= 0.02)
            or (l_g >= max(0.05, e_g * 2.5) and l_r <= e_r * 0.80)
        )
        return pack_check(req, "P", "a04_red_to_green_p", 1.0 if ok else 0.0,
                          {"early_red": round(e_r, 4), "early_green": round(e_g, 4), "late_red": round(l_r, 4), "late_green": round(l_g, 4)},
                          f"early R={e_r:.3f}/G={e_g:.3f} -> late R={l_r:.3f}/G={l_g:.3f}")
    if cid == "R2":
        # Perimeter background (bottom 15% + outer 10% left/right) preserves hue
        h, w = frames[0].shape[:2]
        def _bg_ab(f: np.ndarray) -> np.ndarray:
            lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32)
            strip = np.concatenate([lab[int(0.85 * h):, :, 1:].reshape(-1, 2), lab[:, :int(0.1 * w), 1:].reshape(-1, 2)], axis=0)
            return np.mean(strip, axis=0)
        shift = float(np.linalg.norm(_bg_ab(frames[-1]) - _bg_ab(frames[0])))
        z = ramp_lower_better(shift, tau0=22.0, tau_pass=7.0)
        return pack_check(req, "P", "a04_bg_hue_preserve_p", z, {"bg_ab_shift": round(shift, 2)}, f"bg_ab_shift={shift:.2f}")
    # R4 monotonic progression
    picks = np.linspace(0, n - 1, min(16, n)).round().astype(int)
    vals = [_hsv_color_fracs(frames[i])["green"] - _hsv_color_fracs(frames[i])["red"] for i in picks]
    rho = float(spearmanr(range(len(vals)), vals).statistic) if np.std(vals) > 1e-5 else 0.0
    z = ramp_higher_better(rho, tau0=0.0, tau_pass=0.75)
    return pack_check(req, "P", "a04_monotonic_p", z, {"spearman_rho": round(rho, 3)}, f"rho={rho:.3f}")


def verify_a09(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    cid = req["cid"]
    n = len(frames)
    if n < 12:
        return pack_check(req, "P", "a09_paint_p", 0.0, {}, "too_few_frames")
    early = frames[: max(2, n // 6)]
    late = frames[-max(2, n // 6):]
    if cid == "R1":
        y_f = float(np.mean([_hsv_color_fracs(f)["yellow"] for f in early]))
        b_f = float(np.mean([_hsv_color_fracs(f)["blue"] for f in early]))
        tot = y_f + b_f
        ratio_y = y_f / max(tot, 1e-6)
        ok = (tot >= 0.025) and (0.25 <= ratio_y <= 0.75)
        return pack_check(req, "P", "a09_yellow_blue_init_p", 1.0 if ok else 0.0,
                          {"yellow": round(y_f, 4), "blue": round(b_f, 4), "yellow_share": round(ratio_y, 3)},
                          f"Y={y_f:.3f},B={b_f:.3f},Y_share={ratio_y:.2f}")
    if cid == "R3":
        eg = float(np.mean([_hsv_color_fracs(f)["green"] for f in early]))
        lg = float(np.mean([_hsv_color_fracs(f)["green"] for f in late]))
        gain = lg - eg
        ok = (lg >= 0.025) and (gain >= 0.015)
        return pack_check(req, "P", "a09_green_mix_p", 1.0 if ok else 0.0,
                          {"early_green": round(eg, 4), "late_green": round(lg, 4)}, f"green {eg:.3f}->{lg:.3f}")
    if cid == "R4":
        h, w = frames[0].shape[:2]
        m = max(8, int(0.10 * min(h, w)))
        b0 = np.concatenate([frames[0][:m].reshape(-1, 3), frames[0][-m:].reshape(-1, 3)], axis=0)
        b1 = np.concatenate([frames[-1][:m].reshape(-1, 3), frames[-1][-m:].reshape(-1, 3)], axis=0)
        mae = float(np.mean(np.abs(b1.astype(np.float32) - b0.astype(np.float32))))
        z = ramp_lower_better(mae, tau0=25.0, tau_pass=6.0)
        return pack_check(req, "P", "a09_rim_unstained_p", z, {"border_mae": round(mae, 2)}, f"border_mae={mae:.2f}")
    return check_smooth_motion(ctx, req)


def verify_a12_r3(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    if not frames:
        return pack_check(req, "P", "a12_dispersion_order_p", 0.0, {}, "no_frames")
    mid = frames[len(frames) // 2]
    h, w = mid.shape[:2]
    right = mid[:, w // 2:]
    hsv = cv2.cvtColor(right, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ok_px = (sat >= 65) & (val >= 55)
    red_y = np.where(ok_px & ((hue <= 12) | (hue >= 166)))[0]
    vio_y = np.where(ok_px & (hue >= 105) & (hue <= 162))[0]
    if len(red_y) < 30 or len(vio_y) < 30:
        return pack_check(req, "P", "a12_dispersion_order_p", 0.0,
                          {"red_px": int(len(red_y)), "violet_px": int(len(vio_y))}, "missing_spectrum_bands")
    ry, vy = float(np.mean(red_y)), float(np.mean(vio_y))
    ok = ry + 4.0 < vy  # red higher (smaller y) than violet
    return pack_check(req, "P", "a12_dispersion_order_p", 1.0 if ok else 0.0,
                      {"red_mean_y": round(ry, 1), "violet_mean_y": round(vy, 1)}, f"red_y={ry:.1f} vs violet_y={vy:.1f}")


def verify_a15(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    cid = req["cid"]
    n = len(frames)
    if n < 24:
        return pack_check(req, "P", "a15_app_p", 0.0, {}, "too_few_frames")
    if cid == "R4":
        h, w = frames[0].shape[:2]
        m_px = max(8, int(0.035 * min(h, w)))
        b_diffs = sorted([
            float(np.mean(np.abs(frames[i][:m_px].astype(np.float32) - frames[i - 1][:m_px].astype(np.float32))))
            for i in range(1, n)
        ], reverse=True)
        after_tr = b_diffs[4] if len(b_diffs) > 4 else b_diffs[-1]
        med_bd = float(np.median(b_diffs))
        ok = (med_bd <= 0.8 and after_tr <= 4.0)
        return pack_check(req, "P", "a15_margin_stability_p", 1.0 if ok else 0.0,
                          {"med_diff": round(med_bd, 3), "p98_after_tr": round(after_tr, 2)},
                          f"med={med_bd:.3f},after_tr={after_tr:.2f}")
    # R2 / R3 OCR checks
    from .media_utils import get_rapidocr
    if get_rapidocr(ctx.get("shared_cache")) is None:
        return pack_check(req, "P", "a15_ocr_p", "U", {"ocr_available": False}, "RapidOCR_not_installed_in_env")
    fps = float(ctx.get("fps") or 24.0)
    if cid == "R2":
        sample_is = [min(n - 1, int(t * fps)) for t in (2.8, 3.6, 4.4, 4.9)]
        found_txt = []
        for si in sample_is:
            found_txt.extend(t for t, _ in ocr_image_texts(frames[si], ctx.get("shared_cache")))
        joined = " ".join(found_txt).lower()
        has_amt = any(k in joined for k in ("485", "503", "500", "dining", "18.50"))
        # Motion progression between 2.8s and 4.8s
        prog = float(np.mean(np.abs(frames[sample_is[-1]].astype(np.float32) - frames[sample_is[0]].astype(np.float32))))
        ok = has_amt and prog >= 1.0
        return pack_check(req, "P", "a15_ocr_ledger_p", 1.0 if ok else 0.0,
                          {"has_amt": has_amt, "prog_mae": round(prog, 2), "sample_ocr": found_txt[:8]},
                          f"has_amt={has_amt},prog={prog:.2f}")
    # R3: 5.0-8.0s coral-red + banner OCR + 6% margin
    sample_is = [min(n - 1, int(t * fps)) for t in (5.6, 6.6, 7.5)]
    banner_ok = False
    margin_viol = 0
    coral_px = 0
    all_ocr = []
    for si in sample_is:
        fr = frames[si]
        coral = (fr[:, :, 0] > 195) & (fr[:, :, 1] < 130) & (fr[:, :, 2] < 120)
        coral_px = max(coral_px, int(np.sum(coral)))
        for txt, (x0, y0, x1, y1) in ocr_image_texts(fr, ctx.get("shared_cache")):
            all_ocr.append(txt)
            tl = txt.lower()
            if any(k in tl for k in ("exceeded", "3.50", "cap")):
                banner_ok = True
                if x0 < 0.04 or x1 > 0.96 or y0 < 0.04 or y1 > 0.96:
                    margin_viol += 1
    ok = banner_ok and coral_px >= 600 and margin_viol == 0
    return pack_check(req, "P", "a15_ocr_banner_p", 1.0 if ok else 0.0,
                      {"banner_ok": banner_ok, "coral_px": coral_px, "margin_viol": margin_viol, "sample_ocr": all_ocr[:8]},
                      f"banner={banner_ok},coral={coral_px},mviol={margin_viol}")


def verify_a16_r1(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    from .media_utils import get_rapidocr
    if get_rapidocr(ctx.get("shared_cache")) is None:
        return pack_check(req, "P", "a16_ocr_p", "U", {"ocr_available": False}, "RapidOCR_not_installed")
    frames: list[np.ndarray] = ctx["frames"]
    picks = np.linspace(0, len(frames) - 1, min(10, len(frames))).round().astype(int)
    hits = []
    margin_viol = 0
    for i in picks:
        for txt, (x0, y0, x1, y1) in ocr_image_texts(frames[i], ctx.get("shared_cache")):
            hits.append(txt)
            if x0 < 0.03 or x1 > 0.97 or y0 < 0.03 or y1 > 0.97:
                margin_viol += 1
    joined = " ".join(hits).lower()
    has_math = any(k in joined for k in ("180", "270", "sphere", "plane", "euclid", "angle", "triangle", "pi"))
    ok = has_math and len(hits) >= 2 and margin_viol <= 2
    return pack_check(req, "P", "a16_ocr_p", 1.0 if ok else 0.0,
                      {"has_math": has_math, "n_texts": len(hits), "margin_viol": margin_viol},
                      f"has_math={has_math},texts={len(hits)}")


def verify_a17(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    n = len(frames)
    if n < 16:
        return pack_check(req, "P", "a17_stopmotion_p", 0.0, {}, "too_few_frames")
    if req["cid"] == "R1":
        diffs = np.array([float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, n)])
        p80 = float(np.percentile(diffs, 80))
        if p80 < 0.25:
            return pack_check(req, "P", "a17_ontwos_cadence_p", 0.0, {"p80": round(p80, 3)}, "frozen_video")
        held_frac = float(np.mean(diffs < max(0.15, 0.30 * p80)))
        # True on-twos holds ~50% of transitions (allow 0.32..0.68)
        ok = (0.32 <= held_frac <= 0.68)
        return pack_check(req, "P", "a17_ontwos_cadence_p", 1.0 if ok else 0.0,
                          {"held_frac": round(held_frac, 3), "p80_diff": round(p80, 2)},
                          f"held_frac={held_frac:.2f}(target~0.50)")
    # R4 static framing lock (v4.1: illumination-invariant gradient correlation alongside border PSNR so requested daylight change is not penalized!)
    h, w = frames[0].shape[:2]
    m = max(8, int(0.10 * min(h, w)))
    ps = [psnr_rgb(frames[i][:m], frames[0][:m]) for i in range(0, n, max(1, n // 10))]
    mp = float(np.mean(ps))
    # Illumination-invariant border structural correlation (zero-mean Sobel magnitude + normalized luminance)
    def _grad(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).ravel()
    g0 = _grad(frames[0][:m])
    gcorrs = []
    for i in range(0, n, max(1, n // 10)):
        gi = _grad(frames[i][:m])
        if np.std(g0) > 1e-4 and np.std(gi) > 1e-4:
            gcorrs.append(float(np.corrcoef(g0, gi)[0, 1]))
    mgc = float(np.mean(gcorrs)) if gcorrs else 0.0
    z_psnr = ramp_higher_better(mp, tau0=18.0, tau_pass=28.0)
    z_grad = ramp_higher_better(mgc, tau0=0.45, tau_pass=0.80) if gcorrs else 0.0
    z = max(z_psnr, z_grad)
    return pack_check(req, "P", "a17_framing_lock_p", z, {"border_psnr": round(mp, 2), "border_grad_corr": round(mgc, 3)}, f"border_psnr={mp:.1f}dB,grad_r={mgc:.2f}")


def verify_a18(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    n = len(frames)
    if n < 24:
        return pack_check(req, "P", "a18_loop_p", 0.0, {}, "too_few_frames")
    diffs = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, n)]
    med = float(np.median(diffs))
    if req["cid"] == "R1":
        wrap_mae = float(np.mean(np.abs(frames[-1].astype(np.float32) - frames[0].astype(np.float32))))
        ok = (med > 0.08) and (wrap_mae > 0.03) and (wrap_mae <= max(2.5, 1.8 * med))
        return pack_check(req, "P", "a18_periodic_loop_p", 1.0 if ok else 0.0,
                          {"wrap_mae": round(wrap_mae, 3), "med_step": round(med, 3), "ratio": round(wrap_mae / max(med, 1e-4), 2)},
                          f"wrap_mae={wrap_mae:.2f} vs med={med:.2f}")
    # R3 static contraption frame locked
    h, w = frames[0].shape[:2]
    m = max(8, int(0.08 * min(h, w)))
    bp = float(np.mean([psnr_rgb(frames[i][:m], frames[0][:m]) for i in range(0, n, max(1, n // 10))]))
    z = ramp_higher_better(bp, tau0=20.0, tau_pass=30.0)
    return pack_check(req, "P", "a18_camera_lock_p", z, {"border_psnr": round(bp, 2)}, f"border_psnr={bp:.1f}dB")


# ==============================================================================
# GROUP B Verifiers
# ==============================================================================

def verify_b_anchors(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tid = ctx["task"]["id"]
    tdir = ctx["v3_root"] / "tasks" / tid
    frames: list[np.ndarray] = ctx["frames"]
    if not frames:
        return pack_check(req, "P", "b_anchors_p", 0.0, {}, "no_frames")

    def _load_img(rel: str) -> np.ndarray | None:
        p = tdir / rel
        if not p.is_file():
            return None
        bgr = cv2.imread(str(p))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None

    pairs: list[tuple[int, str]] = []
    if tid == "B01":
        pairs = [(0, "inputs/first_frame.png")]
    elif tid == "B02":
        pairs = [(0, "inputs/first_frame.png"), (len(frames) - 1, "inputs/last_frame.png")]
    elif tid == "B03":
        pairs = [(len(frames) - 1, "last_frame.png")]
    elif tid == "B04":
        pairs = [(0, "first_frame.png"), (len(frames) - 1, "last_frame.png")]
    elif tid == "B11":
        pairs = [(0, "inputs/kf_000.png"), (48, "inputs/kf_048.png"), (96, "inputs/kf_096.png"),
                 (144, "inputs/kf_144.png"), (len(frames) - 1, "inputs/kf_191.png")]
    elif tid == "B12":
        pairs = [(0, "inputs/shot1_hero.png"), (min(96, len(frames) - 1), "inputs/shot2_pour.png"),
                 (len(frames) - 1, "inputs/shot3_endcard.png")]

    psnrs, ssims = [], []
    for idx, rel in pairs:
        ref = _load_img(rel)
        if ref is None or idx >= len(frames):
            return pack_check(req, "P", "b_anchors_p", "U", {"missing": rel}, f"missing_{rel}")
        psnrs.append(psnr_rgb(frames[idx], ref))
        ssims.append(ssim_gray(frames[idx], ref))
    min_p = min(psnrs)
    min_s = min(ssims)
    # Ramp from 14 dB (random/black) to 27 dB (pass); v4.1 removes CRAFT_NOT_FROZEN parent double-punishment
    z = ramp_higher_better(min_p, tau0=14.0, tau_pass=27.0)
    if tid == "B12":
        z = min(z, ramp_higher_better(min_s, tau0=0.45, tau_pass=0.85))
    return pack_check(
        req, "P", "b_anchors_p", z,
        {"anchor_psnrs": [round(x, 2) for x in psnrs], "anchor_ssims": [round(x, 3) for x in ssims]},
        f"min_psnr={min_p:.1f}dB,min_ssim={min_s:.3f}",
    )


def verify_b05_b06(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    tid = ctx["task"]["id"]
    tdir = ctx["v3_root"] / "tasks" / tid
    frames: list[np.ndarray] = ctx["frames"]
    is_prefix = (tid == "B05")
    ref_p = tdir / ("inputs/prefix_2s.mp4" if is_prefix else "suffix_2s.mp4")
    ref_f, _ = decode_video_rgb(ref_p)
    if not ref_f or len(frames) < len(ref_f) + 10:
        return pack_check(req, "P", "b05_b06_p", 0.0, {}, "decode_or_length_fail")
    k = len(ref_f)
    if req["cid"] == "R1":
        cand_seg = frames[:k] if is_prefix else frames[-k:]
        ps = [psnr_rgb(cand_seg[i], ref_f[i]) for i in range(0, k, 4)]
        mp = float(np.mean(ps))
        z = ramp_higher_better(mp, tau0=20.0, tau_pass=38.0)
        return pack_check(req, "P", "b_prefix_suffix_lock_p", z, {"mean_psnr_db": round(mp, 2)}, f"lock_psnr={mp:.2f}dB")
    # R2: seam smoothness + genuine non-frozen continuation
    seam_idx = k if is_prefix else (len(frames) - k)
    d_seam = float(np.mean(np.abs(frames[seam_idx].astype(np.float32) - frames[seam_idx - 1].astype(np.float32))))
    cont = frames[k:] if is_prefix else frames[: len(frames) - k]
    c_diffs = [float(np.mean(np.abs(cont[i].astype(np.float32) - cont[i - 1].astype(np.float32)))) for i in range(1, len(cont))]
    med_c = float(np.median(c_diffs)) if c_diffs else 0.0
    ok = (med_c >= 0.15) and (d_seam <= max(18.0, 4.0 * max(med_c, 1.5)))
    return pack_check(req, "P", "b_seam_continuity_p", 1.0 if ok else 0.0,
                      {"seam_diff": round(d_seam, 2), "cont_med_diff": round(med_c, 2)},
                      f"seam={d_seam:.2f},cont_med={med_c:.2f}")


def verify_b12_extra(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    frames: list[np.ndarray] = ctx["frames"]
    if len(frames) < 166:
        return pack_check(req, "P", "b12_extra_p", 0.0, {}, "too_few_frames")
    if req["cid"] == "R6":
        c72 = float(np.mean(np.abs(frames[72].astype(np.float32) - frames[71].astype(np.float32))))
        c120 = float(np.mean(np.abs(frames[120].astype(np.float32) - frames[119].astype(np.float32))))
        m1 = float(np.mean(np.abs(frames[36].astype(np.float32) - frames[0].astype(np.float32))))
        m2 = float(np.mean(np.abs(frames[110].astype(np.float32) - frames[80].astype(np.float32))))
        m3 = float(np.mean(np.abs(frames[-1].astype(np.float32) - frames[124].astype(np.float32))))
        ok = (min(c72, c120) >= 8.0) and (min(m1, m2, m3) >= 0.4)
        return pack_check(req, "P", "b12_cuts_motion_p", 1.0 if ok else 0.0,
                          {"cuts": [round(c72, 1), round(c120, 1)], "shot_motion": [round(m1, 2), round(m2, 2), round(m3, 2)]},
                          f"cuts=({c72:.1f},{c120:.1f}),mot=({m1:.2f},{m2:.2f},{m3:.2f})")
    # R4: Shot 3 motion + OCR 'KETTLE NO. 07'
    m3 = float(np.mean(np.abs(frames[-1].astype(np.float32) - frames[124].astype(np.float32))))
    from .media_utils import get_rapidocr
    if get_rapidocr(ctx.get("shared_cache")) is None:
        return pack_check(req, "P", "b12_r4_ocr_p", "U", {"shot3_motion": round(m3, 2), "ocr_available": False}, "RapidOCR_not_installed")
    hits = []
    for i in (135, 150, len(frames) - 1):
        hits.extend(t for t, _ in ocr_image_texts(frames[i], ctx.get("shared_cache")))
    joined = " ".join(hits).lower()
    has_wm = ("kettle" in joined) and ("07" in joined or "no" in joined)
    ok = has_wm and (m3 >= 0.35)
    return pack_check(req, "P", "b12_r4_ocr_p", 1.0 if ok else 0.0,
                      {"has_wordmark": has_wm, "shot3_motion": round(m3, 2), "ocr": hits[:8]},
                      f"wm={has_wm},m3={m3:.2f}")


def verify_b_physics_iq(ctx: dict[str, Any], req: dict[str, Any]) -> CheckResult:
    """Physics-IQ B13..B18 deterministic verifier using conditioning_3s.mp4 and held-out gt_future_5s.mp4."""
    tid = ctx["task"]["id"]
    tdir = ctx["v3_root"] / "tasks" / tid
    gt_p = ctx["v3_root"] / "gt_heldout" / tid / "gt_future_5s.mp4"
    frames: list[np.ndarray] = ctx["frames"]
    cond_f, _ = decode_video_rgb_cached(ctx, tdir / "inputs/conditioning_3s.mp4", max_frames=32)
    gt_f, _ = decode_video_rgb_cached(ctx, gt_p, max_frames=len(frames)) if gt_p.is_file() else ([], 24.0)
    if not frames or not cond_f:
        return pack_check(req, "P", "b_physiq_p", 0.0, {}, "missing_frames")

    cid = req["cid"]
    # Static background mask from GT (cached per task!)
    mask_key = f"_physiq_masks_{tid}"
    if mask_key in ctx:
        static_mask, motion_gt_mask = ctx[mask_key]
    elif gt_f:
        n_g = min(len(frames), len(gt_f))
        g0 = gt_f[0].astype(np.float32)
        gt_max_diff = np.zeros(g0.shape[:2], dtype=np.float32)
        for i in range(0, n_g, max(1, n_g // 24)):
            d = np.mean(np.abs(gt_f[i].astype(np.float32) - g0), axis=-1)
            gt_max_diff = np.maximum(gt_max_diff, d)
        static_mask = gt_max_diff < 10.0
        motion_gt_mask = gt_max_diff >= 14.0
        ctx[mask_key] = (static_mask, motion_gt_mask)
    else:
        h, w = frames[0].shape[:2]
        static_mask = np.zeros((h, w), dtype=bool)
        static_mask[: int(0.35 * h), :] = True
        motion_gt_mask = None
        ctx[mask_key] = (static_mask, motion_gt_mask)

    if cid == "R1":
        # Seamless join with end of conditioning_3s.mp4 + camera/background framing match
        f0_psnr = psnr_rgb(frames[0], cond_f[-1])
        if static_mask.shape == frames[0].shape[:2] and np.sum(static_mask) > 500:
            c0_r = cv2.resize(cond_f[-1], (frames[0].shape[1], frames[0].shape[0]))
            mse_bg = float(np.mean((frames[0][static_mask].astype(np.float32) - c0_r[static_mask].astype(np.float32)) ** 2))
            bg_psnr = 60.0 if mse_bg < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse_bg)
        else:
            bg_psnr = f0_psnr
        # Note: a frozen copy of cond_f[-1] would pass R1 (it's a guard!) and fail R2/R3 (goal!) and CRAFT_NOT_FROZEN!
        z = ramp_higher_better(min(f0_psnr, bg_psnr), tau0=14.0, tau_pass=25.0)
        return pack_check(req, "P", "b_physiq_join_p", z,
                          {"f0_psnr": round(f0_psnr, 2), "bg_psnr": round(bg_psnr, 2)},
                          f"f0={f0_psnr:.1f}dB,bg={bg_psnr:.1f}dB")

    if cid == "R4":
        # Static background stays static across full 5s continuation
        n = len(frames)
        bg_ps = []
        for i in range(4, n, max(1, n // 12)):
            if static_mask.shape == frames[i].shape[:2] and np.sum(static_mask) > 500:
                mse = float(np.mean((frames[i][static_mask].astype(np.float32) - frames[0][static_mask].astype(np.float32)) ** 2))
                bg_ps.append(60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse))
            else:
                bg_ps.append(psnr_rgb(frames[i][: int(0.35 * frames[i].shape[0])], frames[0][: int(0.35 * frames[0].shape[0])]))
        mp = float(np.mean(bg_ps)) if bg_ps else 0.0
        z = ramp_higher_better(mp, tau0=16.0, tau_pass=26.0)
        return pack_check(req, "P", "b_physiq_static_bg_p", z, {"static_bg_psnr": round(mp, 2)}, f"static_bg={mp:.1f}dB")

    # Goal clause (R2 or R3): Physics-IQ spatial + spatiotemporal motion IoU against held-out gt_future_5s.mp4!
    # Null frozen/black control gives motion_iou == 0.0! Positive gt_future_5s.mp4 gives motion_iou == 1.0!
    if not gt_f or motion_gt_mask is None:
        return pack_check(req, "P", "b_physiq_motion_p", "U", {}, "missing_gt_future")
    n_g = min(len(frames), len(gt_f))
    sw, sh = 320, 180
    g0_s = cv2.resize(gt_f[0], (sw, sh)).astype(np.float32)
    f0_s = cv2.resize(frames[0], (sw, sh)).astype(np.float32)
    gt_max_s = np.zeros((sh, sw), dtype=np.float32)
    cand_max_s = np.zeros((sh, sw), dtype=np.float32)
    st_inter = st_union = 0
    for i in range(0, n_g, max(1, n_g // 24)):
        cr = cv2.resize(frames[i], (sw, sh)).astype(np.float32)
        gr = cv2.resize(gt_f[i], (sw, sh)).astype(np.float32)
        cd = np.mean(np.abs(cr - f0_s), axis=-1)
        gd = np.mean(np.abs(gr - g0_s), axis=-1)
        cand_max_s = np.maximum(cand_max_s, cd)
        gt_max_s = np.maximum(gt_max_s, gd)
        cm = cd >= 14.0
        gm = gd >= 14.0
        st_inter += int(np.sum(cm & gm))
        st_union += int(np.sum(cm | gm))
    cand_sp = cand_max_s >= 14.0
    gt_sp = gt_max_s >= 14.0
    sp_inter = int(np.sum(cand_sp & gt_sp))
    sp_union = int(np.sum(cand_sp | gt_sp))
    sp_iou = sp_inter / max(1, sp_union)
    st_iou = st_inter / max(1, st_union)
    pass_sp = 0.12 if tid in ("B14", "B16") else 0.25
    z = ramp_higher_better(sp_iou, tau0=0.02, tau_pass=pass_sp)
    if st_iou < 0.01:
        z = 0.0
    return pack_check(
        req, "P", "b_physiq_motion_iou_p", z,
        {"spatial_motion_iou": round(sp_iou, 3), "spatiotemporal_iou": round(st_iou, 3), "gt_motion_px": int(np.sum(gt_sp))},
        f"sp_iou={sp_iou:.3f}(pass>={pass_sp}),st_iou={st_iou:.3f}",
    )


def build_verifiers_ab() -> dict[tuple[str, str], Any]:
    reg: dict[tuple[str, str], Any] = {}
    # Group A
    for tid in ("A01", "A03", "A06", "A07", "A08"):
        reg[(tid, "R4")] = check_smooth_motion
    for cid in ("R1", "R2", "R4"):
        reg[("A04", cid)] = verify_a04
    for cid in ("R1", "R3", "R4", "R5"):
        reg[("A09", cid)] = verify_a09
    reg[("A12", "R3")] = verify_a12_r3
    for cid in ("R2", "R3", "R4"):
        reg[("A15", cid)] = verify_a15
    reg[("A16", "R1")] = verify_a16_r1
    reg[("A17", "R1")] = verify_a17
    reg[("A17", "R4")] = verify_a17
    reg[("A18", "R1")] = verify_a18
    reg[("A18", "R3")] = verify_a18
    # Group B
    for tid in ("B01", "B02", "B03", "B04", "B11"):
        reg[(tid, "R1")] = verify_b_anchors
        reg[(tid, "R4")] = check_smooth_motion
    for tid in ("B05", "B06"):
        reg[(tid, "R1")] = verify_b05_b06
        reg[(tid, "R2")] = verify_b05_b06
    reg[("B08", "R4")] = check_smooth_motion
    reg[("B09", "R4")] = lambda ctx, req: check_smooth_motion(ctx, req, allow_cuts=4)
    reg[("B12", "R1")] = verify_b_anchors
    reg[("B12", "R4")] = verify_b12_extra
    reg[("B12", "R6")] = verify_b12_extra
    for tid, cids in (
        ("B13", ("R1", "R2", "R4")),
        ("B14", ("R1", "R2", "R4")),
        ("B15", ("R1", "R4")),
        ("B16", ("R1", "R3", "R4")),
        ("B17", ("R1", "R3")),
        ("B18", ("R1", "R2", "R4")),
    ):
        for cid in cids:
            reg[(tid, cid)] = verify_b_physics_iq
    return reg
