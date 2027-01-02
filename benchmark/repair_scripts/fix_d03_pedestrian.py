#!/usr/bin/env python3
"""2-minute VLM-verified pedestrian clip replacement for D03 (static camera with a clearly visible walking person)."""
from __future__ import annotations

import base64, concurrent.futures, io, json, re, shutil, subprocess, tempfile, time, urllib.parse, urllib.request
from pathlib import Path
from typing import Any
import cv2, numpy as np
from PIL import Image

V3 = Path("<CODEVIDEO_V3_ROOT>")
V351 = Path("<CODEVIDEO_V351_ROOT>")
RENV = Path("<RENDER_ENV>")
FFMPEG = str(RENV / "bin/ffmpeg") if (RENV / "bin/ffmpeg").exists() else "ffmpeg"
FFPROBE = str(RENV / "bin/ffprobe") if (RENV / "bin/ffprobe").exists() else "ffprobe"
UA = "CodeVideo-v351-Repair/1.0 (ACL academic benchmark)"
UVG_BASE = "https://ultravideo.fi/UVG-VCM/"
API_URL = "https://<OPENAI_COMPAT_GATEWAY>/v1/chat/completions"

_raw = Path("<WORKSPACE_ROOT>/api_keys.txt").read_text(errors="ignore")
_all = list(dict.fromkeys(re.findall(r"sk-[A-Za-z0-9_\-]{14,}", _raw)))
_hi = json.loads((V351 / ".healthy_key_idxs.json").read_text())
KEYS = [_all[i] for i in _hi if 0 <= i < len(_all)]
_rr = 0


def vlm_pick(sheet_bgr: np.ndarray, question: str) -> dict[str, Any]:
    global _rr
    im = Image.fromarray(cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2RGB))
    if max(im.size) > 1500:
        s = 1500.0 / max(im.size)
        im = im.resize((int(im.size[0] * s), int(im.size[1] * s)), Image.Resampling.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=85)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    for att, mdl in enumerate(["gcp/google/gemini-4-neon", "openai/openai/gpt-5.6-sol"]):
        key = KEYS[(_rr + att) % len(KEYS)]; _rr += 1
        payload: dict[str, Any] = {
            "model": mdl,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": question + '\nRespond ONLY with compact JSON: {"choice": "<exact label or NONE>", "reason": "<brief factual observation>"}'},
                {"type": "image_url", "image_url": {"url": url}},
            ]}],
            "max_tokens": 4096 if "gemini" in mdl else 1024,
        }
        if "gpt-5" not in mdl:
            payload["temperature"] = 0.0
        req = urllib.request.Request(API_URL, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                txt = (json.loads(resp.read().decode())["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                res = json.loads(m.group(0)); res["vlm"] = mdl.split("/")[-1]; return res
        except Exception:
            time.sleep(1.5)
    return {"choice": "NONE", "reason": "api_failed"}


def make_grid(labeled_bgr: list[tuple[str, np.ndarray]], cols: int = 4, tw: int = 320, th: int = 180) -> np.ndarray:
    rows = max(1, (len(labeled_bgr) + cols - 1) // cols)
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for k, (lbl, img) in enumerate(labeled_bgr):
        r, c = divmod(k, cols)
        rs = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(rs, (0, 0), (min(tw, 12 * len(lbl) + 14), 26), (0, 0, 0), -1)
        cv2.putText(rs, lbl, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 255), 2, cv2.LINE_AA)
        canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = rs
    return canvas


def fetch_uvg_frame(rel_yuv: str, fidx: int, w: int = 3840, h: int = 2160, fmt: str = "yuv444p16le") -> tuple[int, np.ndarray]:
    fb = w * h * (6 if fmt == "yuv444p16le" else 2)
    b0, b1 = fidx * fb, (fidx + 1) * fb - 1
    url = UVG_BASE + rel_yuv
    for att in range(4):
        try:
            r = subprocess.run(["curl", "-fsSL", "--connect-timeout", "20", "--max-time", "90", "-A", UA, "-r", f"{b0}-{b1}", url],
                               capture_output=True, timeout=100)
            if r.returncode == 0 and len(r.stdout) >= fb:
                raw = r.stdout
                n = w * h
                if fmt == "yuv444p16le":
                    arr = np.frombuffer(raw[: 3 * n * 2], dtype=np.uint16).reshape(3, h, w)
                    shift = 8 if int(arr[0].max()) > 1024 else 2
                    bgr = cv2.cvtColor(np.stack([np.clip(arr[c] >> shift, 0, 255).astype(np.uint8) for c in range(3)], axis=-1), cv2.COLOR_YUV2BGR)
                else:
                    y = np.frombuffer(raw[:n], dtype=np.uint8).reshape(h, w)
                    u = cv2.resize(np.frombuffer(raw[n : n + n // 2], dtype=np.uint8).reshape(h, w // 2), (w, h))
                    v = cv2.resize(np.frombuffer(raw[n + n // 2 : 2 * n], dtype=np.uint8).reshape(h, w // 2), (w, h))
                    bgr = cv2.cvtColor(np.stack([y, u, v], axis=-1), cv2.COLOR_YUV2BGR)
                return fidx, cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        except Exception:
            pass
        time.sleep(1.5 * (att + 1))
    raise RuntimeError(f"Failed UVG frame {fidx}")


def write_mp4(frames: list[np.ndarray], out_path: Path, fps: float = 24.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    p = subprocess.Popen([
        FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-an", str(out_path),
    ], stdin=subprocess.PIPE)
    assert p.stdin is not None
    for fr in frames:
        p.stdin.write(fr.astype(np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def main() -> None:
    bp_path = V351 / "blueprint/tasks_162.jsonl"
    rows = [json.loads(l) for l in bp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bp = {r["id"]: r for r in rows}

    # Try UVG-VCM UnderPark (1080p yuv422 300f -> super fast!) & JobFair (600f) & FloorballTrain (600f)
    sources = [
        ("UnderPark", "UnderPark/UnderPark_1920x1080_30fps_yuv422_8bits_300.yuv", 1920, 1080, "yuv422p", 300, 1.25),
        ("JobFair", "JobFair/JobFair_3840x2160_60fps_yuv444_16bits_600.yuv", 3840, 2160, "yuv444p16le", 600, 2.0),
        ("FloorballTrain", "FloorballTrain/FloorballTrain_3840x2160_60fps_yuv444_16bits_600.yuv", 3840, 2160, "yuv444p16le", 600, 2.0),
    ]
    picked = None
    for name, rel, w, h, fmt, tot, stride in sources:
        cands = [int(x) for x in np.linspace(15, tot - 20, 8)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            got = dict(ex.map(lambda fi: fetch_uvg_frame(rel, fi, w, h, fmt), cands))
        grid = make_grid([(f"{name}_{fi}", got[fi]) for fi in cands], cols=4)
        cv2.imwrite(str(V351 / f"logs/qc_d03_{name}.jpg"), grid)
        ans = vlm_pick(grid, f"Which frame label ({name}_...) clearly shows a visible walking person / pedestrian / athlete moving across a clean static background (ideal for pedestrian/person removal & background inpainting)?")
        m = re.search(rf"{name}_(\d+)", str(ans.get("choice") or ""))
        if m:
            peak = int(m.group(1))
            span = int(round(119 * stride))
            s0 = max(0, min(tot - span - 1, peak - span // 2))
            idxs = [min(tot - 1, s0 + int(round(k * stride))) for k in range(120)]
            picked = (name, rel, w, h, fmt, idxs, ans)
            break

    assert picked is not None, "Could not find visible person in UVG candidates for D03"
    name, rel, w, h, fmt, idxs, ans = picked
    tdir = V351 / "tasks/D03"
    if tdir.is_symlink():
        tdir.unlink()
    tdir.mkdir(parents=True, exist_ok=True)
    got_f: dict[int, np.ndarray] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_uvg_frame, rel, fi, w, h, fmt) for fi in sorted(set(idxs))]
        for fut in concurrent.futures.as_completed(futs):
            fi, bgr = fut.result()
            got_f[fi] = bgr
    frames = [got_f[fi] for fi in idxs]
    write_mp4(frames, tdir / "inputs/source.mp4", fps=24.0)

    bp["D03"]["instruction_en"] = (
        f"In inputs/source.mp4 (5.0s, 120 frames, 24 fps, static camera shot), cleanly remove the primary walking/moving person "
        f"({ans.get('reason', 'foreground walking person')}) across all frames and reconstruct the occluded background cleanly "
        f"using temporal/clean-plate background synthesis while preserving all non-target regions pixel-faithfully."
    )
    bp_path.write_text("\n".join(json.dumps(bp[r["id"]], ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    res = {"task": "D03", "status": "REPAIRED", "source": f"UVG:{name}@{idxs[0]}..{idxs[-1]}", "vlm_qc": ans}
    (V351 / "logs/fix_d03_report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("OK:", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
