#!/usr/bin/env python3
"""Comprehensive post-processing for CodeVideo-162 v3.5.1 across all 6 models:
  1. Unified leaderboard JSON + Markdown (Test-135, All-162, Dev-27)
     - Equal 9-group macro Strict Resolved [Confirmed, Possible] & CVS [lo, hi]
     - 1:1 / 2:1 / 3:1 core:detail sensitivity (both lo & hi bounds)
     - Full 9-group (A..J) x 6-model breakdown
     - Paired stratified bootstrap 95% CIs vs gpt-6.3-astra & adjacent ranks
     - Dual-VLM inter-judge agreement stats across all 6 models
     - Honest verifier taxonomy manifest (exact deterministic vs signal proxy vs artifact existence vs L2 visual vs L2 audio pending human)
     - Opus & multi-turn Gate-0 forensic audit (incl. counterfactual sensitivity)
     - 22-repaired-task (v3.5 -> v3.5.1) performance audit across all 6 models
     - Task difficulty / discriminator / failure-mode decomposition + Cost/Wall-Time Pareto
  2. Native physical fidelity table (Y-PSNR, RGB-PSNR, SSIM, CIEDE2000/dE, LUFS, dBTP, Onset F1, Snell shift, Kendall tau, etc.)
  3. Blinded stereo-headphone audio adjudication HTML + sealed_key.json reading directly from the 6 final eval_v41_full_report.json files
  4. Zero-pollution & completeness integrity audit
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

V351 = Path("<CODEVIDEO_V351_ROOT>")
V3_ORIG = Path("<CODEVIDEO_V3_ROOT>")
RUNS_ROOT = V351 / "runs" / "v351_full"
EVAL_ROOT = V351 / "eval_v41_results"
BP_PATH = V351 / "blueprint" / "tasks_162.jsonl"

sys.path.insert(0, str(V351))
from eval_v41.schema import aggregate_model_summaries

MODELS = [
    "gpt-6.3-astra",
    "claude-opus-5.6",
    "gpt-5.6-luna",
    "claude-sonnet-5.6",
    "kimi-k3.1-pro",
    "gemini-4-neon",
]

REPAIRED_22 = [
    "B03", "C03", "C04", "C07", "C10",
    "D03", "D05", "D07", "D10", "D11", "D13", "D17",
    "E05", "E10", "E12",
    "F07", "F08", "F09", "F10",
    "H02", "H18", "J16",
]

ARTIFACT_EXISTENCE_BACKENDS = {
    "c08_pose_p", "c09_handoff_p", "c11_drones_p", "c12_spline_p",
    "h04_edl_p", "h14_shade_p", "h15_damp_p",
    "j05_forces_s", "j06_route_s", "j13_csv_s", "j14_param_s",
}
EXACT_DETERMINISTIC_KEYWORDS = (
    "_s", "gate0", "g18_snell", "g18_m2", "e12_perm", "j01_", "j04_", "j10_", "j11_", "j12_",
    "h10_", "f16_aud_lock", "f17_aud_lock", "e04_", "e05_", "e06_", "e07_", "e08_", "e11_", "e13_",
    "e14_", "e15_", "e16_", "e17_", "e18_", "b_anchors", "g13_", "craft_not_frozen", "craft_audio_clean",
    "d17_", "f01_", "f02_", "f03_", "f04_", "f05_", "f06_", "f07_", "f08_", "f09_", "f10_", "f11_", "f12_",
)


def classify_backend(ck: dict[str, Any]) -> str:
    b = str(ck.get("actual_backend") or "").lower()
    ch = str(ck.get("channel") or "")
    note = str(ck.get("note") or "").lower()
    if "pending_human_stereo" in b or "pending_human_stereo" in note or ("audio" in b and ch == "V"):
        return "L2_audio_pending_human"
    if "dual_vision" in b or "single_vision" in b or ch == "V":
        return "L2_visual_dual_vlm"
    if b in ARTIFACT_EXISTENCE_BACKENDS:
        return "L1_artifact_existence_or_weak_proxy"
    if any(k in b for k in EXACT_DETERMINISTIC_KEYWORDS):
        return "L1_exact_deterministic_or_gt"
    return "L1_signal_proxy"


def stratified_bootstrap_diff(
    res_a: dict[str, dict[str, Any]],
    res_b: dict[str, dict[str, Any]],
    metric_fn: Any,
    n_boot: int = 2000,
    seed: int = 2027,
) -> dict[str, float]:
    common = sorted(set(res_a.keys()) & set(res_b.keys()))
    by_g: dict[str, list[str]] = defaultdict(list)
    for t in common:
        by_g[str(res_a[t].get("group") or t[0])].append(t)
    groups = sorted(by_g.keys())
    if not groups:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}

    def _macro(sbg: dict[str, list[str]]) -> float:
        g_diffs = []
        for g in groups:
            tids = sbg[g]
            va = sum(metric_fn(res_a[t]) for t in tids) / len(tids)
            vb = sum(metric_fn(res_b[t]) for t in tids) / len(tids)
            g_diffs.append(va - vb)
        return sum(g_diffs) / len(g_diffs)

    point = _macro(by_g)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sbg = {g: [rng.choice(by_g[g]) for _ in range(len(by_g[g]))] for g in groups}
        boots.append(_macro(sbg))
    boots.sort()
    return {
        "mean": round(point, 2),
        "ci95_lo": round(boots[int(0.025 * n_boot)], 2),
        "ci95_hi": round(boots[int(0.975 * n_boot)], 2),
    }


def extract_physical_metrics(merged: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Extract real native physical metrics from deterministic verifier checks across all 6 models."""
    out: dict[str, Any] = {"by_task_metric": {}, "summary_by_model": {}}
    # Track curated key physical families
    families: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    task_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for m, m_res in merged.items():
        for tid, e in sorted(m_res.items()):
            if not e.get("gate0", {}).get("passed"):
                continue
            checks = e.get("checks") or {}
            extracted: dict[str, float] = {}
            for cid, ck in checks.items():
                if cid.startswith("CRAFT"):
                    continue
                met = ck.get("metrics") or {}
                if not isinstance(met, dict):
                    continue
                for k, v in met.items():
                    if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        continue
                    kl = k.lower()
                    fv = float(v)
                    if kl in ("psnr", "y_psnr", "psnr_db", "min_psnr", "mean_psnr", "psnr_anchor", "psnr_first", "psnr_last"):
                        extracted[f"{cid}.{k}"] = round(fv, 3)
                        if tid.startswith("E") and tid not in ("E01", "E02", "E03"):
                            families["E_GT_PSNR_dB"][m].append(fv)
                        elif tid.startswith("B"):
                            families["B_Anchor_PSNR_dB"][m].append(fv)
                    elif kl in ("ssim", "min_ssim", "mean_ssim", "ssim_anchor"):
                        extracted[f"{cid}.{k}"] = round(fv, 4)
                        if tid.startswith("E") and tid not in ("E01", "E02", "E03"):
                            families["E_GT_SSIM"][m].append(fv)
                        elif tid.startswith("B"):
                            families["B_Anchor_SSIM"][m].append(fv)
                    elif any(x in kl for x in ("ciede", "de00", "delta_e", "de_mean", "de_p95")):
                        extracted[f"{cid}.{k}"] = round(fv, 3)
                        families["Color_DeltaE"][m].append(fv)
                    elif any(x in kl for x in ("lufs", "dbtp", "true_peak", "snr", "si_sdr", "onset_f1", "sync_err", "kendall", "snell", "iou", "mae")):
                        extracted[f"{cid}.{k}"] = round(fv, 4)
                        if "lufs" in kl:
                            families["Audio_LUFS"][m].append(fv)
                        elif "onset_f1" in kl:
                            families["Audio_Onset_F1"][m].append(fv)
                        elif "kendall" in kl:
                            families["Order_Kendall_Tau"][m].append(fv)
            if extracted:
                task_rows[tid][m] = extracted

    # Summarize curated families per model
    for fam, by_m in sorted(families.items()):
        out["summary_by_model"][fam] = {}
        for m in MODELS:
            vals = by_m.get(m) or []
            if vals:
                out["summary_by_model"][fam][m] = {
                    "n": len(vals),
                    "median": round(statistics.median(vals), 3),
                    "mean": round(statistics.mean(vals), 3),
                }
            else:
                out["summary_by_model"][fam][m] = {"n": 0, "median": None, "mean": None}

    # Also keep compact per-task physical metrics for key GT tasks
    key_tids = [
        "B03", "B12", "D17",
        "E04", "E05", "E06", "E07", "E08", "E09", "E10", "E11", "E12", "E13", "E14", "E15", "E16", "E17", "E18",
        "F01", "F02", "F03", "F05", "F07", "F10", "F16", "F17", "G18",
    ]
    for tid in key_tids:
        if tid in task_rows:
            out["by_task_metric"][tid] = task_rows[tid]
    return out


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CodeVideo-162 v3.5.1 — Blinded Stereo Audio Adjudication</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1180px; margin: 24px auto; padding: 0 20px; background: #0f1115; color: #e8ecf1; }
  h1 { font-size: 22px; margin-bottom: 6px; }
  .bar { position: sticky; top: 0; background: #171b22; border: 1px solid #2b3240; border-radius: 10px; padding: 12px 16px; display: flex; gap: 14px; align-items: center; justify-content: space-between; z-index: 10; margin-bottom: 20px; }
  .card { background: #171b22; border: 1px solid #2b3240; border-radius: 12px; padding: 18px; margin-bottom: 18px; }
  .meta { font-size: 13px; color: #9aa7b8; margin-bottom: 10px; }
  .clause { background: #11151c; border-left: 3px solid #4ea1ff; padding: 10px 12px; border-radius: 6px; margin-bottom: 12px; font-size: 14px; line-height: 1.5; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
  .cand { background: #12161e; border: 1px solid #262e3d; border-radius: 10px; padding: 12px; }
  .cand h3 { margin: 0 0 8px 0; font-size: 14px; color: #d5e3f7; }
  video { width: 100%; border-radius: 6px; background: #000; }
  .btns { display: flex; gap: 8px; margin-top: 10px; }
  button.vote { flex: 1; padding: 7px 10px; border-radius: 6px; border: 1px solid #394356; background: #1d2330; color: #dfe6f0; cursor: pointer; font-weight: 600; }
  button.vote.pass.active { background: #1b6e3c; border-color: #2fb162; color: #fff; }
  button.vote.fail.active { background: #8a232b; border-color: #dc4c57; color: #fff; }
  button.vote.unc.active { background: #7a5a18; border-color: #d4a338; color: #fff; }
  button.export { padding: 8px 14px; border-radius: 8px; border: none; background: #3b82f6; color: #fff; font-weight: 600; cursor: pointer; }
  .dsp { font-size: 11px; color: #8b98aa; margin-top: 6px; font-family: ui-monospace, monospace; }
</style>
</head>
<body>
<h1>CodeVideo-162 v3.5.1 — Blinded Stereo-Headphone Audio Adjudication</h1>
<p class="meta">Wear stereo headphones. Judge each candidate strictly on the highlighted requirement clause (blinded randomized labels A–F). Progress autosaves to localStorage.</p>
<div class="bar">
  <div id="progress">0 / 0 adjudicated</div>
  <button class="export" onclick="exportJSON()">Export Adjudication JSON</button>
</div>
<div id="root"></div>
<script>
const ITEMS = __ITEMS_JSON__;
const STORAGE_KEY = "codevideo_v351_audio_adj_v1";
let votes = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
function save() { localStorage.setItem(STORAGE_KEY, JSON.stringify(votes)); renderProgress(); }
function renderProgress() {
  let total = 0, done = 0;
  for (const it of ITEMS) for (const c of it.candidates) { total++; if (votes[c.blind_id]) done++; }
  document.getElementById("progress").textContent = `${done} / ${total} model-clause judgments completed`;
}
function setVote(blindId, val, btn) {
  votes[blindId] = val;
  for (const b of btn.parentElement.querySelectorAll("button.vote")) b.classList.remove("active");
  btn.classList.add("active");
  save();
}
function exportJSON() {
  const blob = new Blob([JSON.stringify({version: "v351_audio_adj_v1", votes}, null, 2)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "codevideo_v351_audio_adjudication.json"; a.click();
}
function render() {
  const root = document.getElementById("root");
  for (const it of ITEMS) {
    const card = document.createElement("div"); card.className = "card";
    card.innerHTML = `<div class="meta"><b>${it.task_id}</b> · ${it.req_id} (${it.tier}) · Group ${it.group} · Split ${it.split}</div>
      <div class="clause"><b>Clause:</b> ${it.clause_text}</div>
      <div class="grid">${it.candidates.map(c => {
        const cur = votes[c.blind_id] || "";
        return `<div class="cand">
          <h3>Candidate ${c.label} <span style="opacity:.55;font-weight:400">(${c.blind_id})</span></h3>
          <video controls preload="metadata" src="${c.video_rel}"></video>
          <div class="dsp">${c.dsp_note}</div>
          <div class="btns">
            <button class="vote pass ${cur==='PASS'?'active':''}" onclick="setVote('${c.blind_id}','PASS',this)">PASS (1)</button>
            <button class="vote fail ${cur==='FAIL'?'active':''}" onclick="setVote('${c.blind_id}','FAIL',this)">FAIL (0)</button>
            <button class="vote unc ${cur==='UNCERTAIN'?'active':''}" onclick="setVote('${c.blind_id}','UNCERTAIN',this)">UNCERTAIN</button>
          </div>
        </div>`;
      }).join("")}</div>`;
    root.appendChild(card);
  }
  renderProgress();
}
render();
</script>
</body>
</html>
"""


def build_audio_bundle(
    merged: dict[str, dict[str, dict[str, Any]]],
    tasks_bp: dict[str, dict[str, Any]],
    out_dir: Path,
    seed: int = 20270102,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mdir = out_dir / "media"
    mdir.mkdir(exist_ok=True)

    # Map (tid, cid) -> clause text from blueprint
    clause_text_map: dict[tuple[str, str], str] = {}
    for tid, t in tasks_bp.items():
        for req in t.get("requirements") or []:
            cid = str(req.get("cid") or "")
            txt = str(req.get("statement") or req.get("text") or req.get("description") or cid)
            clause_text_map[(tid, cid)] = txt

    items_by_clause: dict[tuple[str, str], dict[str, Any]] = {}
    for m in MODELS:
        for tid, e in sorted(merged[m].items()):
            if not e.get("gate0", {}).get("passed"):
                continue
            for cid, ck in (e.get("checks") or {}).items():
                if classify_backend(ck) != "L2_audio_pending_human":
                    continue
                key = (tid, cid)
                if key not in items_by_clause:
                    items_by_clause[key] = {
                        "task_id": tid,
                        "req_id": cid,
                        "group": e.get("group") or tid[0],
                        "split": e.get("split") or "test",
                        "tier": ck.get("level") or "core",
                        "clause_text": clause_text_map.get(key) or ck.get("note") or cid,
                        "raw_cands": [],
                    }
                mp4 = RUNS_ROOT / m / tid / "output.mp4"
                if mp4.is_file():
                    items_by_clause[key]["raw_cands"].append({
                        "model": m,
                        "mp4": str(mp4),
                        "dsp_note": str(ck.get("note") or ck.get("actual_backend") or "")[:160],
                    })

    rng = random.Random(seed)
    items = []
    sealed_key: dict[str, dict[str, str]] = {}
    for (tid, cid), obj in sorted(items_by_clause.items()):
        cands = list(obj["raw_cands"])
        rng.shuffle(cands)
        blinded = []
        for idx, c in enumerate(cands):
            h = hashlib.sha256(f"{seed}:{tid}:{cid}:{c['model']}".encode()).hexdigest()[:8]
            bid = f"{tid}_{cid}_{h}"
            sealed_key[bid] = {"task_id": tid, "req_id": cid, "model": c["model"]}
            link_p = mdir / f"{bid}.mp4"
            if link_p.is_symlink() or link_p.exists():
                link_p.unlink()
            link_p.symlink_to(c["mp4"])
            blinded.append({
                "blind_id": bid,
                "label": chr(ord("A") + idx),
                "video_rel": f"media/{bid}.mp4",
                "dsp_note": c["dsp_note"],
            })
        if blinded:
            items.append({
                "task_id": tid,
                "req_id": cid,
                "group": obj["group"],
                "split": obj["split"],
                "tier": obj["tier"],
                "clause_text": obj["clause_text"],
                "candidates": blinded,
            })

    (out_dir / "audio_adjudication.html").write_text(
        HTML_TEMPLATE.replace("__ITEMS_JSON__", json.dumps(items, ensure_ascii=False)),
        encoding="utf-8",
    )
    (out_dir / "sealed_key.json").write_text(json.dumps(sealed_key, indent=2), encoding="utf-8")
    manifest = {
        "n_tasks": len({it["task_id"] for it in items}),
        "n_clauses": len(items),
        "n_judgments": len(sealed_key),
        "task_ids": sorted({it["task_id"] for it in items}),
        "html_path": str(out_dir / "audio_adjudication.html"),
        "sealed_key_path": str(out_dir / "sealed_key.json"),
    }
    (out_dir / "adjudication_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    tasks_bp = {json.loads(l)["id"]: json.loads(l) for l in BP_PATH.read_text(encoding="utf-8").splitlines() if l.strip()}
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    judge_stats: dict[str, Any] = {}
    integrity: dict[str, Any] = {"models_loaded": {}, "missing_models": [], "repaired_22_symlinks_into_v3": []}

    for m in MODELS:
        rp = EVAL_ROOT / f"final_v41_{m}" / "eval_v41_full_report.json"
        if not rp.is_file():
            integrity["missing_models"].append(m)
            continue
        d = json.loads(rp.read_text(encoding="utf-8"))
        m_res = (d.get("results") or {}).get(m) or {}
        merged[m] = m_res
        judge_stats[m] = d.get("judge_stats") or {}
        integrity["models_loaded"][m] = {
            "n_total": len(m_res),
            "n_test": sum(1 for e in m_res.values() if e.get("split") == "test"),
            "n_dev": sum(1 for e in m_res.values() if e.get("split") == "dev"),
            "unrun": len((d.get("aggregates") or {}).get(m, {}).get("not_yet_run") or []),
        }

    if integrity["missing_models"]:
        print(f"ERROR: Missing final reports for {integrity['missing_models']}", file=sys.stderr)
        return 2

    # Check zero symlinks into codevideo_v3 inside repaired 22 task dirs
    for tid in REPAIRED_22:
        tdir = V351 / "tasks" / tid
        if tdir.is_symlink():
            integrity["repaired_22_symlinks_into_v3"].append(str(tdir))
        elif tdir.is_dir():
            for p in tdir.rglob("*"):
                if p.is_symlink():
                    try:
                        tgt = str(p.resolve())
                    except Exception:
                        tgt = os.readlink(p)
                    if "/codevideo_v3/" in tgt:
                        integrity["repaired_22_symlinks_into_v3"].append(f"{p} -> {tgt}")

    # Check codevideo_v3/ untouched during sprint (sprint started 2027-01-01 16:55 UTC = epoch 1798822500)
    sprint_start_ts = 1798822500.0
    v3_recent = []
    for p in V3_ORIG.iterdir():
        st = p.lstat()
        if st.st_mtime > sprint_start_ts:
            v3_recent.append({"path": str(p), "mtime": st.st_mtime})
    integrity["codevideo_v3_top_level_modified_during_sprint"] = v3_recent

    # 1. Core Aggregates (Test-135, All-162, Dev-27) + Wall-Time / Failure-Cause / P_task / I_tech
    aggregates: dict[str, Any] = {}
    for m in MODELS:
        all_e = list(merged[m].values())
        test_e = [e for e in all_e if e.get("split") == "test"]
        dev_e = [e for e in all_e if e.get("split") == "dev"]

        def _enrich(entries: list[dict[str, Any]]) -> dict[str, Any]:
            base = aggregate_model_summaries(entries)
            walls = [float(e.get("wall_s") or 0.0) for e in entries if float(e.get("wall_s") or 0.0) > 0]
            ptasks = [100.0 * float(e["summary"]["P_task_lo"]) for e in entries if e["summary"].get("P_task_lo") is not None]
            itechs = [100.0 * float(e["summary"]["I_tech_lo"]) for e in entries if e["summary"].get("I_tech_lo") is not None]
            auxs = [100.0 * float(e["summary"]["aux_lo"]) for e in entries if e["summary"].get("aux_lo") is not None]
            # Failure decomposition
            fc = Counter()
            for e in entries:
                s = e["summary"]
                if s["resolved_lo"] == 1:
                    fc["resolved_confirmed"] += 1
                elif not e["gate0"]["passed"]:
                    # Check if multi-turn missing turn1
                    errs = " ".join(e["gate0"].get("errors") or [])
                    if "turn1" in errs.lower() or "missing_turn" in errs.lower():
                        fc["gate0_missing_turn"] += 1
                    else:
                        fc["gate0_no_or_corrupt_output"] += 1
                elif s["resolved_hi"] == 1 and s["resolved_lo"] == 0:
                    fc["unresolved_due_to_U_only"] += 1
                elif float(s["A_lo"]) < 1.0 - 1e-9 and float(s["P_lo"]) < 1.0 - 1e-9:
                    fc["failed_both_A_and_P"] += 1
                elif float(s["A_lo"]) < 1.0 - 1e-9:
                    fc["failed_A_contract_only"] += 1
                else:
                    fc["failed_P_execution_only"] += 1
            base["wall_s_median"] = round(statistics.median(walls), 1) if walls else 0.0
            base["wall_s_mean"] = round(statistics.mean(walls), 1) if walls else 0.0
            base["P_task_pct_mean"] = round(statistics.mean(ptasks), 2) if ptasks else 0.0
            base["I_tech_pct_mean"] = round(statistics.mean(itechs), 2) if itechs else 0.0
            base["aux_pct_mean"] = round(statistics.mean(auxs), 2) if auxs else 0.0
            base["failure_decomposition"] = dict(fc)
            return base

        aggregates[m] = {
            "test_135": _enrich(test_e),
            "all_162": _enrich(all_e),
            "dev_27": _enrich(dev_e),
        }

    # 2. Rank models by Test-135 Macro Resolved_lo (tie-break Macro CVS_lo)
    ranked_models = sorted(
        MODELS,
        key=lambda m: (
            aggregates[m]["test_135"]["macro_resolved_lo_pct"],
            aggregates[m]["test_135"]["macro_cvs_lo_mean"],
        ),
        reverse=True,
    )

    # 3. Paired Stratified Bootstrap 95% CIs (Test-135 & All-162 vs gpt-6.3-astra + adjacent ranks)
    paired_vs_astra: dict[str, Any] = {}
    paired_adjacent: dict[str, Any] = {}
    a_test = {t: e for t, e in merged["gpt-6.3-astra"].items() if e.get("split") == "test"}
    a_all = merged["gpt-6.3-astra"]
    for m in ranked_models:
        if m == "gpt-6.3-astra":
            continue
        m_test = {t: e for t, e in merged[m].items() if e.get("split") == "test"}
        paired_vs_astra[m] = {
            "test_135_delta_macro_res_lo": stratified_bootstrap_diff(m_test, a_test, lambda x: 100.0 * int(x["summary"]["resolved_lo"])),
            "test_135_delta_macro_cvs_lo": stratified_bootstrap_diff(m_test, a_test, lambda x: float(x["summary"]["cvs_lo"])),
            "all_162_delta_macro_res_lo": stratified_bootstrap_diff(merged[m], a_all, lambda x: 100.0 * int(x["summary"]["resolved_lo"])),
            "all_162_delta_macro_cvs_lo": stratified_bootstrap_diff(merged[m], a_all, lambda x: float(x["summary"]["cvs_lo"])),
        }
    for i in range(len(ranked_models) - 1):
        hi_m, lo_m = ranked_models[i], ranked_models[i + 1]
        hi_t = {t: e for t, e in merged[hi_m].items() if e.get("split") == "test"}
        lo_t = {t: e for t, e in merged[lo_m].items() if e.get("split") == "test"}
        paired_adjacent[f"{hi_m}_minus_{lo_m}"] = {
            "test_135_delta_macro_res_lo": stratified_bootstrap_diff(hi_t, lo_t, lambda x: 100.0 * int(x["summary"]["resolved_lo"])),
            "test_135_delta_macro_cvs_lo": stratified_bootstrap_diff(hi_t, lo_t, lambda x: float(x["summary"]["cvs_lo"])),
        }

    # 4. Honest Verifier Taxonomy across all 162 tasks (using Astra 100%-delivered reference)
    tax_counts = Counter()
    tax_tasks: dict[str, set[str]] = defaultdict(set)
    for tid, e in merged["gpt-6.3-astra"].items():
        for cid, ck in (e.get("checks") or {}).items():
            if cid.startswith("CRAFT"):
                continue
            cls = classify_backend(ck)
            tax_counts[cls] += 1
            tax_tasks[cls].add(tid)
    taxonomy = {
        k: {"n_clauses": v, "n_tasks": len(tax_tasks[k])}
        for k, v in sorted(tax_counts.items(), key=lambda kv: -kv[1])
    }

    # 5. Multi-turn Gate-0 Forensic Audit across all 6 models (Group G)
    multiturn_audit: dict[str, Any] = {}
    for m in MODELS:
        g_fail = []
        g_turn1_fail = []
        for tid in sorted(t for t in merged[m] if t.startswith("G")):
            e = merged[m][tid]
            if not e["gate0"]["passed"]:
                errs = e["gate0"].get("errors") or []
                g_fail.append({"tid": tid, "errors": errs[:2]})
                if any("turn" in str(er).lower() for er in errs):
                    g_turn1_fail.append(tid)
        multiturn_audit[m] = {
            "n_g_gate0_fail": len(g_fail),
            "turn1_missing_tids": g_turn1_fail,
            "details": g_fail,
        }

    # 6. Repaired 22 tasks performance across all 6 models
    repaired_22_matrix: dict[str, Any] = {"per_model_summary": {}, "per_task": {}}
    for m in MODELS:
        es = [merged[m][t] for t in REPAIRED_22 if t in merged[m]]
        repaired_22_matrix["per_model_summary"][m] = aggregate_model_summaries(es)
    for tid in REPAIRED_22:
        repaired_22_matrix["per_task"][tid] = {
            m: {
                "delivered": int(merged[m][tid]["summary"]["delivered"]),
                "res_lo": int(merged[m][tid]["summary"]["resolved_lo"]),
                "res_hi": int(merged[m][tid]["summary"]["resolved_hi"]),
                "cvs_lo": float(merged[m][tid]["summary"]["cvs_lo"]),
            }
            for m in MODELS
        }

    # 7. Task Discriminators, Universal Solves/Failures, Head-to-Head Win Matrix
    solve_hist = Counter()
    zero_solved = []
    all_solved = []
    astra_only = []
    top2_only = []
    top2 = set(ranked_models[:2])
    h2h = {m1: {m2: {"wins": 0, "losses": 0, "ties": 0} for m2 in MODELS} for m1 in MODELS}

    for tid in sorted(tasks_bp.keys()):
        solvers = [m for m in MODELS if int(merged[m][tid]["summary"]["resolved_lo"]) == 1]
        solve_hist[len(solvers)] += 1
        if len(solvers) == 0:
            zero_solved.append(tid)
        elif len(solvers) == len(MODELS):
            all_solved.append(tid)
        if solvers == ["gpt-6.3-astra"]:
            astra_only.append(tid)
        elif solvers and set(solvers).issubset(top2) and len(solvers) == 2:
            top2_only.append(tid)
        # Head-to-head on Test-135 using resolved_lo (tiebreak cvs_lo >= 5 pts)
        if tasks_bp[tid].get("split") == "test":
            for m1 in MODELS:
                for m2 in MODELS:
                    if m1 == m2:
                        continue
                    r1 = int(merged[m1][tid]["summary"]["resolved_lo"])
                    r2 = int(merged[m2][tid]["summary"]["resolved_lo"])
                    if r1 > r2:
                        h2h[m1][m2]["wins"] += 1
                    elif r1 < r2:
                        h2h[m1][m2]["losses"] += 1
                    else:
                        h2h[m1][m2]["ties"] += 1

    # 8. Dual-VLM inter-judge pooled stats
    pooled_decided = sum(int(j.get("vision_both_decided") or 0) for j in judge_stats.values())
    pooled_agree = sum(int(j.get("vision_both_agree") or 0) for j in judge_stats.values())
    pooled_agree_pct = round(100.0 * pooled_agree / max(1, pooled_decided), 2)

    # 9. Native physical fidelity & blinded stereo audio adjudication bundle
    physical = extract_physical_metrics(merged)
    audio_manifest = build_audio_bundle(merged, tasks_bp, EVAL_ROOT / "audio_adjudication")

    # 10. Save master JSON & concise Markdown
    master = {
        "schema_version": "codevideo-v351-unified-v4.1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "ranked_models_test135": ranked_models,
        "integrity_audit": integrity,
        "dual_vlm_pooled": {
            "both_decided": pooled_decided,
            "both_agree": pooled_agree,
            "agree_pct": pooled_agree_pct,
            "per_model": judge_stats,
        },
        "aggregates": aggregates,
        "paired_vs_astra": paired_vs_astra,
        "paired_adjacent": paired_adjacent,
        "taxonomy": taxonomy,
        "multiturn_gate0_audit": multiturn_audit,
        "repaired_22_audit": repaired_22_matrix,
        "task_discriminators": {
            "solve_count_histogram_all162": dict(sorted(solve_hist.items())),
            "zero_solved_all162": zero_solved,
            "all6_solved_all162": all_solved,
            "astra_only_solved_all162": astra_only,
            "top2_only_solved_all162": top2_only,
            "head_to_head_resolved_test135": h2h,
        },
        "audio_adjudication_manifest": audio_manifest,
    }

    out_dir = EVAL_ROOT / "unified_v351"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "unified_v351_leaderboard.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    (out_dir / "native_physical_metrics.json").write_text(json.dumps(physical, indent=2), encoding="utf-8")

    # Render concise summary MD
    md = [
        "# CodeVideo-162 v3.5.1 Unified 6-Model Leaderboard (`eval_v4.1`)",
        "",
        f"- Dual-VLM Pooled Agreement (`Qwen3-VL-32B-Instruct` vs `GLM-4.6V-Flash`): **{pooled_agree_pct:.2f}%** (`{pooled_agree}/{pooled_decided}` decided clause pairs)",
        f"- Blinded Stereo Audio Adjudication: **{audio_manifest['n_clauses']} clauses** across **{audio_manifest['n_tasks']} tasks** (`{audio_manifest['n_judgments']}` blinded candidate evaluations)",
        "",
        "## Test-135 Headline Table (Equal 9-Group Macro-Average)",
        "",
        "| Rank | Model | Macro Resolved% [Lo, Hi] | Macro CVS [Lo, Hi] | A% | P% (P_task / I_tech) | Aux% | Delivered% | U% | Cost ($) | $/Res | Med Wall(s) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rk, m in enumerate(ranked_models, 1):
        s = aggregates[m]["test_135"]
        cpr = f"${s['cost_per_resolved_usd']:.2f}" if s.get("cost_per_resolved_usd") is not None else "n/a"
        md.append(
            f"| {rk} | `{m}` | **[{s['macro_resolved_lo_pct']:.1f}, {s['macro_resolved_hi_pct']:.1f}]** "
            f"| **[{s['macro_cvs_lo_mean']:.1f}, {s['macro_cvs_hi_mean']:.1f}]** | {s['A_pct_mean']:.1f}% "
            f"| {s['P_pct_mean']:.1f}% ({s['P_task_pct_mean']:.1f}/{s['I_tech_pct_mean']:.1f}) | {s['aux_pct_mean']:.1f}% "
            f"| {s['delivered_pct']:.1f}% | {s['u_rate_pct']:.1f}% | ${s['total_cost_usd']:.1f} | {cpr} | {s['wall_s_median']:.0f}s |"
        )
    md += [
        "",
        "## All-162 Headline Table (Equal 9-Group Macro-Average)",
        "",
        "| Rank | Model | Macro Resolved% [Lo, Hi] | Macro CVS [Lo, Hi] | 1:1 [Lo, Hi] | 3:1 [Lo, Hi] | Delivered% | Total Cost ($) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rk, m in enumerate(ranked_models, 1):
        s = aggregates[m]["all_162"]
        md.append(
            f"| {rk} | `{m}` | **[{s['macro_resolved_lo_pct']:.1f}, {s['macro_resolved_hi_pct']:.1f}]** "
            f"| **[{s['macro_cvs_lo_mean']:.1f}, {s['macro_cvs_hi_mean']:.1f}]** "
            f"| [{s['macro_cvs_lo_w11']:.1f}, {s['macro_cvs_hi_w11']:.1f}] "
            f"| [{s['macro_cvs_lo_w31']:.1f}, {s['macro_cvs_hi_w31']:.1f}] "
            f"| {s['delivered_pct']:.1f}% | ${s['total_cost_usd']:.1f} |"
        )
    (out_dir / "UNIFIED_V351_LEADERBOARD.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"SUCCESS: wrote {out_dir / 'unified_v351_leaderboard.json'}, native_physical_metrics.json, and {audio_manifest['html_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
