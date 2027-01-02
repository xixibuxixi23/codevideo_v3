#!/usr/bin/env python3
"""Generate a blinded stereo-headphone human adjudication HTML tool for CodeVideo-v3.5.1 subjective audio clauses.

Reads eval_v4.1 per-task reports across all evaluated models, finds every clause with
`pending_human_stereo` (or audio L2), extracts/links blinded stereo MP4 + WAV pairs with
deterministic randomized model IDs (`Option A..F` mapped via a separate sealed key file),
and produces a self-contained HTML adjudication UI that exports JSON decisions cleanly.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CodeVideo-162 v3.5.1 — Blinded Stereo Audio Adjudication</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1120px; margin: 24px auto; padding: 0 20px; background: #0f1115; color: #e8ecf1; }
  h1 { font-size: 22px; margin-bottom: 6px; }
  .bar { position: sticky; top: 0; background: #171b22; border: 1px solid #2b3240; border-radius: 10px; padding: 12px 16px; display: flex; gap: 14px; align-items: center; justify-content: space-between; z-index: 10; margin-bottom: 20px; }
  .card { background: #171b22; border: 1px solid #2b3240; border-radius: 12px; padding: 18px; margin-bottom: 18px; }
  .meta { font-size: 13px; color: #9aa7b8; margin-bottom: 10px; }
  .clause { background: #11151c; border-left: 3px solid #4ea1ff; padding: 10px 12px; border-radius: 6px; margin-bottom: 12px; font-size: 14px; line-height: 1.5; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 14px; }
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
<p class="meta">Wear stereo headphones. Judge each candidate strictly on the highlighted requirement clause (ignore blinded ID). Progress autosaves to localStorage.</p>
<div class="bar">
  <div id="progress">0 / 0 adjudicated</div>
  <button class="export" onclick="exportJSON()">Export Adjudication JSON</button>
</div>
<div id="root"></div>
<script>
const ITEMS = __ITEMS_JSON__;
const STORAGE_KEY = "codevideo_v351_audio_adj_v1";
let votes = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(votes));
  renderProgress();
}
function renderProgress() {
  let total = 0, done = 0;
  for (const it of ITEMS) {
    for (const c of it.candidates) {
      total++;
      if (votes[c.blind_id]) done++;
    }
  }
  document.getElementById("progress").textContent = `${done} / ${total} model-clause judgments completed`;
}
function setVote(blindId, val, btn) {
  votes[blindId] = val;
  const grp = btn.parentElement;
  for (const b of grp.querySelectorAll("button.vote")) b.classList.remove("active");
  btn.classList.add("active");
  save();
}
function exportJSON() {
  const blob = new Blob([JSON.stringify({version: "v351_audio_adj_v1", votes}, null, 2)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "codevideo_v351_audio_adjudication.json";
  a.click();
}
function render() {
  const root = document.getElementById("root");
  for (const it of ITEMS) {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<div class="meta"><b>${it.task_id}</b> · ${it.req_id} (${it.tier}) · Group ${it.group}</div>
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


def build_adjudication_bundle(eval_results_dir: Path, runs_root: Path, out_dir: Path, seed: int = 20270102) -> dict[str, Any]:
    """Scan eval_v4.1 JSON results and write blinded audio_adjudication.html + sealed_key.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items_by_clause: dict[tuple[str, str], dict[str, Any]] = {}
    for rf in sorted(eval_results_dir.glob("*/*.json")):
        if rf.name.startswith("summary"):
            continue
        model = rf.parent.name
        try:
            d = json.loads(rf.read_text(encoding="utf-8"))
        except Exception:
            continue
        tid = d.get("task_id") or rf.stem
        group = d.get("group") or tid[0]
        for cr in d.get("clauses") or d.get("requirements") or []:
            ev = str(cr.get("evaluator") or cr.get("channel") or "")
            reason = str(cr.get("reason") or "")
            if "audio" in ev.lower() or "pending_human_stereo" in reason:
                rid = str(cr.get("id") or cr.get("req_id") or "")
                key = (tid, rid)
                if key not in items_by_clause:
                    items_by_clause[key] = {
                        "task_id": tid,
                        "req_id": rid,
                        "group": group,
                        "tier": cr.get("tier") or "core",
                        "clause_text": cr.get("description") or cr.get("text") or rid,
                        "raw_cands": [],
                    }
                mp4 = runs_root / model / tid / "output.mp4"
                if mp4.is_file():
                    items_by_clause[key]["raw_cands"].append({
                        "model": model,
                        "mp4": str(mp4),
                        "dsp_note": reason[:140],
                    })

    rng = random.Random(seed)
    items = []
    sealed_key: dict[str, dict[str, str]] = {}
    for (tid, rid), obj in sorted(items_by_clause.items()):
        cands = list(obj["raw_cands"])
        rng.shuffle(cands)
        blinded = []
        for idx, c in enumerate(cands):
            h = hashlib.sha256(f"{seed}:{tid}:{rid}:{c['model']}".encode()).hexdigest()[:8]
            bid = f"{tid}_{rid}_{h}"
            sealed_key[bid] = {"task_id": tid, "req_id": rid, "model": c["model"]}
            # Create relative symlink inside out_dir/media/
            mdir = out_dir / "media"
            mdir.mkdir(exist_ok=True)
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
                "req_id": rid,
                "group": obj["group"],
                "tier": obj["tier"],
                "clause_text": obj["clause_text"],
                "candidates": blinded,
            })

    (out_dir / "audio_adjudication.html").write_text(
        HTML_TEMPLATE.replace("__ITEMS_JSON__", json.dumps(items, ensure_ascii=False)),
        encoding="utf-8",
    )
    (out_dir / "sealed_key.json").write_text(json.dumps(sealed_key, indent=2), encoding="utf-8")
    return {"n_clauses": len(items), "n_judgments": len(sealed_key), "html": str(out_dir / "audio_adjudication.html")}


if __name__ == "__main__":
    import sys
    res = build_adjudication_bundle(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(res, indent=2))
