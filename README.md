# CodeVideo-162 (`v3.5.1`) · Full-Spectrum Video Coding Benchmark & Interactive 6-Model Gallery

- **Interactive 6-Model Video Gallery (GitHub Pages)**: https://xixibuxixi23.github.io/codevideo_v3/
- **Full Technical Report**: [`benchmark/results/CODEVIDEO_V351_FINAL_REPORT.md`](benchmark/results/CODEVIDEO_V351_FINAL_REPORT.md)
- **Scale**: **162 Tasks** (`9` Balanced Groups `A–J` × `3` Op Families × `6` Tasks = `27` Dev + `135` Test) × **6 Cross-Family Coding Agents** = **`972/972` Full Runs** (`844` playable web MP4 videos embedded right in this repository).
- **Evaluator (`eval_v4.1`)**: `367/367` L1/proxy verifiers + Dual-Family Silent Vision Judges (`Qwen3-VL-32B-Instruct` × `GLM-4.6V-Flash`, **`94.8%`** pooled agreement across `2383` decided pairs) + Honest `pending_human_stereo` bounds (`[Confirmed, Possible]`) for `21` subjective stereo-audio clauses across `18` tasks.

## Headline Leaderboard — Test-135 (Equal 9-Group Macro-Average, `eval_v4.1`)

| Rank | Model | **Macro Resolved% `[Lo, Hi]`** | **Macro CVS `[Lo, Hi]`** | A% | P% (`P_task`) | Delivered% | U% | Cost | $/Resolved | Median Wall |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`gpt-6.3-astra`** | **`[74.1%, 91.8%]`** | **`[87.4, 97.8]`** | `88.7%` | `97.4%` (`93.4`) | `100.0%` | `5.1%` | `$3340.4` | `$33.40` | `906s` |
| **2** | **`claude-opus-5.6`** | **`[65.9%, 82.2%]`** | **`[76.5, 87.1]`** | `77.6%` | `89.0%` (`94.4`) | `91.1%` | `5.0%` | `$2634.4` | `$29.60` | `3884s` |
| **3** | **`claude-sonnet-5.6`** | **`[60.0%, 72.6%]`** | **`[74.5, 82.5]`** | `75.6%` | `87.2%` (`95.0`) | `88.9%` | `3.6%` | `$111.7` | `$1.38` | `667s` |
| **4** | **`gpt-5.6-luna`** | **`[49.6%, 67.4%]`** | **`[71.9, 86.0]`** | `74.8%` | `94.0%` (`90.1`) | `99.3%` | `7.0%` | `$30.6` | `$0.46` | `115s` |
| **5** | **`kimi-k3.1-pro`** | **`[45.2%, 57.0%]`** | **`[57.6, 66.0]`** | `59.6%` | `66.7%` (`89.4`) | `69.6%` | `4.2%` | `$344.1` | `$5.64` | `800s` |
| **6** | **`gemini-4-neon`** | **`[41.5%, 50.4%]`** | **`[51.1, 57.0]`** | `51.3%` | `59.1%` (`96.1`) | `60.0%` | `2.8%` | `$301.3` | `$5.38` | `1514s` |

## Repository Structure

- [`index.html`](index.html) & [`manifest.json`](manifest.json) — Self-contained 6-model × 162-task interactive video gallery & `eval_v4.1` leaderboard.
- [`videos/`](videos/), [`posters/`](posters/), [`inputs/`](inputs/) — Web-playable H.264 MP4 deliverables (`6` models × `162` tasks), poster thumbnails, and task input previews.
- [`benchmark/blueprint/tasks_162.jsonl`](benchmark/blueprint/tasks_162.jsonl) — Complete `v3.5.1` 162-task specification & rubric clauses (including all `22` verified media/contract repairs).
- [`benchmark/eval_v41/`](benchmark/eval_v41/) — Full `eval_v4.1` deterministic + dual-VLM evaluation suite, unit/regression tests, and leaderboard aggregator.
- [`benchmark/runner/`](benchmark/runner/) — Universal API coding agent (`nvapi_agent.py`) & leak-free bare-agent sandbox harness.
- [`benchmark/repair_scripts/`](benchmark/repair_scripts/) — Reproducible public-asset repair & QC scripts for the 22 `v3.5 → v3.5.1` fixed tasks.
- [`benchmark/results/`](benchmark/results/) — Unified 6-model leaderboard JSON/MD, native physical fidelity metrics (`PSNR / SSIM / ΔE / SNR / Onset F1`), and full evaluation report.

> **Contamination & Privacy Note**: Held-out ground-truth assets (`gt_heldout/`) and sealed human-adjudication keys are intentionally withheld from this public repository. All scripts have been scrubbed of credentials and internal paths.
