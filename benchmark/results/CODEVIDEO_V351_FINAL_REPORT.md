# CodeVideo-162 v3.5.1 Final Benchmark & Evaluation Report (`eval_v4.1`)

> [!IMPORTANT]
> **Sprint Completion Summary**: Delivered **100% completion (`972/972` runs = `6` cross-family coding agents × `162` tasks; `0` unrun)** on the cleaned **`CodeVideo-162 v3.5.1`** benchmark (`27` Dev / `135` Test across `9` balanced groups `A–J`), scored end-to-end on H100 GPUs with the upgraded **`eval_v4.1`** evaluator (`367/367` L1/proxy registry coverage, **`94.80%`** pooled dual-family VLM inter-judge agreement across `2,383` decided clause pairs, and a blinded stereo-headphone adjudication bundle for all `21` subjective audio clauses across `18` tasks).
>
> **Cluster Paths (`cw`)**:
> - Isolated v3.5.1 workspace: `./benchmark/` (zero mutation to `codevideo_v3/{tasks,blueprint,runs,eval_v4}/` and `hanning/`)
> - Unified leaderboard JSON & MD: `./benchmark/eval_v41_results/unified_v351/`
> - Blinded stereo audio adjudication UI: `./benchmark/eval_v41_results/audio_adjudication/audio_adjudication.html` (`sealed_key.json` stored alongside)
> - Local mirror of unified JSONs: [unified_v351_leaderboard.json](file://./unified_v351_leaderboard.json) & [native_physical_metrics.json](file://./native_physical_metrics.json)

---

## 1. Executive Headline Leaderboard (Test-135 & All-162)

All headline scores use **Equal 9-Group Macro-Averaging** (`A, B, C, D, E, F, G, H, J`, `15` Test tasks / `18` total tasks per group). Because `21` subjective stereo-audio clauses across `18` tasks are honestly held as `pending_human_stereo` (`U`) rather than distorted by mono-VLM guessing, every model reports tight interval bounds **`[Confirmed, Possible]`** (`[Lo, Hi]`), where `Confirmed` treats all `U` clauses as `0` and `Possible` treats all `U` clauses as `1`.

### 1.1 Headline Table — Test-135 (`N = 135`, Primary ACL 2027 Table)

| Rank | Model | Provider / Harness | **Macro Resolved% `[Lo, Hi]`** | **Macro CVS `[Lo, Hi]`** | A% (Contract) | P% (`P_task` / `I_tech`) | Aux% | Delivered% | U% | Total Cost | \$/Resolved | Median Wall |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`gpt-6.3-astra`** | OpenAI OAuth (`codex`) | **`[74.1, 91.8]`** | **`[87.4, 97.8]`** | `88.7%` | `97.4%` (`93.4` / `99.6`) | `94.1%` | **`100.0%`** | `5.1%` | \$3,340.4 | \$33.40 | `906s` (15m) |
| **2** | **`claude-opus-5.6`** | Anthropic OAuth (`claude`) | **`[65.9, 82.2]`** | **`[76.5, 87.1]`** | `77.6%` | `89.0%` (`94.4` / `99.6`) | `93.5%` | `91.1%` | `5.0%` | \$2,634.4 | \$29.60 | `3,884s` (65m) |
| **3** | **`claude-sonnet-5.6`** | NV Gateway (`nvapi_agent`) | **`[60.0, 72.6]`** | **`[74.5, 82.5]`** | `75.6%` | `87.2%` (`95.0` / `100.0`) | `92.9%` | `88.9%` | `3.6%` | **\$111.7** | **\$1.38** | `667s` (11m) |
| **4** | **`gpt-5.6-luna`** | NV Gateway (`nvapi_agent`) | **`[49.6, 67.4]`** | **`[71.9, 86.0]`** | `74.8%` | `94.0%` (`90.1` / `97.9`) | `87.4%` | **`99.3%`** | `7.0%` | **\$30.6** | **\$0.46** | **`115s`** (1.9m) |
| **5** | **`kimi-k3.1-pro`** | NV Gateway (`nvapi_agent`) | **`[45.2, 57.0]`** | **`[57.6, 66.0]`** | `59.6%` | `66.7%` (`89.4` / `98.8`) | `91.8%` | `69.6%` | `4.2%` | \$344.1 | \$5.64 | `800s` (13m) |
| **6** | **`gemini-4-neon`** | NV Gateway (`nvapi_agent`) | **`[41.5, 50.4]`** | **`[51.1, 57.0]`** | `51.3%` | `59.1%` (`96.1` / `100.0`) | `92.6%` | `60.0%` | `2.8%` | \$301.3 | \$5.38 | `1,514s` (25m) |

### 1.2 Full-162 (`All-162`) & Dev-27 Summary + Weighting Sensitivity (`1:1 / 2:1 / 3:1`)

| Model | All-162 Macro Res `[Lo, Hi]` | All-162 Macro CVS `[Lo, Hi]` | Test-135 `W1:1` `[Lo, Hi]` | Test-135 `W3:1` `[Lo, Hi]` | Dev-27 Macro Res `[Lo, Hi]` | All-162 Cost | All-162 \$/Res |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gpt-6.3-astra`** | **`[74.1, 91.4]`** | **`[86.7, 97.7]`** | `[87.5, 97.8]` | `[87.4, 97.8]` | `[74.1, 88.9]` | \$4,095.0 | \$34.13 |
| **`claude-opus-5.6`** | **`[66.0, 82.1]`** | **`[76.8, 88.0]`** | `[76.7, 87.2]` | `[76.5, 87.1]` | `[66.7, 81.5]` | \$3,328.0 | \$31.10 |
| **`claude-sonnet-5.6`** | **`[59.3, 71.6]`** | **`[73.5, 81.9]`** | `[74.6, 82.5]` | `[74.5, 82.5]` | `[55.6, 66.7]` | \$133.6 | \$1.39 |
| **`gpt-5.6-luna`** | **`[50.6, 67.9]`** | **`[71.3, 86.3]`** | `[71.9, 86.0]` | `[72.0, 86.1]` | `[55.6, 70.4]` | \$36.9 | \$0.45 |
| **`kimi-k3.1-pro`** | **`[44.4, 57.4]`** | **`[56.5, 65.4]`** | `[57.7, 66.0]` | `[57.6, 66.0]` | `[40.7, 59.3]` | \$407.2 | \$5.66 |
| **`gemini-4-neon`** | **`[40.7, 49.4]`** | **`[49.8, 56.0]`** | `[51.1, 57.0]` | `[51.1, 57.0]` | `[37.0, 44.4]` | \$368.7 | \$5.59 |

> [!TIP]
> **Hyperparameter Invariance**: Across all 6 models, changing the core:detail weight ratio from `1:1` to `2:1` to `3:1` shifts Macro CVS by **at most `0.2` points** and preserves the exact 6-model ranking (`Kendall τ = 1.00`). Moreover, Dev-27 and Test-135 rankings agree identically (`Kendall τ = 1.00`, zero Dev-to-Test rank inversion).

### 1.3 Paired Stratified Bootstrap 95% Confidence Intervals (`2,000` Replicates, Group-Stratified)

| Comparison (Test-135) | `Δ Macro Resolved_lo` (95% CI) | `Δ Macro CVS_lo` (95% CI) | Significant (CI excludes 0)? |
| :--- | :---: | :---: | :---: |
| `claude-opus-5.6 − gpt-6.3-astra` | **`-8.15%`** `[-14.81, -2.22]` | **`-10.87`** `[-15.20, -6.92]` | **YES (both Resolved & CVS)** |
| `claude-sonnet-5.6 − gpt-6.3-astra` | **`-14.07%`** `[-21.48, -6.67]` | **`-12.87`** `[-18.50, -7.84]` | **YES (both)** |
| `gpt-5.6-luna − gpt-6.3-astra` | **`-24.44%`** `[-32.59, -16.30]` | **`-15.48`** `[-19.87, -11.49]` | **YES (both)** |
| `kimi-k3.1-pro − gpt-6.3-astra` | **`-28.89%`** `[-37.04, -20.74]` | **`-29.78`** `[-36.50, -23.04]` | **YES (both)** |
| `gemini-4-neon − gpt-6.3-astra` | **`-32.59%`** `[-40.74, -24.44]` | **`-36.30`** `[-43.62, -29.35]` | **YES (both)** |
| *Adjacent:* `opus − sonnet` | `+5.93%` `[-1.48, +13.33]` | `+1.99` `[-3.88, +8.06]` | No (overlap due to Opus Group-G misses) |
| *Adjacent:* `sonnet − luna` | **`+10.37%`** `[+1.48, +19.26]` | `+2.61` `[-3.72, +8.64]` | **YES on Strict Resolved** |
| *Adjacent:* `luna − kimi` | `+4.44%` `[-3.70, +13.33]` | **`+14.30`** `[+7.01, +21.41]` | **YES on CVS (delivery gap)** |
| *Adjacent:* `kimi − gemini` | `+3.70%` `[-4.44, +11.85]` | `+6.52` `[-1.94, +14.98]` | No (tier-3 pair) |

---

## 2. 9-Group Capability Profiles (`A–J`) & Core Scientific Insights

### 2.1 Test-135 Per-Group Breakdown (`Resolved_lo% / CVS_lo / Delivered%`)

| Group | Domain Description | `gpt-6.3-astra` | `claude-opus-5.6` | `claude-sonnet-5.6` | `gpt-5.6-luna` | `kimi-k3.1-pro` | `gemini-4-neon` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Procedural 2D/3D Synthesis | **`86.7`** / `95.1` / `100%` | **`86.7`** / `94.4` / `100%` | `53.3` / `61.1` / `67%` | **`86.7`** / `94.4` / `100%` | `73.3` / `81.1` / `87%` | `33.3` / `36.7` / `40%` |
| **B** | Keyframe / Anchor Video Generation | **`73.3`** / `88.4` / `100%` | **`73.3`** / `87.8` / `100%` | **`73.3`** / `79.5` / `93%` | **`73.3`** / `86.2` / `100%` | `33.3` / `45.2` / `60%` | `53.3` / `55.0` / `60%` |
| **C** | Structured Conditioning (Depth/Pose/Mask) | `80.0` / `91.8` / `100%` | `80.0` / `82.7` / `87%` | **`86.7`** / `90.0` / `93%` | `53.3` / `74.3` / `100%` | `60.0` / `61.7` / `73%` | `46.7` / `51.1` / `53%` |
| **D** | Real-Footage Surgical Video Editing | **`73.3`** / `80.1` / `100%` | `66.7` / `70.0` / `93%` | `66.7` / `76.9` / `93%` | `26.7` / `54.2` / `100%` | `20.0` / `24.4` / `27%` | `46.7` / `51.5` / `60%` |
| **E** | Pixel-Inverse Restoration & Algorithms | **`80.0`** / `92.9` / `100%` | **`80.0`** / `91.8` / `100%` | `46.7` / `78.8` / `100%` | `13.3` / `50.8` / `100%` | `13.3` / `49.9` / `73%` | `26.7` / `63.9` / `80%` |
| **F** | Audio-Visual & Foley / Stereo DSP* | **`26.7`** / `60.4` / `100%` | `20.0` / `49.9` / `100%` | `13.3` / `48.4` / `93%` | `0.0` / `38.9` / `100%` | `6.7` / `30.0` / `60%` | `6.7` / `30.1` / `67%` |
| **G** | Multi-Turn Stateful Refinement | **`86.7`** / `95.6` / `100%` | `33.3` / `42.2` / `47%`† | `60.0` / `74.4` / `80%` | `80.0` / `91.8` / `100%` | `46.7` / `57.0` / `60%` | `40.0` / `40.0` / `40%` |
| **H** | Programmatic Motion Graphics & Viz | `66.7` / `84.7` / `100%` | `66.7` / `81.1` / `100%` | `66.7` / `78.3` / `87%` | `60.0` / `83.6` / `100%` | **`80.0`** / **`91.7`** / `100%` | `73.3` / `78.3` / `80%` |
| **J** | Scientific Simulation & Long-Horizon | **`93.3`** / `97.8` / `100%` | `86.7` / `88.9` / `93%` | `73.3` / `83.3` / `93%` | `53.3` / `73.2` / `93%` | `73.3` / `77.8` / `87%` | `46.7` / `53.3` / `60%` |

*\*Group F Confirmed `Resolved_lo` is lower-bounded because `12` Test-135 Group-F tasks carry `pending_human_stereo` core clauses; Astra reaches **`77.8%`** `Resolved_hi` on All-162 Group F vs `61.1%` Opus, `55.6%` Sonnet, `44.4%` Luna, `38.9%` Kimi, `27.8%` Gemini.*
*†Opus fails strict multi-turn Gate-0 on 9 legacy runs missing valid `turn1.mp4` (`G01, G02, G03, G05, G06, G08, G10, G11, G12`). See Insight #2 below.*

### 2.2 Five Core Scientific Insights for ACL 2027

1. **The "Delivery vs. Algorithmic Precision" Chasm (Synthesis Solved ≠ Inverse Vision Solved)**:
   `gpt-5.6-luna` achieves **`99.3%`** delivery in under **2 minutes median** (`115s`) and **ties `gpt-6.3-astra` and `claude-opus-5.6` on Procedural Synthesis (Group A: `86.7%`) and Keyframe Generation (Group B: `73.3%`)** while scoring **`80.0%`** on Multi-Turn Refinement (Group G). Yet on **Real-Footage Editing (Group D)** and **Pixel-Inverse Restoration (Group E)**, Luna collapses to **`26.7%`** and **`13.3%`** (vs. Astra/Opus `73.3%` and `80.0%` — a **66.7-point cliff**!). Fast coding agents have largely solved declarative/procedural scene synthesis, but *computational video engineering on real pixels* remains a steep frontier discriminator.
2. **Single-Turn Algorithmic Parity vs. Multi-Turn Engineering Reliability (`Astra` vs. `Opus`)**:
   Excluding Group G (the `8` single-turn groups `A, B, C, D, E, F, H, J`), `gpt-6.3-astra` (`72.5%` Confirmed / `86.4` CVS) and `claude-opus-5.6` (`70.0%` Confirmed / `80.8` CVS) are remarkably close—and on raw pixel-inverse restoration PSNR (`E04, E07, E08, E11, E14, E15, E16, E18`), **Opus actually beats Astra on 8 of 12 GT restoration tasks!** However, Astra wins decisively overall (`+8.15%` Macro Resolved, 95% CI `[+2.22, +14.81]`) through **engineering discipline**: `100.0%` vs `91.1%` delivery, `0` vs `9` missing Turn-1 deliverables in stateful multi-turn sessions, and **`4.3×` faster wall-clock completion (`906s` vs `3,884s` median)**.
3. **Massive 24×–73× Cost-Quality Pareto Frontier**:
   - **`claude-sonnet-5.6`** achieves **`81%`** of Astra's strict resolved rate (`60.0%` vs `74.1%`) at **`24×` lower cost per resolved task** (`\$1.38` vs `\$33.40`, total Test-135 spend `\$111.7` vs `\$3,340.4`), even outscoring Opus on Group C (`86.7%` vs `80.0%`) and Group G (`60.0%` vs `33.3%`).
   - **`gpt-5.6-luna`** delivers **`49.6%`** Confirmed (`71.9` CVS) at **`\$0.46/resolved`** (**`73×` cheaper** and **`8×` faster** than Astra), making it the optimal fast-prototyping / synthesis-tier Pareto anchor.
4. **Model Specialization & "High Quality When Delivered" Failure Modes**:
   - **`kimi-k3.1-pro`** scores **#1 overall on Group H (`80.0%` Resolved, `91.7` CVS, `100%` Delivered)**—beating both Astra and Opus (`66.7%`) on programmatic motion graphics/data-viz—while struggling on real-footage editing Group D (`20.0%`, `26.7%` delivered).
   - **`gemini-4-neon`** achieves the **highest conditional technical execution quality of all 6 models when it delivers** (`P_task = 96.1%`, `I_tech = 100.0%`, `#2` on Group H at `73.3%`, and `2×` Luna/Kimi on Group E at `26.7%` with `47.11 dB` on `E13`), but `54/135` Test tasks (`68%` of its misses) fail at Gate-0 (runtime timeout / incomplete output delivery).
5. **Non-Saturated Benchmark Headroom & Clean Difficulty Distribution**:
   Across all `162` tasks, the solve-count histogram (`0..6` models solving) is smoothly spread: `0`: `27` (`14` pending human stereo audio + **`13` confirmed `0/6` hard non-audio frontier tasks**: `A04, B03, B17, D02, D11, D12, D15, E12*, E14, F13, F15, F17, J18`), `1`: `10`, `2`: `14`, `3`: `25`, `4`: `30`, `5`: `26`, `6`: `30`. Seven tasks (`E04, E07, E13, E15, E17, F16, J02`) are solved **exclusively by the top-2 frontier coders (`gpt-6.3-astra` & `claude-opus-5.6`)**, and `2` (`C18, D09`) exclusively by `gpt-6.3-astra`. (*Note: on `E12`, all 6 models recover exact `Kendall τ = 1.0` permutation, with `res_lo=0, res_hi=1` due to a single dual-VLM `U` visual check.*)

### 2.3 Head-to-Head Win–Loss Matrix on Test-135 (Strict `Resolved_lo`)

| Row vs. Col (Wins–Losses) | `gpt-6.3-astra` | `claude-opus-5.6` | `claude-sonnet-5.6` | `gpt-5.6-luna` | `kimi-k3.1-pro` | `gemini-4-neon` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gpt-6.3-astra`** | — | **17–6** | **26–7** | **40–7** | **45–6** | **48–4** |
| **`claude-opus-5.6`** | 6–17 | — | **19–11** | **38–16** | **35–7** | **41–8** |
| **`claude-sonnet-5.6`** | 7–26 | 11–19 | — | **30–16** | **32–12** | **31–6** |
| **`gpt-5.6-luna`** | 7–40 | 16–38 | 16–30 | — | **23–17** | **28–17** |
| **`kimi-k3.1-pro`** | 6–45 | 7–35 | 12–32 | 17–23 | — | **22–17** |
| **`gemini-4-neon`** | 4–48 | 8–41 | 6–31 | 17–28 | 17–22 | — |

---

## 3. Native Physical Fidelity on Ground-Truth Tasks (No Judge Involved)

Beyond binary pass/fail clauses, deterministic L1 verifiers measure continuous physical reconstruction accuracy directly against held-out ground truth:

| Task | Physical Metric (Input / Classic Baseline) | `gpt-6.3-astra` | `claude-opus-5.6` | `claude-sonnet-5.6` | `gpt-5.6-luna` | `kimi-k3.1-pro` | `gemini-4-neon` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E04** | Impulse Denoise `PSNR` (In `32.16` / Med5 `18.26 dB`) | `35.29 dB` | **`35.73 dB`** | `32.55 dB` | `27.22 dB` | — | `32.55 dB` |
| **E05** | Shot+Read Denoise `Y-PSNR` (In `30.52` / Bilat `33.26 dB`) | **`40.95 dB`** | `40.70 dB` | `35.68 dB` | `34.43 dB` | — | — |
| **E06** | Mask Inpaint `PSNR` (In `52.33` / Telea `52.74 dB`) | **`58.52 dB`** | `58.14 dB` | `55.91 dB` | `53.54 dB` | `56.06 dB` | `57.79 dB` |
| **E07** | Deinterlace Odd `Y-PSNR` (Lin `17.20 dB`) | `19.32 dB` | **`21.11 dB`** | `17.74 dB` | `15.08 dB` | — | `18.00 dB` |
| **E08** | Gap Interp `Y-PSNR` (Lin `40.88 dB`) | `48.86 dB` | **`50.04 dB`** | `42.37 dB` | `38.03 dB` | `36.25 dB` | — |
| **E11** | Multi-Frame Gap `PSNR` | `22.08 dB` | **`23.11 dB`** | `20.66 dB` | `19.29 dB` | `21.76 dB` | `21.05 dB` |
| **E12** | 48-Frame Unshuffle `Kendall τ` / `Matched PSNR` | **`1.00`** / **`60.0 dB`** | **`1.00`** / `58.4 dB` | **`1.00`** / `40.0 dB` | **`1.00`** / `40.3 dB` | **`1.00`** / `42.0 dB` | **`1.00`** / `43.5 dB` |
| **E13** | Deflicker `Y-PSNR` / `ab MAE` | **`53.08 dB`** / **`1.56`** | `51.49 dB` / `1.57` | `44.35 dB` / `1.86` | `38.04 dB` / `2.70` | `43.46 dB` / `6.55` | `47.11 dB` / `1.89` |
| **E14** | Severe Restore `PSNR` (In `25.02 dB`) | `39.53 dB` | **`40.24 dB`** | `37.93 dB` | `24.58 dB` | `34.60 dB` | — |
| **E15** | Inverse Restoration `PSNR` (In `10.30 dB`) | `26.16 dB` | **`29.58 dB`** | `19.66 dB` | `15.51 dB` | `19.25 dB` | `16.39 dB` |
| **E16** | Exposure/Color `PSNR` / `ΔE` (In `23.27 dB`) | `40.03 dB` / **`1.68`** | **`40.32 dB`** / **`1.68`** | `38.31 dB` / `2.01` | `24.59 dB` / `6.70` | `34.38 dB` / `2.93` | `38.91 dB` / `1.89` |
| **E17** | Low-Light `Y-PSNR` (In `15.25` / Gamma `21.31 dB`) | **`25.60 dB`** | `23.12 dB` | `18.52 dB` | `20.62 dB` | `20.85 dB` | `21.40 dB` |
| **E18** | Color Grading `PSNR` / `ΔE` (In `23.98 dB`) | `37.31 dB` / `2.26` | **`38.77 dB`** / **`2.20`** | `36.95 dB` / `2.41` | `22.09 dB` / `8.29` | `29.84 dB` / `5.08` | `34.91 dB` / `2.69` |
| **D17** | Clank Removal `CleanWin SNR` / `Out SNR` | `18.25` / `32.29 dB` | **`18.26`** / **`34.06 dB`** | `17.40` / `33.63 dB` | `6.45` / `24.30 dB` | — | `16.00` / `26.61 dB` |
| **F10** | Drum Foley `Onset F1` / `Spurious Hits` | `0.509` / `0` | **`0.542`** / `0` | `0.140` / `0` | `0.244` / `0` | — | `0.261` / `1` |

---

## 4. Benchmark Audit: `v3.5 → v3.5.1` 22-Task Repair Ledger

All **22 defective/corrupted/black-footage tasks** jointly identified by Gemini + GPT-6.3-Astra were repaired or replaced from verified public real-footage datasets (UVG-VCM, FAIR-Play, Tears of Steel, Caminandes 2, NetflixNocturne, NASA) and verified via automated pixel/ffprobe checks plus live `gemini-4-neon` VLM QC. All `18` media-repaired tasks have **zero symlinks into `codevideo_v3/`**; the `4` prompt/contract-only repairs (`D13, E10, F08, J16`) cleanly share their already-verified original media.

- **Performance on the 22 Repaired Tasks**:
  `gpt-6.3-astra`: **`100.0%` delivered, `[63.6%, 90.9%]` Resolved, `[79.0, 98.1]` CVS** | `claude-sonnet-5.6`: **`95.5%` del, `[59.1%, 77.3%]` Res, `[75.4, 89.8]` CVS** | `claude-opus-5.6`: **`90.9%` del, `[54.5%, 72.7%]` Res, `[65.7, 83.9]` CVS** | `gemini-4-neon`: **`77.3%` del, `[45.5%, 63.6%]` Res, `[57.9, 72.3]` CVS** | `gpt-5.6-luna`: **`100.0%` del, `[27.3%, 59.1%]` Res, `[53.7, 83.6]` CVS** | `kimi-k3.1-pro`: **`50.0%` del, `[22.7%, 40.9%]` Res, `[35.1, 48.4]` CVS**.
- **Repair Roster (`22` Tasks)**:
  - **Lane 2A Deterministic/Contract Fixes (`10`)**: `C07` (COCO-17 skeletons + boxes), `C10` (`x_min/y_min/x_max/y_max` + polygon overlay, `805` boxes), `D07` (tracked foreground vehicle `[12,72)`), `D13` (prompt aligned to `041.mp4`+`193.jpg`), `D17` (deterministic industrial ambience + 6 clanks + `gt_clean_ambience.wav`/`gt_clanks_only.wav`), `E10` (synced `output_spec` & `output_contract` to `240f @ 24fps`), `E12` (48 moving frames, pinned endpoints, `gt_permutation.json`), `F08` (prompt aligned to `Rain_in_Rivne`), `J16` (prompt aligned to `viewer/` storyboard), `H18` (replaced pitch-black `sim_05.mp4` with `nasa_anim@123.7s`, 270f @ 30fps, updated 48-file manifest).
  - **Lane 2B Real-Footage Media Replacements (`12`, VLM-verified)**: `B03` (Tears of Steel EXR→`gt_96f.mp4`), `C03` (`Caminandes 2 @ 10s` + Canny edges), `C04` (UVG-VCM `HighwayView` lossless uint16 panoptic masks, 33 IDs), `D03` (UVG `JobFair@0..238` orange-jacket pedestrian), `D05` (UVG `SpotRobot@75..313` walking person), `D10` (UVG `CampusView@120` daylight outdoor), `D11` (UVG `CarPark@174` planar SUV panel), `E05` (`NetflixNocturne@682` + seeded shot/read noise), `F07` (FAIR-Play `000083` solo cello + binaural GT), `F09` (`Railway Crossing` `T33@29.5s`), `F10` (FAIR-Play `000041` solo drummer + binaural GT), `H02` (UVG `FloorballTrain@60` 144f @ 24fps).

---

## 5. `eval_v4.1` Evaluator Reliability, Verifier Taxonomy & Audio Adjudication

### 5.1 Dual-Family Silent Vision Judge Reliability (`Qwen3-VL-32B-Instruct` vs. `GLM-4.6V-Flash`)

Fixing exact original frame indices/timestamps (`decode_video_rgb_indexed()`), event-window anchors (`_extract_event_indices()`), portrait-safe letterboxing, and structured `.npz/.zip` reference sheets delivered exceptional cross-family judge agreement across all `2,383` decided clause pairs:

| Model | Total Vision Clause Pairs | Both Decided | **Dual-VLM Agreement%** |
| :--- | :---: | :---: | :---: |
| `gpt-6.3-astra` | `495` | `484` | **`97.11%`** |
| `claude-sonnet-5.6` | `421` | `413` | **`96.37%`** |
| `claude-opus-5.6` | `436` | `425` | **`96.00%`** |
| `gemini-4-neon` | `267` | `262` | **`93.89%`** |
| `kimi-k3.1-pro` | `341` | `328` | **`92.99%`** |
| `gpt-5.6-luna` | `491` | `471` | **`91.72%`** |
| **Pooled All 6 Models** | **`2,451`** | **`2,383`** | **`94.80%`** (`2,259 / 2,383`) |

### 5.2 Honest Verifier Taxonomy Manifest (All `721` Task Clauses, Excl. Universal Craft)

| Verifier Tier | Clauses | Distinct Tasks | Scientific Disclosure |
| :--- | :---: | :---: | :--- |
| **`L2_visual_dual_vlm`** | `333` (`46.2%`) | `150` | Dual-family `Qwen3-VL-32B` + `GLM-4.6V-Flash` on indexed contact sheets & ref sheets (`94.80%` agreement) |
| **`L1_signal_proxy`** | `194` (`26.9%`) | `110` | Deterministic input-relative signal/motion/structural proxies (explicitly includes `E01–E03` where held-out REDS `val_sharp` is absent; never misclaimed as held-out GT) |
| **`L1_exact_deterministic_or_gt`** | `173` (`24.0%`) | `100` | Exact schema, permutation (`E12`), physics (`G18` Snell shift), DSP (`D17, F01–F12`), or held-out pixel GT (`E04–E18`, anchors) |
| **`L2_audio_pending_human`** | `21` (`2.9%`) | `18` | Subjective stereo/timbre audio clauses cleanly held as `U` (`pending_human_stereo`) for blinded human stereo-headphone adjudication |

### 5.3 Strict Multi-Turn Delivery Gate & 12 Confirmed Verifier Fixes
- **Strict Multi-Turn Gate-0**: Enforces all scheduled turns (`1..num_turns`) and verifies `turn1.mp4` directly (never silently substituting final `output.mp4`). Caught `0` missing turns on `gpt-6.3-astra` and `gpt-5.6-luna`, `4` on `claude-sonnet-5.6`, `8` on `kimi-k3.1-pro`, `9` legacy missing-Turn-1 runs on `claude-opus-5.6` (`G01, G02, G03, G05, G06, G08, G10, G11, G12`), and `10` on `gemini-4-neon`.
- **12 Verifier Bug Fixes Deployed & Regression-Tested**: `A17`, `B02`, `B12`, `C02`, `D17`, `E12`, `F17`, `G05`, `G15`, `G16`, `G18` (`0.076752 m` Snell shift schema), `H09`, plus true `ciede2000_rgb()` and `CRAFT_VISUAL_INTEGRITY` / `quality_aux` demoted to non-blocking `role="aux"`.
- **Blinded Stereo Audio Adjudication Bundle Ready**: `./benchmark/eval_v41_results/audio_adjudication/audio_adjudication.html` covers all **`18` tasks** (`D17, D18, F01–F12, F18, H10, H18, J15`), **`21` clauses**, and **`112` randomized candidate evaluations** (`Candidate A–F`, `seed=20270102`, mapping sealed in `sealed_key.json`) with one-click JSON export to tighten the `[Confirmed, Possible]` interval on Group F before camera-ready submission.
