# Master Empirical Ledger & Option A + Option B Fusion Playbook (`Qwen3.6-35B-A3B-Loop64`)

> **Purpose (Compaction-Proof Single Source of Truth):** This repository-resident ledger permanently records every verified Blackwell (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `96 GB GDDR7 ECC` [`94.97 GiB` usable], `1,597 GB/s`, `sm_120`) empirical measurement, code artifact, root-cause diagnosis, and post-Option-B fusion decision tree so that once **Option B (`option_b_loop64`, Phase 4 `GPQA Diamond` `d=1/d=2`)** completes, **Option A (`40L d=1` + `LSA-NL SuffixReplay` + `MoE-Engram` + `GUARD`)** and **Option B (`64L d=2` `mHC` + `1M RULER` + `33.33% AIME`)** can be unified cleanly into a single production checkpoint.
>
> **Companion Documents:** [DESIGN_MOE_ENGRAM_ANTI_COLLAPSE.md](./DESIGN_MOE_ENGRAM_ANTI_COLLAPSE.md) · [EXPERIMENT_REPORT.md](./EXPERIMENT_REPORT.md) · [MIDWAY_REVIEW_AND_ACTION_PLAN.md](./MIDWAY_REVIEW_AND_ACTION_PLAN.md) · [README.md](../README.md)

---

## 1. Repository, Hub & Infrastructure Snapshot (As of `2026-11-28`)

- **Git Baseline (`main == origin/main`):** `01720bbbf24fffba554b3053bb52b3f53154c2e2` (`182 passed, 0 failed`, `ruff` clean across 16 modified/added files).
- **HF Hub Repository:** `https://huggingface.co/TassP0lar/Qwen3.6-35B-A3B-Loop64`
  - Key promoted/completed checkpoints: `s1_loop_a6b@1000`, `s2_v2_joint_bptt@600`, `s2_2_d1_lora_control@1000`, `s3_v2_long_1m_lsa@600`, `s3_opt_a_block_attn_calib@300`, `s4_opt_a_d1_rl/promoted@0` (`aa5c186c62f4`, pristine `28/80 = 35.00%`), `s2_v3_loop64_mhc@500`.
- **Non-Negotiable Invariants:**
  - `32.212B` (`20.95B` packed) NVFP4 routed MoE experts (`256` experts, `top-8`) are **100% cryptographically frozen** (SHA-256 verified before and after every stage).
  - `0% opus46_*` data subsets across all new training configs.
  - Strict Blackwell hardware nomenclature throughout: `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `96 GB GDDR7 ECC` (`94.97 GiB` usable), `1,597 GB/s`, `sm_120`.
  - Zero fabricated numbers and zero spin; every measurement below is directly verified against raw local JSON/Markdown logs (gitignored local run artifacts cited by exact path under `runs/`).
- **Compute Fleet Status:**
  - **`option_a_k0_rl` VM:** **CLEANLY TERMINATED (`$0` idle burn)** after completing Option A RL v1/v2 + V3 Phase 1 (`K0 SuffixReplay` & `Arm (e)` causal ablation) + V3 Phase 2 (live `35B MoE-Engram` vs. `d1_lora`).
  - **`option_b_loop64` VM:** **RUNNING Phase 4 (final benchmark `GPQA Diamond` `d=1` & `d=2`)** with automatic shutdown upon completion.

---

## 2. Complete Option A (`40L d=1` + `LSA-NL` + `MoE-Engram` + `GUARD`) Verified Ledger

### 2.1 Option A Core Backbone (`s3_opt_a_block_attn_calib@300`, `40L d=1`)
Config: [s3_opt_a_block_attn_calib.yaml](../configs/stages/s3_opt_a_block_attn_calib.yaml) · Raw audit log: `runs/option_a_block_attn/opt_a_audit_8k_128k.md`.

- **Leak-Free `4K` Holdout & Unseen OOD (`repeats=3`, `seed=42`):**
  - `holdout` (`4K`, 0/9 overlap): **`1.22664 ± 0.00007`** (`PPL = 3.410`, `-8.13%` PPL vs. Stock `1.31140`, `z = +284.40`, **`PASS`**).
  - Unseen `wikitext-103` `4K` OOD: **`1.69962 ± 0.00010`** (`PPL = 5.472`, `-1.30%` PPL vs. Stock `1.71266`, `z = +68.06`, **`PASS`**).
- **Long-Context Length Ladder (`FP8 SharedKV`, `0` NaNs):**
  - `8K` sparse `D-LSA`: `0.04276` (`4/4` RULER), `64K` sparse: `0.00624` (`4/4` RULER), **`128K` sparse `D-LSA`: `0.00343`** (dense `0.00336`, sparse−dense gap `+0.00007`, `4/4` RULER `100.0%`, `GDN-2 max_l2 = 186.470`).
- **Gate B Reasoning (`enable_thinking=false`, greedy, `2048/1024`):**
  - `AIME 2026`: **`7/30 (23.33%)`** (`+10.0 pts` vs. Stock `13.33%`; ties `88L d=3` at `2.37×` faster wall-clock speed).
  - `GPQA Diamond`: **`21/50 (42.00%)`** (`+4.0 pts` vs. `88L d=3`).
  - **Combined:** **`28/80 (35.00%)`** (`28` pinned-passing items; benchmark unweighted mean `32.67%`).

### 2.2 `LSA-NL` Kill-Gate `K0` Complete 6-Arm Ablation (`s3_opt_a@300`, `N=20`, `d=1`, `seed=42`)
Code: [kill_gate_k0.py](../src/qloop/eval/kill_gate_k0.py) · Raw logs: `runs/option_a_k0_rl/k0_arm_e_summary.json`, `runs/option_a_k0_rl/k0_arm_e_{bf16_d07,int8_d07}.json`, `runs/option_a_v3_upgrades/k0_suffix_ablation_summary.json`, `runs/option_a_v3_upgrades/k0_suffix{96_deadzone004,128ht_norm,256_svd16}.json`.

| Arm / Configuration | Overall NLL Gap | `codebase_qa` | `contradictory_update` | `multi_hop` | `needle` | Oracle Ret. | Extra State vs. Arm (c) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Arm (a) Contiguous Oracle | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `100.0%` | Full prefill (`25.99 MB` KV) |
| Arm (b) Naive Spliced KV *(6-run range)* | `+0.4416..+0.4720` | `+0.4510..+0.5089` | `+0.4591..+0.5366` | `+0.4356..+0.5364` | `-0.1232..-0.0552` | `100.0%` | `+14.51 MB` (`18.23 MB` total) |
| Arm (c) Pre-RoPE `H64-INT4` Partition-B *(6-run range)* | `+0.4413..+0.5156` | `+0.4589..+0.5823` | `+0.3109..+0.3808` | `+0.5308..+0.6954` | `-0.0323..+0.0857` | `97.5%–100.0%` | `0 B` (`3.72 MB` base) |
| Arm (d) Arm (c) + `5%` CacheBlend *(6-run range)* | `+0.4350..+0.5105` | `+0.4888..+0.5495` | `+0.3452..+0.3819` | `+0.5045..+0.6949` | `-0.0874..+0.0169` | `97.5%–100.0%` | `0 B` (`45` refreshed toks) |
| Arm (e) `bf16` naive (`decay=0.7`) *(prior)* | `+0.7106` | `+0.4207` | `+0.7074` | `+1.0326` | `+0.2150` | `97.5%` | `+614.4 MB` (`+600.0 MiB`) |
| Arm (e) `int8` (`decay=0.7`) *(prior)* | `+0.4229` | `+0.3003` | `+0.6188` | `+0.3983` | `+0.1558` | `100.0%` | `+314.6 MB` (`+300.1 MiB`) |
| Arm (e) `bf16 + svd_rank=16` | `+0.6601` | `+0.4153` | `+0.6992` | `+0.8978` | `+0.2302` | `100.0%` | `+614.4 MB` (`+600.0 MiB`) |
| Arm (e) `bf16 + normalize_weights` | `+0.5665` | `+0.3440` | `+0.6763` | `+0.6941` | `+0.3493` | `100.0%` | `+614.4 MB` (`+600.0 MiB`) |
| **Arm (e) `bf16 + deadzone_rel=0.004`** | **`+0.4383`** | `+0.3914` | `+0.6444` | **`+0.3509`** | `+0.0953` | **`100.0%`** | `+614.4 MB` (`+600.0 MiB`) |
| **Arm (f) `SuffixReplay` `96 tok` (`tail_salient`)** | **`+0.2180`** | **`+0.0830`** | **`+0.1450`** | `+0.4169` | **`+0.0737`** | **`100.0%`** | **`+2.91 KB` (`211,000×` smaller)** |
| Arm (f) `SuffixReplay` `128 tok` (`head_tail`) | `+0.2445` | `+0.1368` | `+0.1492` | `+0.4331` | `+0.1420` | `97.5%` | `+2.91 KB` |
| **Arm (f) `SuffixReplay` `256 tok` (`tail_salient`)** | **`+0.2104` (BEST)** | **`+0.0619`** | **`+0.1269`** | `+0.4171` | `+0.1562` | `97.5%` | **`+2.91 KB` (`3,724,320 B` total)** |

- **Two Proven Findings:**
  1. **Causal Proof of `Arm (e)` Dead-Zone Denoising:** `bf16 + deadzone_rel=0.004` reduced the NLL gap by **`-0.2723` nats** (`+0.7106 -> +0.4383`), matching `int8` (`+0.4229`), whereas `svd_rank=16` (`+0.6601`) and `normalize_weights` (`+0.5665`) failed to close the gap — proving noise-floor pruning (`Stable GDN-2`, `arXiv:2611.34051`) caused `int8`'s improvement rather than low-rank compression or convex weight normalization.
  2. **`Arm (f) SuffixReplay` (`arXiv:2609.33477`) Supersedes Dense State Merging:** Cuts paired same-run overall gap by **`-52.3%`** (`+0.4413 -> +0.2104`), cuts paired `codebase_qa` by **`-87.8%`** (`+0.5086 -> +0.0619`, near `GREEN <= 0.050`), resolves `contradictory_update` (`+0.6444 -> +0.1269`) via exact chronological non-commutative erasure ($\Phi_2 S_1 + S_2$) after filtering superseded sessions, and adds only **`+2.91 KB`** (`2,976 B`, `211,134×` smaller than `614,400 KB` dense `GDN-2` state merging; `8.85 s` warm / `11.71 s` cold across 20 short `K0` probes vs. `3.64 s` warm / `44.94 s` cold full prefill, avoiding $O(L_{\text{hist}})$ full-history prefill at production session lengths). Remaining path to full `GREEN (<= 0.050)` on `multi_hop`: hybrid cold-`GDN-2` / `SuffixReplay`-aware KL calibration + trainable `KVLink` boundary tokens.

### 2.3 Live `Qwen3.6-35B-A3B` Anti-Collapse Continual Learning Benchmark (`d1_lora` vs. `MoE-Engram + SMF + GUARD G4`)
Architecture: [DESIGN_MOE_ENGRAM_ANTI_COLLAPSE.md](./DESIGN_MOE_ENGRAM_ANTI_COLLAPSE.md) · Code: [engram.py](../src/qloop/memory/engram.py), [guard_outer.py](../src/qloop/memory/guard_outer.py) · Configs: [s2_2_d1_lora_control.yaml](../configs/stages/s2_2_d1_lora_control.yaml), [s2_3_d1_moe_engram_control.yaml](../configs/stages/s2_3_d1_moe_engram_control.yaml) · Raw logs: `runs/option_a_v3_upgrades/live_35b_engram_vs_lora.json` & `.md`.

- **Cryptographic Integrity:** `frozen_experts_sha256` = `e583b63192298dda97c970d70564cac5b00524f9b45a60f418a9fbdebcc4cfaf` verified identical before and after both arms (`frozen_experts_intact = true`); `baseline_general_nll = 1.500165` (`8` math/code/science probes).

| Metric (`5`-Task Sequential Fact Stream on Frozen `35B` NVFP4 MoE) | Pure Dense `d1_lora` (`rank=46`) | Sparse `MoE-Engram` (`SMF` + Shield 6) | Sparse `MoE-Engram` (`SMF + WISE @ 0.85`) |
| :--- | :---: | :---: | :---: |
| Trainable / Active Params (`d=1`) | `18,087,936` / `18,087,936` | `25,579,628` / **`3,735,654` (`4.84×` smaller)** | `25,579,628` / `3,735,654` |
| Wall-Clock Time (`40` continual steps + evals) | `110.55 s` | **`93.38 s` (`15.5%` faster)** | `93.38 s` |
| Step-0 Exact Logit Diff | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| Task-1 Acquired NLL → Final NLL (after T2–T5) | `0.4745 → 1.1939` | `1.5994 → 1.6934` | `1.5994 → 3.0155` |
| **Task-1 Forgetting Delta** *(lower is better)* | **`+0.7194` nats** | **`+0.0940` nats (`7.65×` less forgetting)** | *(gated off; see note)* |
| **General Rel RMS Drift Trajectory (T1→T5)** | `15.47% → 28.06% → 38.84% → 42.71% →` **`46.29%`** | `18.23% → 19.92% → 21.87% → 21.97% →` **`24.30%`** | **`0.0000%`** |
| **General NLL Drift (`Δ NLL_gen`, 8 probes)** | **`+0.05207`** | **`+0.02908` (`1.79×` lower)** | **`+0.000000`** |
| **`GUARD G4` `Soft-HURT` Rejection Rollback Diff** | N/A | **`0.00e+00`** (`rolled_back=True`) | **`0.00e+00`** |
| Peak VRAM (`96 GB GDDR7 ECC`) | `65.21 GiB` | `65.52 GiB` | `65.52 GiB` |

- **Empirical Takeaway & Engineering Calibration Lesson:**
  - Directly replicates `SMF` (`arXiv:2510.15103`) and `LoRA vs. N-gram` (`arXiv:2610.14921`) at 35B scale: dense `d1_lora` compounds representation drift monotonically across sequential tasks (`15.47% -> 46.29%`) and forgets **`7.65×`** faster (`+0.7194` vs. `+0.0940` nats), whereas sparse `MoE-Engram + SMF` plateaus near `~22–24%`, runs **`15.5%`** faster (`93.38 s` vs. `110.55 s`), and exhibits **`0.00e+00`** transactional rollback under `GUARD G4`.
  - **Honest `WISE` Calibration Rule:** Never register a single whole-document mean hidden vector with `scope_threshold=0.85` — individual target-task tokens fall below `0.85` cosine similarity to the document mean, gating Task-1 retrieval back to baseline (`3.0155` vs. baseline `3.015471`). Always register **per-entity / k-means token-cluster prototypes** with `scope_threshold ∈ [0.45, 0.60]`.

### 2.4 Option A `GUARD G1–G3` + `SI-RSI` RL Findings (`s4_opt_a_d1_rl` v1 & v2)
Code: [rl.py](../src/qloop/train/rl.py) · Configs: [s4_opt_a_d1_rl.yaml](../configs/stages/s4_opt_a_d1_rl.yaml), [s4_opt_a_d1_rl_v3.yaml](../configs/stages/s4_opt_a_d1_rl_v3.yaml) · Raw logs: `runs/option_a_k0_rl/s4_opt_a_d1_rl/metrics.jsonl`, `runs/option_a_k0_rl/s4_opt_a_d1_rl_v2/metrics.jsonl`, `runs/option_a_k0_rl/s4_opt_a_d1_rl_v2/gate/step_0000010/soft_hurt_diff.json`.

- **v1 (unanchored, `kl_coef=0.0`, `lsa_kl` active):** `SI-RSI` `slap_neg` cut `sirsi/loop_degen_rate` **`3×–6×`** (`37.5%–50.0% -> 6.25%–12.5%`), but unanchored drift drove `global_grad_norm` to `5.12–11.09` and dropped `AIME` `23.33% -> 13.33%` and `GPQA` `42.00% -> 38.00%`; `GUARD G1` rejected cleanly at Step 15 (`gate/score = 0.2567`, `gate/soft_hurt = -0.19`).
- **v2 (KL-anchored `kl_coef=0.02`, `lsa_kl=0.0`, `0.1×` calibrated adapter LR):** `loss/kl` remained `0.00053–0.00096` (`0.00057` at Step 1), `global_grad_norm` dropped from v1's `5.12–11.09` to `1.97` (Step 1) → `1.48` (Step 10), `gdn2/adapter_norm` moved only `2.23e-7` (`1.47308527–1.47308549`), and `lsa/last_recall` / `lsa/min_head_recall` held at `1.0` across every layer. At Step 10 Gate B (`soft_hurt_diff.json`):
  - Held **`AIME 2026 = 7/30 (23.33%)`** (`+2` newly helped `{#7, #16}`, `-2` newly hurt `{#6, #27}`), while math-only prompts (`100% DAPO-Math-17k`) left `GPQA Diamond` unanchored (`21/50 = 42.00% -> 17/50 = 34.00%`, `+3` helped, `-7` hurt; overall `5` helped, `9` hurt, `hurt_frac = 0.1125`, `soft_hurt = -0.1433`, `ok_bench = false`, `ok_len = true`).
  - Verified **LIVE transactional rollback `"rolled back to step_0000000"` + `APOLLOAdamW` seed-preserving reset** on Blackwell with zero crashes.
- **RL Rule for Future `Stage U2` / `s4_v3`:** Always use merged `adv_norm: mean` (`Dr. GRPO`, `arXiv:2503.20783`) + `is_mode: gspo` (`arXiv:2507.18071`) + **multi-domain KL anchor / mixed prompts (Math + Science/Code)**, OR restrict RL updates to **sparse `MoE-Engram` / `d=2`-only `loop_adapters`** (where frozen `d=1` serves as a zero-VRAM KL reference).

---

## 3. Option B (`option_b_loop64`, `s2_v3_loop64_mhc@500`) Verified Ledger & Live Status

Config: [s2_v3_loop64_mhc.yaml](../configs/stages/s2_v3_loop64_mhc.yaml) · Raw logs: `runs/option_b_loop64/s2v2_d2_baseline/sprint2_reasoning.md`, `runs/option_b_loop64/s2_v3_metrics.jsonl`, `runs/option_b_loop64/s2v3_audit_8k_128k.md`, `runs/option_b_loop64/s2v3_audit_512k_1m.md`, `runs/option_b_loop64/s2v3_reasoning/arms/s2_v3_loop64_mhc/aime_2026/summary.json`.

### 3.1 Pre-Fix `s2_v2_joint_bptt@600` `d=2` (`64L`) Baseline (Completed)
- `AIME 2026`: **`5/30 (16.67%)`** (`80.00%` trunc, `1,964.1` mean tok, `7,493.98 s`, `25.089 GiB`).
- `GPQA Diamond`: **`19/50 (38.00%)`** (`68.00%` trunc, `941.0` mean tok, `5,878.47 s`, `25.099 GiB`).
- **Combined:** **`24/80 (30.00%)`** (confirmed the V-shaped `d=2` dip vs. `d=1` `33.75%` and `d=3` `32.50%`).

### 3.2 `s2_v3_loop64_mhc@500` (`500/500`, Fixed `mHC` `M1–M4`, `w_anchor = 0.20`, `|α_2| = 0.0155`)
Training finished cleanly at `500/500` (`65,536,000` tokens seen, `36.06 GiB` peak VRAM, `eval/loss_d2 = 1.05692 < eval/loss_d1 = 1.05804`).

- **Leak-Free `4K` Holdout (`s2v3_audit_8k_128k.md`, `repeats=3`, `0/5` overlap):**
  - `d=2` (`0.83100 ± 0.00023`, `PPL = 2.296`) **strictly beats `d=1`** (`0.83482 ± 0.00013`, gain `+0.00382`, **`z = +20.46, >3σ`**), and beats Stock (`0.91874 ± 0.00014`, `PPL = 2.506`) by `+0.08774` NLL (`z = +456.45`, **`-8.40%` PPL**, **`PASS`**).
- **Unseen `wikitext-103` `4K` OOD (`s2v3_audit_8k_128k.md`, `repeats=3`):**
  - `d=2` (`1.69829 ± 0.00021`, `PPL = 5.465`) beats Stock (`1.71273 ± 0.00061`, `PPL = 5.544`) by `+0.01444` NLL (`z = +31.80`, `-1.43%` PPL, **`PASS`**), while `d=1` (`1.69271 ± 0.00024`) edges `d=2` (`-0.00558`, `z = -25.08`) due to `|α_2| = 0.0155` saddle inertia.
- **Zero-Training Causal Ablation (`S2.3`, `d=2`, `sha256 = 8197624f8e5869a9`, all restorations `PASS`):**
  - `full = 0.83090 ± 0.00007`; `no_gdn2 = 0.88363` (`+0.05274`, `z = +996.33`, **`KEEP_CRITICAL`**); `no_neg_eigval = 0.83110` (`+0.00020`, `z = +3.78`, **`KEEP_CRITICAL`**); `lsa_sparse = 0.83106` (`+0.00017`, `recall = 0.7995`, **`KEEP_CRITICAL`**); `lsa_dense = 0.83151` (`+0.00061`, `z = +3.56`).
- **`8K → 1M` Long-Context Multi-Needle RULER (`d=2`, `FP8 SharedKV`, `0` NaNs):**

| Context Length | Dense NLL | Sparse `D-LSA` NLL | Sparse−Dense Gap | RULER EM (`s2_v3` `d=2`) | Stock RULER EM (`d=1`) | `GDN-2 max_l2` | `GDN-2 max_abs` | NaNs |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8K` (`8,192`) | `0.08448` | `0.08598` | `+0.00149` | **`4/4 (100.0%)`** | `1/4 (25.0%)` | `190.774` | `29.230` | `0` |
| `64K` (`65,536`) | `0.01140` | `0.01296` | `+0.00156` | **`4/4 (100.0%)`** | `1/4 (25.0%)` | `196.242` | `28.548` | `0` |
| `128K` (`131,072`) | `0.00577` | `0.00669` | `+0.00092` | **`4/4 (100.0%)`** | `1/4 (25.0%)` | `196.560` | `29.164` | `0` |
| `512K` (`524,288`) | *(skipped)* | **`0.00660`** | — | **`4/4 (100.0%)`** | — | `196.297` | `28.330` | `0` |
| `1M` (`1,048,576`) | *(skipped)* | **`0.01320`** | — | **`4/4 (100.0%)`** | — | `196.821` | `29.000` | `0` |
| **Aggregate (`8K → 1M`)** | — | — | — | **`20/20 (100.0%)`** | `3/12 (25.0%)` | **`190.8 → 196.8` (flat)** | `28.3 → 29.2` | **`0`** |

- **`AIME 2026` Complete `d=1` vs. `d=2` (`aime_2026/summary.json`, `weights: f2f05d48470c31f32e1cdda7`, greedy `2048` tok):**
  - **`d=1 (40L)`: `10/30 (33.33%)`** (`60.0%` trunc, `1,758.3` mean tok, `3,894.21 s`) — **ALL-TIME RECORD** (`+20.0 pts` vs. Stock `13.33%`, `+10.0 pts` vs. Option A `s3_opt_a@300` `23.33%`; solved `{1, 3, 4, 5, 6, 8, 16, 19, 21, 24}`).
  - **`d=2 (64L)`: `8/30 (26.67%)`** (`60.0%` trunc, `1,734.3` mean tok, `6,487.75 s`) — **`+10.0 pts` vs. pre-fix `s2_v2@600 d=2`** (`16.67%`), beats `88L d=3` (`23.33%`), and solves **2 extra hard items (`#7`, `#20`) missed by `d=1`** (solved `{1, 3, 6, 7, 8, 16, 20, 21}`; Oracle Union `d=1 ∪ d=2` = **`12/30 = 40.00%`**).
- **`GPQA Diamond` (`d=1` & `d=2`):** **`[IN PROGRESS — Option B Phase 4 running]`**.

---

## 4. Exact Post-Option-B Decision Matrix & Option A+B Fusion Playbook

> **CRITICAL ENGINEERING RULE:** **DO NOT TIES/DARE linear-merge** `s2_v3_loop64_mhc@500` and `s3_opt_a@300` (their shared `self_attn` / `gdn2` / `lsa` / `norms` weights conflict). Instead, execute the **Frozen-`d=1` Sequential Unified Architecture** already implemented on `main` (coupled with the `stack.py` `shared_expert` restore-hash fix).

### Step 1 — Select the Single Winning Frozen `40L d=1` Base Once Option B `GPQA Diamond` Lands

| Option B `s2_v3@500` `GPQA Diamond` (`d=1`) Outcome | Recommended Single Unified Frozen-`d=1` Base | Rationale |
| :--- | :--- | :--- |
| **`GPQA >= 40%` (`>= 20/50`, Combined `>= 30/80 = 37.5%`)** | **`s2_v3_loop64_mhc@500`** *(optional lightweight 50–100 step `SuffixReplay`-aware Block-Attn polish if `K0` check warrants)* | Strictly dominates Option A (`+10 pts` AIME, `20/20` `8K–1M` RULER, `>= 37.5%` Combined). |
| **`GPQA < 38%` (`< 19/50`)** | Run `K0 SuffixReplay` on `s2_v3@500` AND compare against `s3_opt_a@300` (`28/80 = 35.00%`, `K0 +0.2104`), or run lightweight `100`-step `SuffixReplay` Block-Attn + science-mix calibration starting from `s2_v3@500` | Preserves `s2_v3`'s `33.33%` AIME surge while lifting `GPQA` and `K0` simultaneously. |

### Step 2 — Run Unified **Stage U1** (`s2_v4_opt_ab_loop_unlock.yaml`) on the Winning Frozen-`d=1` Base (`~2.5 h` Blackwell)
Config: [s2_v4_opt_ab_loop_unlock.yaml](../configs/stages/s2_v4_opt_ab_loop_unlock.yaml) · Code: [stack.py](../src/qloop/train/stack.py), [loop.py](../src/qloop/model/loop.py).

- Requires the `stack.py` restore-hash fix (`sha256_frozen_experts(include_shared=False)` strictly verifying the `256` NVFP4 routed experts during `restore_checkpoint()`, then refreshing the full frozen baseline digest once prior-stage `shared_expert.*` weights are loaded).
- Freezes `100%` of `d=1` (`0.00%` regression guarantee) and trains ONLY `loop_adapters` (`250–500` steps) with:
  - Direct-`h_2` Coda Supervision (`0.25 -> 0.0` cosine, breaking the `67×` saddle),
  - `gate_mode: softplus_floor` (`0.05 -> 0.02`) + `no_decay_patterns` (`wd=0.0` on `loop_adapters.gates`),
  - `surprisal_weight_from_d1: true` (`[0.25, 4.0]`).
- **Acceptance Gate:** `|α_2| >= 0.12` AND `eval/loss_d2 < eval/loss_d1` on BOTH Holdout AND OOD AND `d=2` AIME + GPQA strictly beats `d=1` (`> 33.33%` AIME).

### Step 3 — Mount Sparse **`MoE-Engram`** (`blackwell_sparse` / `lora_matched` + `SMF` + Cluster-`WISE` + `GUARD G4`) & Run **Stage U2** (`d=2`-Only Verifiable RL)
Configs: [s2_3_d1_moe_engram_control.yaml](../configs/stages/s2_3_d1_moe_engram_control.yaml), [s4_opt_a_d1_rl_v3.yaml](../configs/stages/s4_opt_a_d1_rl_v3.yaml) · Code: [engram.py](../src/qloop/memory/engram.py), [guard_outer.py](../src/qloop/memory/guard_outer.py), [rl.py](../src/qloop/train/rl.py).

- **Content / Long-Term Memory (`L2 -> L3 -> L4`):** `KV-Mem + SuffixReplay (256 tail_salient)` $\to$ `NullSpace ESM (<= 500–1,000 keys/shard)` $\to$ `AnchoredMoEEngramBank` (`SMF` TF-IDF masking + `EngramEdit` freq reg + per-entity / k-means cluster-centroid `WISE` `@ 0.45–0.60` + `GUARD G4` `graduate_to_engram` transactional rollback).
- **Skill / Depth Policy (`Stage U2`):** Freeze `d=1` (`0`-VRAM KL ref), train ONLY `loop_adapters` (and/or sparse `MoE-Engram` slots) via [s4_opt_a_d1_rl_v3.yaml](../configs/stages/s4_opt_a_d1_rl_v3.yaml) (`adv_norm: mean` `Dr. GRPO` + `is_mode: gspo` + mixed Math + Science prompts + `GUARD G1–G3`).
- **Serving (`Stage U3`):** Single unified checkpoint supporting `--depth 1` (fast `40L`), `LoopSpec` / `Floodgates` (`d=1` draft + `d=2` parallel verify over `SharedKVView`), and entropy-gated selective depth.

### Step 4 — Final Bilingual Documentation Closeout (`v2.2`)
- Once Option B `GPQA Diamond` (`d=1` & `d=2`) completes, update [EXPERIMENT_REPORT.md](./EXPERIMENT_REPORT.md), [EXPERIMENT_REPORT_ZH.md](./EXPERIMENT_REPORT_ZH.md), [MIDWAY_REVIEW_AND_ACTION_PLAN.md](./MIDWAY_REVIEW_AND_ACTION_PLAN.md), [MIDWAY_REVIEW_AND_ACTION_PLAN_ZH.md](./MIDWAY_REVIEW_AND_ACTION_PLAN_ZH.md), and [README.md](../README.md) with all Option A + Option B + `SuffixReplay` + live `35B MoE-Engram` numbers.
- Fix the 4 minor §8 citations in [RESEARCH_ESSAY.md](./RESEARCH_ESSAY.md) (`2607.16051`, `2610.23036`, `2610.00673`, `ETD 2510.07358` vs. `Ouro 2510.25741`) plus `[14]` attribution in [MIDWAY_REVIEW_AND_ACTION_PLAN.md](./MIDWAY_REVIEW_AND_ACTION_PLAN.md) and [MIDWAY_REVIEW_AND_ACTION_PLAN_ZH.md](./MIDWAY_REVIEW_AND_ACTION_PLAN_ZH.md).
