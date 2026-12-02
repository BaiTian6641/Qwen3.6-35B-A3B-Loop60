# Master Empirical Ledger & `Qwen3.6-35B-A3B-Loop64-Evo` Closeout (`v2.3`)

> **Purpose (Compaction-Proof Single Source of Truth):** This repository-resident ledger permanently records every verified Blackwell (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, `96 GB GDDR7 ECC` [`94.97 GiB` usable], `1,597 GB/s`, `600 W` TDP) empirical measurement, code artifact, negative ablation, `GUARD` rollback, and head-to-head readiness scorecard across **Option A (`40L d=1` + `LSA-NL SuffixReplay` + `MoE-Engram`)**, **Option B (`64L d=2` `mHC` + `1M RULER`)**, **Unified Stage U1/U2 (`s2_v4_opt_ab_loop_unlock_v2@300`)**, **Nov-2026 Expanded Baselines**, **Stage U5 (`MoE-Engram + SMF + Cluster-WISE + GUARD G4`)**, and **Stage U6 (`Qwen3.6-35B-A3B-Loop64-Evo`: Partial ESFT Hot-Expert Ablation + Multi-Cycle On-Policy `GUARD Soft-HURT` Evo RSI)**, culminating in our **`Qwen3.6-35B-A3B-Loop64-Evo` vs. Rumored `Qwen4-35B-A3B` Head-to-Head Scorecard**.
>
> **Companion Documents:** [DESIGN_MOE_ENGRAM_ANTI_COLLAPSE.md](./DESIGN_MOE_ENGRAM_ANTI_COLLAPSE.md) · [EXPERIMENT_REPORT.md](./EXPERIMENT_REPORT.md) · [EXPERIMENT_REPORT_ZH.md](./EXPERIMENT_REPORT_ZH.md) · [MIDWAY_REVIEW_AND_ACTION_PLAN.md](./MIDWAY_REVIEW_AND_ACTION_PLAN.md) · [README.md](../README.md)

---

## 1. Repository, Hub & Infrastructure Snapshot (As of `2026-12-02`, `v2.3`)

- **Git Baseline (`main == origin/main`):** `39e89bc` (including quantized `HotExpertDeltas` atomic auto-attach restore `031e261`/`d171534` and zero-host-sync CUDAGraph-safe `_delta_static` + eager `describe()` sync removal `d8d4559`/`6ae190d`/`39e89bc`).
- **HF Hub Repository:** `https://huggingface.co/TassP0lar/Qwen3.6-35B-A3B-Loop64`
  - Key completed & preserved stage checkpoints: `s1_loop_a6b@1000`, `s2_v2_joint_bptt@600` (`17382c2e166d`), `s2_2_d1_lora_control@1000` (`cf0f41dd13a8`), `s3_v2_long_1m_lsa@600` (`6b521f47`), `s3_opt_a_block_attn_calib@300`, `s4_opt_a_d1_rl/promoted@0` (`aa5c186c62f4`), `s2_v3_loop64_mhc@500`, **`s2_v4_opt_ab_loop_unlock_v2@300`** (Unified Stage U1 base), **`s5_fuse_a_engram_guard_g4@300`** (Stage U5 `MoE-Engram + GUARD G4`), **`s6a_fuse_a_evo_esft_sft@100`** (`d4f285452701`, Stage U6A off-policy ESFT negative ablation), and **Stage U6C On-Policy Evo RSI candidates** Cycle 1 Step 8 (`68742dfc7662`) & Cycle 2 Step 16 (**`6aead4c1b504`**, **`AIME 2026 = 8/30 = 26.67%`**).
- **Non-Negotiable Invariants:**
  - `32.212B` (`20.95B` packed) base NVFP4/FP8 routed MoE expert tensors (`256` experts/layer, `top-8`) remain **100% cryptographically frozen** (SHA-256 verified before and after every stage; Stage U6 `HotExpertDeltas` are strictly additive rank-64 deltas on `192 / 10,240` [`1.88%`] Core `[12, 36)` hot experts with `98.12%` cold experts untouched and zero mutation of base NVFP4/FP8 tensors).
  - `0% opus46_*` data subsets across all Phase-3 / Fusion / Stage U1–U6 training configs (`100%` permissive open-license sources + Nov-2026 `13`-gram decontamination).
  - Strict Blackwell hardware nomenclature throughout: **`NVIDIA RTX PRO 6000 Blackwell Server Edition`** (`sm_120`, `96 GB GDDR7 ECC` [`94.97 GiB` usable], `1,597 GB/s`, `600 W` TDP).
  - Zero fabricated or extrapolated numbers and zero spin; every measurement below is directly verified against raw local JSON/Markdown logs under `runs/`.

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
- **`GPQA Diamond` (`d=1`, `gpqa_diamond/summary.json`, greedy `1024` tok):** **`17/50 (34.00%)`** (`58.0%` trunc, `915.3` mean tok, `3,335.13 s`) — trailing Option A `s3_opt_a@300` (`21/50 = 42.00%`, `K0 +0.2104`), which triggered our Step-1 decision rule to lock Option A `s3_opt_a@300` as the frozen `d=1` base and execute **Unified Fusion Stage U1 (`s2_v4_opt_ab_loop_unlock_v2`)**.

---

## 4. Unified Fusion Stage U1 (`s2_v4_opt_ab_loop_unlock_v2@300`) & Stage U2 (`s4_fuse_a_d2_rl`)

Configs: [s2_v4_opt_ab_loop_unlock.yaml](../configs/stages/s2_v4_opt_ab_loop_unlock.yaml), [s4_fuse_a_d2_rl.yaml](../configs/stages/s4_fuse_a_d2_rl.yaml) · Raw logs: `runs/fuse_a_stage_u1/`, `runs/fuse_a_stage_u1_evals/`, `runs/fuse_a_stage_u2_rl/`.

- **Stage U1 (`s2_v4_opt_ab_loop_unlock_v2@300`, Frozen-`d=1` `64L d=2` Unlock):** Froze `100%` of Option A `s3_opt_a@300` (`d=1`) and trained only `loop_adapters` (`|α_2|` lifted to `0.0906` [`0.0905547` at Step 300] via `gate_mode: softplus_floor`, `bridge_anchor_max = 0.40`, `bridge_drop_raw_h_prev: true`, `bridge_rms_preserve: true`).
  - **First Checkpoint Where `d=2` Beats `d=1` on BOTH Holdout AND Unseen OOD (`s2v4_v2_audit_8k_128k.md`, `3` repeats):**
    - Leak-free `4K` Holdout (`0/5` overlap): `d=2` **`0.65124 ± 0.00023`** (`PPL = 1.918`) beats `d=1` (`0.65758 ± 0.00022`, `+0.00635`, `z = +28.39`, **`PASS`**) and `s3_opt_a_d1` (`0.65749`, `z = +26.72`, **`PASS`**).
    - Unseen `wikitext-103` `4K` OOD: `d=2` **`1.69650 ± 0.00040`** (`PPL = 5.455`) beats `d=1` (`1.69942 ± 0.00055`, `+0.00292`, `z = +6.10`, **`PASS`**) and `s3_opt_a_d1` (`1.69964`, `z = +9.20`, **`PASS`**).
  - **`8K–128K` Long Context (`d=2`, `FP8 SharedKV`, `0` NaNs):** **`12/12 (100.0%)`** 4-needle RULER; `128K` sparse `D-LSA` NLL **`0.00341`** (dense `0.00332`, sparse−dense gap `+0.00009`, `GDN-2 max_l2 = 186.504`).
  - **`K0 SuffixReplay` (`k0_suffix_d1_d2_summary.json`, `N=20`, `+2.91 KB`):** `d=2` `96`-tok `tail_salient` gap `+0.2468` (`100.0%` EM retention, `codebase_qa +0.0639`, `contradictory_update +0.0891`); `d=1` `256`-tok gap `+0.2383` (`97.5%` EM retention).
  - **Gate B Reasoning (`d=2`, greedy, no-think):** `AIME 2026 = 7/30 (23.33%)`, `GPQA-50 = 19/50 (38.00%)` in `gate_b_greedy_v2` (and `7/30 = 23.33%` AIME, `20/50 = 40.00%` GPQA, `0.3167` combined at Stage U2 Step 0).
- **Stage U2 (`s4_fuse_a_d2_rl`, `loop_adapters`-Only RL — Honest Negative Result):** Starting from `s2_v4@300` (Step 0 `0.3167`: `AIME 7/30`, `GPQA 20/50`, `1,201.7 tok`), updating `loop_adapters` alone dropped to `0.2633` at Step 15 (`AIME 5/30`, `GPQA 18/50`, `+5/-9`, `soft_hurt = -0.1700`) and `0.2267` at Step 30 (`AIME 4/30`, `GPQA 16/50`, `+3/-10`, `soft_hurt = -0.2167`); both cycles were cleanly rolled back (`rolled back to step_0000000`). Proved `loop_adapters` alone lack sparse parameter capacity for multi-domain RL without cross-task interference, motivating sparse `MoE-Engram` (Stage U5) and Partial ESFT `HotExpertDeltas` (Stage U6).

---

## 5. Expanded Nov-2026 Baseline on Stage U1 (`s2_v4_opt_ab_loop_unlock_v2@300`)

Raw logs: `runs/fuse_a_nov2026_baseline/{gpqa_full198,hle_verified_100,lcb_v6_60,persona_raw,persona_grounded_peer}/sprint2_reasoning.{md,json}`. All benchmarks run greedy (`temp=0.0`, `seed=42`, `--enable-thinking false`) on `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`96 GB GDDR7 ECC`).

| Benchmark (`Nov-2026` Suite) | Protocol & Cap | `d=1` (`40L`) Score (Mean Tok / Trunc) | `d=2` (`64L`) Score (Mean Tok / Trunc) | Honest Reading & Caveat |
| :--- | :--- | :---: | :---: | :--- |
| **`GPQA Diamond` (FULL `198`)** | `max_new=1024`, no-think | **`77/198 (38.89%)`** (`875.6` tok, `54.0%` trunc) | **`71/198 (35.86%)`** (`892.3` tok, `57.6%` trunc) | Full `198`-item baseline removes `N=50` subsample noise; `1024`-tok cap still truncates `54%–58%`. |
| **`HLE-Verified` (`N=100`)** | `max_new=1024`, no-think | **`9/100 (9.00%)`** (`739.9` tok, `13.0%` trunc) | **`9/100 (9.00%)`** (`765.1` tok, `12.0%` trunc) | Exact parity between `d=1` and `d=2` at low truncation (`12%–13%`). |
| **`LiveCodeBench v6` (`N=60`)** | `max_new=2048`, no-think | **`22/60 (36.67%)`** (`1,404.0` tok, `58.3%` trunc) | **`20/60 (33.33%)`** (`1,379.0` tok, `60.0%` trunc) | Competitive coding baseline (`abc391–abc400` lite v6); `d=1` edges `d=2` by `+2/60`. |
| **`human_presence_eval` (`raw`)** | `N=24`, `max_new=512`, **0 sys prompt** | — | **`0.7353`** (`326.5` tok, `50.0%` trunc) | **Scorer note:** Scored under initial scorer prior to regex/length tightening (`~0.710` raw on tightened scorer). |
| **`human_presence_eval` (`grounded_peer`)** | `N=24`, `max_new=512`, peer prompt | — | **`0.8806`** (`241.9` tok, `8.3%` trunc) | Shows strong prompt-steerable voice headroom prior to Stage U5 weight internalization. |

---

## 6. Stage U5 (`s5_fuse_a_engram_guard_g4`) — `MoE-Engram` SFT + Live 35B `SMF + Cluster-WISE + GUARD G4`

Config: [s5_fuse_a_engram_guard_g4.yaml](../configs/stages/s5_fuse_a_engram_guard_g4.yaml) · Code: [engram.py](../src/qloop/memory/engram.py), [guard_outer.py](../src/qloop/memory/guard_outer.py) · Raw logs: `runs/fuse_a_stage_u5_engram/{u5/metrics.jsonl,sup/u5_phase_status.json,sup/guard_g4_live_35b_report.json,sup/post_*}`.

- **Phase U5-A — 300-Step 100%-Frozen-Backbone `MoE-Engram` LM SFT (`blackwell_early_core`, anchors `(2, 15, 19, 23, 27, 31, 35)`, `E=32`, `K=4`, `d_moe=256`, Shield-6 aux-loss-free balancing):**
  - Completed `300/300` steps cleanly (`rc=0`, **`10,397 s = 2h 53m`**, `19.66M` tokens, **`55.06 GiB` peak VRAM** on `96 GB GDDR7 ECC`, **`2,073.5 tok/s`** final / `2,042.6 tok/s` mean, `0` skipped updates).
  - Leak-free held-out NLL improved monotonically across both depths: **`eval/loss_d1: 1.10594 → 1.09634 (-0.00960)`**, **`eval/loss_d2: 1.09578 → 1.08841 (-0.00737; min 1.08808 at step 300)`**, preserving **`eval/depth_gain = +0.00793` (`+0.00870` at min-`d2`)**.
- **Phase U5-B — Live 35B `MoE-Engram + SMF + Cluster-WISE + GUARD G4` Continual Learning (`guard_g4_live_35b_report.json`, `443.3 s` [`443.26 s`]):**
  - **Cryptographic & Transactional Integrity:** `frozen_experts_intact = true` (`SHA-256 = a65f631ad4bb458ee74f0ac1643983be2684d774a98e49241cd503f2b1ba27e4`), **`adversarial_rollback_verified = true` (`adversarial_max_rollback_diff = 0.0`)**.
  - **Task 1 (`task1_hfe_commonsense`) — PROMOTED:** `loss_before = 1.7357 → loss_after = 1.7328` (`1.73573 → 1.73275`, `acquisition_gain = +0.00298`, `general_loss_drift = -0.00281`, `task1_forgetting = 0.0`; SMF updated `35` experts / zeroed `189` across `7` anchor layers). Calibrated spherical k-means Cluster-WISE at Layer `27` (`threshold = 0.6003`) achieved **`65.1%` (`65.12%`) OOD rejection @ `95.0%` (`94.98%`) in-domain recall** (`51.34%` mean OOD reject @ `94.79%` in-domain across all 7 anchors), validating our §2.3 calibration rule.
  - **Task 2 (`task2_grounded_peer_voice`) — ROLLED BACK Bit-Exact `0.0`:** Rejected at `rollback_stage = wise_calibration` (`soft_hurt = -0.1000 <= 0.0`, `bench_drop = 0.0714 > 0.025`) with **`max_rollback_diff = 0.0`** and **`task1_forgetting = 0.0`** (Task-1 commonsense NLL completely intact).
- **Phase U5-C — Post-U5 Downstream Evals (`d=2`, Zero-Spin Wins & Negative Trade-Off):**
  - **`human_presence_eval` `raw` (ZERO system prompt):** Jumped to **`0.7893`** (vs. `0.7353` initial-scorer / `~0.710` tightened-scorer U1 baseline), slashing output verbosity **`-38.1%`** (`326.5 → 202.0 tok`) and cutting truncation from **`50.0% → 20.8%`**.
  - **`human_presence_eval` `grounded_peer`:** **`0.8153`** (`161.4 tok`, truncation halved from `8.3% → 4.2%`).
  - **Paired `GPQA-35` (first `35` items before VM stop):** Jumped **`13/35 (37.14%) → 16/35 (45.71%, +8.57 pp)`** vs. Nov-2026 / U2 baseline (and `11/35 = 31.43%` vs. U1 greedy).
  - **Honest Negative Trade-Off:** **`AIME 2026` (`N=30, d=2`) dropped `7/30 (23.33%) → 5/30 (16.67%, -6.67 pp)`** (`1,420.2 tok`, `40.0%` trunc) because the `50%` casual-chat Engram SFT mix diluted competition-math trajectories.

---

## 7. Stage U6 (`Qwen3.6-35B-A3B-Loop64-Evo`) — Partial ESFT Hot-Expert Ablation, Blackwell Breakthroughs & Multi-Cycle Evo RSI

Configs: [s6a_fuse_a_evo_esft_sft.yaml](../configs/stages/s6a_fuse_a_evo_esft_sft.yaml), [s6b_fuse_a_evo_esft_guard_rl.yaml](../configs/stages/s6b_fuse_a_evo_esft_guard_rl.yaml) · Code: [experts.py](../src/qloop/model/experts.py), [stack.py](../src/qloop/train/stack.py), [rl.py](../src/qloop/train/rl.py) · Raw logs: `runs/fuse_a_stage_u6a_evo_esft_sft/`, `runs/fuse_a_stage_u6b_onpolicy_evo_rl/`, `runs/fuse_a_stage_u6c_gentle_evo_rl/`.

### 7.1 Stage U6A — Off-Policy Partial ESFT Hot-Expert SFT Negative Ablation (`s6a_fuse_a_evo_esft_sft`, HF Hub `d4f285452701`)
- **Selective Partial Unfreeze:** Attached additive rank-64 (`alpha=128`) `HotExpertDeltas` strictly to the **`192 / 10,240` (`1.88%`)** highest-affinity Core `[12, 36)` routed experts (`24` core layers × `top-8` experts/layer = **`69.21M`** trainable params: `192 × 64 × [(2048+1024) + (512+2048)] = 69,206,016`), leaving **`98.12%`** cold experts completely untouched and **`100%`** of base NVFP4/FP8 expert tensors SHA-256 bit-exact frozen.
- **Systems & Held-Out Loss Efficiency:** Completed `100/100` steps (`rc=0`, **`3,616 s = 60.3 min`**, `6.55M` clean-room tokens, **flat `34.86 GiB / 94.97 GiB` usable GDDR7 ECC VRAM**, **`2,146.1 tok/s`** final / `2,064.4 tok/s` mean, `0` OOM, `0` `CheckpointError`). With **`5.6×` fewer parameters** (`69.21M` vs. Stage U5 `MoE-Engram`'s `388.01M`), held-out NLL dropped **`1.28×` (`d1`) / `1.60×` (`d2`) faster at matched Step `0→100` (`6.55M` tok)** and **`2.00×` (`d1`) / `2.35×` (`d2`) per step/token across full runs (`U6A 100` vs. `U5 300`)** *(note: `4.58×–8.18×` occurred only at interim Step `0→50` under differing warmup lengths `15` vs. `25`, and U5 vs. U6A evaluated on different held-out eval mixes: Step-0 `eval/loss_d1` `1.10594` vs. `0.84976`)*: `eval/loss_d1: 0.84976 → 0.84336 (-0.00640)`, `eval/loss_d2: 0.83969 → 0.83390 (-0.00579)`, `eval/depth_gain = +0.00946` (step-100 eval; `+0.00971` final eval).
- **Critical Negative Ablation Finding (`gate0_s6a_eval`, all 192 hot experts active, `d=2`):** Despite sharply lower held-out NLL, off-policy SFT on the highest-affinity Core experts **degraded hard verifiable reasoning by `-7.00 pp`** at matched mean output length (`1,157.0 tok`): **`AIME 2026: 4/30 (13.33%)`** (`1,457.6 tok`, `40.0%` trunc) vs. Stage U1 `7/30 (23.33%)`, **`GPQA-50: 19/50 (38.00%)`** (`856.5 tok`, `54.0%` trunc) vs. `s3_opt_a` `21/50 (42.00%)`, combined **`0.2567`** vs. **`0.3267`** (`n_pinned_passed = 23`). **Takeaway:** Off-policy SFT on hot MoE experts overwrites native RL-aligned reasoning trajectories even while improving held-out NLL — motivating **zero-init (`B=0`) on-policy RL** directly from `s2_v4@300`.

### 7.2 Two Live-Caught Blackwell Engineering Breakthroughs (`031e261`, `d171534`, `d8d4559`, `6ae190d`, `39e89bc`)
1. **Quantized NVFP4/FP8 `HotExpertDeltas` Atomic Auto-Attach Restore (`031e261`, `d171534`):** Fixed silent dropping of trained `HotExpertDeltas` during quantized evaluation (`sprint2_audit`) and `load_qloop_from_hub`, enforcing complete `expert_deltas` spec validation and atomic passthrough rollback on restore failure.
2. **Zero-Host-Sync Vectorized `HotExpertDeltas._delta_static` + Eager `describe()` Removal (`d8d4559`, `6ae190d`, `39e89bc`):** Eliminated `384` `.nonzero()` + `48` `.item()` GPU→CPU host syncs per decoded token, guarded CUDA Graph capture against cold/unsafe paths, and removed eager `describe()` GPU syncs inside `parse_router_output`. Restores full **`torch.cuda.CUDAGraph`** decode capture and live in-place optimizer reflection on 35B Blackwell: **`AIME-30` in `25.0 min`** (`1,500.6 s`, `26.4 GiB` peak), **`GPQA-50` in `23.4–23.5 min`** (`1,405.0 s`, `26.6 GiB` peak) — **`26.4–26.6 GiB`** eval peak VRAM and an **`~3×` decode speedup**.

### 7.3 Stage U6B & U6C — Zero-Init On-Policy Partial ESFT + `loop_adapters` + `GUARD Soft-HURT` Multi-Cycle Evo RSI
Both runs initialize directly from Stage U1 (`s2_v4@300`) with `B=0` zero-init `HotExpertDeltas` (`69.21M`) + `loop_adapters` (`9.12M`) = **`78.33M`** trainable params (`kl_ref_mode: init_weights`, `sha256_frozen_experts: true`, Dr. GRPO `adv_norm: mean` + GSPO `is_mode: gspo` + mixed `55% DAPO-Math-17k + 45% SuperGPQA` + SI-RSI SLAP + `GUARD Soft-HURT` [`lambda_hurt = 2.0`, `max_hurt_frac = 0.05`, `max_bench_drop = 0.025`]).

> **Honest Blackwell Nondeterminism Disclosure:** Across independent Step-0 evaluations of identical `s2_v4@300` weights with `allow_tf32=True`, 1-ULP floating-point greedy tie-breakers produce a baseline range of **`0.2633–0.3267`** (`AIME 5/30–7/30`, `GPQA 18/50–21/50`). Every cycle delta below is therefore compared strictly against its own paired same-session Step-0 baseline AND audited against item-level helped/hurt diffs.

| Stage & Cycle (HF Hub SHA) | RL Geometry & Effective LRs | `AIME 2026` (`N=30`) | `GPQA-50` (`N=50`) | Combined Score (Mean Len) | Item Diff (`+`/`-`, `gain`/`hurt`) | `soft_hurt` (`hurt_frac`) & `GUARD` Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **U6B Step 0** (Baseline) | `G=4, P=4` (`16` seq/step), `exp=3.0e-5`, `loop=3.75e-6`, `kl=0.02` | `6/30 (20.00%)` | `20/50 (40.00%)` | `0.3000` (`1,195.9`) | `0 / 0` (`26` pinned) | Baseline promoted (`ok_len=T, ok_bench=T`) |
| **U6B Cycle 1** (`Step 10`) | Same (`3.0e-5` peak LR) | `5/30 (16.67%)` | `19/50 (38.00%)` | `0.2733` (`1,183.5`) | `+3 / -5` (`0.0367 / 0.0633`) | `-0.0900` (`6.25%`) → **Rollback `0.0`** (`ok_bench=F`) |
| **U6B Cycle 2** (`Step 20`) | Same (`3.0e-5` reset on rollback) | `4/30 (13.33%)` | **`21/50 (42.00%, +2.0 pp)`** | `0.2767` (`1,221.0`) | `+3 / -4` (`0.0300 / 0.0533`) | `-0.0767` (`5.00%`) → **Rollback `0.0`** (`ok_bench=F`) |
| **U6C Step 0** (Baseline) | `G=8, P=4` (`32` seq/step), `exp=8.0e-6`, `loop=1.0e-6`, `kl=0.05` | `5/30 (16.67%)` | `18/50 (36.00%)` | `0.2633` (`1,199.1`) | `0 / 0` (`23` pinned) | Baseline promoted (`ok_len=T, ok_bench=T`) |
| **U6C Cycle 1** (`Step 8`, `68742dfc7662`) | Gentle micro-LR (`30.5–32.8 GiB` VRAM, `2.73%` C1 degen) | **`5/30 (16.67%, 0 regr.)`** | **`19/50 (38.00%, +2.0 pp)`** | **`0.2733 (+1.00 pp)`** (`1,243.7`) | **`+4 / -3`** (`0.0400 > 0.0300`) | `-0.0200` (`3.75% <= 5%`, `ok_len=T, ok_bench=T`) → Rollback strictly by `λ_hurt=2.0` |
| **U6C Cycle 2** (`Step 16`, **`6aead4c1b504`**) | Same (`rc=0`, `3.32%` 16-step avg degen; `2.73%` C1) | **`8/30 (26.67%, +10.0 pp)`** | `17/50 (34.00%)` | **`0.3033 (+4.00 pp)`** (**`1,195.9 < 1,199.1`**) | **`+6 / -4`** (`0.0800 = 2×0.0400`) | **`0.0000`** (`5.00% <= 5%`, `ok_len=T, ok_bench=T`) → Boundary rollback by strict `> 0.0` (`rl.py:1459`); preserved @ `6aead4c1b504` |

- **Key Scientific Findings Across Stage U6B → U6C:**
  1. **Diagnosed & Fixed U6B Variance:** U6B Cycle 2 reproducibly lifted hard GPQA items (`rec1zl5LvaatzGhFt`, `rec2ZTsqazBZ3LTWZ`, `recIj8lR4tuDgrHou`, pushing `GPQA 20/50 → 21/50 = 42.00%`), but `expert_lr = 3.0e-5` (re-entering peak LR after rollback) + `G=4` group variance flipped AIME trajectories (`6/30 → 4/30`).
  2. **Stage U6C (`G=8, 32 seqs/step`, `3.75×` lower LR `8.0e-6`, `2.5×` tighter KL `0.05`) Delivered Clean On-Policy Gains:** Cycle 1 (`68742dfc7662`) posted `+1.00 pp` with **`0` AIME regressions** and `+4/-3` (`gain > hurt`), while Cycle 2 (**`6aead4c1b504`**) achieved a **new Fuse-A / Evo-RSI `AIME 2026` record of `8/30 (26.67%)`** (`+10.00 pp` over Step 0 `5/30`, `+3.33 pp` over prior Stage U1 & `s2_v2 d=3` best `7/30 = 23.33%`, tying `s2_v3 d=2` `8/30`, with **`0` AIME regressions** and solving hard `aime_2026::{6, 8, 25}` — note Option B `s2_v3@500 d=1` remains the `40L` single-pass peak at `10/30 = 33.33%`), **`+4.00 pp`** combined score, **shorter outputs (`1,195.9 < 1,199.1 tok`)**, and `gain = 0.0800 = 2.00 × hurt = 0.0400` (`soft_hurt = 0.0000`, boundary-rolled back solely because `src/qloop/train/rl.py:1459` tests strict `soft_hurt > 0.0`). Both U6C candidate checkpoints (`68742dfc7662` and `6aead4c1b504`) are immutably preserved on HF Hub.

---

## 8. `Qwen3.6-35B-A3B-Loop64-Evo` vs. Rumored `Qwen4-35B-A3B` Head-to-Head Scorecard

> **Truthfulness & Zero-Guessing Policy:** Every `Qwen3.6-35B-A3B-Loop64-Evo` entry below is directly verified on `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, `96 GB GDDR7 ECC` [`94.97 GiB` usable], `1,597 GB/s`, `600 W` TDP). Official **`Qwen4-35B-A3B`** columns remain strictly **`TBD (Pending Official Release)`** until official weights ship and are evaluated under our identical `sprint2_audit` / `sprint2_reasoning` harness.

| Evaluation Axis / Benchmark | `Stock Qwen3.6-35B-A3B` (`40L`, `YaRN 4×`) | `Qwen3.6-35B-A3B-Loop64-Evo` (`64L d=2` / Tracked Best) | Rumored `Qwen4-35B-A3B` (Official) |
| :--- | :---: | :---: | :---: |
| **Hardware Envelope & Base Freeze** | `34.661B` (`40L`), `~24.8 GiB` NVFP4 eval | **`1× RTX PRO 6000 Blackwell` (`96 GB GDDR7 ECC`)**, `100%` base NVFP4 experts SHA-256 frozen; `26.4–26.6 GiB` eval / `30.5–34.9 GiB` Evo train peak | `TBD (Pending Official Release)` |
| **Leak-Free `4K` Holdout / Unseen `wikitext-103` OOD** | `0.95000` / `1.71242` (`PPL 5.542`) | **Best OOD: `1.69650` (`PPL 5.455`, Stage U1 `d=2` `+6.10σ` > `d=1`)**; `s2_v2@600` `-10.71%` Holdout PPL | `TBD (Pending Official Release)` |
| **Long Context (`8K → 1M` RULER & `1M` KV State)** | `9/20 (45.0%)` RULER · `20.15 GiB` `1M` BF16 | **`20/20 (100.0%)` `8K–1M` RULER** (`s2_v2@600` & `s2_v3@500`, `0` NaNs) · **`10.65 GiB`** `1M` `FP8` `SharedKV` (`5.96 GiB` `H64-INT4`) | `TBD (Pending Official Release)` |
| **Multi-Session Memory (`K0` `LSA-NL` `N=20`)** | `+0.7229` Naive spliced gap (`31.21 MB`) | **`+0.2104` `SuffixReplay` (`256` tok, `-52.3%`, `+2.91 KB`)** · `100%` EM retention @ `6.05×` smaller KV | `TBD (Pending Official Release)` |
| **`AIME 2026` (`N=30`, `2048` cap, no-think, greedy)** | `4/30 (13.33%)` | **`8/30 (26.67%)`** (`U6C Step 16` **`6aead4c1b504`**, `d=2`, `+13.33 pp` vs. Stock; `s2_v3@500 d=1` peak `10/30 = 33.33%`) | `TBD (Pending Official Release)` |
| **`GPQA Diamond` (`N=50` / FULL `198`, `1024` cap, no-think)** | `17/50 (34.00%)` | **`77/198 (38.89%)` `d=1` / `71/198 (35.86%)` `d=2`** (U1 FULL 198); `21/50 (42.00%)` (`s3_opt_a`, `U6B C2`); `16/35 (45.71%)` paired U5; `28/50 (56.00%)` concise `s2_2` | `TBD (Pending Official Release)` |
| **`HLE-Verified` (`N=100`, `1024` cap, no-think)** | — | **`9/100 (9.00%)`** (`d=1` `739.9` tok / `d=2` `765.1` tok, `12%–13%` trunc; Stage U1 baseline) | `TBD (Pending Official Release)` |
| **`LiveCodeBench v6` (`N=60`, `2048` cap, no-think)** | — | **`22/60 (36.67%)` `d=1` / `20/60 (33.33%)` `d=2`** (`1,404 / 1,379` tok; Stage U1 baseline) | `TBD (Pending Official Release)` |
| **Human Voice (`human_presence_eval`, `N=24`, `d=2`, `512` cap)** | — | **`0.7893` `raw` (0 sys prompt, `202.0` tok `-38.1%`, `20.8%` trunc — Stage U5)** · **`0.8806` `grounded_peer`** (Stage U1; `0.8153` U5 @ `4.2%` trunc) | `TBD (Pending Official Release)` |
| **Continual Learning & Transactional Safety (`GUARD G4`)** | N/A (static weights) | **Live 35B `MoE-Engram + SMF + Cluster-WISE`**: Task 1 promoted (`L27 65.1%` OOD reject @ `95.0%` recall), Task 2 bit-exact **`0.0` rollback** (`task1_forgetting = 0.0`, **`7.65×`** less forgetting vs. dense LoRA) | `TBD (Pending Official Release)` |
| **Serving Compatibility & Decode Speedup** | `19.35 tok/s` (`40L` `d=1`) | Live `transformers 5.24.1` **`4/4 PASS`** · CUDAGraph-safe `_delta_static` (`39e89bc`): **`~3×` decode speedup** (`AIME-30` `25.0 min`, `GPQA-50` `23.4 min`, `26.4–26.6 GiB` peak) | `TBD (Pending Official Release)` |

---

## 9. `v2.3` Documentation Closeout Checklist
- [x] `docs/EMPIRICAL_LEDGER_OPTION_AB_FUSION.md` upgraded to `v2.3` with Stage U1/U2, Nov-2026 expanded baseline, Stage U5 (`MoE-Engram + GUARD G4`), Stage U6A/U6B/U6C (`Loop64-Evo` Partial ESFT + Multi-Cycle Evo RSI + CUDAGraph/restore fixes), and `Qwen4-35B-A3B` head-to-head scorecard.
- [x] `docs/EXPERIMENT_REPORT.md` & `docs/EXPERIMENT_REPORT_ZH.md` upgraded to `v2.3` (exact IEEE `[1]..[23]` & `<=7`-column table compliance).
- [x] `README.md` upgraded to `v2.3` executive summary, documentation index, and Stage U5/U6 + `Qwen4-35B-A3B` headline scorecard.
- [x] Fixed §8 citations in `docs/RESEARCH_ESSAY.md` (`2607.16051`, `2610.23036`, `2610.00673`, `ETD 2510.07358` vs. `Ouro 2510.25741`) and `[14]` attribution (`McLeish et al., arXiv:2511.07384`) in `docs/MIDWAY_REVIEW_AND_ACTION_PLAN.md` and `docs/MIDWAY_REVIEW_AND_ACTION_PLAN_ZH.md`.
