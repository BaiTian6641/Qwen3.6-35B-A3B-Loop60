# `Qwen3.6-35B-A3B-Loop64-Evo` — Clean v2.3 Looped Hybrid MoE, Continual `MoE-Engram`, & Partial ESFT Evo RSI (`40L / 64L / 88L`)

Retrofits **`Qwen/Qwen3.6-35B-A3B`** (`40` physical layers = `10 × [3 Gated DeltaNet + 1 Gated Full Attention]`, `256` routed experts/layer, `34.661B` stored decoder parameters with `32.212B` base NVFP4/FP8 routed MoE tensors 100% SHA-256 frozen) into a **`v2.3` Looped Hybrid MoE & Evolutionary Continual-Learning Backbone (`Qwen3.6-35B-A3B-Loop64-Evo`)** featuring a calibrated **`[12, 36)` core** (`Prelude [0,12)×1 + Core [12,36)×R + Coda [36,40)×1` $\to$ `40L / 64L / 88L` virtual layers), pruned **`GDN-2-1M`** over `fla 0.6.0` DPLR kernels, **`1M` `FP8` `1.0×` `SharedKV` + per-pass `D-LSA` + `LSA-NL SuffixReplay`**, **`MoE-Engram + SMF + Cluster-WISE + GUARD G4`**, and **Partial ESFT `HotExpertDeltas` + `GUARD Soft-HURT` Multi-Cycle On-Policy Evo RSI** via low-rank **`APOLLO`** on a single **`NVIDIA RTX PRO 6000 Blackwell Server Edition`** (`sm_120`, `96 GB GDDR7 ECC` [`94.97 GiB` usable], `1,597 GB/s`, `600 W` TDP). All stage checkpoints sync to **[`TassP0lar/Qwen3.6-35B-A3B-Loop64`](https://huggingface.co/TassP0lar/Qwen3.6-35B-A3B-Loop64)** (Whole Model Pack export targeting **[`TassP0lar/Qwen3.6-35B-A6B-LoopHSSD-Pack`](https://huggingface.co/TassP0lar/Qwen3.6-35B-A6B-LoopHSSD-Pack)**). **`HSSD v3.1/v3.2`** is explicitly retained in-repo solely as a **Retired Negative Ablation** (`docs/EXPERIMENT_REPORT.md §III-E`).

### Current Status & Tracked Documentation (`v2.3` Final Closeout)

> **`v2.3` Milestone Closeout — Unified Fusion (`Stage U1`), Stage U5 (`MoE-Engram + GUARD G4`), Stage U6 (`Loop64-Evo` Partial ESFT + Evo RSI), & `Qwen4-35B-A3B` Readiness (`1× NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, `96 GB GDDR7 ECC` [`94.97 GiB` usable], `1,597 GB/s`, `600 W` TDP):**
> - **Unified Stage U1 (`s2_v4_opt_ab_loop_unlock_v2@300`) & Expanded Nov-2026 Baselines:** Following Sprint 1–2 (`20/20` `8K–1M` RULER, live `transformers 5.24.1` `4/4 PASS`, `s2_v3@500` `10/30 = 33.33%` `d=1` AIME) and Option A (`K0 SuffixReplay +0.2104` @ `+2.91 KB`), Stage U1 unlocked frozen-`d=1` `64L` (`d=2`) so `d=2` strictly beats `d=1` on **both** leak-free `4K` Holdout (`0.65124`, `+28.39σ`) and unseen `wikitext-103` OOD (`1.69650`, `+6.10σ`, `PASS`), while holding `12/12` `8K–128K` RULER (`128K` sparse NLL `0.00341`, `0` NaNs) and establishing expanded Nov-2026 baselines (`GPQA Diamond` FULL `198`: **`77/198 = 38.89%`** `d=1` / **`71/198 = 35.86%`** `d=2`; `HLE-Verified` `N=100`: **`9/100 = 9.00%`** `d=1/d=2`; `LiveCodeBench v6` `N=60`: **`22/60 = 36.67%`** `d=1` / **`20/60 = 33.33%`** `d=2`).
> - **Stage U5 (`s5_fuse_a_engram_guard_g4`) — `MoE-Engram + SMF + Cluster-WISE + GUARD G4`:** 300-step 100%-frozen-backbone LM SFT (`rc=0`, `10,397s = 2h 53m`, `55.06 GiB` peak, `2,073.5 tok/s`, `d1 1.10594→1.09634`, `d2 1.09578→1.08841`, min `1.08808`) + live 35B `GUARD G4` continual learning (`443.3s`, `SHA-256 a65f631ad4...`, Task 1 `hfe_commonsense` **PROMOTED** `1.7357→1.7328` with L27 Cluster-WISE **`65.1%` OOD reject @ `95.0%` recall**; Task 2 `grounded_peer_voice` **ROLLED BACK bit-exact `0.0`**, `task1_forgetting = 0.0`). Post-U5 `human_presence_eval` `raw` (0 system prompt) jumped to **`0.7893`** (`202.0 tok`, `-38.1%` length, `20.8%` trunc vs. `50.0%`), `grounded_peer` hit `0.8153` (`4.2%` trunc), and paired `GPQA-35` jumped **`13/35 (37.1%) → 16/35 (45.7%, +8.6 pp)`** — with the honest trade-off that `AIME 2026` dropped `7/30 → 5/30 (16.67%)` from the `50%` casual-chat SFT mix.
> - **Stage U6 (`Qwen3.6-35B-A3B-Loop64-Evo`) — Partial ESFT Negative SFT Ablation (`U6A`), Blackwell `CUDAGraph` Breakthroughs (`031e261`/`d171534`/`39e89bc`), & On-Policy Evo RSI (`U6B`/`U6C`):** Stage U6A (`d4f285452701`, `192/10,240 = 1.88%` Core hot experts `69.21M`, `34.86 GiB` flat, `2,146 tok/s`) dropped held-out NLL **`1.28×` (`d1`) / `1.60×` (`d2`) faster than Engram at matched Step `0→100` (`6.55M` tok)** and **`2.00×` (`d1`) / `2.35×` (`d2`) per step/token across full runs (`U6A 100` vs. `U5 300`; `4.58×–8.18×` only at Step-50 warmup `15` vs. `25`; distinct held-out eval mixes: Step-0 `d1` `1.10594` vs. `0.84976`)** with `5.6×` fewer params yet **degraded Gate 0 reasoning `-7.00 pp`** (`0.2567` vs. `0.3267`), proving off-policy SFT overwrites hot-expert RL trajectories. Fixing quantized `HotExpertDeltas` atomic restore (`031e261`/`d171534`) and zero-host-sync `_delta_static` + eager `describe()` removal (`d8d4559`/`6ae190d`/`39e89bc`) restored full `torch.cuda.CUDAGraph` capture (`AIME-30` `25.0 min` [`26.4 GiB`], `GPQA-50` `23.4 min` [`26.6 GiB`], **`26.4–26.6 GiB`** peak, **`~3×` decode speedup**). Zero-init on-policy Stage U6C (`G=8, P=4 = 32` seqs/step, `expert_lr=8.0e-6`, `loop_lr=1.0e-6`, `kl=0.05`, `30.5–32.8 GiB`, `rc=0`) lifted Cycle 1 (`68742dfc7662`, `+1.00 pp`, `0` AIME regressions) and Cycle 2 (**`6aead4c1b504`**, **Fuse-A/Evo-RSI record `AIME 2026 = 8/30 (26.67%)`**, `+10.00 pp` over Step 0 `5/30`, `+3.33 pp` above Stage U1 `7/30`, `0` AIME regressions, solved `aime_2026::25`, shorter `1,195.9 < 1,199.1 tok`, `+6/-4`, `soft_hurt = 0.0000` boundary-rolled back by strict `> 0.0` at `rl.py:1459` and immutably preserved on HF Hub). Official **`Qwen4-35B-A3B`** head-to-head slots are wired and marked **`TBD (Pending Official Release)`**.

| Document | Role & Scope | Status |
| :--- | :--- | :---: |
| **[`docs/EMPIRICAL_LEDGER_OPTION_AB_FUSION.md`](docs/EMPIRICAL_LEDGER_OPTION_AB_FUSION.md)** | **Master `v2.3` Empirical Ledger & `Qwen4-35B-A3B` Head-to-Head Scorecard:** Complete verified numbers for Option A/B, Stage U1/U2, Expanded Nov-2026 Baselines, Stage U5 (`MoE-Engram + GUARD G4`), Stage U6A/U6B/U6C (`Loop64-Evo` Partial ESFT + Multi-Cycle Evo RSI + `39e89bc` `CUDAGraph` fixes), and `Qwen3.6-Loop64-Evo` vs. `Qwen4-35B-A3B` scorecard | **Final v2.3** |
| **[`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md)** | Full Empirical Technical Report (English, `v2.3`): Retired HSSD v3.2 ablation, Sprint 2 5-arm validation (`4K–1M` RULER, `S2.2`, `S2.3`, `K0`, TF `5.24.1` `4/4 PASS`, Gate B), 6-point `mHC` audit, **`§IV-F` `v2.3` Unified Stage U1, Nov-2026 Baselines, Stage U5 (`MoE-Engram + GUARD G4`), Stage U6 (`Loop64-Evo`), & `Qwen4-35B-A3B` Matrix**, Blackwell `sm_120` kernels, & `[1]..[23]` IEEE refs | **Final v2.3** |
| **[`docs/EXPERIMENT_REPORT_ZH.md`](docs/EXPERIMENT_REPORT_ZH.md)** | Full Empirical Technical Report (Simplified Chinese mirror of `EXPERIMENT_REPORT.md`, `v2.3`, exact 1-to-1 line, table, & IEEE `[1]..[23]` parity) | **Final v2.3** |
| **[`docs/MIDWAY_REVIEW_AND_ACTION_PLAN.md`](docs/MIDWAY_REVIEW_AND_ACTION_PLAN.md)** | **Mid-Way External Audit Cross-Verification Ledger, Sprint 2 Closeout & `mHC` Audit (`v2.1`):** Sprint 1 `Tracks A–D`, Sprint 2 `100%` Blackwell GPU closeout, & `§8` 6-point `mHC` audit (`[14]` McLeish et al. attribution fixed) | **Final v2.1** |
| **[`docs/MIDWAY_REVIEW_AND_ACTION_PLAN_ZH.md`](docs/MIDWAY_REVIEW_AND_ACTION_PLAN_ZH.md)** | Mid-Way External Audit Cross-Verification Ledger, Sprint 2 Closeout & `mHC` Audit (`v2.1`, exact 1-to-1 Simplified Chinese companion with identical IEEE `[1]..[20]` citation & line-count parity) | **Final v2.1** |
| **[`docs/DESIGN_MOE_ENGRAM_ANTI_COLLAPSE.md`](docs/DESIGN_MOE_ENGRAM_ANTI_COLLAPSE.md)** | `MoE-Engram + SMF + Cluster-WISE + GUARD G4` Anti-Collapse Continual Learning Architecture Spec (validated live on 35B in Stage U5) | **Verified v1.0** |
| **[`docs/PROPOSAL_LSA_NESTED_LEARNING.md`](docs/PROPOSAL_LSA_NESTED_LEARNING.md)** | Next-Gen Research Proposal (`v2.0`): **Latent-Sparse Nested Learning (`LSA-NL`)** 5-Frequency CMS (`L0 → L4`), Split-Horizon `3M–4M` (`100M+` cold SSD) + `10B`-token funnel, 6 Original-LSA upgrades, 3-Axis Dynamic Compute, `<= 24 GB` profiles, `K0–K4` | **Frozen v2.0** |
| **[`docs/PROPOSAL_LSA_NESTED_LEARNING_ZH.md`](docs/PROPOSAL_LSA_NESTED_LEARNING_ZH.md)** | Next-Gen Research Proposal (`v2.0`, Simplified Chinese companion with 1-to-1 math, tables, Mermaid & `[1]..[50]` IEEE citation parity) | **Frozen v2.0** |
| **[`docs/ARCHITECTURE_NEXTGEN_LOOP64_LSANL.md`](docs/ARCHITECTURE_NEXTGEN_LOOP64_LSANL.md)** | Component-by-Component Architecture & Implementation Spec (`v1.0`): `C0–C6` diagrams, `src/qloop/` anchors, `<= 24 GB` serving ledger, & `K0–K4` build order | **Frozen v1.0** |
| **[`docs/ARCHITECTURE_NEXTGEN_LOOP64_LSANL_ZH.md`](docs/ARCHITECTURE_NEXTGEN_LOOP64_LSANL_ZH.md)** | Component-by-Component Architecture & Implementation Spec (`v1.0`, Simplified Chinese companion with exact 1-to-1 diagrams, tables & `[1]..[52]` IEEE citation parity) | **Frozen v1.0** |
| **[`docs/ROADMAP_NEXTGEN_LOOP64_COMEM.md`](docs/ROADMAP_NEXTGEN_LOOP64_COMEM.md)** | Next-Gen **`Qwen3.6-64L-CoMem` (`LSA-NL` v2.0)** Phased Execution Plan, `Inkling 2 Mini` comparison, `Qwen3.6`/`Qwen3.8` tokenizer parity audit ([`scripts/verify_q36_q38_tokenizer_parity.py`](scripts/verify_q36_q38_tokenizer_parity.py)), & 3-Paper Ladder | **Gated v2.0** |
| **[`docs/ROADMAP_NEXTGEN_LOOP64_COMEM_ZH.md`](docs/ROADMAP_NEXTGEN_LOOP64_COMEM_ZH.md)** | Next-Gen **`Qwen3.6-64L-CoMem` (`LSA-NL` v2.0)** Phased Execution Plan (Simplified Chinese companion with exact 1-to-1 tables, Mermaid & `[1]..[43]` IEEE citation parity) | **Gated v2.0** |
| **[`docs/COMPUTE_GRANT_PROPOSAL.md`](docs/COMPUTE_GRANT_PROPOSAL.md)** | Professor / Lab Cooperation & Multi-GPU Compute Allocation Proposal (`v2.0`, `400 / 2,500 / 6,000` GPU-h tiers with `K0–K4` kill-gates & 3-Paper Ladder) | **Draft v2.0** |
| **[`docs/COMPUTE_GRANT_PROPOSAL_ZH.md`](docs/COMPUTE_GRANT_PROPOSAL_ZH.md)** | Professor / Lab Cooperation & Multi-GPU Compute Allocation Proposal (`v2.0`, Simplified Chinese companion with 1-to-1 numerical & `[1]..[54]` IEEE citation parity) | **Draft v2.0** |
| **[`docs/papers/`](docs/papers/)** | US-Letter IEEE PDFs: [`Loop64_Technical_Report_EN.pdf`](docs/papers/Loop64_Technical_Report_EN.pdf) · [`Loop64_Technical_Report_ZH.pdf`](docs/papers/Loop64_Technical_Report_ZH.pdf) | **Snapshot v1.4** |

### Canonical Parameter Accounting (`Qwen3.6-35B-A3B-Loop64`, `[12, 36)` Core)

To prevent conflating stored capacity, unique parameters consulted per token, and compute-equivalent parameter applications across looped passes, every report and card in this repository uses the exact closed-form ledger below (`expert = 3 × 2048 × 512 = 3,145,728`; `40 × 256 = 32.212B` routed; `40 × 1 = 0.126B` shared; `routed + shared = 32.338B`; `dense_unique ex-input-embed/norms = 1.9396B`):

| Accounting Metric | Definition / Regime | Parameter Count | Notes & Caveats |
| :--- | :--- | :---: | :--- |
| **Stored Base Parameters** | Total `Qwen3.6-35B-A3B` decoder weights (`40L`) | **`34.661B`** | `32.212B` frozen routed MoE (SHA-256 verified) + `0.126B` shared + `2.323B` mixers/routers/untied embed+head |
| **Unique Consulted / Token** *(ex-input-embed/norms)* | `d=1` (`U=8`) / `s1` (`U=17.36`) / `s2_v2@600` (`U=18.19`, `1.764×`) / max (`U=24`) | **`2.947B` / `3.653B` / `3.716B` / `4.154B`** | Unique weights touched across `16` prelude+coda (`K=8`) and `24` core layers (`U` distinct experts/tok; `s2_v2@450` mid-way was `U=14.96` / `3.472B`) |
| **Compute-Equivalent Applications** *(incl. untied embed+head)* | `40L (d=1)` / `64L (d=2)` / `88L (d=3)` | **`3.454B` / `4.916B` / `6.378B`** | Re-executed weight applications (`2.946B / 4.409B / 5.871B` ex-input-embed); **completed `A2` verdict:** mid-way exit-gate magnitude was $\lvert g \rvert = 0.022\text{–}0.058$, **`s2_2` (`40L`, `18.26M`) beat `s1` (`88L`, `18.41M`) on Holdout, native OOD, & `128K` RULER**, and `s2_v2 d=3` (`88L`) led `AIME 2026` (`23.33%` vs. `20.00%`) yet trailed `d=1` on OOD & `GPQA` at `2.36×` slower decode |
| **Trainable Delta Parameters** | `s2_2` / `s1` / `s3_v2` / `s2_v2` | **`18.26M` / `18.41M` / `24.56M` / `156.94M`** | `0.053%` / `0.053%` / `0.071%` / `0.453%` of stored decoder parameters (`s2_2` = `18,256,896` across `48` hooks + norms, within `0.85%` of `s1`; `0` routed MoE params trained) |

### Verified Complete Sprint 2 Empirical Highlights (`1× RTX PRO 6000 Blackwell`, `s2_v2@600` `17382c2e166d`, `s2_2@1000` `cf0f41dd13a8`, `e1cf41b`, `e693379`)

| Benchmark / Audit (`fp8` KV, `3` repeats where applicable) | Stock `Qwen3.6 + YaRN 4×` | `s2_2_d1_lora_control@1000` (`40L`, `d=1`, `18.26M`) | `s2_v2_joint_bptt@600` (`d=1` / `d=3`, `156.94M`) | Verified Signal & Honest Caveat |
| :--- | :---: | :---: | :---: | :--- |
| **Leak-Free `4K` Holdout (`0/4` overlap, `19,093` tok)** | `0.95000` / `0.94978` (PPL `2.585`) | **`0.85294`** (`4× YaRN`, `-9.23%`) / **`0.85011`** (native) | `0.87281` / **`0.83671`** (PPL `2.309`, **`-10.71%`**) | **`s2_2` beat `s1` (`88L`, `0.87588`) by `-0.02294` nats (`A2` FAILED for `s1`)**; `s2_v2` `d=3` still holds best overall Holdout (`+469σ`). |
| **Pure Unseen OOD (`wikitext-103-raw-v1`, `30,030` tok)** | `1.71242` / `1.71261` (PPL `5.543`) | `1.70543` (`4× YaRN`) / **`1.70154`** (native, `-1.10%`) | **`1.69971`** / `1.70122` (PPL `5.481`, **`-1.11%`**) | Native `s2_2` beats `s1` (`1.70439`) & `s3_v2` (`1.70284`) and statistically ties `s2_v2 d=3` (`1.70122`); **`s2_v2 d=1` (`1.69971`) leads overall**. |
| **`8K–1M` Ladder & 4-Needle RULER (`1,048,576` tok)** | `0.01429` (`1M`) · `9/20 (45.0%)` | `0.01610` (`128K`) · `12/12` (`8K–128K`) | — / **`0.00120`** (`1M`) · **`20/20 (100.0%)`** | **`s2_v2` owns long context**: `2.02×` lower `128K` NLL than `s2_2` (`0.00796`), `11.9×` lower `1M` NLL than Stock, `1.32×` faster at `1M`, `65.19 GiB` peak (`0` OOM, `0` NaNs; synthetic repeating-filler caveat applies). |
| **Gate B `AIME 2026` (`N=30`, `2048` cap, no-think)** | `4/30 (13.33%)` · `86.7%` trunc | `5/30 (16.67%)` · `10.0%` trunc (`18.5%` fin-acc) | `6/30 (20.00%)` / **`7/30 (23.33%, +10.00 pp)`** | **`s2_v2` wins cleanly** (`100.0%` / `87.5%` fin-acc, `0` regressions vs. Stock); `s2_2` emitted short confident errors (`5/27` finished correct, `p = 0.6875` vs. `s2_v2 d=3`). |
| **Gate B `GPQA Diamond` (`N=50`, `1024` cap, no-think)** | `17/50 (34.00%)` · `19.35 tok/s` | **`28/50 (56.00%, +22.00 pp)`** · `18.05 tok/s` | `21/50 (42.00%)` / `19/50 (38.00%)` | Combined `N=80`: `s2_2` **`33/80 (41.25%, p = 0.0042)`** vs. `s2_v2` `27/80` (`d=1`, `13.4 tok/s`) / `26/80` (`d=3`, `5.66 tok/s`, `2.36×` slower) vs. Stock `21/80`. **Confound:** `s2_2` emitted `660.5`-tok answers (`16%` trunc) vs. `s2_v2`'s `940–953` tok (`66–68%` trunc, `88–94%` fin-acc). |
| **`S2.3` Causal, `K0` (`N=20`), & Live TF `5.24.1`** | — | `A2` **CLOSED** (`w_anchor=0.85` loop FAILED) | `GDN-2 +156.6σ` · `K0 YELLOW_B` · **`4/4 PASS`** | **Keep:** `GDN-2-1M` (pruned `QED`/`neg_eigval`), `D-LSA 1.0×`, `LSA-NL` Pre-RoPE + `SuffixReplay` (`+0.2104` @ `+2.91 KB`), & `v2.3` Fusion (`Stage U1` → `U5` → `U6` below). |

### Verified `v2.3` `Loop64-Evo` Headline Scorecard & `Qwen4-35B-A3B` Head-to-Head Readiness (`1× RTX PRO 6000 Blackwell`, `96 GB GDDR7 ECC`)

| Axis / Stage (Greedy No-Think unless noted) | `Stock Qwen3.6` (`40L`, `YaRN 4×`) | `Qwen3.6-35B-A3B-Loop64-Evo` (`64L d=2` / Tracked Best) | Rumored `Qwen4-35B-A3B` | Zero-Spin Note & Hub / Log Anchor |
| :--- | :---: | :---: | :---: | :--- |
| **Stage U1 (`s2_v4@300`) Holdout / OOD & `128K`** | `0.95000` / `1.71242` | **`0.65124` (`+28.39σ`)** / **`1.69650` (`+6.10σ` > `d=1`)** · `12/12` RULER | `TBD (Pending Official Release)` | First checkpoint where `d=2` strictly beats `d=1` on BOTH Holdout & unseen OOD (`s2v4_v2_audit_8k_128k.md`). |
| **Expanded Nov-2026 (`GPQA-198`, `HLE-100`, `LCB-60`, Voice)** | — | **`77/198 (38.89%)`** `d=1` / **`71/198 (35.86%)`** `d=2` GPQA · **`9/100 (9.00%)`** HLE · **`22/60 (36.67%)`** `d=1` / **`20/60 (33.33%)`** `d=2` LCB v6 · `hp_raw 0.7353` (`~0.710` tightened) / **`grounded_peer 0.8806`** | `TBD (Pending Official Release)` | Measured directly on Stage U1 (`runs/fuse_a_nov2026_baseline/`); `1024`-tok cap still truncates `54%–58%` on GPQA-198. |
| **Stage U5 (`MoE-Engram + SMF + Cluster-WISE + GUARD G4`)** | — | **`0.7893` `raw`** (`202.0` tok `-38.1%`, `20.8%` trunc) · `0.8153` `peer` (`4.2%` trunc) · **`16/35 (45.7%, +8.6 pp)`** paired GPQA-35 · **T1 PROMOTED (`L27 65.1%` OOD reject @ `95.0%`), T2 bit-exact `0.0` rollback** | `TBD (Pending Official Release)` | `300`-step frozen-backbone SFT (`55.06 GiB`, `2,073.5 tok/s`); **honest trade-off:** `AIME` dropped `7/30→5/30` due to 50% casual-chat mix (`runs/fuse_a_stage_u5_engram/`). |
| **Stage U6A Off-Policy ESFT SFT (`d4f285452701`)** | — | `192/10,240` (`1.88%`) Core hot experts (`69.21M`, **`34.86 GiB`**, `2,146 tok/s`): `1.28×`/`1.60×` matched-100 (`2.00×`/`2.35×` full-run/step; `4.58×–8.18×` Step-50 warmup; distinct eval mixes) NLL drop w/ `5.6×` fewer params; **Gate 0: `0.2567` (`-7.00 pp`, `AIME 4/30`, `GPQA 19/50`)** | `TBD (Pending Official Release)` | **Negative ablation:** off-policy SFT on hot MoE experts overwrites native RL-aligned reasoning trajectories despite lower NLL (`runs/fuse_a_stage_u6a_evo_esft_sft/`). |
| **Stage U6B / U6C On-Policy Evo RSI (`68742dfc7662`, `6aead4c1b504`)** | `AIME 4/30 (13.33%)` | **U6C Cycle 2 (`6aead4c1b504`): `AIME 2026 = 8/30 (26.67%)`** (`+10.00 pp` vs Step 0 `5/30`, `+3.33 pp` vs Stage U1 `7/30`, `0` AIME regr., solved `aime_2026::25`), `score = 0.3033 (+4.00 pp)`, shorter `1,195.9` tok (`+6/-4`, `soft_hurt = 0.0000`) | `TBD (Pending Official Release)` | Zero-init `78.33M`, `G=8`, `exp_lr=8.0e-6`, `kl=0.05`, `30.5–32.8 GiB`, CUDAGraph `_delta_static` (`39e89bc`, `~3×` decode speedup). Boundary-rolled back by strict `> 0.0` (`rl.py:1459`); `allow_tf32=True` Step-0 range `0.2633–0.3267`. |

### Architectural Highlights (Clean v2 Active Stack)
- **Calibrated `[12, 36)` Sandwich Recurrence (`40L / 64L / 88L`)**: Loops `Prelude [0,12)×1 + Core [12,36)×R + Coda [36,40)×1` (`R ∈ {1, 2, 3}`) via rank-256 subspace `ReEntryBridge`, zero-initialized `PassExitGate` (`torch.equal` Step-0 identity on unquantized paths), rank-64 per-pass Q/O LoRA adapters, and rank-32 `PassRouterAdapters` — keeping all `32.212B` routed MoE weights 100% frozen (SHA-256 verified).
- **Clean v2 Linear Backbone (`Native-GDN → GDN-2-1M`)**:
  - **Active Clean v2 (`s3_v2_long_1m_lsa` → `s2_v2_joint_bptt` → `s4_v2_rl`)**: Uses stock Qwen3.6 Gated DeltaNet during `1M` `D-LSA` calibration (`s3_v2`), then enables Step-0 bit-identical **`GDN-2-1M`** (`27.53M` params, `0` extra recurrent state bytes) mapped onto production `fla 0.6.0` DPLR Triton kernels with checkpointed `4×8K` macro-segmenting (`574898d`, cutting `T=32K` peak transient VRAM `3.28×` from `23.051 → 7.032 GiB`, keeping `s2_v2@600` peak at `69.97 GiB`). Sprint 2A `S2.3` causal ablations confirmed base `GDN-2` (`+156.6σ`) is the #1 driver while Bounded `QED` (`-0.31σ`) and Soft Neg-Eigval (`-0.97σ`) are zero-lift `PRUNE_CANDIDATE`s to remove in future stages.
  - **Retired Negative Ablation (`HSSD v3.1/v3.2`)**: Retained in `src/qloop/model/hssd.py` and `configs/stages/{s1b_hssd_distill,s3_long_1m_lsa,s2_joint_bptt,s4_rl}.yaml` strictly for audit/reproducibility; retired after 4-stage causal swap proved HSSD caused a `+0.79`-nat shock, dead vault pages (`3.26e-05`), `18K` needle failure, `+5.17 GiB` extra 1M state, and `5.6×` slower decode.
- **Cross-Pass Dynamic Expert Re-Routing**: Per-pass router residual adapters recruit distinct Top-8 experts on Passes 2 and 3 (`U=18.19` core unique experts/tok in completed `s2_v2@600`, `U=17.36` in `s1`; `S2.3` `no_pass_router` `+6.8σ`), expanding unique parameters consulted per token from `2.947B` (`d=1`) to `3.653B–3.716B` (`4.154B` theoretical max at `U=24`) with zero base-weight duplication.
- **Memory-Feasible `1M` `FP8` `1.0×` `SharedKV` + Per-Pass `D-LSA` & `4×32K` K/V-Replay BPTT**:
  - **Tier 1 (`1M` GPU-Resident Analytical State; `8K–1M` Empirically Verified)**: Pure `4.0×` YaRN + `10.00 GiB` `FP8` `1.0×` `SharedKV` across `R=1..3` + `0.33 GiB` GDN state + `0.32 GiB` Ward centroids = **`10.65 GiB`** (`+1.04 GiB` current eager `int64` `BucketIndex` compactable to `~0.04 GiB`), with untied per-pass `D-LSA` query indexers (`num_query_passes=3`). Sprint 2A + Closeout (`e1cf41b`) verified **`20/20 (100.0%)`** `8K–1M` 4-needle RULER, bounded `GDN-2` norms (`max_l2 = 191.21`, `0` NaNs) through `1,048,576` tokens at **`65.19 GiB`** peak VRAM (`0` OOM warnings), and `+0.00050` `128K` sparse–dense gap.
  - **Tier 2 (`10M` Host-DDR5 Stretch, Analytical)**: `Block64HadamardINT4Cache` (`2,304 B` 4-token micro-page, `53.64 GiB` pinned DDR5 @ `10M`) keeping `[0:64)` mRoPE orthogonal to `[64:256)` NoPE for exact `ReRoPE` commutativity.
  - **`SegmentedKVBPTTRunner` (`4×32K = 128K`)**: Streams `4 × 32K` segments while differentiably re-projecting Top-`2,048` selected prior-segment K/V tokens.
- **Single-GPU `APOLLO` Optimization & Blackwell Quantized Base (`sm_120` · `96 GB GDDR7 ECC` / `230 GB` SSD)**:
  - **`APOLLO` (`rank=256, channel`) inside `FusedStepOptimizer`**: Compresses optimizer moments on large 2D `k/v/o` (`104.86M` params in `s2_v2`, `-0.60 GiB` net) and `shared_expert` (`209.72M` in `s4_v2_rl`, `-0.94 GiB` net) while preserving exact `AdamW` on narrow adapters and 1D norms.
  - **`NVFP4` (`unsloth/Qwen3.6-35B-A3B-NVFP4`, `configs/model/qwen36_nvfp4.yaml`) & `FP8` (`Qwen/Qwen3.6-35B-A3B-FP8`, `configs/model/qwen36_fp8.yaml`)**: `~21–24 GiB` (`NVFP4`) or `~35 GiB` (`FP8`) VRAM & SSD footprint with Blackwell `sm_120` kernels (`kernels>=0.18.2,<0.19.0`, auto-installed and verified by `scripts/colab_setup.sh` and `setup_env`, with a zero-crash PyTorch fallback if unavailable) plus transient on-the-fly dequantizing `quant_autograd` for full backward support without persistent `BF16` weight copies.
- **Self-Contained Whole Model Pack & `OptimizedLoopInferenceEngine`**: Streams sharded `model-00001-of-NNNNN.safetensors` one `~4.5 GB` shard at a time (`< 6 GB` peak temporary SSD on Colab's `230 GB` disk) alongside standalone `configuration_qwen36_loophssd.py` & `modeling_qwen36_loophssd.py` (`QL60-001` `QuantizedHybridCache`, `QL60-002` in-package & standalone `.generate()` across `d = 1, 2, 3`, and `QL60-005` `13/13` completion gates all **`4/4 PASS`** live-verified on `transformers 5.24.1` at `e1cf41b`).

📄 **Historical Design & Audit Documentation (`docs/`):**
- 📘 **[Backbone Architecture Specification (`Loop-HSSD v3`, Historical)](docs/ARCHITECTURE_SPEC.md)** — Original `v3` blueprint (HSSD portion now retired as negative ablation; `[12, 36)` loop & `D-LSA` carried into Clean v2).
- 🛠️ **[Implementation & Kill-Gate Plan (Historical)](docs/IMPLEMENTATION_PLAN.md)** — Original `M1–M6` work packages and `Gate -1 -> Gate 4` schedule.
- 📜 **[Formal Research Essay (Historical, Citations Fixed)](docs/RESEARCH_ESSAY.md)** — Proofs of Complex-to-Real `chunk_kda`, Write-Mass Retention, and Block-64 Hadamard `INT4` (`§8` citations verified & fixed in `v2.3`).
- 🧪 **[Dataset Audit Report (`Loop64-Fable-SIRSI-v1`)](docs/DATASET_AUDIT_REPORT.md)** — Live streaming triage, dedup, and 13-gram decontamination audit (see `MIDWAY_REVIEW_AND_ACTION_PLAN.md §5` for public-release data provenance policy).
- 🧭 **[Baseline Engineering Review (Chinese)](docs/ANALYSIS.md)** — Initial engineering audit of the foundation stack.

## Specialized Google Colab Notebooks (`notebooks/`)

| Notebook | Role & Workflow |
| :--- | :--- |
| **[`notebooks/colab_probe.ipynb`](notebooks/colab_probe.ipynb)** | **Zero-Training Diagnostic & Calibration Suite**: Executes `Gate -1` (`fp64` math proofs), `Gate 0a` (hardware backward & step-0 surgery), `Gate 0p-1..4` (expert headroom, Procrustes subspace re-entry sweep, `native` vs `yarn` vs `rerope` extrapolation, single-layer profiler), writes `probe_report.{json,md}`, and prints calibrated `-s` overrides. |
| **[`notebooks/colab_train_e2e.ipynb`](notebooks/colab_train_e2e.ipynb)** | **Self-Resuming E2E Training & Whole-Model Pack Release**: Runs/resumes Clean v2 stages (`s0_probe → s1_loop_a6b → s3_v2_long_1m_lsa → s2_v2_joint_bptt → s4_v2_rl`, with `s4_v2_rl` and pack export gated by Phase-3 Option A/B completion & clean-room provenance checks) across 24h Colab sessions and streams sharded `safetensors` (`< 6 GB` temp SSD). |
| **[`notebooks/colab_infer_eval.ipynb`](notebooks/colab_infer_eval.ipynb)** | **Shipped On-Weight Inference & Frontier `R=1/2/3` Evaluation**: Loads the exported pack into `OptimizedLoopInferenceEngine` (`40L / 64L / 88L`), demos `1M FP8` + `10M H_64 INT4` offload, and runs held-out depth-curve evaluation suites (`ARC-AGI-2`, `AIME 2026`, `LongBench v2`, `KernelBench`). |
| **[`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb)** | **Single-Notebook Pipeline**: Resumable `GDN-2` + `mHC` + `D-LSA` + `GRPO` single-notebook workflow. |

## Guarantees Enforced by Unit Tests (`make check`)

| Invariant | Test Suite |
|---|---|
| `GDN-2-1M + Bounded QED + Soft Neg-Eigval` Step-0 identity, `fla 0.6.0` DPLR equivalence, `4×8K` macro-segmenting, & Clean v2 stage wiring | `tests/test_gdn2.py`, `tests/test_gdn2_1m_qed_dplr.py`, `tests/test_v2_gdn_dlsa_pipeline.py` |
| Loop-wrapped model is **bit-identical** to stock Qwen3.6 at step 0 in unquantized precision (`PassRouterAdapters`, `ReEntryBridge`, `PassExitGate`, per-pass Q/O LoRA) | `tests/test_loop.py`, `tests/test_loop_v3.py`, `tests/test_gdn2.py` |
| Per-pass `D-LSA` (`num_query_passes=3`), `ReRoPE` distance clamping, `FP8KVCacheQuantizer`, `Block64HadamardINT4Cache` (`2,304 B` micro-page + `H_64` ReRoPE commutativity), and `SegmentedKVBPTTRunner` cross-segment K/V gradients | `tests/test_lsa.py`, `tests/test_longctx_v3.py` |
| Sharded `safetensors` Whole Model Pack export, low-disk `< 6 GB` shard streaming, standalone HF `AutoModelForCausalLM` loading, and `OptimizedLoopInferenceEngine` (`R=1/2/3`, chunked prefill, `1.0×` FP8/INT4 SharedKV) | `tests/test_pack_infer.py`, `tests/test_v3_integration_e2e.py` |
| Zero-training `Gate 0p-1..4` structured probe suite & frozen MoE SHA-256 invariance | `tests/test_probes_v3.py`, `tests/test_loop_v3.py`, `tests/test_v3_integration_e2e.py` |
| Retired `HSSD v3.1/v3.2` math & audit regression suite (preserved for negative-ablation reproducibility) | `tests/test_loop_hssd_v3_math.py`, `tests/test_hssd.py`, `tests/test_hssd_audit_regressions.py` |
| Isolated `LSA-NL` memory primitives (`kv_blob.py`, `esm.py`, `engram.py` — frozen pending Phase-3 Option A/B selection + `K0` `GREEN` calibration) | `tests/test_lsanl_memory.py`, `tests/test_engram_module.py` |
| Sprint 1 correctness/serving fixes & Sprint 2 harnesses (`d1_lora.py`, `kill_gate_k0.py`, `sprint2_audit.py`, `sprint2_reasoning.py`, `verify_tf524_serving_gpu.py`) | `tests/test_sprint1_*.py`, `tests/test_sprint2_*.py`, `tests/test_kill_gate_k0.py`, `tests/test_tf524_cache_compat.py` |
| Fused in-backward `APOLLO`/`AdamW` optimizer & chunked CE / log-probs == reference values & grads | `tests/test_optim_loss.py` |
| Cross-session HF Hub commit resume, cumulative stage delta handoff, quota squash, & `230 GB` disk cleanup | `tests/test_hub_sync.py` |
| Exact trainer resume & GRPO verifiable-reward promote/rollback gate | `tests/test_trainer_e2e.py`, `tests/test_rl.py` |
| All shipped Clean v2 & historical v3 YAML configs + all 4 Colab notebooks validate on Python 3.9 AST grammar | `tests/test_configs_cli.py`, `scripts/ast_check.py` |

## Repository Layout

```text
src/qloop/
  model/  loop.py (40L/64L/88L ETD + ReEntryBridge + PassExitGate + PassRouterAdapters + MoR)
          gdn2.py (Clean v2: GDN-2-1M + Bounded QED + Soft Neg-Eigval + fla DPLR 4x8K)
          mhc.py   lsa.py (per-pass D-LSA + YaRN)
          pos_rerope.py (ReRoPE + LongPrefixCalibrator)   offload.py (FP8 + Block-64 H_64 INT4)
          experts.py (ESFT scan + HotExpertDeltas + SHA-256 guard)   probes.py (Gate 0a / 0p-1..4)
          hssd.py (Retired HSSD v3.1/v3.2 negative ablation — kept for audit reproducibility)
          d1_lora.py (Sprint 2B parameter-matched d=1 LoRA control — A2 gate completed)
          loading.py   introspect.py   toy.py
  memory/ kv_blob.py   esm.py   engram.py (Isolated LSA-NL primitives — frozen pending Phase-3 Option A/B + K0 GREEN)
  train/  stack.py (cumulative v2/v3 delta stack)   trainer.py (LM + long-prefix + BPTT)
          bptt.py (SegmentedKVBPTTRunner 4x32K)     rl.py (GRPO/RSI)
          optim.py (fused APOLLO)   loss.py (CCE/chunked)   checkpoint.py
  infer/  engine.py (OptimizedLoopInferenceEngine: R=1/2/3, chunked prefill, FP8/INT4 SharedKV)
          hf_custom_modeling.py (standalone Qwen36LoopHSSDConfig & Qwen36LoopHSSDForCausalLM)
  export_pack.py (Whole Model Pack sharded safetensors exporter & low-disk HF Hub streamer)
  data/   registry.py  adapters.py  packing.py  mixture.py  decontam.py (13-gram)  sirsi_dataset.py
  eval/   generate.py  scorers.py  registry.py (16 frontier benchmarks)  runners.py
          sprint2_audit.py  sprint2_reasoning.py  kill_gate_k0.py  kernelbench.py  external.py (Harbor / tau-bench)  server.py
  hub.py (HF commit sync, 230 GB disk guard, Hub loader)
  env/doctor.py   debug.py (structured crash reports)   colab.py   cli.py
configs/  base.yaml, model/, stages/ (Clean v2 & historical v3), eval/suite.yaml, local/
notebooks/colab_probe.ipynb  colab_train_e2e.ipynb  colab_infer_eval.ipynb  colab_train.ipynb
```

## Local Development (macOS Apple Silicon / CPU)

```bash
make venv     # create .venv with torch + pytest + ruff
make check    # Python 3.9 AST check (.py + .ipynb) + ruff lint + full pytest suite
.venv/bin/python -m qloop probe -c configs/local/toy_lm.yaml --structured --seq-len 64
.venv/bin/python -m qloop train -c configs/local/toy_lm.yaml   # smoke-test looped LM + D-LSA
.venv/bin/python -m qloop train -c configs/local/toy_rl.yaml   # smoke-test looped GRPO + gate
```

## End-to-End Clean v2 Colab Workflow (`Probe → Train & Validate → Ship Pack`)

1. **Calibrate (`notebooks/colab_probe.ipynb`)**: Run zero-training `Gate -1` + `Gate 0a` + `Gate 0p-1..4` probes (`BASE_PRECISION = "nvfp4"` `~21–24 GiB`, or `"fp8"` `~35 GiB`):
   ```python
   from qloop.colab import setup_env, run_probe_notebook_suite
   setup_env(hf_repo="TassP0lar/Qwen3.6-35B-A3B-Loop64", base_precision="nvfp4")  # sets HF_XET_HIGH_PERFORMANCE=1 & verifies kernels>=0.18.2,<0.19.0
   report = run_probe_notebook_suite(
       config_path="configs/stages/s0_probe.yaml",
       base_precision="nvfp4",  # "nvfp4" | "fp8" | "bf16"
       push_to_hub=True,
   )
   ```
2. **Train Clean v2 Stages (`notebooks/colab_train_e2e.ipynb`)**: Self-resumes across Colab 24h sessions (`s0_probe → s1_loop_a6b → s3_v2_long_1m_lsa → s2_v2_joint_bptt → s4_v2_rl`) and streams sharded `safetensors` (`< 6 GB` peak temporary SSD) only after verified completion gates pass:
   ```python
   from qloop.colab import setup_env, run_v3_e2e_and_ship_pack
   setup_env(hf_repo="TassP0lar/Qwen3.6-35B-A3B-Loop64", base_precision="nvfp4")
   run_v3_e2e_and_ship_pack(
       hf_repo="TassP0lar/Qwen3.6-35B-A3B-Loop64",
       pack_repo="TassP0lar/Qwen3.6-35B-A6B-LoopHSSD-Pack",
       base_precision="nvfp4",  # "nvfp4" | "fp8" | "bf16"
       time_budget_hours=21.5,
       stream_low_disk=True,
   )
   ```
   Or export / stream a validated stage checkpoint directly via CLI:
   ```bash
   python -m qloop export-pack -c configs/stages/s2_v2_joint_bptt.yaml --ckpt runs/s2_v2_joint_bptt \
       --push-repo TassP0lar/Qwen3.6-35B-A6B-LoopHSSD-Pack --stream-low-disk
   ```

## Shipped On-Weight Inference (`OptimizedLoopInferenceEngine` & Hugging Face `AutoModel`)

```python
from qloop.infer import InferenceConfig, OptimizedLoopInferenceEngine

engine = OptimizedLoopInferenceEngine.from_pretrained(
    "TassP0lar/Qwen3.6-35B-A6B-LoopHSSD-Pack",
    cfg=InferenceConfig(prefill_chunk_size=4096, fp8_kv_cache=True),
)
# Switch dynamically per request: R=1 (40L, 3.454B eq.) | R=2 (64L, 4.916B eq.) | R=3 (88L, 6.378B eq.)
with engine.depth(3):
    out = engine.generate(
        "Prove that there are infinitely many primes p = 1 (mod 4).",
        max_new_tokens=2048,
        temperature=0.0,
    )
    print(out.text, out.metrics)
```

Standard Hugging Face `AutoModelForCausalLM` (`trust_remote_code=True`) and stage-sync `load_qloop_from_hub` are also supported out of the box:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("TassP0lar/Qwen3.6-35B-A6B-LoopHSSD-Pack", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "TassP0lar/Qwen3.6-35B-A6B-LoopHSSD-Pack", trust_remote_code=True, torch_dtype="auto"
)
```
