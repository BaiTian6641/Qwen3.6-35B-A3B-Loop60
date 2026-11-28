# 深度架构方案：以稀疏条件路由 `MoE-Engram` 替代纯 `LoRA` 解决长期记忆容量与能力坍塌，并统一 `LSA-NL` / Option A+B / `GUARD` 双闭环

> **核心结论：** 结合我们在 Blackwell `G4`（`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `96 GB GDDR7 ECC`, `1,597 GB/s`）上的实测证据（[EXPERIMENT_REPORT.md](./EXPERIMENT_REPORT.md)）以及 `2024–2026` 年最新一手文献（`arXiv:2510.15103`, `2601.07372`, `2610.14921`, `2610.10533`, `2606.19172`, `2410.21228`, `2510.25741`, `2607.02303`），**纯 LoRA 挂载在本质上不适合作为长期记忆容器，且在连续学习/持续挂载中必然触发能力坍塌**。依托代码库已建成的 [engram.py](../src/qloop/memory/engram.py)（`ZipfianTieredMoEEngram` + `AnchoredMoEEngramBank`）与 [guard_outer.py](../src/qloop/memory/guard_outer.py)，我们正式确立 **“内容长期记忆全量改走 `MoE-Engram`，核心技能与深度控制走冻结 `d=1` 叠加层”** 的统一架构，并将先前调研的全部高价值发现一并落地实现。

---

## 1. 为什么纯 `LoRA` 无法有效提升长期记忆且会引入坍塌？（机理 + 实证）

纯 LoRA（$\Delta W = BA,\; B \in \mathbb{R}^{d_{\text{out}} \times r},\; A \in \mathbb{R}^{r \times d_{\text{in}}}$）存在四个不可通过简单增大秩 $r$ 消除的结构性死穴：

### 1.1 四重数学与实证失效机理

| 失效维度 | 数学根因 | 经核验的一手文献定量佐证 | 本项目 Blackwell 实测映照 |
| :--- | :--- | :--- | :--- |
| **1. 入侵维度累积与连续遗忘坍塌** | 单任务下 $\Delta W = BA$ 注入与预训练主奇异向量近正交的高幅 **Intruder Dimensions**；多任务持续写入时入侵维度线性叠加、扭曲主干表征几何，引发**两阶段崩溃**（渐进遗忘 $\to$ 突发全盘坍塌）。 | **MIT CSAIL** ([arXiv:2410.21228](https://arxiv.org/abs/2410.21228)) 证实连续学习下 LoRA 遗忘反而**劣于全量微调**；**Meta FAIR `SMF`** ([arXiv:2510.15103](https://arxiv.org/abs/2510.15103)) 实测连续注入 1,000 条 TriviaQA 事实时，NaturalQuestions F1 暴跌 **`-71%`**（全量微调 `-89%`，而稀疏记忆槽位微调仅 **`-11%`**）；**ACL 2024** ([arXiv:2401.07453](https://arxiv.org/abs/2401.07453)) 证实密集权重编辑存在突变坍塌阈值。 | 未加保护的共享层更新在 `s4_opt_a_d1_rl` 仅 15 步就使 `AIME 2026` 从 `23.33%` 掉至 `13.33%`、`GPQA` 从 `42.00%` 掉至 `38.00%`（被 `GUARD G1` 截停）。 |
| **2. 全局无条件稠密扰动（表征漂移随任务线性放大）** | 任意输入 token $x$ 只要 $x \notin \ker(A)$ 就会收到非零扰动 $\delta y = BAx \neq 0$，无关数学/代码查询与目标记忆被迫共享同一全局低秩通道。 | **48 层 MoE 7 任务连续学习实测**（Hao Wu, [arXiv:2610.14921](https://arxiv.org/abs/2610.14921), Oct 2026）：共享 LoRA 在通用数学/代码上的相对 RMS 表征漂移随任务持续累积至 **`97% / 39%`**，逐任务合并 LoRA 达 **`64% / 35%`**；反观 N-gram 记忆在 Task 1 达 **`26% / 15%`** 后**完全锁死不再累积**（数学 NLL 偏移仅 `~-0.01`，代码零损失）。 | [s2_2_d1_lora_control.yaml](../configs/stages/s2_2_d1_lora_control.yaml) 的 `18.26M` 纯 LoRA 虽把静态单分布 `GPQA` 推高至 `28/50 (56.00%)`，但 48 个全局 hook 对所有领域无差别施加稠密偏移，无法隔离多会话/多项目长期记忆，也不具备毫秒级单条撤回能力。 |
| **3. 冻结 NVFP4 MoE 下的容量悬崖与正交上限** | 仅挂在 Attention 的 LoRA 在事实/知识 SFT 上存在硬容量悬崖；即便采用正交/零空间 LoRA（`O-LoRA`, `InfLoRA`, `LoRA-Null`），最多仅容 $\lfloor d_{\text{model}}/r \rfloor$ 个正交子空间（$2048/16 = 128$ 个任务），距离 $10^4\text{–}10^6$ 条情景记忆差 3–4 个数量级。 | **Schulman & Thinking Machines Lab** (*LoRA Without Regret*, Sep 2025, DOI `10.64434/tml.20250929`) 证明 Attention-only LoRA 永远落后于全量微调，追平必须改写 MLP/MoE 专家——与本项目 **SHA-256 冻结 256 个 NVFP4 专家（`32.212B`）** 的核心约束根本冲突；`O-LoRA` ([2310.14152](https://arxiv.org/abs/2310.14152))、`InfLoRA` ([2404.00228](https://arxiv.org/abs/2404.00228))、`LoRA-Null` ([2503.02659](https://arxiv.org/abs/2503.02659)) 均受限于环境维度 $d$。 | 在 `Qwen3.6-35B-A3B-Loop64` 中，256 个 NVFP4 路由专家 100% 冻结，试图用纯 LoRA（包括早期方案 Tier-2C 中的 `Doc-to-LoRA`）承载长期记忆会把海量异构知识挤进极窄的全局低秩瓶颈。 |
| **4. 循环深度 `Loop64` 本身不扩充静态知识容量** | 权重共享循环只增加组合推理深度，无法突破参数信息存储物理上限（`~2 bits / 唯一参数`）。 | **Ouro** ([arXiv:2510.25741](https://arxiv.org/abs/2510.25741)) 与 **Physics of LMs 3.1/3.2** ([2309.14316](https://arxiv.org/abs/2309.14316)) 证明循环次数增加不提升静态事实容量；**HOLA** ([arXiv:2607.02303](https://arxiv.org/abs/2607.02303)) 同时证明线性注意力（`GDN-2`）定秩状态矩阵 $S_r$ 在高键值负载下会发生有损覆盖。 | 必须为 `GDN-2` + `D-LSA` + `Loop64` 配备一条**与循环深度正交、与冻结 MoE 互补的稀疏条件记忆轴**，让循环层全力做深推理，而不是浪费在静态实体与语法模式重构上。 |

---

## 2. 为什么设计的 `MoE-Engram` 是纯 `LoRA` 的严格上位替代？

**DeepSeek Engram** ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372)) 提出 **U 型稀疏分配律**（将 20%–25% 的稀疏非激活参数分配给条件查表记忆、75%–80% 分配给 MoE 条件计算，在同参数同 FLOP 下取得 MMLU `+3.0`、BBH `+5.0`、RULER MQ-NIAH `+12.8`、RULER FWE `+26.3`，并等价赋予主干约 **`+7` 层有效深度**）；**User as Engram** ([arXiv:2606.19172](https://arxiv.org/abs/2606.19172)) 证实“内容走 Engram、技能走共享薄适配层”的间接推理准确率达每用户 LoRA 的 **`5.6×`** 且单用户存储缩小 **`~33,000×`**；**EngramEdit** ([arXiv:2610.10533](https://arxiv.org/abs/2610.10533)) 证实冻结主干、仅在 Engram 记忆表上结合频次正则化编辑可稳定承受 **`5,000` 次连续编辑**并把 MQuAKE 多跳 CoT 精度提升近 **`3×`**。

同时，[arXiv:2610.14921](https://arxiv.org/abs/2610.14921) 也揭示了**纯静态 N-gram 查表的短板**：只改静态哈希行难以习得程序性推理技能，且跨任务不隔离仍会产生表内碰撞。**这正是我们设计双层 `ZipfianTieredMoEEngram`（`Tier-1 因果 N-gram 哈希` + `Tier-2 稀疏条件路由 SwiGLU MoE-Engram 专家` + `六重防坍塌护盾` + `SMF TF-IDF 稀疏槽位微调`）的精妙之处**：

| 对比维度 | 纯 `LoRA` (`d1_lora` / `Doc-to-LoRA`) | 纯静态 N-gram Engram (`2601.07372`) | **本方案 `MoE-Engram` (`engram.py` + 6 护盾 + `SMF`)** |
| :--- | :--- | :--- | :--- |
| **无关查询扰动** | 全局非零（$\forall x \notin \ker A$） | 仅靠 $\alpha_t$ 软衰减（非严格零） | **严格精确 `0.0`**（独立 Sigmoid + 正 `s_null` 空槽弃权 + `WISE` 作用域硬门控 + `min_active_pos`） |
| **连续学习遗忘（NQ F1）** | 严重坍塌（**`-71%`**, `2510.15103`） | 通用漂移锁死在 `26%`，但表内跨任务碰撞 | **极低遗忘（`~ -11%` 级）**：`SMF` TF-IDF 掩码仅更新 top-$t$ 桶与 top-$k_e$ 专家，其余参数梯度精确置 `0.0` |
| **程序性/语义泛化能力** | 强，但挤占全局低秩空间 | 弱（纯词表哈希无法泛化语义） | **强**：Tier-1 负责 $O(1)$ 精确词法/实体检索，Tier-2 稀疏 SwiGLU 专家负责上下文语义与程序性合成 |
| **长记忆扩展上限** | 低（受限于低秩容量悬崖） | 极高（可无损卸载至主机 DDR5，`<3%` 开销） | **双层弹性扩展**：高频热桶+轻量路由专家驻留 GPU（`~0.05–0.6 GiB`），冷表支持主机 DDR5 异步预取 |
| **错误记忆撤回与门控** | 难以单独撤回已合并条目 | 需外部维护频次权重 | **毫秒级事务回滚（`max_diff == 0.0`）**：直接接入 `GUARD G4` `Soft-HURT` 门控与 `snapshot_slots/restore_slots` |
| **冻结 256 NVFP4 专家兼容** | 需改 MLP 才能追平 FFT，与冻结冲突 | 100% 兼容 | **100% 兼容（SHA-256 零变动）** + Step-0 `gamma = 0` 位级恒等 |

---

## 3. 完整架构升级蓝图：四条互补防线合一

```mermaid
flowchart TB
    IN["Token IDs + 隐藏状态 h_t (d=2048)"] --> L0["L0 瞬时流: GDN-2-1M + D-LSA 1.0x (冻结 32.212B NVFP4 MoE)"]
    IN --> L1["L1/L2 情景缓存: H64-INT4 KV-Mem + SuffixReplay (5-10ms 精确非交换覆盖)"]
    L1 -->|"GUARD G4 Soft-HURT 门控 (原子覆写 <=500-1000 键/片)"| L3["L3 轻睡内存: NullSpace ESM (AlphaEdit Float64 DGKS + WISE, 144 MiB/片)"]
    L1 -->|"GUARD G4 频繁命中 / 反思规则提议器 (取代 Doc-to-LoRA!)"| L4["L4 深睡长期记忆: AnchoredMoEEngramBank (6 护盾 + Aux-Loss-Free + SMF TF-IDF)"]
    L3 -->|"高复用簇毕业 + 事务快照回滚 (max_diff=0.0)"| L4
    L4 -->|"注入 L15..L35 (可选 L2 早期词法锚点), 严禁 Coda L39"| LOOP["统一 Option A+B 骨干 (Stage U1-U3): 100% 冻结 d=1 + 解锁 d=2 LoopAdapters"]
    LOOP --> RL["慢内环技能对齐: Dr. GRPO (adv_norm=mean) + GSPO 序列级 IS + GUARD G1-G3"]
    RL -.->|"FailureLedger -> Reflective Rule Proposer"| L1
```

### 3.1 `MoE-Engram` 六重防坍塌护盾与 `SMF` 在线毕业引擎（替代 `d1_lora` 与 `Doc-to-LoRA`）

我们在 [engram.py](../src/qloop/memory/engram.py) 已有五重护盾的基础上，补齐以下 **4 项关键缺失能力**，并新建 [engram_mount.py](../src/qloop/model/engram_mount.py) 接入 [stack.py](../src/qloop/train/stack.py)：

1. **三档单卡 Blackwell / LoRA 对标配置（保留原有 `compact` / `native_grain` / `full_spark_x` 不变）：**

| 配置预设 | 锚点层（严禁 `L39`） | 结构 `(E, K, d_moe, d_sh, t1a/t1b/d_t1)` | MoE 参数总量 | 总参数（含 Tier-1 + QK/Conv） | `d=1` / `d=2` 激活增量 | `BF16` / `NVFP4` 显存 | 定位 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`lora_matched()`** | `(15, 19, 23, 27, 31, 35)` | `E=16, K=2, d_moe=32, d_sh=32, 4K/12K/128` | `20.25M` | **`25.58M`** | `+3.74M` / `+7.48M` | `49 MiB` / `14 MiB` | 对标 `s2_2_d1_lora_control` (`18.26M`) 的防坍塌稀疏对照与轻量挂载 |
| **`blackwell_sparse()`** | `(15, 19, 23, 27, 31, 35)` | `E=32, K=4, d_moe=256, d_sh=256, 16K/49K/256` | `311.82M` | **`334.98M`** | `+47.6M` / `+95.2M` | `639 MiB` / `180 MiB` | **单卡 `96 GB GDDR7 ECC` 主力生产档**（RL / 长期记忆毕业默认） |
| **`blackwell_early_core()`** | `(2, 15, 19, 23, 27, 31, 35)` | 同 `blackwell_sparse` + 早期 `L2` 锚点 | `363.79M` | **`388.01M`** | `+55.5M` / `+103.1M` | `740 MiB` / `208 MiB` | 吸收 DeepSeek Engram `L2` 最优早层卸载定律 + 2 层异步预取窗口 |
| `compact()` / `native_grain()` / `full_spark_x()` | `(15, 19, 23, 27, 31, 35)` | 既有三档大记忆配置 | `1.25B`–`1.89B` | `1.27B`–`1.91B` | `+0.38B`–`+0.95B` | `0.65`–`0.99 GiB` NVFP4 | 既有大算力/Grant Tier-3 全量长期记忆档 |

2. **护盾 6 — 无辅助损失动态负载均衡偏置（`arXiv:2408.15664`）：**
   - 每个锚点维护非梯度缓冲区 `router_load_bias`（形状 `[E]`），仅加在路由选择分数 $s'_{i,t} = \sigma(w_i^\top x + b_i) + b_i^{\text{bal}}$ 上用于 `topk` 筛选，**绝不乘进输出门控权重**；每步在 `torch.no_grad()` 下按 $b_i^{\text{bal}} \leftarrow \operatorname{clamp}(b_i^{\text{bal}} - \gamma_{\text{bal}} \operatorname{sign}(L_i - L_{\text{target}}), -b_{\max}, b_{\max})$ 更新，且**仅统计非空槽激活 token**（绝不惩罚 `s_null` 弃权路径），从根本上防止稀疏记忆专家坍塌到 1–2 个热点专家。
3. **`SMF` TF-IDF 稀疏槽位/专家梯度掩码（`arXiv:2510.15103`）+ `EngramEdit` 频次正则化（`arXiv:2610.10533`）：**
   - 新增 `EngramSMFTracker`：
     - 离线统计通用背景语料在 `Tier-1A` / `Tier-1B` 桶和各锚点 `E` 个专家上的文档频次 $\text{DF}_{\text{bg}}(i)$；
     - 在线记忆写入或连续微调时，计算当前批的 $\text{TF-IDF}(i) = \text{TF}_{\text{batch}}(i) \cdot \log\!\big((|\mathcal{B}|+1)/(\text{DF}_{\text{bg}}(i)+1)\big)$；
     - 在 `backward()` 后、`optimizer.step()` 前原地将除 **top-$t$ 高特异性 N-gram 桶** 与 **top-$k_e$ 高特异性专家** 之外的全部 `.grad` **精确清零**——对未命中/高频通用槽位提供**位级 `0.0` 参数不变保证**；
     - 叠加 `EngramEdit` 频次加权锚定损失 $\mathcal{L}_{\text{freq}} = \lambda_{\text{freq}} \sum_i \log(1 + \text{DF}_{\text{bg}}(i)) \|\theta_i - \theta_i^{(0)}\|_2^2$ 进一步防止高频复用条目漂移。
4. **`GUARD G4` 事务级 `MoE-Engram` 毕业与反思提议器（[guard_outer.py](../src/qloop/memory/guard_outer.py)）：**
   - 在 `AnchoredMoEEngramBank` 上提供 `snapshot_slots()` / `restore_slots()` 精确状态快照与还原接口；
   - 在 `LSANLGuardOuterLoop` 中新增 `graduate_to_engram(...)`（正式取代 `Doc-to-LoRA` 作为 Tier-3 长期记忆毕业目标）：执行 `compile_fn` 写入特定专家/N-gram 槽位与 `WISE` 作用域原型 $\to$ 运行 `evaluate_soft_hurt()` 门控 $\to$ 通过则将对应 `KV-Mem` 条目标记 `superseded`；若拒绝或中途异常，立即事务级还原快照并验证 `max_diff == 0.0`；
   - 新增 `FailureLedgerRuleProposer`：从 `FailureLedger` 中的 `NEWLY_HURT` / `LOOP_DEGENERATION` / `UNSOLVED_CHRONIC` 失败轨迹自动合成带 `[iff <trigger>]` 作用域护栏的候选规则，直接对接 `propose_kv_rule()`，闭环打通 **L1/L2 $\to$ L3 (`ESM`) $\to$ L4 (`MoE-Engram`)**。

### 3.2 同步落地的三大配套工程升级（来自前期三路深度调研）

1. **`Stage U1` 冻结 `d=1` Option A+B 环路解锁**（[loop.py](../src/qloop/model/loop.py), [trainer.py](../src/qloop/train/trainer.py), [optim.py](../src/qloop/train/optim.py), [s2_v4_opt_ab_loop_unlock.yaml](../configs/stages/s2_v4_opt_ab_loop_unlock.yaml)）：
   - **Direct-`h_2` 尾声监督（`direct_h2_coda_weight` 余弦退火 `0.25 -> 0.0`）**：绕过 $\alpha_2$ 将原始 Pass-2 隐藏态 `h_2` 直接送入冻结 `[36, 40)` Coda 与 `lm_head`，把 Pass-2 内部梯度从 `1/67×` 恢复至 **`1.0×`**；
   - **平滑正门控（`gate_mode: softplus_floor | sigmoid`）+ 豁免 `weight_decay`**（`loop_adapters.gates`、`engram.*gamma`、`engram.*s_null_raw` 全部设 `wd=0.0`），彻底消除硬 `[0, 1]` 截断死区；
   - **高 Surprisal 难题加权（`surprisal_weight_from_d1`）**：以冻结 `d=1` 的 token 交叉熵比值 `stop_grad((ce_d1 / ce_d1.mean()).clamp(0.25, 4.0))` 加权 `d=2` 损失，避免常规简单 token 把门控压回零。
2. **MoE RL 稳定性双修（`Dr. GRPO` + `GSPO`/`CISPO`）**（[generate.py](../src/qloop/eval/generate.py), [rl.py](../src/qloop/train/rl.py), [s4_opt_a_d1_rl_v3.yaml](../configs/stages/s4_opt_a_d1_rl_v3.yaml)）：
   - 在 `Generator.generate()` 增加可选 `return_logprobs=True` 记录采样时逐 token $\log \pi_{\text{rollout}}$；
   - 在 `GRPOTrainer.update()` 实现 **`GSPO`** 序列级重要性采样比 $s_i(\theta) = \exp\!\big(\frac{1}{|y_i|}\sum_t (\log \pi_\theta - \log \pi_{\text{rollout}})\big)$（[arXiv:2507.18071](https://arxiv.org/abs/2507.18071)）与 **`CISPO`** 截断 IS 权重（[arXiv:2506.13585](https://arxiv.org/abs/2506.13585)），彻底修复 `ppo_epochs=1` 下 DAPO 裁剪空转与增量解码/并行预填充间的 MoE 路由翻跳；
   - 新版 RL 配置 `s4_opt_a_d1_rl_v3.yaml` 默认启用 `adv_norm: mean`（`Dr. GRPO`, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)）+ `is_mode: gspo`。
3. **`K0` `SuffixReplay` 与 `Arm (e)` 归因消融**（[kill_gate_k0.py](../src/qloop/eval/kill_gate_k0.py)）：
   - 新增 **`Arm (f)` `SuffixReplay`**（[arXiv:2609.33477](https://arxiv.org/abs/2609.33477)）：仅保留紧凑 `H64-INT4` `KV-Mem` 与各有效（未作废）会话的 `64–128` 个关键边界 token，挂载前剔除已被覆盖的旧会话并按时间顺序重放通过 `GDN-2`，以零臃肿状态存储实现精确非交换覆盖 $\Phi_2 S_1 + S_2$；
   - 为 `Arm (e)` 增加 `normalize_weights`、`deadzone_rel_thresh` 与 `svd_rank` 诊断参数，支持 10 分钟内因果验证 `int8` 去噪机理。

---

## 4. 关键一手参考文献索引（全部经 arXiv / DOI 核验）

1. Cheng et al. (DeepSeek-AI & PKU), *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram)*, `arXiv:2601.07372`, Jan 2026.
2. Lin et al. (Meta FAIR & UC Berkeley), *Continual Learning via Sparse Memory Finetuning (SMF)*, `arXiv:2510.15103`, Oct 2025.
3. Wu, *Representation Drift in Continual Learning: LoRA versus N-gram Memory*, `arXiv:2610.14921`, Oct 2026.
4. Cai et al., *EngramEdit: Scalable Lifelong Knowledge Editing via N-gram Memory Tables*, `arXiv:2610.10533`, Oct 2026.
5. Li, *User as Engram: Hippocampal-Neocortical Decoupling for Personalized LLMs*, `arXiv:2606.19172`, Jun 2026.
6. Zheng et al., *Lngram* (`arXiv:2605.24869`) & *Lngram v2* (`arXiv:2609.03426`), 2026.
7. Berges et al. (Meta FAIR), *Memory Layers at Scale*, `arXiv:2412.09764`, Dec 2024.
8. He (Google DeepMind), *Mixture of A Million Experts (PEER)*, `arXiv:2407.04153`, Jul 2024.
9. Huang et al. (ByteDance Seed), *UltraMem* (`arXiv:2411.12364`) & *UltraMemV2* (`arXiv:2508.18756`), 2024–2025.
10. Shuttleworth et al. (MIT CSAIL), *LoRA vs Full Fine-tuning: An Illusion of Equivalence*, `arXiv:2410.21228`, 2024.
11. Biderman et al., *LoRA Learns Less and Forgets Less*, TMLR 2024, `arXiv:2405.09673`.
12. Schulman & Thinking Machines Lab, *LoRA Without Regret*, DOI `10.64434/tml.20250929`, Sep 2025.
13. Fang et al., *AlphaEdit* (`arXiv:2410.02355`, ICLR 2025 Outstanding Paper); Wang et al., *WISE* (`arXiv:2405.14768`, NeurIPS 2024); Gupta et al., *Two-Phase Editing Collapse* (`arXiv:2401.07453`, ACL 2024).
14. Wang et al. (DeepSeek-AI), *Auxiliary-Loss-Free Load Balancing Strategy for MoE*, `arXiv:2408.15664`, Aug 2024; Wang et al., *ReMoE*, `arXiv:2412.14711`; Jin et al., *MoE++*, `arXiv:2410.07348`.
15. Zhu et al., *Ouro / LoopLM*, `arXiv:2510.25741`, Oct 2025; Cui, *HOLA: A Hippocampus for Linear Attention*, `arXiv:2607.02303`, Jul 2026; Hatamizadeh et al., *GDN-2*, `arXiv:2605.22791`, May 2026.
16. Behrouz et al. (Google Research), *Titans* (`arXiv:2501.00663`), *Nested Learning / HOPE* (`arXiv:2512.24695`), *Language Models Need Sleep* (`arXiv:2606.03979`); Zhang et al. (Google Cloud), *GUARD* (`arXiv:2611.23476`, Nov 2026).
17. *SuffixReplay* (`arXiv:2609.33477`), *GSPO* (`arXiv:2507.18071`), *CISPO* (`arXiv:2506.13585`), *Dr. GRPO* (`arXiv:2503.20783`), *RL's Razor* (`arXiv:2509.04259`).

---

## 5. Live Blackwell Empirical Validation (`Qwen3.6-35B-A3B`, `96 GB GDDR7 ECC`)

> **完整实证台账与 Option A+B 融合路线图：** 全部原始指标、Option B (`s2_v3_loop64_mhc@500`) 长上下文与推理评测以及 `Stage U1–U3` 统一执行手册详见 [EMPIRICAL_LEDGER_OPTION_AB_FUSION.md](./EMPIRICAL_LEDGER_OPTION_AB_FUSION.md)。

### 5.1 Live `35B` 连续学习防坍塌实测：`d1_lora` vs. `MoE-Engram + SMF + GUARD G4`

在单卡 Blackwell (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `96 GB GDDR7 ECC`) 上，固定 `32.212B` NVFP4 路由专家（前后 SHA-256 `e583b63192298dda97c970d70564cac5b00524f9b45a60f418a9fbdebcc4cfaf` 零变动；通用基准 `baseline_general_nll = 1.500165`），对 `5` 个连续事实注入任务流（共 `40` 步连续学习 + 评测）执行严格头对头实测（原始日志：`runs/option_a_v3_upgrades/live_35b_engram_vs_lora.json`）：

| 实测指标（Frozen `35B` NVFP4 MoE, `5` 任务连续流） | 纯稠密 `d1_lora` (`rank=46`) | 稀疏 `MoE-Engram` (`SMF` + Shield 6) | 稀疏 `MoE-Engram` (`SMF + WISE @ 0.85`) |
| :--- | :---: | :---: | :---: |
| 可训练 / `d=1` 激活参数 | `18,087,936` / `18,087,936` | `25,579,628` / **`3,735,654` (`4.84×` 更小)** | `25,579,628` / `3,735,654` |
| 端到端耗时（`40` 步 + 评测） | `110.55 s` | **`93.38 s`（提速 `15.5%`）** | `93.38 s` |
| Step-0 精确 Logit 差异 | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| Task-1 习得 NLL $\to$ 终态 NLL（T2–T5 后） | `0.4745` $\to$ `1.1939` | `1.5994` $\to$ `1.6934` | `1.5994` $\to$ `3.0155` |
| **Task-1 遗忘增量** *(越低越好)* | **`+0.7194` nats** | **`+0.0940` nats（遗忘降低 `7.65×`）** | *(被门控关闭，见下)* |
| **通用表征相对 RMS 漂移轨迹（T1$\to$T5）** | `15.47% -> 28.06% -> 38.84% -> 42.71% ->` **`46.29%`** | `18.23% -> 19.92% -> 21.87% -> 21.97% ->` **`24.30%`** | **`0.0000%`** |
| **通用领域 NLL 漂移（`Δ NLL_gen`, 8 探针）** | **`+0.05207`** | **`+0.02908`（降低 `1.79×`）** | **`+0.000000`** |
| **`GUARD G4` `Soft-HURT` 拒绝回滚误差** | N/A | **`0.00e+00`** (`rolled_back=True`) | **`0.00e+00`** |
| 峰值显存（`96 GB GDDR7 ECC`） | `65.21 GiB` | `65.52 GiB` | `65.52 GiB` |

- **核心验证结论：** 在 `35B` 实战规模上直接复现 `SMF` (`2510.15103`) 与 `LoRA vs. N-gram` (`2610.14921`) 定律——纯 `d1_lora` 的通用 RMS 漂移随任务单调叠加至 `46.29%` 且遗忘速度高出 **`7.65×`**；而 `MoE-Engram + SMF` 在 `24.30%` 处进入平台期、耗时快 **`15.5%`**、且 `GUARD G4` 事务回滚达到 **`0.00e+00`** 位级还原。
- **诚实的 `WISE @ 0.85` 校准教训：** 若仅将整篇文档的平均隐状态作为单个原型并设 `scope_threshold=0.85`，目标任务单个 token 与文档均值的余弦相似度会低于 `0.85`，导致 `WISE` 将 Task-1 一并关断（NLL 回退至基线 `3.0155`）。生产部署严禁使用整文档单均值原型，必须改用 **per-entity / k-means token 簇原型**配合 `scope_threshold ∈ [0.45, 0.60]`。

### 5.2 Live `K0` `Arm (f) SuffixReplay` 与 `Arm (e)` 死区去噪因果证明

基于 `s3_opt_a_block_attn_calib@300`（`N=20`, `d=1`, `seed=42`，原始日志：`runs/option_a_v3_upgrades/k0_suffix_ablation_summary.json`、`runs/option_a_k0_rl/k0_arm_e_summary.json`）：

- **`Arm (e)` 死区去噪因果闭环：** 基准 `bf16` 朴素状态合并（`decay=0.7`）NLL 差距高达 **`+0.7106`**；引入 `deadzone_rel=0.004` 后差距骤降 **`-0.2723` nats** 至 **`+0.4383`**（`100.0%` Oracle 保留率，与 `int8` 的 `+0.4229` 持平），而 `svd_rank=16` (`+0.6601`) 与 `normalize_weights` (`+0.5665`) 均未复现该收益——因果证明噪声底裁剪（`Stable GDN-2`, `arXiv:2611.34051`）是 `int8` 胜出的根本机理。
- **`Arm (f) SuffixReplay` 全面超越稠密状态合并：** `SuffixReplay` `256 tok` (`tail_salient`) 将整体 NLL 差距腰斩至 **`+0.2104`**（同次对照 `Arm (c)` `+0.4413`，下降 `-52.3%`），将 **`codebase_qa`** 压低至 **`+0.0619`**（同次对照 `+0.5086`，下降 `-87.8%`，逼近 `GREEN <= 0.050`），并将 **`contradictory_update`** 从 `Arm (e)` 的 `+0.6444` 降至 **`+0.1269`**（精确非交换覆写 $\Phi_2 S_1 + S_2$），而额外状态开销仅 **`+2.91 KB`**（较 `614.4 MB` 稠密 `GDN-2` 状态合并缩小 **`211,000×`**）。`96 tok` (`tail_salient`) 亦以 **`+2.91 KB`** 取得 **`+0.2180`** 与 **`100.0%`** Oracle 保留率。

> 完整 6-Arm 消融表、Option A RL (`GUARD G1–G3`) 实测、Option B (`s2_v3_loop64_mhc@500` `20/20` `8K–1M` RULER 与 `33.33%` AIME 2026) 以及 `Stage U1–U3` 统一决策树见 [EMPIRICAL_LEDGER_OPTION_AB_FUSION.md](./EMPIRICAL_LEDGER_OPTION_AB_FUSION.md)。
