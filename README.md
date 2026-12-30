# Longitudinal Medical Agent Benchmark

面向真实长程临床时间线的多数据集、多范式纵向医疗 Agent 评测基准。

本基准围绕**稀疏、长程、异步演进的多模态患者历史**，以统一的决策截点（`t_cut`）、证据可追溯标准和成本计量体系，系统评测不同纵向信息利用范式——**Tool Calling（按需工具检索）**、**Memory（持久化纵向记忆）** 与 **Hybrid（记忆与工具协同）**——在**性能、纵向增益与 Token 消耗**上的综合表现与帕累托权衡。

---

## 1. Motivation（研究动机）

1. **真实临床是稀疏且长程演进的，而非单次静态快照**
   现有大多数医疗大模型与 Agent 基准聚焦于单次就诊问答、医学执业考试或短窗口诊断，较少覆盖真实临床中最普遍的挑战：患者信息跨数月乃至数年分散在多次就诊与多种模态（化验、用药、生理信号、医学影像、临床事件）中，且天然具有**稀疏性、不规则间隔、数据缺失与动态变化**。

2. **需要把“纵向临床任务”与“Agent 信息访问范式”解耦**
   处理长程患者历史主要有三条技术路线：**按需查库（Tool Calling）**、**跨次记忆压缩与维护（Memory）** 以及 **记忆引导 + 精准回查（Hybrid）**。但现有工作往往将评测集绑定在特定系统架构或单一数据集上，难以在同一信息边界下公平回答两个核心问题：
   - 在不同性质的纵向临床任务中，**Tool Calling、Memory 与 Hybrid 各自的能力边界和失效模式是什么？**
   - 在追求高准确率与严格证据可追溯性的同时，**不同范式在 Token 消耗、交互步数与推理延迟上的效费比（Performance–Cost Trade-off）如何？**

---

## 2. Benchmark Overview（统一两类大任务架构）

本基准采用**与具体数据集解耦的通用框架**：所有接入的纵向临床数据集（如住院多模态 EHR、门诊慢病随访、重症时序记录、纵向影像复查等）均在同一套时间截点隔离（`t_cut`）、历史深度视图（`current / last / full`）、证据核验与成本计量协议下，将各自的子任务统一归入**两大互补任务类别**：

```text
                ┌────────────────────────────────────────────────┐
                │   Longitudinal Clinical Benchmark (Multi-DB)   │
                │   Unified t_cut Boundary · Evidence · Cost     │
                └───────────────────────┬────────────────────────┘
                                        │
            ┌───────────────────────────┴───────────────────────────┐
            ▼                                                       ▼
┌───────────────────────────────────────┐       ┌───────────────────────────────────────┐
│   Task 1: Explicit Longitudinal       │       │   Task 2: Implicit Longitudinal       │
│   (Sparse Long-Range Retrieval &      │       │   (History-Grounded Reasoning &       │
│    Evidence-Verified Reasoning)       │       │    Prospective Clinical Prediction)   │
│  · Longitudinal phenotype trajectories│       │  · Medication strategy transitions    │
│  · Cross-modal multi-hop / extrema    │       │  · Future treatment / follow-up plans │
│  · Longitudinal imaging comparison    │       │  · Longitudinal clinical prognosis    │
└───────────────────┬───────────────────┘       └───────────────────┬───────────────────┘
                    └───────────────────────┬───────────────────────┘
                                            ▼
             Evaluated Across Three Longitudinal Access Paradigms:
         [1] Tool Calling     [2] Longitudinal Memory     [3] Hybrid (Memory + Tool)
                                            │
                                            ▼
                 Joint Evaluation: Performance × Longitudinal Gain × Token Cost
```

### Category 1 · Explicit Longitudinal（显式纵向：稀疏长程检索与证据推理）
- **核心问题**：Agent 能否在稀疏、长程、跨模态的患者历史中，**准确找到、关联并核实**与临床问题直接相关的显式信息？
- **任务本质**：答案在决策截点 `t_cut` 之前**客观存在且唯一确定**，但分散在长程历史记录中，无法仅靠单次就诊快照作答。
- **实现范式无关**：显式纵向问题不绑定单一检索机制——既可通过数据库/工具按需查询，也可直接从持久化患者 Memory 中提取，或先由 Memory 定位线索再经工具回查验证。
- **典型子任务形态**：
  - 单模态纵向表型轨迹与趋势抽象（可控的历史深度消融探针）；
  - 跨模态多跳问答（历史极值定位、事件先后与时间间隔、跨模态最近邻匹配、条件筛选计数、全称陈述核查与反例查找）；
  - 跨时间点纵向影像对比判读。

### Category 2 · Implicit Longitudinal（隐式纵向：历史基线融合与前瞻临床推理）
- **核心问题**：当目标结论**尚未出现在截至 `t_cut` 的历史记录中**时，Agent 能否**自主识别相关病史基线**，并结合患者当前最新临床状态做出前瞻性临床推理与预测？
- **任务本质**：题目不显式规定检索路径，答案发生在 `t_cut` 之后；Agent 必须将检索或记忆得到的历史背景（既往治疗策略、合并症、化验基线、历史耐受情况）与本次最新状态融合推理。
- **典型子任务形态**：
  - 纵向用药策略与剂量调整前瞻预测（首次启用、重启、停药、延续、换药与显著剂量调整）；
  - 后续扩展数据集中的临床处置预测、随访策略与风险演变推断等。

### 两类任务对比

| 维度 | Task 1 · Explicit Longitudinal（显式纵向） | Task 2 · Implicit Longitudinal（隐式纵向） |
|---|---|---|
| **答案在 `t_cut` 前是否存在** | 存在且唯一确定（回顾性事实/状态） | 尚未发生（前瞻性临床决策/预测） |
| **纵向依赖方式** | 显式指向历史轨迹、极值、筛选条件或跨次对照 | 隐式依赖，需自主决定哪些历史基线服务于当前决策 |
| **核心考查能力** | 稀疏长程召回、跨模态多跳核验、抗近因偏置、证据溯源 | 主动信息收集、历史基线与当前急性状态融合、临床决策推理 |
| **历史消融的意义** | 验证是否真正覆盖更早历史而非仅看最近一次 | 验证长程历史对前瞻临床决策究竟带来增益还是引入噪声 |

---

## 3. Three Evaluated Paradigms（三种评测解法）

在固定相同底座模型（Backbone）与相同 `t_cut` 信息边界的前提下，本基准通过上述两类大任务及下属多数据集子任务，横向评判三种纵向 Agent 范式：

| 范式 | 工作机制 | 潜在优势 | 关键挑战与失效风险 |
|---|---|---|---|
| **Tool Calling（按需查库）** | 不保留跨次记忆；每次在 `t_cut` 通过只读工具按需检索结构化记录与原始影像 | 原始数据零压缩、精确数值与原始 `ref` 保真度高 | 多跳规划易漏查或重复查；长程多轮交互导致 Prompt Token 迅速膨胀、延迟较高 |
| **Memory（纵向记忆）** | 随患者时间线 `V1 → V2 → ... → Vk` 增量更新患者记忆；在 `t_cut` 直接从记忆提取并推理 | 决策期 Token 极省、几乎无需工具调用、响应快 | 有损压缩易丢失精确极值、反例、罕见既往用药与精确事件编号，导致显式核验失真或幻觉 |
| **Hybrid（记忆 + 工具协同）** | 用 Memory 维护患者纵向画像与检索线索，遇到精确数值、边界核验或影像比对时定向调用工具 | 有望在“性能–Token 成本”帕累托前沿取得最优平衡 | 路由策略难（何时直接信任记忆、何时必须回查原始记录） |

---

## 4. Evaluation Metrics（性能 × 纵向增益 × Token 消耗）

为全面刻画三种范式的真实能力与部署代价，评测体系同时报告三组核心指标：

1. **性能与证据忠实度（Effectiveness & Grounding）**
   - **任务准确率与分类质量**：Explicit 任务的答案准确率与 Macro-F1；Implicit 任务的去多数类偏置动作 Macro-F1（如 `action_macro_f1`）、长程敏感动作指标（如 `restart_f1`）与剂量方向 Macro-F1。
   - **证据可追溯性**：证据引用 F1（`evidence_f1`）与答案-证据联合正确率（`joint`），区分“真正基于有效历史得出结论”与“凭先验猜测或幻觉蒙对”。
   - **患者级公平聚合**：按患者互斥划分 `train / val / test`，同时报告样本平均与按患者平均（`patient_mean_*`）。

2. **纵向历史增益（Longitudinal Gain）**
   - 固定患者与题目，通过 `current`（仅本次）→ `last`（本次+上次）→ `full`（全部已发布历史）的受控历史消融（`--mode compare`），直接度量长程历史带来的增益（`full_minus_last`）以及“更早历史改变答案”关键子集的表现。

3. **效率与 Token 消耗（Efficiency & Cost）**
   - **分拆 Token 计量**（公平计入记忆维护与在线推理总开销）：
     - `memory_build_tokens`：跨住院构建/更新 Memory 的累计 Token（按患者平摊到各评测样本）；
     - `inference_tokens`：决策期 `prompt_tokens + completion_tokens`；
     - `total_tokens_per_case`：单题综合 Token 成本。
   - **交互与时间成本**：工具调用次数（`mean_calls`）、冗余调用率、端到端耗时（`elapsed_sec`）。
   - **效费比分析（Pareto Frontier）**：以 **性能（`joint` / `Macro-F1`）vs. 平均单题 Token 消耗** 刻画三种范式在不同任务与数据集上的帕累托前沿。

---

## 5. Current Dataset Instantiations（已接入数据集与规划）

| 数据集实例 | 状态 | Explicit Longitudinal 子任务 | Implicit Longitudinal 子任务 | 详细文档 |
|---|---|---|---|---|
| **MIMIC-IV v2**（多住院多模态 EHR：Lab / Med / ICU / ECG / CXR） | ✅ 50 人试点已完成并全量校验（1,239 题） | `phenotype`（纵向表型轨迹，676 题）<br>`cross_modal_qa`（6 类跨模态问答与跨次胸片对照，263 题） | `medications`（8 类用药策略与剂量变化预测，300 题） | [benchmark_v2.md](benchmark_v2.md) |
| **扩展纵向医疗数据集**（多中心 EHR / 随访 / 纵向影像等） | 🚧 规划扩展中 | 按统一 `t_cut` 与证据接口接入显式纵向子任务 | 按统一 `t_cut` 与前瞻标签接入隐式纵向子任务 | — |

---

## 6. Repository Structure & Quick Start

```text
.
├── README.md                          # 项目总览与通用评测框架说明（本文档）
├── benchmark_v2.md                    # MIMIC-IV v2 实例的详细规则与试点统计
├── preprocess/
│   ├── build_benchmark_v2.py          # MIMIC-IV v2 两任务统一构建入口
│   ├── tasks_v2.py / qa_v2.py         # 显式表型/跨模态 QA 与隐式用药目标定义
│   ├── tools_v2.py                    # 严格按 t_cut 隔离的只读工具会话 ToolSession
│   ├── verify_v2.py                   # 时间截点防泄漏与参考证据全量回放校验
│   └── examples_v2.py                 # 训练集可读样例生成器
├── evaluation/
│   ├── evaluate_v2.py                 # 离线重放评分器（支持 --mode current/last/full/compare）
│   └── pilot_openrouter_test.py       # Tool-Calling (ReAct) 原型试跑脚本（支持 .env 读取 API Key）
└── tests/
    ├── test_benchmark_v2.py           # 两任务标签、工具隔离与评分器单元测试
    └── test_qa_v2.py                  # 六类跨模态 QA 边界条件单元测试
```

### 常用命令（以 MIMIC-IV v2 实例为例）

1. **运行单元测试**
   ```bash
   /home/a1866823/.conda/envs/lang_wm/bin/python -m unittest discover -s tests -v
   ```

2. **构建并校验 MIMIC-IV v2 试点数据集**
   ```bash
   /home/a1866823/.conda/envs/lang_wm/bin/python -m preprocess.build_benchmark_v2 \
     --benchmark_dir ../Datasets/mimic-iv_longitudinal_agentic_datasets \
     --data_dir /home/a1866823/Project/Dataset/MIMIC-IV \
     --out_dir artifacts/benchmark_v2_pilot
   ```

3. **使用 OpenRouter API 试跑 Tool-Calling (ReAct) Baseline**（将 `OPENROUTER_API_KEY=...` 放在已 gitignore 的 `.env` 中）
   ```bash
   /home/a1866823/.conda/envs/lang_wm/bin/python -m evaluation.pilot_openrouter_test \
     --model nvidia/nemotron-3-ultra-550b-a55b:free --limit 6
   ```

4. **使用官方评分器评测完整预测文件（支持历史消融对比）**
   ```bash
   /home/a1866823/.conda/envs/lang_wm/bin/python -m evaluation.evaluate_v2 \
     --benchmark_dir artifacts/benchmark_v2_pilot \
     --data_dir /home/a1866823/Project/Dataset/MIMIC-IV \
     --pred_file artifacts/your_preds.jsonl \
     --split test --mode full
   ```
