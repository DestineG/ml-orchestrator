# Multi-Agent Team Orchestration Reference (`ml-orchestrator` v1.0–v1.3)

> 本文档依据 `team-architect` 规范，纪实记录 `ml-orchestrator`（`v1.0.0` → `v1.3.0`）实际研发与发布所采用的团队编排与门禁基线。所有本机路径、会话 ID、内网地址、凭据与个人配额均已脱敏；他人复用时请按本地 `ModelPool` 重新求解 `BindingPlan`。

**半同源交叉异构 · 实盘参考配置**（双族 `Neon + Astra`，`R ≠ F`、`A` 含跨族交叉，显式披露 `R ~ K`、`F ~ A` 同族冷隔离）

- **ModelPool 摘要（脱敏）**：
  - 谱系 A（Gemini 4 Neon 系列）：`gemini-4-neon-high`（主控协调）、`gemini-4-neon-xhigh`（深度架构 & 系统盲审），宿主为 Antigravity 主会话 + 本地 Swarm 独立冷会话；
  - 谱系 B（GPT-6.3 Astra 系列）：`gpt-6.3-astra (medium)`（隔离 worktree 编码实现）、`gpt-6.3-astra (high)`（深度架构 & 实现反例盲审），宿主为 Orca 受管 Codex worker；
  - 持久化规则：个人 `modelpool.json` 仅存仓外本地目录，不入仓。
- **TeamSpec**：
  - **主验收对象**：本地控制面状态机、租约/预算账本、远端 `.pyz` 引导与跨平台算力/存储适配器的协议与并发正确性；
  - **最坏可信后果**：云端算力泄漏持续烧钱、预算双花、共享宿主机误伤他人进程/数据或凭证泄露；
  - **类型与级别**：`P`（多端协议/状态机/并发控制面）｜`L4`（核心租约、预算账本、`BudgetGrant` 与运行时鉴权） / `L3`（CLI、打包器、文档与适配器）｜命中 **`[不可逆红线]`**（真实 Google Colab CU 计费 + 实验室共享 RTX 4090 宿主机）；
  - **拓扑与演进**：`P3`，先冻结 `interface-v1.0-frozen` 契约，后续按 Wave 拆分为互斥写域在独立 Git worktree 并行实现，每轮大版本必经双盲红队审计与真机闭环验证。
- **核心门禁与串行点**：
  - **不可变约束**：`src/ml_orch/contracts/` 零破坏、`pyproject.toml` 保持 `dependencies = []` 且不引入 `uv.lock`、Colab 保持 `max_active_leases=None` 默认策略；
  - **真实写并发**：`min(2~3, 就绪互斥写域数, 独立 Git worktree 数, 可用写配额)`；
  - **共享串行点**：`main` 集成与 tag 发布（仅 `C`）、`pyproject.toml` 版本号升级（单票收口）、Windows 与 WSL2 全量回归（顺序执行防文件系统锁冲突）、真实云算力实测与零残留清场（`C` 独占调度 + 连续 3 次零查）。
- **实盘 BindingPlan（以 `v1.3.0` 交付为例）**：
  - `S0~S5 C（总控，O2 E1）`：`gemini-4-neon-high @ Antigravity` — 负责任务拆解、规格书编写、Diff 审查、`git merge --ff-only` 集成、Windows/WSL2 全量验证、真机实测与打标；**严禁直接手改仓库生产代码与单元测试**，不兼任终审。
  - `S0→S1 A（双路架构设计，G2 D1）`：
    - `Architect A`：`gpt-6.3-astra (high) @ Orca Codex（只读）`
    - `Architect B`：`gemini-4-neon-xhigh @ Local Swarm（只读）`
    - 两路独立出案后经两轮交叉收敛定稿，交付 ADR、状态契约表、反例清单与互斥写域表即退，不参与后续写码。
  - `S2 K / W（隔离实现席，K: D2 E1 T2 / W: E2 T1）`：`gpt-6.3-astra (medium) @ Orca Codex（每票独立 Git worktree）`
    - Wave 1 并行互斥域：`v13-p1-core`（`core/{_locks,grants,ledger,local_service,workflow,snapshot}`）与 `v13-p2-bootstrap`（`bootstrap/pyz.py` + `providers/compute/{colab,lab_ssh}.py` + `core/broker.py` + `node/runtime_service.py`）；
    - Wave 2 顺序依赖域：`v13-p3a-ops`（`config/`、`packaging/`、`ops/{redact,cleanup}`、`conformance/`、`providers/registry.py`）→ `v13-p3b-cli`（`ops/runner.py`、`cli/`、`docs/`）；
    - Wave 4 红队整改与发布收口：`v13-rt-fixes`（`bd3a3d2` + `ab52c2b`）。
  - `S4 R（实现反例盲审，D2 Q2 T2）`：`gpt-6.3-astra (high) @ Orca Codex（全新只读冷会话）` — 侧重内存探针复现、状态机/并发/鉴权漏洞与逃逸路径（与 `K` 同族，通过全新冷会话 + 只读隔离满足 `R ~ K` 冷隔离）。
  - `S4 F（系统失效盲审，G2 Q2 T1）`：`gemini-4-neon-xhigh @ Local Swarm（全新只读冷会话）` — 侧重全链路协议一致性、跨平台边界（Windows/POSIX）、Agent 护栏与故障回退（确保 `R ≠ F`，且与 `A` 会话隔离，满足 `F ~ A` 冷隔离）。
  - **双盲实测收敛记录（`v1.3.0`）**：`R` 与 `F` 各自独立封存报告后再由 `C` 对照合并；Round 1 合并 18 项 P0/P1 整改并在真机复测通过；Round 2 双路均达 **0 P0** 并补齐最后 5 项边界 P1，在 2 轮内完成停火放行。
- **`v1.3.0` 实盘 `SignOffKey`**：
  - `Commit SHA`: `ab52c2b`（tag `v1.3.0`）
  - `制品摘要`: 确定性 `.pyz` 运行包（零第三方依赖，`X-ML-Orch-Runtime-SHA256` 全路由校验）
  - `配置`: `pyproject.toml` `version = "1.3.0"`, `dependencies = []`, 无 `uv.lock`
  - `契约版本`: `interface-v1.0-frozen`（`src/ml_orch/contracts/` 零改动）
  - `数据与环境指纹`: Windows (`760 passed, 8 skipped`, `mypy --strict` 59 文件 0 错, `ruff` 0 错) + WSL2 Linux (`765 passed, 3 skipped`) + 双平台真机 E2E 闭环（零残留三连查 `active=0, rate=0.00/hr`）
- **审批门禁**：方案批准、补偿接受、真机付费预算授权与最终发布放行均由人类操作者独立确认。
