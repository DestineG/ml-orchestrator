# 平台无关云端 ML 训练框架：研发流程与实施路线书

> **核心原则（Steel-Thread 钢丝探路法）**  
> **先用极低成本探明 2 个决定接口长相的物理事实 → 定义 4 套候选统一接口（`v1.0-rc`）→ 完全屏蔽真实云平台，用纯接口 + Mock 搭完核心框架并跑绿故障注入与契约测试（正式锁定 `v1.0-frozen`）→ 最后像插卡带一样机械接入实体平台适配器。**  
> 配合架构规格书阅读：[project_architecture_framework_v1_1.md](./project_architecture_framework_v1_1.md)

---

## 一、三阶段研发总流程

```mermaid
flowchart LR
    S1A["Stage 1A: 30min 物理探路 — Colab CPU P1/P2 ~0.1 CU"] --> S1B["Stage 1B: 接口定义落盘 — 4套 Protocol/Schema (v1.0-rc)"]
    S1B --> S2A["Stage 2A: 纯抽象核心骨架 — Reconciler + Runtime + JobSupervisor + StorageProxy"]
    S2A --> S2B["Stage 2B: 故障注入与契约测试 — WSL2/Linux 0-CU 跑绿 P3-P10"]
    S2B --> Freeze["接口正式冻结 v1.0-frozen"]
    Freeze --> S3A["Stage 3A: 接入实体适配器 — Colab + GoogleDrive + LabSSH"]
    S3A --> S3B["Stage 3B: 跨平台契约测试验收 — 全绿即交付 v1 MVP"]
```

*(注：Stage 1A 绝不写框架或适配器代码，只拿物理可行性布尔值；Stage 2 全程零云平台 SDK 依赖，0 CU 成本。)*

---

## 二、分阶段任务、产出与准出闸门（Exit Gates）

### Stage 1：探明实际情况 + 落盘 4 套接口定义（`v1.0-rc`）
- **目标**：消除“Mock 现实漂移”风险，先把决定底层传输与退租接口的 2 个物理事实测实，随后把 4 套接口写成可直接导入的 Python `Protocol` / `dataclass` 与 HTTP JSON Schema。
- **核心动作**：
  1. **Step 1A（Colab CPU VM 实测，`~0.1 CU`）**：
     - 实测 **P1（通信与续期）**：`colab ssh --proxy-mode` + `ssh -N -L` 转发 VM 本机回环 HTTP（验证 `AllowTcpForwarding`、断网重连及 ~1h Token 过期恢复）；
     - 实测 **P2（无头自释放）**：检查无浏览器 VM 中是否存在 `TBE_RUNTIME_ADDR`，实测 `POST http://$TBE_RUNTIME_ADDR/unassign` 是否令 `active_assignments` 真归零；
     - 顺手探测机内原语：`prctl(PR_SET_CHILD_SUBREAPER)`、`/sys/fs/cgroup` 布局（v1/v2）、`/content` 与 `/tmp` 挂载。
  2. **Step 1B（定义接口包 `contracts/`）**：
     - 根据 P1/P2 实测值填实 `ColabProvider.capabilities()`，以 Python `Protocol` + `dataclass` 定稿 `ComputeProvider`、`StorageBackend`、`RuntimeService` HTTP Schema、`WorkloadContract`、`ObjectRef`、`AllocationCapabilities` 与统一错误码。
- **准出闸门**：`contracts/` 包通过 `mypy --strict` 与 Schema 单元测试，标为 **`Interface v1.0-rc`**。

---

### Stage 2：纯抽象核心框架 + 故障注入闭环（`0` 平台耦合、`0 CU`）
- **目标**：彻底抛开 Colab 与 Google Drive，在 **WSL2 / Docker Linux** 环境下用 `MockComputeProvider`（支持延迟、丢包、崩溃、抢占、弱可见性注入）和 `LocalDirStorageBackend`（附加可配置 `allows_duplicate_names=True` 故障包装器）把整套核心引擎打透。
- **实施顺序（严格按依赖自底向上）**：
  1. **`JobSupervisor`（`< 200` 行纯标准库）**：单作业执行锁、`waitpid()`、三时钟 `authorized_until` 硬停、退出码/信号原子落盘（严禁耦合存储上传）。
  2. **`StorageProxy`（Sidecar IPC + 进程内同契约双模）**：`Pass-by-Local-Path`、本地计算 `ObjectRef.sha256`、路径白名单/`realpath` 软链校验、不可变版本化检查点两阶段发布。
  3. **`RuntimeService`**：6 个幂等 HTTP 接口、异步 `202` 接单 + WAL 防双启、`POST /stop` 单调不可逆排序（`DRAINING`/终态对 `PATCH /policy` 返回 `409`）、带 `stream_id/earliest_offset/truncated` 的环形日志游标、重启接管 `JobSupervisor` 状态文件。
  4. **`Local Control Service`**：`Reconciler`（7 行终态裁决真值表 + `generation` 代际围栏）、双状态机（含 `ALLOCATION_UNKNOWN` / `UNKNOWN` / `RELEASE_PENDING`）、WAL 注册表、双账本（Account Ledger + Job Ledger）与原子预算预留。
  5. **`Contract Test Suite`（黑盒跨平台契约测试套件）**：分别面向 `ComputeProvider` 与 `StorageBackend` 的通用合规测试集。
- **准出闸门**：WSL2/Linux 下 **P3–P10 全部 8 项故障注入测试 100% 通过**，核心代码对任何具体云商名称零引用（`grep -i "colab\|gdrive"` 在 `core/` 中为 0 命中）→ 接口正式锁定为 **`Interface v1.0-frozen`**。

---

### Stage 3：接入平台实体适配器（像插卡带一样扩展）
- **目标**：核心代码一行不改，仅按冻结接口逐个编写薄适配器，并通过同一套 `Contract Test Suite` 验收入网。
- **首批实体接入顺序（Rule of Two 校验）**：
  1. **存储实体**：`GoogleDriveBackend`（接入 `files.generateIds` 409 防重、`incompleteSearch` 完整分页、750 GB/天滑窗告警、Sidecar 内 OAuth 自主刷新）→ 跑通 `StorageBackend Contract Tests`。
  2. **算力实体 A**：`ColabProvider`（封装 Tunnel API 分配/列举/计费/释放 + P1 实测确认的隧道方式 + 持久化 `nbh/request_id`）→ 跑通 `ComputeProvider Contract Tests` + 完整 P1/P2 端到端冒烟（含本地真实断网离线测试）。
  3. **算力实体 B**：`LabSSHProvider`（`resource_ownership=SHARED_RESERVED`，固定 SSH 机器占卡/解锁，验证零计费、不销毁宿主机、不清空全局 `/dev/shm`）→ 跑通同一套 `ComputeProvider Contract Tests`。
- **准出闸门**：两套算力适配器 + 两套存储适配器均原样跑绿 `Contract Test Suite`，端到端真实训练任务（含主动中断续跑与回收核销）零报错闭环 → 发布 **`v1.0 MVP`**。

---

## 三、10 项验收探针与故障注入清单（P1–P10）

| 编号 | 探针名称 | 执行阶段 & 环境 | 核心验收标准 |
|---|---|---|---|
| **P1** | 通信续期与真实离线 | Stage 1A + 3B · Colab CPU | 端口转发断网与 ~1h Token 过期后无需重建 VM 恢复通信；本地真实断网期间云端继续训练并自主刷新存储凭证 |
| **P2** | 无头自释放与核销 | Stage 1A + 3B · Colab CPU | 后台独立进程调 `POST http://$TBE_RUNTIME_ADDR/unassign` 后，平台确认实例消失且计费停止（若不可用则将 `supports_self_release` 锁 `false`） |
| **P3** | 服务崩溃防双启与退出码 | Stage 2B · WSL2/Linux (0 CU) | 在 `PREPARING`/`STARTING`/`RUNNING` 任意点强杀 `RuntimeService`，重启后通过 `JobSupervisor` 恢复运行态并准确拿到最终退出码，0 重复进程 |
| **P4** | 上传中途硬抢占 | Stage 2B · WSL2/Linux + Mock/Drive | 检查点上传至 50% 时强制销毁节点；恢复端忽略未提交脏对象，完整回退至上一已提交 Manifest |
| **P5** | 双 Attempt 脑裂阻断 | Stage 2B · WSL2/Linux (0 CU) | 人为制造 `UNKNOWN` 断联与双代际并发提交；Reconciler 拒绝另开新机且拒绝过期 `generation` 晋升权威结果 |
| **P6** | 分配响应丢失与弱可见性 | Stage 2B · Mock Provider (0 CU) | 模拟平台已建 VM 但响应丢失且首次 `list()` 延迟不可见；Lease 正确转入 `ALLOCATION_UNKNOWN`、保留预算且不盲目重租第二台 |
| **P7** | 检查点并发修改检测 | Stage 2B · WSL2/Linux (0 CU) | 合规脚本走原子重命名唯一版本文件；不合规脚本上传期间原地覆写时被 `inode+ctime_ns+size` 校验拦停，绝不提交新旧混合损坏包 |
| **P8** | 控制请求乱序与重放 | Stage 2B · WSL2/Linux (0 CU) | 旧代际迟到 `POST /stop` 被 `generation` 拒收；进入 `DRAINING`/终态后延迟到达的 `PATCH /policy` 返回 `409`；同 `Idempotency-Key` 异体返回 `409` |
| **P9** | 存储长时故障与限流 | Stage 2B · Mock Storage (0 CU) | 模拟 429 限流、凭证刷新失败、本地磁盘满与上传积压；超出容忍阈值后触发优雅排空停训，绝不失去持久化后无限空跑 |
| **P10** | 预算并发准入与崩溃恢复 | Stage 2B · WSL2/Linux (0 CU) | 多任务同时抢占不足余额，仅合法子集获批；预留后本地进程崩溃重启，对账后不泄漏也不重复扣减预留 |

---

## 四、克制的版本分期（防止范围膨胀）

| 版本 | 交付边界 | 明确不做的事 |
|---|---|---|
| **`v1.0` MVP** | 四套冻结接口 + 纯抽象核心（Reconciler/双状态机/双账本/三时钟/JobSupervisor/StorageProxy `L0`）+ `Contract Test Suite`（P3–P10）+ `ColabProvider` / `LabSSHProvider` / `GoogleDriveBackend` / `LocalDirBackend`；仅保留 `IDLE` 与 `generation` 契约占位 | ❌ 暖机复用 5 项卫生门禁实现（默认 OFF，推至 `v1.1`）；<br>❌ 双向存储控制邮箱；<br>❌ 自动死锁强杀（只告警）；<br>❌ 同 Attempt 代码热补丁；<br>❌ 精确多卡 CU 分摊；<br>❌ `L1/L2` OS 级多租户隔离；<br>❌ SSE/WebSocket 与 Go 重写 |
| **`v1.1`** | 启用分级暖机复用（优先 `cgroup v2` `populated` 门禁，默认 TTL 5–10m）；不可逆急停存储邮箱（绑定 `lease_id+attempt_id+generation`）；运行期完整 Policy 动态扩卡池；自动跨机恢复；定期 GC 清理策略 | — |
| **`v2.0`** | 可选极薄 24/7 云端协调面（Cloud Run + Firestore/GCS，实现真 CAS 锁、短效 Token Vending 与本地休眠全自治）；新增 `S3/R2Backend`、`RunPodProvider`；按需用 Go 替换 `RuntimeService` | — |

---

## 五、与 Codex / 多 Agent 协同开发纪律
1. **契约先行，按层分工**：Agent A 负责 `core/`（严禁 import 任何云 SDK），Agent B 负责 `providers/` 实体适配器，二者通过 `contracts/` 与 `tests/contract/` 解耦并行，避免代码相互污染。
2. **禁止跳过故障注入**：任何核心状态机或适配器合入前，必须先跑绿 WSL2/Linux 下的对应故障注入用例（P3–P10）与契约测试。
3. **不把旧工具细节带入新架构**：新项目从独立干净仓库起步，仅将旧经验转化为 `tests/contract/` 里的回归测试用例，而非复制旧耦合代码。
