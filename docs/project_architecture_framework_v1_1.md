# 平台无关云端 ML 训练框架：项目整体架构规格书（RFC v1.1 · Implementation Candidate）

> **文档定位**：本文件为经过两轮外部架构终审并全部闭环 P0/P1 漏洞后的**实现候选蓝图（Implementation Candidate）**，可直接作为独立新项目的架构规范与 Codex 编码依据。  
> **配套实施流程**：[development_workflow_and_roadmap.md](./development_workflow_and_roadmap.md)

---

## 一、架构总览与冻结决策

### 1.1 核心目标与非目标
- **核心目标**：通过**四套统一高层接口**彻底解耦 **算力平台（Colab / 实验室 SSH GPU / RunPod / Spot VM）** 与 **存储平台（Google Drive / S3 / R2 / GCS / NAS）**；将 AI Agent 与人类从底层 bash 拼接、日志拉取和故障抢救中解放出来，仅面向 5 个声明式实验原语工作：
  `submit_experiment(spec, policy)` · `get_experiment_state(track_id)` · `update_policy(track_id, policy)` · `stop_experiment(track_id)` · `resume_experiment(track_id)`
- **明确非目标（Non-Goals）**：不做跨节点分布式集群调度/复杂 DAG（严守 `1 Lease = 1 Active Attempt`）；不做运行期热改模型超参；不做单卡多进程硬塞；不引入中心数据库、消息队列或公网中继集群。

### 1.2 冻结的三层架构与三态权威归属

| 层次 | 唯一权威状态 | 核心职责 |
|---|---|---|
| **Local Control Service** | **期望状态（Desired State）** | `Reconciler` 统一裁决；`Lease Manager` + 双账本预算预留；WAL + 代际注册表；`HTTP Broker` 短轮询转语义事件；`ComputeProvider` 适配 |
| **Cloud Compute Node (`RuntimeService` + `JobSupervisor` + `StorageProxy`)** | **实际执行状态（Observed State）** | 100% 平台无关且存储 SDK 无关；进程监督与三时钟授权守卫；非阻塞环形日志；节点本地存储代理直连远端存储 |
| **Durable Storage** | **已提交事实（Committed State）** | 共享只读数据集/底座权重；按 `tracks/<track_id>/attempts/<attempt_id>/` 隔离的不可变检查点与终态清单 |

```mermaid
flowchart TD
    Agent["人类 / AI Agent"] <-->|"声明式原语 & 语义事件"| Reconciler

    subgraph LocalControl["Local Control Service (本地总控)"]
        Reconciler["Reconciler (状态协调器)"]
        LeaseMgr["Lease Manager + 预算双账本"]
        WalReg["WAL + Generation 代际注册表"]
        HttpBroker["HTTP Broker (自适应短轮询)"]
        CompProv["接口 1: ComputeProvider"]
        LocalStore["接口 2: StorageProxy (v1 进程内挂载)"]

        Reconciler --> LeaseMgr
        Reconciler --> WalReg
        Reconciler --> HttpBroker
        Reconciler --> LocalStore
        LeaseMgr --> CompProv
    end

    CompProv -.->|"平台控制面: 租/查/退/计费/打洞"| Platform["任意算力平台 (Colab / Lab SSH / Spot VM)"]
    HttpBroker <-->|"主通道: 认证端口转发 HTTP (<=64KB JSON)"| RuntimeSvc

    subgraph ComputeNode["Cloud Compute Node (任意 Linux GPU 节点)"]
        RuntimeSvc["接口 3: RuntimeService (HTTP控制面 · 环形日志 · WAL)"]
        Supervisor["JobSupervisor (<200行独立进程: 锁 · waitpid · 授权截止 · 退出码)"]
        Workload["接口 4: ML Workload (不可变版本检查点 · 无云密钥)"]
        NodeStore["接口 2: StorageProxy Sidecar (UDS · Pass-by-Path · 白名单校验)"]
        LocalDisk["Tier-0 本地 NVMe (只读缓存 / 不可变代码 / 环形日志)"]

        RuntimeSvc -->|"启动与读取退出状态"| Supervisor
        Supervisor -->|"直接子进程 waitpid"| Workload
        RuntimeSvc <-->|"Pass-by-Local-Path IPC"| NodeStore
        Workload <-->|"高速本机 I/O"| LocalDisk
        NodeStore <-->|"校验不可变文件上传"| LocalDisk
    end

    RealStore["任意真实存储 (Google Drive / S3 / R2 / GCS / NAS)"]
    NodeStore <-->|"数据面: 内网直传大文件"| RealStore
    LocalStore <-->|"元数据面: 仅读写几KB清单与终态"| RealStore
```

---

## 二、四套统一抽象接口定义（`Interface v1.0-rc` 蓝图）

所有接口均遵循 **“最小核心方法 + 强类型 `Capabilities` 声明”**，核心 `Reconciler` 严禁出现任何平台名称硬编码。

### 2.1 接口 1：`ComputeProvider`（算力平台适配器）
采用通用“资源使用权（Lease）”语义，彻底消除云端 VM 与实验室共享 SSH 服务器的抽象泄漏：

```python
from dataclasses import dataclass
from typing import Literal, Protocol

ResourceOwnership = Literal["EPHEMERAL_OWNED", "SHARED_RESERVED", "EXTERNAL_MANAGED"]

@dataclass(frozen=True)
class AllocationCapabilities:
    supports_idempotent_allocate: bool     # 平台原生支持 request_id 幂等分配
    supports_lookup_by_request_id: bool    # 可按 request_id 精确反查已有实例
    supports_resource_tags: bool           # 支持打标区分归属
    supports_authoritative_absence: bool   # list() 缺失能否权威判定未创建/已销毁

@dataclass(frozen=True)
class ComputeCapabilities:
    provider_name: str
    resource_ownership: ResourceOwnership  # 共享机禁止整机销毁或清空全局 /dev/shm
    preemptible: bool
    max_session_s: int | None              # None 表示常驻机无会话上限
    billing_unit: Literal["CU", "USD", "NONE"]
    supports_self_release: bool            # 需探针 P2 实测确认，默认 False
    supports_native_deadline: bool         # 如 GCE Spot maxRunDuration
    supports_port_forward: bool            # 需探针 P1 实测确认
    supports_cgroup_v2: bool               # 决定隔离与暖机复用等级
    allocation: AllocationCapabilities

class ComputeProvider(Protocol):
    def capabilities(self) -> ComputeCapabilities: ...
    def acquire(self, request_id: str, hw_req: dict) -> dict: ...      # 返回 lease 描述
    def inspect(self, lease_id: str) -> dict: ...                      # 查询单实例状态
    def list(self) -> list[dict]: ...                                  # 列举当前账号全部活跃租约
    def reconcile(self, request_id: str) -> dict | None: ...           # ALLOCATION_UNKNOWN 对账
    def release(self, lease_id: str) -> bool: ...                      # 销毁 VM 或归还共享卡槽位
    def connect(self, lease_id: str, remote_port: int) -> str: ...     # 返回本地可达 HTTP 基址
    def get_billing(self) -> dict | None: ...                          # 可选：余额与聚合费率
```

### 2.2 接口 2：`StorageBackend` 与节点本地 `StorageProxy`
统一返回**稳定对象引用 `ObjectRef`**（规避 Google Drive 同名路径歧义），并以 `StorageCapabilities` 暴露底层语义边界：

```python
@dataclass(frozen=True)
class ObjectRef:
    backend: str
    object_id: str          # 稳定身份（Drive File ID / S3 Key+Version / 本地路径）
    uri: str                # 逻辑 URI，如 track://exp01/attempts/3/ckpt.1000.pt
    version: str | None
    size: int
    sha256: str             # 由 StorageProxy 本地计算并校验（不盲信服务端 ETag）

@dataclass(frozen=True)
class StorageCapabilities:
    backend_name: str
    visibility: Literal["NODE_LOCAL", "SHARED_FILESYSTEM", "REMOTE_DURABLE"]
    supports_cas: bool                     # S3/GCS=True; Drive=False
    supports_atomic_rename: bool           # Drive=False
    allows_duplicate_names: bool           # Drive=True（必须用唯一文件名 + 预生成 ID）
    supports_pregenerated_id: bool         # Drive files.generateIds=True（409 防重）
    daily_upload_limit_gb: float | None    # Drive=750.0（本地滑窗估算告警）

class StorageBackend(Protocol):
    def capabilities(self) -> StorageCapabilities: ...
    def put_file(self, local_path: str, uri: str, *, object_id: str | None = None) -> ObjectRef: ...
    def get_file(self, ref: ObjectRef, local_path: str) -> None: ...
    def list(self, prefix: str) -> list[ObjectRef]: ...    # 必须处理分页与 incompleteSearch
    def delete(self, ref: ObjectRef) -> None: ...
    def commit_manifest(self, prefix: str, doc: dict, *, expected_version: str | None = None) -> ObjectRef: ...
```

- **`StorageProxy` 节点本地代理约束**：
  1. **控制走本地 IPC（`Pass-by-Local-Path`），数据直连远端存储**：算力端为独立 Sidecar 子进程（Unix Socket），本地端 `v1` 默认进程内同契约挂载。
  2. **信任分级明确化（P0-05 闭环）**：
     - **`L0`（`v1` 实现级别，适用 Colab 与可信科研代码）**：不主动向训练进程环境变量注入云凭证；`StorageProxy` 强制实施**本地读取路径白名单 + `realpath` 软链越界校验 + 远端写入前缀锁定**。明确声明 `L0` 不防御恶意/不可信训练代码。
     - **`L1` / `L2`（后续演进分级声明）**：`L1` 独立 Linux UID + Socket 权限；`L2` OS 容器隔离 + 云实例元数据服务访问隔离。
  3. **8h+ 休眠存储凭证续期**：`StorageProxy` 内部维护受限作用域刷新链路（Drive 使用 `In production` OAuth 自主刷新 1h Access Token；对象存储签发覆盖 `authorized_until` 的目录受限凭证）；续期失败或临近硬过期且本地离线时，立刻通知 `RuntimeService` 触发 `DRAINING` 抢救检查点并停训。
  4. **Drive 专用防重与留存**：优先结合 `files.generateIds`（重复上传返回 `409`）+ 唯一不可变清单名（`manifest.<attempt_id>.<seq>.<uuid>.json`）+ `incompleteSearch` 完整分页校验；检查点默认保留最新 3 份 + 最佳验证集权重 + 终态 Manifest，超每日上传预算滑窗即发告警。

### 2.3 接口 3：`RuntimeService`（HTTP 契约）与 `JobSupervisor`
- **所有运行期控制请求强制携带代际围栏**：`lease_id` + `attempt_id` + 单调递增 `generation`（过期代际一律返回 `409 Conflict`）。
- **6 个最小幂等 HTTP 接口（主通道端口转发回环 HTTP 短轮询，`<= 64 KB` 载荷）**：
  - `GET /healthz`：返回 `protocol_version`、`gpu_info`、`isolation_mode`（协议不匹配直接重建节点）。
  - `POST /jobs`（`Idempotency-Key`）：落盘 `PREPARING` WAL 并获取机内执行互斥锁后**立即异步返回 `202 Accepted`**（同键异体返回 `409`）；后台拉取只读数据 → 落盘 `STARTING` → 拉起独立 `JobSupervisor` 进程。
  - `PATCH /policy`（`if_policy_rev` 乐观锁 + 代际围栏）：热更新预算/授权时长；**一旦进入 `DRAINING` 或任何终态，一律返回 `409 Conflict`（单调不可逆）**。
  - `GET /state`（`< 2 KB`）：返回阶段、三时钟倒计时、`last_committed_checkpoint_age_s`、`latest_object_ref`、遥测聚合与 `policy_rev`。
  - `GET /logs?offset=&limit=`：返回 `stream_id`、`earliest_offset`、`next_offset`、`truncated`、`data`（总响应体 `<= 64 KB`，被环形覆盖时显式标 `truncated=true`）。
  - `POST /stop`（`Idempotency-Key` + 代际围栏）：不可逆转入 `DRAINING` → 通知 `JobSupervisor` 发合作停止信号 → 超过硬宽限期 `drain_timeout_s` 强制 `cgroup.kill` / `kill(-pgid)` 并标记 `FAILED`。
- **`JobSupervisor` 硬约束（P0-02 闭环）**：
  - 严控 **`< 200` 行纯 Python 标准库独立进程**，**绝不耦合存储上传**；
  - 职责严格限定为 5 件事：① 持机内互斥锁；② 直接 `fork/exec` 训练进程并 `waitpid()` 捕获真实退出码/信号；③ 独立监控 `authorized_until` / `hard_deadline` 倒计时；④ 原子落盘执行状态与退出码供重启后的 `RuntimeService` 读取；⑤ 自身异常死亡导致无退出证据时，`RuntimeService` 只能上报 `UNKNOWN`，禁止猜测成功或重复拉起。

### 2.4 接口 4：`WorkloadContract`（不可变版本化检查点发布协议）
- **标准环境变量**：`JOB_OUT`、`JOB_CKPT`、`JOB_SCRATCH`、`JOB_STOP_FILE`、`JOB_PROGRESS_FILE`、`JOB_RESUME_FROM`、`JOB_ATTEMPT_ID`、`JOB_GENERATION`、`JOB_SPEC_SHA256`、`JOB_RESULT_FILE`。
- **标准退出码**：`0`（正常完成，需落盘 `JOB_RESULT_FILE`）、`75`（响应 `JOB_STOP_FILE` 优雅保存退出）、`78`（硬件不满足数值锁）。
- **不可变版本化检查点发布协议（P0-01 闭环 · 弃用硬链接快照）**：
  1. 训练脚本将完整状态（模型权重、优化器、LR Scheduler、AMP GradScaler、RNG 状态、Global Step/Epoch/采样进度）写入唯一临时文件（如 `ckpt.1000.tmp`）；
  2. 执行 `flush + fsync + close` 后原子重命名为唯一不可变版本文件 `ckpt.1000.pt`（目录型检查点以 `.READY` 哨兵封口），**严禁再次原地覆写已发布版本**；
  3. `StorageProxy` 仅上传已发布不可变版本 → 远端校验完整性 → 写入不可变 Manifest（**基于不可变对象与 Manifest 的两阶段发布协议**，弃用“2PC”措辞）；
  4. 对无法修改的第三方不合规脚本，回退为上传前后检查 `(inode, ctime_ns, size)` 栅栏，发现变动即中止该次提交并重试。

---

## 三、双状态机、终态裁决真值表与经济安全模型

### 3.1 `Lease` 与 `Job Attempt` 双状态机

```mermaid
stateDiagram-v2
    direction LR
    [*] --> ALLOCATING: 持久化 request_id + 预算预留
    ALLOCATING --> BOOTSTRAPPING: acquire 成功
    ALLOCATING --> ALLOCATION_UNKNOWN: 分配响应丢失/超时 (保持预留)
    ALLOCATION_UNKNOWN --> BOOTSTRAPPING: reconcile 找到对应实例
    ALLOCATION_UNKNOWN --> ALLOCATING: 确认未分配且平台允许幂等重试
    ALLOCATION_UNKNOWN --> RELEASE_PENDING: 发现待清理实例或人工放弃
    BOOTSTRAPPING --> IDLE: /healthz 协议匹配
    BOOTSTRAPPING --> RELEASE_PENDING: 引导失败/协议不匹配
    IDLE --> OCCUPIED: 绑定新 Attempt + Generation
    OCCUPIED --> IDLE: 终态 (v1 默认直接释放; 暖机复用默认 OFF)
    OCCUPIED --> UNKNOWN: 心跳超时
    IDLE --> RELEASE_PENDING: TTL 到期 / 释放
    OCCUPIED --> RELEASE_PENDING: 停机 / 预算耗尽 / 终态默认释放
    UNKNOWN --> OCCUPIED: 重连确认存活
    UNKNOWN --> RELEASE_PENDING: 放弃或已确认终态清单
    RELEASE_PENDING --> RELEASED: 平台权威确认消失 + 结算释放剩余预留
    RELEASED --> [*]
```

```mermaid
stateDiagram-v2
    direction LR
    [*] --> PENDING
    PENDING --> PREPARING: POST /jobs 202 接单
    PREPARING --> STARTING: 准备完成
    PREPARING --> STOPPED: 拉起前停止 (stopped_before_launch)
    STARTING --> RUNNING: JobSupervisor 拉起进程
    STARTING --> DRAINING: 收到停止请求
    STARTING --> FAILED: 启动失败
    STARTING --> UNKNOWN: 通道断联
    PREPARING --> FAILED: 数据/校验/启动失败
    RUNNING --> DRAINING: 授权到期 / POST stop
    RUNNING --> UNKNOWN: 通道断联 (云端按三时钟继续)
    UNKNOWN --> RUNNING: 重连确认存活
    UNKNOWN --> SUCCEEDED: 真值表裁决 Committed SUCCEEDED
    UNKNOWN --> STOPPED: 真值表裁决 Committed STOPPED
    UNKNOWN --> FAILED: 真值表裁决 Committed FAILED
    UNKNOWN --> LOST: 确认 VM 消失且无终态清单
    DRAINING --> STOPPED: 退出码 75 + 终态清单已发布
    DRAINING --> FAILED: 排空超时强杀 / 发布失败
    RUNNING --> SUCCEEDED: 退出码 0 + 终态清单已发布
    RUNNING --> STOPPED: 退出码 75 + 终态清单已发布
    RUNNING --> FAILED: 非零退出 / 78 不兼容 + 终态清单
    STOPPED --> [*]
    SUCCEEDED --> [*]
    FAILED --> [*]
    LOST --> [*]
```

### 3.2 `Reconciler` 7 行终态裁决真值表（P0-04 闭环）

| 远端事实（Committed + Platform 状态） | 本地 `Reconciler` 裁决 | 后续动作 |
|---|---|---|
| 存在当前有效 `generation` 的合法 `SUCCEEDED` 清单且必要产物完整 | **`SUCCEEDED`** | 晋升 Track 权威结果；Lease 转 `RELEASE_PENDING` |
| 存在当前有效 `generation` 的合法 `TERMINAL_STOPPED` 清单 | **`STOPPED`** | 停止状态与 `resume_anchor` 解耦，首个检查点前停止时可无锚点。`resume_experiment` 需要已验证的锚点，除非显式设置 `allow_restart_from_scratch=True`；Lease 转 `RELEASE_PENDING` |
| 存在当前有效 `generation` 的合法 `FAILED` 清单 | **`FAILED`** | 记录错误签名；Lease 转 `RELEASE_PENDING` |
| 仅有过程检查点，VM 仍存活但通道不可达 | **`UNKNOWN`** | 保持预留，**严禁另开新机** |
| VM 已确认消失，但存储暂时不可访问 | **`UNKNOWN`** | 延后重试对账，禁止误判 `LOST` |
| VM 已确认消失，且存储权威确认无终态清单 | **`LOST`** | 仅保留最近已发布检查点供后续恢复 |
| 同一 Attempt 出现冲突终态清单 | **冻结（人工裁决）** | **禁止自动裁决与自动续跑** |

### 3.3 三时钟、RPO/RTO 与双账本经济模型
- **三时钟独立解耦**：`heartbeat_timeout_s`（网络断联探测，只转 `UNKNOWN` 不杀训练）< `authorized_until`（人类授权独立运行截止时间）< `hard_deadline`（必须强制排空停止底线）。
- **诚实的 RPO / RTO 指标**：
  - `RPO` 实时监控 **`last_committed_checkpoint_age_s`**（$\approx T_{\text{interval}} + T_{\text{save}} + T_{\text{upload}} + T_{\text{verify}}$）；
  - `RTO` 明确拆分 $T_{\text{recovery}} = T_{\text{detect}} + T_{\text{queue}} + T_{\text{bootstrap}} + T_{\text{restore}}$：外部排队 $T_{\text{queue}}$ 归为不可控统计项，系统优化目标锁定为 **GPU 就绪后恢复 `< 10 分钟`**。
- **双账本与预算预留生命周期**：
  - **Account Ledger**（平台实测余额，做全局熔断）+ **Job Ledger**（费率×时长估算，显式记录 `unattributed_cu`）；
  - 准入互斥锁内校验 $B_{\text{available}} = B_{\text{account}} - B_{\text{reserved\_remaining}} - B_{\text{safety}}$（已扣账部分从预留中扣减，避免重复扣减）；预留从 `ALLOCATING` 持续锁定（含 `ALLOCATION_UNKNOWN` / `UNKNOWN` / `RELEASE_PENDING`），直到 `RELEASED` 确认后结算释放剩余预留。
- **严格的科学指纹 `spec_sha256`**：涵盖代码内容摘要、数据集与划分版本、完整超参、随机种子、依赖锁指纹、数值精度锁、初始权重摘要；严格排除 `attempt_id`、`generation`、`lease_id`、`policy` 与时间戳。

---

## 四、推荐项目目录骨架（直接对应三阶段开发）

```text
ml-orchestrator/
├── pyproject.toml
├── src/ml_orch/
│   ├── contracts/                 # [Stage 1] 4套纯抽象接口 + Dataclass + 错误码（零外部依赖）
│   │   ├── compute.py             # ComputeProvider, AllocationCapabilities, ComputeCapabilities
│   │   ├── storage.py             # StorageBackend, ObjectRef, StorageCapabilities
│   │   ├── runtime_api.py         # HTTP 请求/响应 Schema, 代际围栏校验
│   │   ├── workload.py            # WorkloadContract, 环境变量/退出码/检查点发布规范
│   │   └── spec_policy.py         # Immutable Spec (spec_sha256), Mutable Policy (policy_rev)
│   ├── core/                      # [Stage 2] 100% 平台无关核心引擎（禁止 import 云商 SDK）
│   │   ├── state_machines.py      # Lease 与 JobAttempt 双状态机
│   │   ├── reconciler.py          # 三态对账 + 7行终态真值表 + generation 围栏
│   │   ├── ledger.py              # Account/Job 双账本 + 原子预算预留 + WAL
│   │   ├── broker.py              # 自适应 HTTP 短轮询客户端 + 语义事件生成器
│   │   └── local_service.py       # 对外声明式原语 (submit/get_state/update_policy/stop/resume)
│   ├── node/                      # [Stage 2] 部署在任意 Linux 算力节点的运行时组件
│   │   ├── runtime_service.py     # 6 幂等 HTTP 接口 + WAL防双启 + 环形日志游标
│   │   ├── job_supervisor.py      # <200行纯标准库独立监督进程 (锁/waitpid/authorized_until)
│   │   └── storage_proxy.py       # Sidecar UDS 服务 + Pass-by-Local-Path + L0 路径/软链白名单
│   └── providers/                 # [Stage 3] 可插拔实体适配器（仅此处允许接触平台 SDK/CLI）
│       ├── compute/
│       │   ├── mock.py            # 故障注入 MockComputeProvider (Stage 2)
│       │   ├── colab.py           # ColabProvider (Stage 3)
│       │   └── lab_ssh.py         # LabSSHProvider (Stage 3)
│       └── storage/
│           ├── local_dir.py       # LocalDirBackend + 重名/限流故障包装器 (Stage 2)
│           └── gdrive.py          # GoogleDriveBackend (generateIds + 分页校验 + 刷新链路)
└── tests/
    ├── contract/                  # 跨平台黑盒契约测试套件 (Compute / Storage 通用准入)
    └── fault_injection/           # P3-P10 本地 WSL2/Linux 自动化故障注入测试
```
