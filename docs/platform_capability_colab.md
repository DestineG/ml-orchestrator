# 平台能力实测报告：Google Colab VM（`platform_capability_colab`）

> **探测时间**：`2026-12-17 13:34–13:38 (UTC+8)`  
> **测试环境**：Google Colab Pro+ · Standard CPU VM（`m-s-use4a5-128jfrjlm2m3i`，镜像 `release-colab-external-images_20261215-060051_RC00`，Python 3.13，费率 `0.08 CU/h`）  
> **实际开销与清场核验**：起始余额 `1393.83 CU` → 结束余额 **`1393.83 CU`（实耗 `0.00 CU`）**，结束核验 **`Active assignments: 0, Usage rate: 0.00/hr`**（零残留机器）。  
> **文档用途**：为高层抽象接口 `ComputeProvider` 填写 `ColabProvider` 的真实能力体检表（**不因本平台限制裁剪高层抽象**，不支持项在实例化调用时显式报错或走透明降级）。

---

## 一、核心能力体检总表（大白话结论）

| 能力项 | 实测状态 | 实测证据与现象 | 对 `ColabProvider` 的直接指导 |
|---|---|---|---|
| **1. 本机直连云端自定义 HTTP 服务** | **✅ 完全支持** | `ssh -N -L 18765:127.0.0.1:18765` 经 `colab ssh --proxy-mode` **3.93 秒建链成功**，HTTP 200 稳态往返延迟 **`603–652 ms`** | 确认**端口转发回环 HTTP** 可直接作为主控通道，无需第三方公网穿透 |
| **2. 断网后不重租机器秒级重连** | **✅ 完全支持** | 强杀本机 SSH 隧道确认断开后，重拉新隧道 **3.95 秒恢复连通**，命中**完全相同的远端服务 PID (`9769`)**，零重建 | 本地断网/重连只需重拉端口转发，不中断云端训练与服务 |
| **3. 单台机器 SSH 并发连接上限** | **⚠️ 硬上限 = 1** | 第 1 条隧道存活时，第 2/3 条 `colab ssh` 均被服务端拒绝：**`HTTP 429: Already-active SSH session`** | **铁律**：每台 Colab 机器只由 `Local Service` 维护**唯一 1 条**端口转发隧道，所有本地请求复用本地转发端口；异常断链重连带 `--force` 清理僵尸会话 |
| **4. 云端自己退租停扣费（无浏览器/无 OAuth）** | **✅ 完全支持（重大利好）** | SSH 默认环境变量不含 `TBE_RUNTIME_ADDR`，但 **`/proc/1/environ` 中稳定存在 `TBE_RUNTIME_ADDR=172.28.0.1:8011`**；从独立后台进程发 `POST http://172.28.0.1:8011/unassign` 返回 **`HTTP 200`**，**5 秒内**账单 `Active assignments` 由 `1 → 0`、费率 `0.08 → 0.00/hr` | **本地休眠怕空烧钱的死结彻底解开**：云端到达 `authorized_until` 或任务终态后，可在上传完检查点后自主安全退租；本地恢复后仍保留 `RELEASE_PENDING` 核销兜底 |
| **5. 子进程防逃逸收割（`PR_SET_CHILD_SUBREAPER`）** | **✅ 完全支持** | `prctl(36, 1)` 返回 `rc=0, errno=0`，回读 `val=1`（seccomp 放行） | `JobSupervisor` 可启用 `subreaper` + `PGID` 收割孤儿训练子进程 |
| **6. 降低监控服务 `oom_score_adj`（免死保护）** | **⚠️ 仅支持反向变通** | 写 `-500` 报 **`PermissionError (Errno 13)`**（缺 `CAP_SYS_RESOURCE`）；但写 **`+100` 和恢复 `0` 均成功** | 监控服务保持 `0`，启动训练进程时**把训练进程调高至 `+500`**，等价实现“OOM 优先杀训练、保活监控服务” |
| **7. `cgroup v2` 子组创建与内存硬限** | **❌ 仅只读监控，不可建子组** | `/sys/fs/cgroup` 确为 `cgroup2fs`，`memory.current` 与 `memory.events`（含 `oom`/`oom_kill`）**可读**；但挂载为 **`Read-only file system (Errno 30)`**，无法 `mkdir` 子 cgroup 或用 `cgroup.kill` | 强要求 `cgroup v2` 硬隔离时直接报 `UnsupportedCapabilityError`；默认走 `subreaper + PGID + memory.current 水位监控` 降级方案，暖机复用默认关闭 |
| **8. 本地盘与 `/dev/shm` 空间及写速** | **✅ 实测达标** | `/`、`/content`、`/tmp` 共用 **`226 GB` overlay 盘**，`fsync` 实测写速 **`256 MB/s`**；Standard CPU 机 `/dev/shm` 为 **`5.7 GB` tmpfs** | 临时缓存统一落 `/content` 或 `/tmp`；`/dev/shm` 容量随卡型变化，运行时必须动态 `statvfs` 探测 |

---

## 二、原始关键实测摘录（供适配器开发直接对照）

1. **分配与计费耗时**：
   - `colab new -s probe-cpu`：耗时 `4,501 ms`，分配 `m-s-use4a5-128jfrjlm2m3i`（Standard CPU，`0.08 CU/h`）。
2. **SSH 与端口转发细节**：
   - 容器 `sshd` 监听 `Port 2222`（通过 `colab ssh --proxy-mode` WebSocket 桥接，支持 `AllowTcpForwarding`）；
   - Windows PowerShell 下直接拼接 `-o ProxyCommand="..."` 易触发参数拆裂，**适配器实现必须通过临时 SSH config 文件（`-F <tmp_cfg>`）传参**；
   - 必须使用 `ed25519` 或 `ecdsa` 密钥且同时存在对应 `.pub`（显式 `-i <key>`）。
3. **PID 1 环境变量发现（`/proc/1/environ`）**：
   - PID 1 为 `/sbin/docker-init -- /datalab/run.sh`（`uid=0, CapEff=00000000a82c25fb`）；
   - `sshd` 登录会话会清空 `TBE_*` / `COLAB_*` 环境变量，但 **`/proc/1/environ` 完整保留了 `TBE_RUNTIME_ADDR=172.28.0.1:8011`**（以及 `COLAB_ENABLE_SSH=1`、`COLAB_IMAGE_TYPE=cpu`、`COLAB_BACKEND_VERSION=next`）。
4. **自释放实测记录**：
   - 独立后台 Python 进程读取 `/proc/1/environ` 并 `POST http://172.28.0.1:8011/unassign` → 立即返回 `HTTP 200`；
   - 5 秒后本机 `colab usage`：`Current balance: 1393.83 compute units | Usage rate: 0.00/hr | Active assignments: 0`；`colab sessions`：`No active sessions found on server.`

---

## 三、映射到高层抽象 `ColabProvider.capabilities()` 的实测建议值

```python
ComputeCapabilities(
    provider_name="colab",
    resource_ownership="EPHEMERAL_OWNED",
    preemptible=True,
    max_session_s=86400,                  # Pro+ 24h 硬上限（具体随套餐动态变化）
    billing_unit="CU",
    supports_self_release=True,           # [实测 PASS] 经 /proc/1/environ TBE_RUNTIME_ADDR POST /unassign，5s 停计费
    supports_native_deadline=False,       # 平台无 GCE maxRunDuration 式原生硬截止
    supports_port_forward=True,           # [实测 PASS] ssh -N -L via colab ssh --proxy-mode，3.9s 建链
    max_concurrent_tunnels_per_lease=1,   # [实测硬限] 第 2 条报 HTTP 429，重连需 --force
    supports_cgroup_v2_isolation=False,   # [实测 FAIL] /sys/fs/cgroup 为只读，无法建子组（仅可读 memory.current/events）
    supports_cgroup_v2_metrics=True,
    supports_subreaper=True,              # [实测 PASS] PR_SET_CHILD_SUBREAPER 可用
    supports_negative_oom_adj=False,      # [实测 FAIL] 写 -500 报 EACCES，改用“抬高训练进程 +500”变通
    allocation=AllocationCapabilities(
        supports_idempotent_allocate=False,   # Tunnel API 侧需在接入阶段通过 P6 进一步核实 nbh 复用语义
        supports_lookup_by_request_id=False,
        supports_resource_tags=False,
        supports_authoritative_absence=False,
    ),
)
```

---

## 四、后续待补项（按需排期）
- **~1 小时 Token 过期长连实测**：本次快速档（~5 分钟）已验证主动断网重连，尚未实测跨 65 分钟后 `proxy_token` 过期自动重连（可在 Stage 3 接入 `ColabProvider` 联调 P1 时一次性补验）。
- **其他平台能力报告（同模板规划）**：`platform_capability_gdrive.md`、`platform_capability_lab_ssh.md`。
