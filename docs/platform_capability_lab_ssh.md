# 平台能力实测报告：实验室共享 Linux 服务器（`545server2` & `545server4`）

> **探测时间**：`2026-12-17 13:44–13:46 (UTC+8)`  
> **测试节点**：`545server2`（`172.27.30.245`，Ubuntu 22.04.5，56 vCPU，64 GB RAM）与 `545server4`（`172.27.87.34`，Ubuntu 24.04.4，64 vCPU，128 GB RAM，`2 × RTX 4090 24GB`）；均以普通非 root 用户 `sixfunny` 接入，且均备有阿里云 FRP 校外跳板入口（`545server2-aly` / `545server4-aly`）。  
> **清场核验**：全程只读体检 + 临时测试服务已立即 `kill` 并删净临时脚本（`CLEANED`），零影响其他用户。  
> **文档用途**：为高层抽象接口 `ComputeProvider` 填写 `LabSSHProvider` 的真实能力体检表，与 [platform_capability_colab.md](./platform_capability_colab.md) 构成 **Rule of Two** 极端对照。

---

## 一、核心能力体检总表（大白话结论）

| 能力项 | `545server2` | `545server4` | 实测证据与对 `LabSSHProvider` 的直接指导 |
|---|---|---|---|
| **1. 资源归属与硬件实态** | **⚠️ 多人共享（10 用户）· 当前 GPU 异常** | **✅ 多人共享（12 用户）· `2×RTX 4090`** | `545server2` 当前 `nvidia-smi` 报 `rc=18 (NVML Driver/library version mismatch 595.112)`；`545server4` 的 GPU 0 空闲（`1 MiB / 0%`）、GPU 1 已被他人占 `15.8 GB`。**硬结论**：必须按**单卡槽位（`CUDA_VISIBLE_DEVICES`）**分配并在 `inspect()` 强检 `nvidia-smi` 健康与空闲显存；**绝不可销毁主机或清空全局 `/dev/shm`** |
| **2. 本机直连云端小服务 + 断网重连** | **✅ 极速全通** | **✅ 极速全通** | `ssh -N -L` 仅 **`0.51 秒`** 建链，稳态往返延迟 **`90–95 ms`**（s2）/ **`123–153 ms`**（s4）；断网重连 **`0.52 秒`** 无缝回到同一远端 PID |
| **3. 并发 SSH / 转发连接上限** | **✅ ≥ 3 路全通** | **✅ ≥ 3 路全通** | 3 条并发 `-L` 隧道同时返回 `HTTP 200`（无 Colab 的 429 单连接限制） |
| **4. 断 SSH 后后台进程存活** | **✅ 100% 存活** | **✅ 100% 存活** | 虽 `Linger=no`，但 `/etc/systemd/logind.conf` 为默认 `#KillUserProcesses=no`；经 `setsid -f` 启动的服务在全部 SSH 断开后 **100% 保持原 PID 存活** |
| **5. `cgroup v2` 进程隔离与内存硬限** | **✅ 非 root 原生支持** | **✅ 非 root 原生支持** | 普通用户执行 `systemd-run --user --scope -p MemoryMax=256M` **返回 `rc=0`**，实测写入 `memory.max = 268435456`（精确 256 MiB）！**这是 Colab 没有的强能力**，可实现真正可靠的内存硬上限与整棵进程树清理 |
| **6. 子进程收割与 `oom_score_adj`** | **✅ subreaper / ⚠️ 仅可抬高** | **✅ subreaper / ⚠️ 仅可抬高** | `PR_SET_CHILD_SUBREAPER` 均可用；`oom_score_adj` 均不可写 `-500`（普通用户无 `CAP_SYS_RESOURCE`），同样采用“监控服务保持 `0` + 训练进程抬高至 `+500`” |
| **7. 计费与释放语义** | **无计费（`NONE`）** | **无计费（`NONE`）** | 无云账单与关机退租；`release()` 语义为**停止本作业进程组 + 归还用户级 GPU 槽位锁**（若强行调用“云端销毁/查账单”需显式按 `Capabilities` 跳过或报不支持） |
| **8. 本地大容量盘与 `/dev/shm`** | `/home` `3.2 TB`、`/data1` `2.7 TB`、`/data2` `6.0 TB`；`/dev/shm` `32 GB`（写速 `59.8 MB/s`） | `/home` `4.5 TB`、`/data` `3.0 TB`、`/strata` `200 GB`；`/dev/shm` `63 GB`（写速 `174.1 MB/s`） | 拥有 TB 级持久化本地盘，非常适合直接配合 `LocalDirBackend` / `SharedFS`；切记 `/dev/shm` 为全机共享，**严禁清空非本作业文件** |
| **9. 外网连通与预装工具** | 国内直连 ✅ / Google ❌（`rc=7`）；有 `uv`/`docker`/`tmux`，无 `rclone`/`conda`/`Slurm` | 国内直连 ✅ / Google ❌（`rc=7`）；有 `tmux`，无 `uv`/`docker`/`rclone`/`conda`/`Slurm` | **关键存储约束**：实验室机器直连不到 Google Drive（除非显式走本机 `RemoteForward` 代理，且大流量走代理会慢）；再次印证必须把 `StorageBackend` 与 `ComputeProvider` 解耦，实验室场景优先走本地持久盘 / 校内 NAS / S3 |

---

## 二、两台服务器对比与运维注意点

1. **硬件与软件差异显著（哪怕同在 545 实验室）**：
   - `545server2`：Ubuntu 22.04，内核 5.15，56 vCPU / 64 GB RAM，`uv` & `docker` 已装，`/home` 偏机械盘写速（`59.8 MB/s`），当前 NVML 驱动版本失配（`rc=18`）不可调度 GPU；
   - `545server4`：Ubuntu 24.04，内核 6.8，64 vCPU / 128 GB RAM，`2 × RTX 4090 (24 GB)`，写速 `174.1 MB/s`，但未装 `uv`/`docker`——说明 **`RuntimeService` 引导不能假设远端预装 `uv` 或 `docker`，只能依赖基础 `python3`**！
2. **SSH 配置防坑**：
   - 本机 `~/.ssh/config` 在直连段写了 `RemoteForward 7890 127.0.0.1:7897`；`LabSSHProvider` 建立控制隧道时应**显式构造隔离参数（`-F NUL` 或独立 config）**，避免与用户的 7890 反向代理端口互相抢占，也绝不要混用 `-o ClearAllForwardings=yes`（它会把命令行 `-L` 一并清空）。
   - 若未来用户在校外办公，适配器可自动支持从直连 `172.27.*` 回落至 `*-aly` FRP 跳板入口。

---

## 三、映射到高层抽象 `LabSSHProvider.capabilities()` 的实测建议值

```python
ComputeCapabilities(
    provider_name="lab_ssh",
    resource_ownership="SHARED_RESERVED",   # 共享宿主机：单卡分配，绝不毁机/不清全局 /dev/shm
    preemptible=False,                      # 常驻物理机，无平台抢占
    max_session_s=None,                     # 无 24h 会话硬上限
    billing_unit="NONE",                    # 零计费
    supports_self_release=False,            # 无云端退租概念（仅需停作业 + 释放本地/用户槽位锁）
    supports_native_deadline=False,         # 可靠性改由 systemd-run --user + JobSupervisor 承担
    supports_port_forward=True,             # [实测 PASS] ssh -N -L 0.51s 建链，90-153 ms 延迟
    max_concurrent_tunnels_per_lease=8,     # [实测 >=3 全通，无 Colab 429 限制]
    supports_cgroup_v2_isolation=True,      # [实测 PASS] 非 root systemd-run --user --scope MemoryMax 原生可用！
    supports_cgroup_v2_metrics=True,
    supports_subreaper=True,                # [实测 PASS] PR_SET_CHILD_SUBREAPER 可用
    supports_negative_oom_adj=False,        # [实测 FAIL] 普通用户无 CAP_SYS_RESOURCE，沿用抬高训练进程 +500
    allocation=AllocationCapabilities(
        supports_idempotent_allocate=True,      # 基于用户侧 GPU 槽位锁文件，本地/远端锁天然幂等
        supports_lookup_by_request_id=True,     # 可从用户锁目录按 request_id 精确反查
        supports_resource_tags=True,            # 锁文件/systemd scope 命名自带 track/attempt 标签
        supports_authoritative_absence=True,    # 物理机常驻且可直查锁与 nvidia-smi
    ),
)
```

---

## 四、Colab vs 实验室服务器：Rule of Two 对照总结
把这两份实测体检单摆在一起，完美验证了为什么高层抽象必须保留完整能力并用 `Capabilities` 驱动分支：
- **Colab 强在**：云端自退租（`supports_self_release=True`）、Google Drive 内网高速直连、独立独占容器；**弱在** `cgroup v2` 只读、SSH 单连接 429 限制、24h 抢占。
- **实验室服务器强在**：非 root `cgroup v2` 内存硬限与进程树清理（`supports_cgroup_v2_isolation=True`）、0.5 秒极速建链与多路并发、TB 级本地持久盘、零计费常驻；**弱在** 多人共享（需单卡分配与严禁误伤全局资源）、Google 直连不通、节点间驱动/工具差异大（如 `545server2` NVML 失配）。
