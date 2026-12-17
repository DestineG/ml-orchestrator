# 平台能力实测报告：Google Drive 存储后端（`platform_capability_gdrive`）

> **探测时间**：`2026-12-17 13:48 (UTC+8)`  
> **测试对象**：Google Drive REST API v3（复用本机 `rclone` `gdrive:` 真实 OAuth 凭据，经本地代理 `127.0.0.1:7890`；仅在独立临时目录 `_ml_orch_cap_probe_*` 内写入几百 KB 测试数据）。  
> **清场核验**：全部 4 个临时文件 + 1 个临时目录均已执行永久 `DELETE` 并返回 **`5/5 HTTP 204`**（零残留、未触碰任何业务目录与回收站）。  
> **文档用途**：为高层抽象接口 `StorageBackend` 填写 `GoogleDriveBackend` 的真实能力体检表，与本地目录（`LocalDirBackend`）/ 对象存储（S3/GCS）形成对照。

---

## 一、核心能力体检总表（大白话结论）

| 能力项 | 实测状态 | 实测证据与现象 | 对 `GoogleDriveBackend` 的直接指导 |
|---|---|---|---|
| **1. 空间配额与凭据基线** | **✅ 极充裕（30 TB）** | 已配置自定义 `client_id` + `refresh_token`；总空间 **`30.0 TB`**，已用 `638.7 GB`（其中回收站占 `475.4 GB`），可用 **`29.4 TB`** | 容量完全不是瓶颈；注意提醒清理回收站，并监控每日 `750 GB` 滚动上传上限 |
| **2. 服务端原生 `SHA256` 与 `MD5` 校验** | **✅ 双重原生支持（惊喜）** | `fields=md5Checksum,sha256Checksum` 对普通上传与分片续传均**直接返回精确 `sha256Checksum`**，与本地 `hashlib.sha256` 逐位一致 | 可实现**“本地算 SHA256 + 服务端返回 `sha256Checksum` 双验签”**，彻底打通 `ObjectRef.sha256` 完整性闭环 |
| **3. 预生成文件 ID 幂等防重（`files.generateIds`）** | **✅ 严格 `HTTP 409` 防重** | 先调 `files/generateIds` 拿到 ID 上传（`200 OK`），再用**相同 ID 重放上传**，服务端严格拒绝：**`HTTP 409: A file already exists with the provided ID.`** | **解决断网重传产生重名脏文件的银弹**：`StorageProxy` 上传前先落盘预生成 ID，超时重传遇 `409` 直接核对远端 `sha256` 即可确认已成功 |
| **4. 同目录同名重复文件行为** | **⚠️ 允许重名（实锤）** | 不带预生成 ID 连续两次上传同名 `dup_test.json`，Drive 返回两次 `200 OK` 并生成**两个不同 `file_id`** | **硬纪律**：绝不能按“路径/文件名”假设唯一覆写！必须以稳定 **`ObjectRef.object_id`（Drive File ID）** 为准 + 唯一不可变文件名 |
| **5. `If-Match` 条件写 / 服务端 CAS 锁** | **❌ 完全不支持（实锤）** | 向文件发送 `PATCH` 并故意传入错误的 `If-Match: "definitely-wrong-etag-99999"`，Drive **直接忽略 `If-Match` 返回 `200 OK`** 并把文件覆盖至 `version: 3` | **绝不能拿 Drive 做服务端分布式锁或 CAS 覆写**；并发互斥与权威指针晋升必须留在单一本地 `Reconciler` |
| **6. 分片断点续传（`uploadType=resumable`）** | **✅ 原生支持** | `512 KiB` 分两块（256 KiB 对齐）上传：第 1 块返回 **`HTTP 308`** + `Range: bytes=0-262143`，第 2 块返回 **`200 OK`** 且 `sha256Checksum` 精确匹配 | 大检查点（GB 级）必须走 resumable + 预生成 ID，支持断网断点续传（上传会话 URI 有效 7 天） |
| **7. 分页列举与不完整搜索标记** | **✅ 原生返回标记** | `files.list?pageSize=2` 原生返回 `nextPageToken` 与 `incompleteSearch` 字段（本次 `false`） | 对账扫描目录时必须循环翻页直至 `nextPageToken` 为空，且若 `incompleteSearch=true` 必须判定列表不权威并重试/告警 |
| **8. 网络可达性差异（跨算力平台注意）** | **⚠️ 视算力节点而定** | Colab 内网直连极快且免流量费；**实验室机器（`545server2/4`）直连 Google 不通（`curl rc=7`）**，仅能走代理 | `StorageProxy` 与 `ComputeProvider` 解耦价值凸显：Colab 配 `GoogleDriveBackend`，实验室机器默认配 `LocalDirBackend` / 校内存储 |

---

## 二、原始实测耗时与配额摘录

- **单次 API 延迟（经 Windows 本地代理）**：
  - `files.generateIds`：`892 ms`；
  - `files.list`：`1,300 ms`；
  - `uploadType=resumable` 初始化：`1,318 ms`；
  - 小文件 multipart 上传：`2,154–2,338 ms`。
  *(注：上述延迟为本机经代理访问，仅用于本地拉取 KB 级 Manifest/终态；大文件均在 Colab 云端走 Google 内网直传，不经过本机代理。)*
- **已知平台配额硬限（结合官方文档）**：
  - 单账号每日滚动上传/拷贝上限：`750 GB / 24h`（按检查点大小做本地滑窗估算告警）；
  - API 写并发建议控制在 `<= 4` 并发，读下载并发最高 `16`（遇 `429 / 403 rateLimitExceeded` 走指数退避）。

---

## 三、映射到高层抽象 `GoogleDriveBackend.capabilities()` 的实测建议值

```python
StorageCapabilities(
    backend_name="gdrive",
    visibility="REMOTE_DURABLE",
    supports_cas=False,                    # [实测 FAIL] 忽略 If-Match，错 ETag 仍返回 200
    supports_atomic_rename=False,          # 无 POSIX 原子替换语义
    allows_duplicate_names=True,           # [实测 CONFIRMED] 同名两次上传生成两个独立 file_id
    supports_pregenerated_id=True,         # [实测 PASS] files.generateIds 重放上传严格返回 409 Conflict
    supports_resumable_upload=True,        # [实测 PASS] 256 KiB 对齐分块 308 + Range 续传
    server_checksum_algo="sha256",         # [实测 PASS] 原生返回精确 sha256Checksum（亦含 md5Checksum）
    daily_upload_limit_gb=750.0,           # Google 账号级日上传硬上限，需滑窗估算告警
)
```

---

## 四、三份实测体检单齐活（Rule of Two 闭环）
至此，首批 3 份核心平台能力体检单已全部按真实实测落盘：
1. **算力平台 A（云端易抢占）**：[platform_capability_colab.md](./platform_capability_colab.md)
2. **算力平台 B（实验室常驻共享）**：[platform_capability_lab_ssh.md](./platform_capability_lab_ssh.md)
3. **存储平台（云盘非 CAS 存储）**：[platform_capability_gdrive.md](./platform_capability_gdrive.md)
