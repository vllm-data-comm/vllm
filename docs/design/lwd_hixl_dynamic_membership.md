# LWD 动态成员：一体机 Host RoCE 与 A2/A3 Device RoCE 的 HIXL 数据面设计

> 状态：**控制面与 CPU/fake-HIXL/fake-NPU 实现及测试阶段，尚未完成真实 HIXL/NPU、性能或长稳验证**。本文区分当前实现与验收要求，不能把源码路径或模拟测试视为真机可用。
>
> 代码基线：vllm `93c2a90811`、vllm-ascend `7760e33d7`，均来自 `feat/lwd-hixl-dynamic-membership`；原始实现分别基于 `feat/lwd-dynamic-membership` 的 vllm `405a1a4521`、vllm-ascend `b694985879`。
>
> HIXL/HCOMM 实现基线：HIXL `74ee2367973af9dd128aa2649a6c40a0064b364d`、HCOMM `735605dedacb75e862432e78925232206fa1609b`，与 `hixl_demo` main 的 `versions.env` 一致，来自 Hybrid `feature/host-device-hybrid-v1`。HIXL 本次仅修复 UT 的 HCCN `Access` mock；HCOMM 本次补充 Hybrid RA connect 自愈与 Notify drain 修复，不改变 LWD 使用的 Python API。混合 matcher、910B 白名单、Hybrid QP 和完成内存支持沿用既有实现；LWD 数据面仍以真机验收为准。
>
> 目标部署使用官方 Python `Hixl()` binding、`connect_async/get_async_connect_status`、`transfer_async/get_transfer_status`、`send_notify/get_notifies`、`BufferPool="0:0"` 和 `MEM_DEVICE` arena。LWD 按 HIXL CS 的地址与内存交换格式构造/校验 arena MD，不依赖旧 `HixlCS`、`export_local_md/import_remote_md` 或 `LocalCommRes.version="1.3"` API。环境版本与硬件能力以部署检查和第 13.3 节验收为准。
>
> 前置文档：`docs/design/lwd_dynamic_membership_no_coordinator.md`。本文复用其中的无独立 Coordinator、云自治、边侧发现、逐边逐云逐 DP READY 和外部 API 网关边界，只替换动态成员的边云数据面及必要的传输协议。

## 1. 结论与范围

### 1.1 推荐结论

采用“**复用动态成员控制面 + 抽象边云数据面 + 在 vllm-ascend 实现 HIXL NPU 后端**”：

- **动态 HIXL 首期只面向 910B 一体机边 ↔ A2/A3 云**：边发布 `roce:host`，云发布 `roce:device`，双端注册的业务内存均为 `MEM_DEVICE`。实际 payload 路径是 `910B HBM ↔ 910B Host RoCE NIC ↔ A2/A3 Device RoCE NIC ↔ A2/A3 HBM`；不为跨网发送或接收增加边侧 Device→Host/Host→Device 搬运，不在一体机 Host DDR 设置 payload staging buffer。
- 标准 A2/A3 ↔ A2/A3 继续使用原有静态 `data_plane_comm: device` HCCL 路径，不切换 HIXL，也不为这条路径增加动态建链。云内、边内的 TP/EP/DP 集合通信同样继续使用原生 `torch.distributed` 和 HCCL，不替换 `PyHcclCommunicator`，不建立跨边云 HCCL world。
- 边云动态 HIXL 不要求共享 HCCL rank 拓扑。每个 HIXL Engine 按 `remote_engine` 建立独立 peer，生命周期归属 `LwdConnectionKey(edge_name, cloud_name, dp_idx)`。
- 每边仍连接云的每个 DP。云每个 DP 的所有 TP rank 都提供 HIXL endpoint，按未释放连接数做最小负载分配，数量相同按 TP rank 从前到后选择；分配后保持 sticky，成员增删不迁移既有连接。
- 继续复用云发现、CloudDescriptor、PREPARE、双边 boot、`descriptor_revision`、session fencing、READY/DRAINING/DOWN、名称路由和按连接回收。
- 新增 `deployment.data_plane_comm: hixl` 和独立的 `deployment.data_plane_hixl` 配置块。HIXL 不伪装成 `host`，也不复用 `data_plane_host` 的同义字段。
- 边云软件发布版本可以不同。通过共同协议版本和基础能力摘要支持滚动升级；双方实现相同 v2 基础协议即可建链，首期不引入可选功能协商。
- **首期只由边主动连接云 Engine：UP 由边 WRITE，DOWN 由边 READ。** 云不主动连接边，边不开放 LWD/HIXL 入站 listener。
- 使用预注册的 HBM arena。云每 DP/TP 共享 Server Engine，其 arena 大小为 `max_peers_per_endpoint × peer_bytes`，连接增删只分配、释放窗口租约，不为新边重新注册 MR；边为每条连接建立独立 Client Engine 和 `peer_bytes` arena，仅在预建/释放该连接时注册/解注册一次，不在请求热路径操作 MR。云 UP arena 窗口只是短期 receive slot，跨网 WRITE 到云 HBM 后，再分段 D2H 到全 prompt Host pinned buffer并释放窗口；这是云侧收到数据后的业务留存，不是一体机发送前的 Host 中转。
- HIXL 只搬运内存。LWD 自己维护 seqno、数据就绪通知、窗口租约、stream/event、abort/tombstone 和故障恢复。

### 1.2 目标

1. 新增边或云时，其他边云不修改成员 YAML、CLI、环境变量或拉起脚本，也不重启。
2. 控制面、HIXL peer、UP/DOWN 窗口和 Worker 状态均在真实请求前预建；请求热路径不发现成员、不建 peer、不注册 MR。
3. 每条连接独立准入、就绪、排空、断链和回收；一条连接失败不迫使其他健康连接重建。
4. 云复用组 batch 后，DOWN、abort、usage 仍按 `(edge_name, cloud_name, dp_idx)` 和 `(edge_name, request_id)` 正确归属。
5. 一体机跨网 payload 始终直接读写本端已注册 HBM，不增加边侧 D2H/H2D 或 Host DDR staging；云侧仍保留现有 early-recv、UP 接收后的 Device→Host→Device staging、prefix/refill 和 arrival/consumed 水位线语义，全 prompt Host 副本继续服务 preemption 重算、abort 和 refill，不能改为 Device 常驻。
6. 静态 `device`（包括标准 A2/A3 ↔ A2/A3）和静态/动态 `host` 行为保持原路径；任何 HIXL 加载或能力失败都不得静默回落 HCCL 或 UCX。
7. 支持边云独立滚动升级：新旧版本选择共同协议版本，相同 v2 基础协议即可建链；本地窗口数量不要求一致，也不需要事前协商。
8. 云每个 DP 内的新连接均匀分散到各 TP rank，释放后的低负载位置优先复用；既有连接不因其他边增删而换 rank 或重建。

### 1.3 非目标与首期边界

- 不使用 `HcclCommGrow/Shrink` 做边云动态成员管理。
- 不支持 sidecar HIXL；首期 HIXL 与现有动态 UCX 一样运行在 Engine/Worker 进程内。
- 不支持单云在线增删 DP、云内集合通信弹性扩缩容、DP0 自动容错接管。
- 不实现第二阶段全局有界云池或全局容量最优分配；首期只承诺小规模全连接。
- 不承诺断链后的请求 exactly-once 或无损续传；在途请求按连接失败，由上层现有重试机制处理。
- 不把共享 arena 的软件窗口分配当作不可信租户间的内存安全边界。不可信多边隔离需要 HIXL per-peer 内存权限能力，或改为独立 Engine/MR 的隔离部署，后者需单独评审端口和资源模型。
- 首期复用现有 HIXL CS Engine、MD 和 peer 生命周期 API，直接使用实现基线已有的混合数据面增量：HIXL 受控支持 `roce:host ↔ roce:device`，HCOMM 放行 910B 一体机并复用 Hybrid 双 MR、Device 侧协商和完成修复。不得把 HBM 伪报成 Host 内存、伪造一体机 Device NIC，或回退 Host DDR/HCCL staging。demo 同时修改了 HCOMM `base_comm` 和 `legacy`；`base_comm` 是 HCOMM 仓内已有基础通信目录，不是 LWD 与 HIXL/HCOMM 之间的新壳。生产版本按 HCOMM 规则分类复用：现有 responder 的 bug 修复可留在 `legacy`，新增 Hybrid 功能或接口落在 `base_comm`，不重写整个 Device transport。
- 910B Host NIC 对本机 HBM 的 pin/MR、PCIe/P2P DMA 路由，以及 Host NIC QP 与 A2/A3 Device NIC QP 的实际互通，是目标驱动、固件和板卡的强制能力门禁。源码路径存在不等于硬件已经支持，未通过时 LWD/HIXL 明确失败。

## 2. 现状代码事实与改造理由

### 2.1 现有动态成员主路径

基线的动态成员主路径只支持 `lwd_cluster + host + in_process`；本分支新增显式 `hixl` 后端，原 Host 默认 direct-UCT/UHC3 和显式 UCP/UHC1 保持不变：

- `lwd_protocol.py` 的 v1 `LwdCloudDescriptor` 是严格 schema，DP 只含 `dp_idx/addr/ctrl_port/data_port`；协议使用双边 boot、`config_revision`、`descriptor_revision`、`capability_digest` 和 session。新代码没有改变这些 v1 固定字段。
- `deployment.data_plane_host.backend` 新增 `uct|ucp`，默认 `uct`；`lwd_host_channels.py` 为每连接建立 UP/DOWN 数据通道，云每 DP 一个共享 listener，边主动连接，只有 TP0 持有 Host IO。原动态 Host 只在 YAML 配置每 DP 的 `addr/data_port`，边从 Descriptor 获取地址，不手工配置每边或每 TP 的 endpoints 清单。HIXL 不复用 UHC1/UHC3 线协议，只复用传输无关的成员和队列接缝。
- `LwdBaseTransferQueue` 已实现每 `(connection, channel, op)` 的 seqno FIFO、空洞暂存、skip/abort 和重连序号基线。`LwdDataPlane.reset_connection()` 同时 reset UP/DOWN FIFO、清 pending skip 并解除永久失败隔离，`abort_connection()` 删除并失败该连接全部队列；HIXL 必须复用这些会话边界，不能另写一套序号或失败恢复。
- 边侧 `LwdEdgeRuntimeConnector` 先 open 数据面，再在 Engine 每次 step 用 `wait_host(..., 0.0)` 非阻塞轮询，就绪后才启动 ZMQ 控制面；整云所有 DP 都收到 CloudParams 后才逐个开放路由。释放开始先摘除整云所有 DP 的路由，释放命令和远程 DOWN 轮询最多 10 秒，远程不可达不阻止本地强制释放。HIXL 的 `wait_data_plane()` 必须保留非阻塞轮询和整云放流边界。
- 云侧 `LwdCloudEngineAdapter` 的 PREPARE 顺序是 Worker build、hint/done MQ 装配、`lwd_reset_peer_connection`、ZMQ allow；旧会话完全 `removed + revoked` 前，同名新会话继续 DRAINING，不能覆盖。云按 `control_plane.peer_liveness_timeout_s` 回收失联边和未收到合法 HELLO 的半建链，超时时先退休/失效请求，再复用安全释放路径。
- 云删除先退休请求并等待业务空闲，Worker 标记 early-recv 退役、关闭旧数据面 IO 并 abort FIFO，再取消预投、等待 D2H 事件安全完成，最后释放 stager/MQ、revoke 控制面并报告 RELEASED。动态模式即使所有连接失败也保留 early-recv 线程接受后续会话。HIXL 必须保留这些业务与资源安全语义。
- vllm-ascend 的 Host channel/queue 当前主要是 vllm 公共实现的兼容转发；HCCL 专用 `LwdTransferQueue` 已展示 NPU stream、event、`recv_buffer_ready_event` 和 `stage_segments` 的接法。动态 Worker 已具备按 DP/TP 唯一 endpoint 返回 `True/None` 的接缝，HIXL 将选中 TP rank 接入同一分派。

本分支在 `lwd_hixl_protocol.py`、`lwd_hixl_runtime.py` 和 Ascend `lwd_data_plane/hixl/` 中实现上述接缝；EPLB 的 HIXL 代码及 binding 探测不作为动态成员后端复用。

### 2.2 HIXL 与现有 Host 数据面的实质差异

| 维度 | 当前 Host/UCX | 本设计 HIXL |
| --- | --- | --- |
| 边云通信身份 | Host endpoint + UHC1/UHC3 token | `remote_engine` + LWD session |
| RDMA 端点与内存 | Host/Host 网络，Device 内存另行拷贝 | 边 `roce:host` + `MEM_DEVICE`，云 `roce:device` + `MEM_DEVICE` |
| 云端点分配 | 每 DP 固定 TP0 | 每 DP 各 TP rank 最小连接数优先，同级取前，分配后 sticky |
| 边监听 | 无 | 无，纯 Client 初始化 |
| UP | 边 send，云 recv | 边 WRITE 到云授权窗口 |
| DOWN | 云 send，边 recv | 云发布源窗口，边 READ 后 ACK |
| 数据缓冲 | 每连接 Host block pool + 短期 NPU 收发 buffer + 全 prompt Host pinned buffer | 双端 HBM arena 窗口 + 云侧原有全 prompt Host pinned buffer；一体机无 Host payload pool |
| 跨网 payload 路径 | 边 D2H、Host 网络收发、云 H2D | 910B HBM ↔ Host RoCE NIC ↔ A2/A3 Device RoCE NIC ↔ A2/A3 HBM；云收到后再做业务 D2H 留存 |
| 数据完成 | UCX completion + 云 UP D2H staging event + 调度窗口 H2D event | HIXL 状态 + 接收/copy event + 云 UP D2H staging event + 调度窗口 H2D event；RDMA→stream 可见性待真机验证 |
| 接收背压 | posted recv 和 block 所有权 | 窗口授权和租约释放 |
| 元数据变化 | 连接级参数协商 | MD/arena 地址变化必须断链、重新建链 |

`transfer_async` 的 `COMPLETED` 只说明本次内存传输结束。它既不证明对端已经消费，也不自动释放 LWD 窗口；UP/DOWN 的就绪通知和 ACK 因此是协议必需项。

### 2.3 固定基线的真实 API 与复用边界

本次适配固定使用 HIXL `74ee2367`、HCOMM `735605de`。下表是当前源码核查结果；demo 四相传输通过只覆盖其自身路径，不代表 LWD 动态数据面已经通过真机验收。

| 能力 | 源码事实 | 当前 LWD 用法与边界 |
| --- | --- | --- |
| Client 与 Server 标识 | Python binding 提供 `Hixl()`；`local_engine` 是控制面实例地址，不是 RDMA NIC 地址。负端口用于不监听的 Client，正端口用于 Server listener | 边每连接使用 `IP:-N`，云每 DP/TP 使用 `IP:正端口`。云 MD 的 `engine_name` 与 `listen_info` 都是该 Server 地址；无需 LWD `engine_addr/roce_addr` |
| arena MD 与建链 | HIXL CS 通过地址建立连接并交换内存；当前 binding 提供 `connect_async/get_async_connect_status`，没有本设计旧稿所述的 MD import 调用 | LWD 构造并校验 `{"version":"1.0","engine_name":"IP:port","listen_info":"IP:port","mem":[{"addr":...,"size":...}]}`。边对 `remote_engine=listen_info` 异步建链，再轮询 `CONNECTED` |
| Host/Device 选路 | `endpoint_matcher.cc` 的 `TryMatchRoceHybrid` 在 `enable_host_device_hybrid=true` 时接受 host↔device，原生匹配优先 | 边 `roce:host`，云 `roce:device`，双端业务 arena 都是 `MEM_DEVICE`。配置失败显式报错，不改用 Host DDR 或 HCCL |
| 910B 与 Hybrid 通路 | HCOMM `cpu_roce_endpoint.cc` 白名单含 910B/950/960；`host_cpu_roce_channel.cc` 包含 Hybrid capability、QP、MR 描述符和按地址区间选 buffer | 复用现有基线。实际硬件的 HBM pin/MR、P2P DMA、QP 互通和设备可见性必须真机验证 |
| HIXL Host 调用路径 | `src/hixl/cs/hixl_cs_client.cc` 经 `HcommProxy::ReadNbiOnThread/WriteNbiOnThread` 发起传输，`BatchTransferTask` 后执行 `ChannelFenceOnThread`；`endpoint.cc` 使用 `exchangeAllMems=true` | 复用固定版本。Host 控制/完成内存不是 Tensor payload staging |
| 业务与完成内存 | HIXL 内部创建带 `_hixl_builtin_host_trans_flag` tag 的 completion MR/tag，与业务 payload MR 交换 | LWD 每 Engine 只注册一个业务 arena；内建 completion 由 HIXL 管理，不写入 LWD YAML 或业务 MD |
| 状态查询 | `comm_engine.cc` 的批量 `GetTransferStatus` 返回 `UNSUPPORTED`；单笔 `get_transfer_status` 可用 | 当前逐 request 收割 `COMPLETED/TIMEOUT/FAILED`，不调用批量接口 |
| Client/session 绑定 | `send_notify` 发送后同步等待 NotifyAck；`get_notifies` 返回 `(name, notify_msg)` | 边 CONNECTED 后将真实 Client 名与 session 发到云，云据此调用 `disconnect(client_engine)`。LWD 用单线程 executor 异步执行同步 binding，零超时轮询只查询 future |
| 共享 Server 多 peer | HIXL 可以按 Client 名管理 peer 和断开单个 Client | 云共享 Server Engine，删除连接只断开该 Client，不 finalize Engine；动态多 peer 和长稳仍需实测 |

`hixl_d2rd_multiproc_sample.py` 的单 peer Device/Device 示例不能证明动态多 peer，也不能证明一体机 Host RoCE 与 A2/A3 Device RoCE 的混合通路。2026-12-21 交接记录中的 Hybrid demo 已在两组机器对完成四相 HBM READ/WRITE；其 `peer.py::verify_tensor` 明确记录了 RDMA wire completion 后本地 NPU 读取可见性可能滞后约 60–200ms，并以有界全量校验轮询验收。该结果支持底层混合通路，但不能证明 LWD 当前 NPU stream/event 接缝已覆盖同一可见性窗口，也不能把 demo 的全量 Tensor 轮询直接作为生产热路径方案。

## 3. 候选方案比较

| 方案 | 优点 | 主要代价 | 结论 |
| --- | --- | --- | --- |
| A. 复用动态控制面，vllm-ascend 增加 HIXL 后端 | 复用发现、fencing、READY/DRAIN、名称路由；NPU stream/event 和 Worker 集成最直接 | 需要抽象 Host 专用接缝，并新增 RDMA 窗口协议 | **推荐** |
| B. HIXL sidecar 适配 | 传输进程隔离，可独立重启部分通信组件 | 增加进程间拷贝/共享内存和协议转换；当前 sidecar 动态拆链、故障恢复本就不在已交付范围 | 后续评估，不进首期 |
| C. 边云 HCCL Grow/Shrink | 复用集合通信 API | 需要全体参与者协调换代，且不支持本文的一体机 Host RoCE ↔ A2/A3 Device RoCE 动态混合拓扑 | 动态混合场景排除；标准 A2/A3 静态 HCCL 保留 |

方案 A 不把“HCCL 换 HIXL”扩大成全系统通信替换。标准 A2/A3 ↔ A2/A3 的静态跨侧 HCCL 和各自进程组内的原生 HCCL 都保持原路径；动态 HIXL 只负责一体机边与 A2/A3 云之间跨独立通信域的 HBM 内存传输。

## 4. 总体架构

```mermaid
flowchart LR
    GW["外部 API 网关<br/>选云 / prefix / usage"]

    subgraph EDGE["边：独立进程组"]
        EC["动态发现与本地云视图<br/>HTTP Descriptor / PREPARE"]
        EZ["ZMQ 控制面<br/>业务控制 + HIXL 窗口元数据"]
        EH["每连接独立 HIXL Client Engine<br/>roce:host + MEM_DEVICE"]
        EA["每连接固定 910B HBM arena<br/>UP 源窗口 / DOWN 目的窗口"]
        ENIC["910B Host RoCE NIC<br/>无 Host DDR payload staging"]
        EHCCL["边内原生 HCCL<br/>TP / EP / DP"]
        EC --> EZ
        EZ --> EH
        EH --> EA
        EHCCL --- EA
    end

    subgraph CLOUD["云：独立进程组，每 DP"]
        CC["DP0 动态成员路由<br/>其他 DP 内部建链接口"]
        CZ["ZMQ ROUTER<br/>按连接注册与 fencing"]
        CH["HIXL Server Engine<br/>roce:device + MEM_DEVICE<br/>每 DP 每 TP rank 一个 listener"]
        CA["每端点固定 A2/A3 HBM arena<br/>短期 UP 接收窗口 / DOWN 源窗口"]
        CNIC["A2/A3 Device RoCE NIC"]
        STAGER["原有 LwdHostStager<br/>全 prompt Host pinned buffer<br/>arrival / consumed / tombstone"]
        CR["云原生 prefill runner<br/>调度窗口 H2D / 重算 / abort"]
        CHCCL["云内原生 HCCL<br/>TP / EP / DP，保持不变"]
        CC --> CZ
        CZ --> CH
        CH --> CA
        CA -->|"UP 分段 D2H 后释放窗口"| STAGER
        STAGER -->|"按 W1/W2 调度窗口 H2D"| CR
        CHCCL --- CR
    end

    EC -->|"发现 / PREPARE / STATUS / RELEASE"| CC
    EZ <-->|"名称控制面 + READY / 窗口通知"| CZ
    EH -->|"仅边主动 connect_async + Client/session Notify"| CH
    EA <--> ENIC
    CA <--> CNIC
    ENIC <-->|"UP WRITE / DOWN READ<br/>HBM payload 直传，无边侧 D2H/H2D"| CNIC
    GW -->|"真实 prefill 仍走既有网关路径"| EDGE
    GW -->|"真实 prefill 仍走既有网关路径"| CLOUD
```

### 4.1 Engine、连接和 rank 的边界

HIXL `Engine` 是 Worker 进程内的通信实例，`local_engine` 是控制面实例地址。边为每个 `LwdConnectionKey` 创建独立 Client Engine，使用 `IP:-N`，`N` 由仍存活的边 Engine 数确定；关闭后释放引用，该负端口可以复用。云每个 DP 的每个 TP rank 创建共享 Server Engine，使用 `IP:正端口`，在同 boot 内服务多个 Client。Descriptor/PREPARE 不新增 `engine` 字段，云地址由 `addr/data_port` 和 arena MD 的 `engine_name/listen_info` 表达。

RDMA endpoint 与控制面身份是另一层资源：边 Worker 发布 `roce:host`，其 `comm_id` 是一体机 Host NIC IP；云 Worker 发布 `roce:device`，其 `comm_id` 是 A2/A3 Device NIC IP。双端 payload 都注册为 `MEM_DEVICE`。Server 的 `IP:正端口` 使用 Worker 上报的控制面单播地址，不要求等于 Device NIC IP。

- 边独立 Client Engine 各自持有一个云 DP peer；云每个 DP 的每个 TP rank 都在本地 NPU 上持有共享 Server Engine，不再把该 DP 所有边固定到 TP0。
- 云 `data_port + tp_rank` 得到每 TP rank 的实际 listener 端口。DP0 通过内部 SELF_READY 聚合各端点后发布 Descriptor；YAML 不手工列全量 endpoints，边云 payload 不经过 DP0 或 TP0 转发。
- 边 `local_engine=IP:-N` 不启动 listener，只作为真实 Client 名称用于云侧绑定与断开；同机不同边进程可独立使用自己的编号。边实例 fencing 继续使用 `edge_boot_id`，PREPARE 不上送 Client Engine 标识。
- 云 MD 的 `engine_name` 等于 `listen_info=addr:(data_port+tp_rank)`。边校验后将其作为 `remote_engine` 调用 `connect_async/get_async_connect_status`、transfer 和 disconnect；没有另一套命名 Engine 或 MD import 身份。
- LWD 的身份仍是 `LwdConnectionKey`，`edge_boot_id` 负责边实例 fencing。`tp_rank` 是云 DP 内本地编号，运行时由该 DP 的 TP group 映射到 Worker/global rank；HIXL Engine 名不参与请求路由。
- 边云拓扑不配置 `hccl_world_size` 或跨侧 `dp[].ranks`。云内原有 rank、ProcessGroup 和集合通信初始化不从 HIXL 描述推导。

### 4.2 云 DP 内端点分配：最小负载与 sticky

每边仍与云的每个 DP 建立一条逻辑连接，各 DP 独立选择本 DP 内的一个 TP rank。每个 DP 维护自己的端点容量、连接租约和分配表，不需要全局 Coordinator：

1. 对没有既有分配的新 `(edge_name, edge_boot_id)`，只考虑 listener/arena 已 READY 且能容纳一条完整连接窗口租约的 TP rank。
2. 选择**未释放连接租约数最少**的端点；数量相同选择本地 `tp_rank` 最小者。PRECONNECTING、READY、DRAINING 和尚未完成清理的 DOWN 连接都计入，不能只统计正在传数的 peer。
3. DP 在内部 PREPARE 的串行临界区内完成“选择端点 + 预留窗口 + 记录分配 + 增加计数”，再返回选中的 `tp_rank/arena_md`。并发新边不能读到同一份旧计数后重复占位。
4. 分配对 `(edge_name, edge_boot_id, cloud_name, dp_idx)` 保持 sticky。相同 session 重试返回同一材料且不重复计数；同 boot 网络故障后的新 session 也回到原 TP rank，即使其他 rank 当前负载更低。
5. 新增或删除其他边时不重新排序、不按活跃边清单取模，也不迁移既有连接。没有后台 rebalance。
6. 优雅删除只有在 peer 停止、窗口租约和 arena 区间全部释放后，才删除分配并腾出位置。QUARANTINED 区间继续占容量；同名边的新 boot 必须等旧 incarnation 完成 `removed + revoked` 后才建立新分配，旧资源未清理期间继续占容量并返回 DRAINING，不并行分配第二份窗口。
7. 端点故障不为既有连接静默换 rank，仍按本 DP/云故障语义处理。故障或未 READY 的端点不接受新分配；云重启后的新 boot 可以在全量重连时重新分配。

例如 DP 四个 TP rank 的未释放连接数为 `[2, 2, 1, 1]`，新边选择 TP2；若随后 TP0 的一条连接完全释放，计数变为 `[1, 2, 1, 1]`，下一条新边选择 TP0，其他三条连接保持不动。多边超过 TP rank 数后自然共享端点；均衡只作用于新分配，不为追求全局计数差值而迁移既有连接。

## 5. 协议 v2：能力、MD 与窗口分配

### 5.1 版本协商与基础兼容原则

v1 描述 schema 严格拒绝未知字段，因此不能向 v1 响应静默添加 HIXL 字段。新增 `protocol_version=2` 的 Descriptor、PREPARE 和窗口通知；三者共用同一个协议版本，不再单设 `hixl_wire_version`。

- `protocol_version` 是固定字段、身份/fencing 和完成语义的 major 版本，只有破坏这些基础语义的变更才升 major。
- 新边在 discovery/descriptor 请求中携带 `X-Lwd-Supported-Protocols: 1,2`，云选择双方都支持的最高版本；旧边不携带该头时，新云仍返回 v1。旧云忽略该头并返回 v1 时，新边按实际响应处理，不能假定已选择 v2。
- 首期不设置 `required_features`、`optional_features`、`extensions` 或 feature digest。相同 v2 的边云代码版本可以不同，但必须实现相同的基础字段和传输语义。
- 根对象和嵌套对象继续严格校验类型、长度、重复键和取值。后续出现真实可选能力时，再按实际兼容需求设计可缺省能力字段，不在首期放置空扩展点。
- `capability_digest` 覆盖基础兼容不变量：模型/layer 布局、payload dtype 和几何、基础传输类型、窗口字节大小、加扰和基础 QoS。
- `descriptor_revision` 绑定云本次完整描述，防止 GET 与 PREPARE 之间混用不同 boot、端点或 MD 摘要。
- `up/down_window_count` 是各侧本地流水深度，不进入 Descriptor 或 PREPARE 请求。云在 PREPARE 响应中返回选中端点的区域窗口数量，供边校验 `window_id` 和远端区间边界；边本地数量不上送。UP 由云实际发放的 grant 限流，DOWN 由边实际提交的 request 和云已发布的源窗口限流，不需要事前协商双方最小值。

### 5.2 Descriptor：公开连接事实，不公开原始 MR

```json
{
  "protocol_version": 2,
  "cloud_name": "cloud-az1-023",
  "boot_id": "cloud-boot-uuid",
  "capability_digest": "model-layout-hixl-window-qos-digest",
  "data_plane": {
    "comm": "hixl",
    "up_window_size": 134217728,
    "down_window_size": 33554432
  },
  "dp": [
    {
      "dp_idx": 0,
      "addr": "10.30.0.23",
      "ctrl_port": 18100,
      "endpoints": [
        {
          "tp_rank": 0,
          "addr": "10.30.0.23",
          "data_port": 18200,
          "arena_md_digest": "sha256-of-dp0-tp0-exported-md"
        },
        {
          "tp_rank": 1,
          "addr": "10.30.0.23",
          "data_port": 18201,
          "arena_md_digest": "sha256-of-dp0-tp1-exported-md"
        }
      ]
    }
  ]
}
```

约束：

- `endpoints[].tp_rank` 必须覆盖本 DP 的完整 TP rank 集合且从 0 连续编号。每个 Worker 自行上报本机实际单播 `addr`，`data_port = dp.data_port + tp_rank`；DP0 汇总后发布，同机不同云/DP/TP 的监听地址和端口必须唯一。
- `arena_md_digest` 绑定对应端点实际构造的 arena MD 内容。云 boot、session 和 MD digest 共同隔离旧内存布局，原始 HBM 地址不进入普通日志。Descriptor 的 `addr/data_port` 和 MD 的 `listen_info` 都是 Engine 控制面地址；A2/A3 Device NIC 资源由 HIXL 内部配置和混合匹配选择，不新增公开 `roce_addr` 字段。
- GET 只返回各端点摘要，不返回 `arena_md`。原始 MD 含 HBM 地址和 Engine 监听信息，只能通过认证后的 PREPARE 或后续专用 POST 获取；PREPARE 只返回本连接选中端点的 MD。
- `SELF_READY` 的门槛增加：每 DP 每 TP rank 的 HIXL listener、固定 arena、MR 注册和 MD 摘要均已就绪。DP0 不返回部分 HIXL 描述。
- Descriptor 不再携带 `config_revision/coord_addr/coord_port`。共享配置一致性由云内部 SELF_READY 校验，PREPARE/STATUS/RELEASE 继续使用本次发现 Descriptor 的 DP0 地址。

### 5.3 PREPARE：按会话分配端点、下发 MD 和窗口

PREPARE 始终为 Descriptor 中的全部 DP 建链，不再携带 `dp_indices`。请求只绑定双边身份、描述版本和 session：

```json
{
  "protocol_version": 2,
  "edge_name": "edge-az1-001",
  "edge_boot_id": "edge-boot-uuid",
  "cloud_name": "cloud-az1-023",
  "cloud_boot_id": "cloud-boot-uuid",
  "descriptor_revision": "descriptor-etag-sha256",
  "session": "connection-session-uuid"
}
```

请求中的 `edge_boot_id` 已唯一标识边实例，Client 的 `IP:-N` 只在边进程内使用，PREPARE 不上送 Client Engine 标识。云根据 `descriptor_revision` 直接取得能力摘要，请求不再重复携带 `capability_digest`。

云 DP0 接收整云 PREPARE，各 DP 在内部 PREPARE 中按 4.2 原子完成 TP rank 分配和窗口准入；DP0 聚合后响应。响应只包含会话状态和各 DP 选中的传输材料：

```json
{
  "protocol_version": 2,
  "session": "connection-session-uuid",
  "status": "PRECONNECTING",
  "dp_transports": [
    {
      "dp_idx": 0,
      "tp_rank": 1,
      "arena_md": "version=1.0 的 HIXL CS 地址与业务 arena JSON string",
      "up_window_count": 2,
      "down_window_count": 4,
      "up_offset_bytes": 0,
      "down_offset_bytes": 268435456
    }
  ]
}
```

- `arena_md` 只在经过 mTLS 或等效平台认证的 PREPARE 响应和云内部建链通道中传输。认证主体必须绑定 `edge_name/cloud_name`。
- `up_offset_bytes/down_offset_bytes` 是选中云 TP rank arena 内分配给该连接的子区间，不包含任何用户 Tensor 地址。
- 边先按 `dp_idx/tp_rank` 在 Descriptor 中找到唯一端点，再解析 `arena_md` 的 `engine_name/listen_info/mem`。必须校验 MD 原始字节的 SHA256 等于该端点的 `arena_md_digest`，`listen_info` 规范化后等于该端点的 `addr:data_port`，`engine_name == listen_info`，且 `mem` 只有一个业务 arena 条目、`addr` 非零、`size` 和窗口区间边界合法。内存条目只有 `addr/size`，不加入 `local_only`、engine 或扩展字段。响应不重复携带 `addr/data_port/arena_md_digest`。
- 校验通过后对 `remote_engine=listen_info` 调用 `connect_async`，由 `get_async_connect_status` 轮询到 `CONNECTED`。HIXL CS 在连接过程中交换实际内存信息；LWD 的 MD 用于选择远端地址、校验 arena 基址和窗口边界。MD 的 `version="1.0"` 是交换格式版本，不与 LWD `protocol_version=2` 混比。
- 边根据 MD 中唯一业务 arena 的基址和授权 offset 计算远端地址；热路径元数据只传 `window_id`，不接受对端直接指定任意 64 位地址。真机验收必须确认实际选中边 `roce:host`、云 `roce:device`，双端业务 MR 都来自 `MEM_DEVICE` 注册；出现 host/host、device/device 或任何 Host DDR 回退均判失败。
- 同一 session 重试必须返回相同的 TP rank 和传输材料。任何字段变化都返回冲突，不能原位改写已经使用的窗口；同 boot 网络重连已有分配记录时也必须返回原 TP rank。
- 同名边的新 boot/session 到来时，若旧 session 尚未完成全部 DP 的 `removed + revoked`，PREPARE 返回 `DRAINING + previous_session`，边按正常等待处理并在后续扫描重试，不把它计为建链失败，也不超时强删旧资源。旧 session 完全 DOWN 后才接受新 PREPARE；旧 session 永远不能借 STATUS、HELLO 或重复 PREPARE 复活。
- MD 或 arena 基址变化时，旧 session 必须先停止新传输、排空并断链；边在新 session 中对新的 `remote_engine` 重新执行异步建链。禁止在有旧传输时原位刷新 MD。

### 5.4 HIXL 窗口元数据

首期复用每连接已有 ZMQ 控制通道承载小体积 RDMA 元数据。业务 `UP_GRANT/UP_READY/DOWN_REQUEST/DOWN_READY/DOWN_ACK/TRANSFER_CANCEL` 不经过 HIXL Notify，因此云到纯 Client 边的 DOWN_READY 不依赖反向连接。

HIXL Notify 只承担建链后的 **Client/session 绑定**：边在 CONNECTED 后调用 `send_notify(remote_engine, NotifyDesc(name=真实Client名, notify_msg="lwd-hixl-"+session))`，云 `get_notifies()` 后绑定连接。该同步 ACK 调用由 LWD 的单线程 executor 执行，`wait_data_plane(..., 0.0)` 不等待它。云必须先取得绑定并 `disconnect(client_engine)`，才能 abort/release；未绑定时 fail-closed。未知或迟到 Notify 不能绑定到新 session。

统一 envelope：

```text
LwdHixlTransferNotice(
    protocol_version = 2,
    session,
    channel = UP | DOWN,
    kind,
    seqno,
    window_id = optional,
    byte_length = optional,
)
```

连接 socket 已绑定完整 `LwdConnectionKey`、双边 boot 和本 session 的 MD 摘要；处理时再次校验 socket 身份、协议版本、session、channel、seqno 和窗口归属。迟到 socket、旧 session 或旧 MD 绑定的消息直接丢弃并记录安全指标。未知 `kind` 按协议错误拒绝，不设置 `critical/extensions` 或可选通知类型。

| kind | 方向 | 作用 |
| --- | --- | --- |
| `UP_GRANT` | 云 -> 边 | 云已为 seqno 预留 UP 目的窗口，授权边 WRITE |
| `UP_READY` | 边 -> 云 | 指定窗口的 WRITE 已完成，可进行接收可见性处理 |
| `DOWN_REQUEST` | 边 -> 云 | 边已提交 DOWN recv 并预留本地目的窗口 |
| `DOWN_READY` | 云 -> 边 | 云 DOWN 源窗口已写入并可被 READ |
| `DOWN_ACK` | 边 -> 云 | READ 已完成，云可释放源窗口 |
| `TRANSFER_CANCEL` | 双向 | 与既有 abort 协同，屏蔽迟到通知并回收未提交租约 |

元数据只进入有界队列。ZMQ IO 线程不执行 NPU/HIXL 调用；事件转发给 Engine/Worker 或 HIXL IO 线程。队列满、校验失败或处理超时按连接 fail-closed，不能无界堆积或静默丢消息。

## 6. 固定 HBM arena 与窗口租约

### 6.1 为什么必须预注册固定 arena

HIXL 建链与传输依赖已注册内存。云若在共享 Server Engine 上随新边改变业务 MR 集合，可能扰动健康 peer；边则通过每连接独立 Client Engine 隔离生命周期，不需要用共享 Client 兼容多个远端内存布局。

当前实现按以下边界管理：

1. 云每 DP/TP 在运行时初始化时按 `max_peers_per_endpoint × peer_bytes` 分配连续 HBM arena，其中只含 UP 2 窗口和 DOWN 4 窗口；没有额外 probe/control reserve。边每条连接在 PREPARE 后的预建阶段分配一个 `peer_bytes` arena。
2. 双端都使用 `register_mem(MEM_DEVICE)` 注册各自业务 arena；边通过 `roce:host` 的 Host NIC 访问本机 HBM，云通过 `roce:device` 的 Device NIC 访问本机 HBM。固定 `BufferPool="0:0"`。每 Engine 一个 LWD 业务 MR；HIXL 内建 completion MR/tag 不计入业务 MD 或 YAML。
3. 云每个 DP/TP 端点构造 MD 并计算 `arena_md_digest`；边纯 Client 不向云 PREPARE 上送本地 MD，而建链后的 Notify 只携带真实 Client 名和 session。云 boot、session 和 digest 绑定内存布局，不另设 `memory_revision`。
4. 云后续连接增删只移动 arena 区间账本，不调用 `register_mem/deregister_mem`。边仅在创建/删除该连接的独立 Client Engine 时注册/解注册一次，请求热路径不操作 MR。
5. 云进程退出时才 finalize 共享 Server Engine，单连接删除只断开已绑定 Client。边连接释放时断开云、等待绑定任务结束并 finalize 自有 Client Engine，随后释放 Engine 引用供负端口编号复用。

窗口几何变化属于配置/boot 变化：该侧以新 boot 和新 MD 重启，对端按新 session 重建，不做在线 MR 变更。HIXL Host 通道的小型完成 flag、QP 元数据和控制 socket 可以经过 Host，但不得承载 Tensor payload。

### 6.2 每连接布局

每侧每连接都有两个逻辑区域，但用途不同：

| 区域 | 边侧用途 | 云侧用途 |
| --- | --- | --- |
| UP region | 待 WRITE 的源窗口 | early-recv 的目的窗口 |
| DOWN region | READ 的目的窗口 | 待 READ 的源窗口 |

```text
peer_bytes = up_window_size * 2 + down_window_size * 4
cloud_arena_bytes = max_peers_per_endpoint * peer_bytes
edge_arena_bytes_per_connection = peer_bytes
```

- 云选中的 TP rank 为每连接分配 UP/DOWN offset，并通过 PREPARE 告知边；边本地如何切分自己的 arena 不需要告诉云。
- 窗口有 `FREE -> RESERVED -> IO_ACTIVE -> CONSUMING -> FREE` 生命周期，异常时进入 `QUARANTINED`。
- `RESERVED` 绑定 connection/session/channel/seqno/window_id；只有 owning session 能推进状态。
- UP 云窗口在分段 D2H staging 完成后释放；边 UP 源窗口在 WRITE 完成、源内存不再被 HIXL 使用后释放。
- DOWN 云源窗口在收到有效 DOWN_ACK 后释放；边 DOWN 目的窗口在本地复制到最终 Tensor 且 event 完成后释放。
- 窗口复用前必须等待相应 NPU event，不能只凭 CPU future 或固定延时。

### 6.3 完成状态和 future 契约

每个方向都区分四个时刻：

```text
producer source-ready event
  -> HIXL transfer completion
  -> receive/copy 所依赖的 NPU event
  -> local copy/staging completion event
```

- 边 UP 主 payload 与 M-RoPE aux 先 pack 到同一源窗口，云 DOWN 也先写入源窗口；只有 source-ready NPU event query 成功后才提交 `transfer_async`，禁止源生产 stream 与 RDMA 并发读写同一窗口。
- 当前逐 request 调用 `get_transfer_status`；HIXL 的批量 `GetTransferStatus` 在该基线返回 `UNSUPPORTED`。终态后清除本地 req，迟到重复 notice 幂等处理。
- `LwdHixlTransferEvent` 是 CPU 完成句柄，不能冒充 NPU stream fence。接收/复制路径另使用 NPU event 与 consumer stream 依赖；`recv future` 只有在 descramble、目标复制和 `stage_segments` 完成并记录 event 后才成功。
- UP `send future` 表示本地源窗口可复用；DOWN `send future` 表示云源窗口已收到 READ ACK、可复用。二者都不表示请求已被对端业务消费。
- **未验证边界**：当前接收侧在 HIXL COMPLETED 后调度解扰、NPU record/copy，没有独立实现的 RDMA→NPU stream visibility fence。Hybrid demo 已观察到 COMPLETED 后约 60–200ms 的 NPU 读取可见性延迟，因此本接缝是否足够必须在 LWD 真机路径复验；第 13.3 节不能用固定 sleep、全量 payload 轮询或 fake event 替代确定性的生产同步机制。

### 6.4 云 UP 的 Host 留存与 HBM 占用边界

HIXL 只替换原 HCCL/UCX 的跨侧接收动作。跨网 WRITE 已把数据从一体机 HBM 经 Host RoCE/Device RoCE 直接写入云 HBM，此后云侧存储与调度路径保持一致：

```text
云 UP arena receive window（有界、短期）
  -> 接收/copy event；RDMA→stream 可见性待真机验证
  -> 按 request/offset 分段 D2H
  -> 全 prompt pinned Host buffer（请求生命周期）
  -> staged event 后发布 arrival / W1
  -> scheduler 按 W2 选择窗口
  -> 独立 stream H2D 到轮换 Device window
  -> native prefill / TP broadcast
```

- 云 UP arena 窗口只容纳当前传输批次，D2H `staged_event` 完成后释放。它不能作为全 prompt embedding 的长期存储，也不能因请求尚未消费而一直占用。
- 首个 hint 仍为每个请求分配全 prompt pinned Host buffer，后续 chunk 按绝对 prompt offset 写入。`arrival/W1` 只能由 D2H staging 完成推进，HIXL `COMPLETED` 或 WRITE 后的 `UP_READY` 都不能直接推进。
- preemption 重算保留 Host buffer 和 W1，只按新的 computed-token 数回退 `consumed`，随后从已有 Host 副本重新 H2D；prefix self-hit/refill 继续使用原有水位线和 Host 布局。
- abort/tombstone 只屏蔽该请求的新 D2H 目的段和迟到 arrival，既有 Host 存储按原规则冻结到正常 finish-release；释放请求不能破坏同 seqno 中其他请求的接收几何。
- HBM arena 容量由固定窗口几何和连接数决定，不随并发请求的全 prompt 总长度增长。全 prompt Host buffer 是独立资源，继续按原有请求生命周期管理。
- 不能以取消云 UP D2H、让全 prompt embedding 常驻 Device 或减少 Host 副本作为 HIXL 性能优化。任何本地 D2D 优化都必须保持上述 Host 副本、arrival/consumed、重算和 abort 语义。
- 云侧这次 D2H/H2D 发生在跨网 RDMA 完成之后，用途是请求留存与调度；它不要求、也不允许在 910B 一体机发送前增加 D2H，或在 DOWN 接收后增加 H2D。

## 7. UP/DOWN 传输协议

### 7.1 UP：边 WRITE，云授权后接收

```mermaid
sequenceDiagram
    autonumber
    participant E as 边 UP send queue
    participant EH as 边 HIXL IO
    participant Z as 每连接 ZMQ 元数据
    participant CH as 云 HIXL/early-recv IO
    participant C as 云 UP recv + Host stager
    participant R as 云 native prefill runner

    C->>C: 根据 RangeNotify 规划 request host segments
    C->>C: 预留云 UP window，提交 recv future
    C->>Z: UP_GRANT(session, seqno, window_id, bytes)
    Z->>E: 校验并唤醒等待该 seqno 的 send
    E->>EH: snapshot 写入边 UP 源窗口，等待 source-ready event
    EH->>CH: WRITE: 910B HBM -> Host RoCE -> Device RoCE -> 云 HBM
    EH->>EH: 查询 COMPLETED，释放边源窗口并完成 send future
    EH->>Z: UP_READY(session, seqno, window_id, bytes)
    Z->>CH: 校验 session/window/seqno
    CH->>CH: 记录接收 event，执行 descramble 与 D2H
    CH->>C: descramble + 分段 D2H 到 request pinned buffers
    C->>C: staged event 后发布 arrival，完成 recv future
    C->>C: 释放云 UP window，可授权后续 seqno
    C->>R: 按 request 推进 arrival / W1
    R->>C: 按 W2 选择 Host 窗口并提交 H2D
    C-->>R: H2D ready event，推进 consumed
    R->>R: native prefill / TP broadcast；重算复用 Host 副本
```

关键点：

- 边可以先生成 payload，但未收到 UP_GRANT 时不得 WRITE。等待是有界的，不能占着 Engine 线程同步阻塞。
- UP_GRANT 必须在云完成 Host staging 规划后发送，避免数据已到但请求归属、prefix/refill 或接收几何尚未建立。
- 主 payload 和 aux 按既有布局放入同一授权区间；DOWN 仍禁止 aux。长度按 dtype 和确切元素数校验。
- 当前云 Host staging 继续保留：HIXL 通过混合 RoCE 直接写云短期 HBM 接收窗口，替代 UCX 收包后的 H2D；一体机发送路径没有 D2H 或 Host DDR 中转。云收到后仍复用分段 D2H、全 prompt pinned Host buffer、按调度窗口 H2D 和 arrival/consumed 水位线。完整约束见 6.4，HIXL 完成不等于数据已经可以被 native prefill 消费。

### 7.2 DOWN：云发布，边 READ 后 ACK

```mermaid
sequenceDiagram
    autonumber
    participant C as 云 DOWN send queue
    participant CH as 云 HIXL/窗口 IO
    participant Z as 每连接 ZMQ 元数据
    participant EH as 边 HIXL IO
    participant E as 边 DOWN recv queue

    C->>CH: 预留云 DOWN 源窗口，snapshot 写入并记录 source-ready event
    CH->>Z: DOWN_READY(session, seqno, window_id, bytes)
    E->>E: 收到 C2E 后提交 recv，预留边 DOWN 目的窗口
    E->>Z: DOWN_REQUEST(session, seqno, bytes)
    Z->>CH: 校验请求与源窗口租约
    Z->>EH: 交付匹配的 DOWN_READY
    EH->>CH: READ: 云 HBM -> Device RoCE -> Host RoCE -> 910B HBM
    EH->>EH: 查询 COMPLETED，记录接收 event并执行复制
    EH->>Z: DOWN_ACK(session, seqno, window_id, bytes)
    Z->>CH: 完成 send future并释放云源窗口
    EH->>E: 复制到最终 recv Tensor，descramble并记录 done event
    E->>E: recv future成功，释放边目的窗口，消费者等待event
```

DOWN_REQUEST 和 DOWN_READY 允许乱序到达：任一侧先到都按 `(session, seqno)` 暂存，匹配后才 READ；暂存数量最多等于该连接 DOWN 窗口数。云源窗口在 ACK 前不可复用，因此 C2E 元数据先达或边调度延迟都不会导致源数据被覆盖。

### 7.3 FIFO、skip、abort 与重连基线

- 继续继承 `LwdBaseTransferQueue`，每 `(connection, channel, op)` 独立 FIFO；`_lazy_seqno_baseline` 与 Host 动态路径一致。
- seqno 是 LWD 逻辑顺序，不假设 HIXL req ID 单调或可跨重连复用。HIXL req ID 只保存在本地 IO 状态。
- `skip_seqno` 先保留公共层的 held-future、空洞推进和 abort 计数，再处理窗口：未提交者直接释放；已提交者有界等待完成，完成后只释放、不发布 arrival。
- abort/tombstone 同时屏蔽 UP_GRANT、UP_READY、DOWN_REQUEST、DOWN_READY、DOWN_ACK 和 TRANSFER_CANCEL 的迟到副本。重复通知可幂等返回当前状态，不能重复启动 RDMA。
- 单个传输超时不在原 peer 上盲目重试。按 HIXL 文档断开该 remote_engine 以清理资源，整条 `LwdConnectionKey` 进入 DOWN，在途请求失败。
- 新 session 使用公共层的重连序号基线；旧 session 的 HIXL req ID、通知和窗口 lease 全部失效。

### 7.4 单边 READ/WRITE 与原 send/recv 的差异和性能

单边语义本身不必然更慢。READ/WRITE 省掉了接收端配对调用和传输库的两面匹配，但 LWD 需要自己完成接收窗口、数据就绪和源窗口释放协调。**性能风险主要来自这些附加元数据以及本地窗口拷贝，而不是“READ”这个名称。**

| 维度 | 静态 HCCL `isend/irecv` | 动态 Host/UCX send/recv | 本设计 HIXL READ/WRITE |
| --- | --- | --- | --- |
| 通信域 | 共享 HCCL world/rank | 独立 endpoint | 独立 `remote_engine` peer |
| 接收方式 | 对端预投 `irecv`，由 HCCL 配对 | 对端预投 recv，按 tag/seqno 配对 | 单边访问已注册窗口，无接收端配对调用 |
| 数据路径 | 跨侧 Device P2P；云侧随后 D2H 留存、按调度 H2D | 发送 D2H、Host 网络传输、云接收 H2D；随后云侧 D2H 留存、按调度 H2D | 910B HBM ↔ Host RoCE ↔ Device RoCE ↔ A2/A3 HBM；边侧无 D2H/H2D；云侧收到后 D2H 留存、按调度 H2D；本地 Tensor 与 HBM arena 间仍可需 D2D |
| 完成信息 | HCCL work/future | UCX completion + 本地拷贝 event | HIXL completion + LWD 就绪/ACK + 本地拷贝 event |
| 背压 | 配对接收和 HCCL 内部资源 | posted recv 和 Host block 所有权 | 应用层窗口 grant/lease/ACK |
| 动态接入 | 需要通信域协调 | 每连接独立 | 每连接独立 |

云 UP 的原 HCCL 基线是“边 Device -> 云 Device receive slot -> 分段 D2H 到全 prompt Host buffer -> 按调度窗口 H2D”。混合 HIXL 路径改为“边 HBM 源窗口 -> 910B Host RoCE -> A2/A3 Device RoCE -> 云短期 HBM UP 窗口 -> 同样的分段 D2H 到全 prompt Host buffer -> 同样的调度 H2D”。边侧允许为窗口布局做 HBM 内 D2D，但不得为网络传输增加 D2H/H2D 或 Host DDR 中转；云侧 Host 留存、重算、abort 和 refill 路径与原 HCCL 保持一致。

DOWN 从“云 D2H -> UCX -> 边 H2D”变为“云 HBM 源窗口 -> A2/A3 Device RoCE -> 910B Host RoCE -> 边 HBM 目的窗口”，随后可在边 HBM 内复制到最终 Tensor。跨网 READ 本身不经过边 Host DDR；云 UP 的 Device→Host→Device 则是跨网接收完成后明确保留的正确性与恢复路径。

UP WRITE 更接近原 send：数据持有方主动推出数据。额外开销是云先给 UP_GRANT、边完成后给 UP_READY；如果每个小帧都同步等待 grant，会增加一个控制往返并降低流水深度。

DOWN READ 与原 send 差别更大：数据持有方云先发布 DOWN_READY，边作为接收方主动拉取，再用 DOWN_ACK 让云释放源窗口。云无法仅从边本地 HIXL completion 得知 READ 已完成，所以 ACK 不能省略。源窗口持有时间也比“send completion 后即复用”更长，窗口不足时容易形成反压。

READ 与 WRITE 的网卡微架构开销、完成延迟和小消息表现需要分别实测，不能预设 READ 一定较慢，也不能用大块带宽替代小帧 p99 结论。首期使用统一的逐 seqno 就绪/ACK 语义，并通过以下基础实现降低等待，不引入可选功能协商：

1. **UP 尽早授权**：云完成 RangeNotify 和 Host staging 规划后即发送 UP_GRANT，不等待边 payload 就绪；边收到 grant 后才可 WRITE。
2. **DOWN 尽早投递**：边获知接收几何后即预留目的窗口并发送 DOWN_REQUEST，DOWN_READY 与 REQUEST 仍按基础协议乱序匹配。
3. **多窗口流水**：同一连接允许多个 grant/request/ready/ACK 与多笔 RDMA 并行，逐 seqno 的完成和租约释放语义保持不变。
4. **逐 request 完成查询**：当前 HIXL 基线的批量状态接口返回 `UNSUPPORTED`，因此逐 req 调用 `get_transfer_status` 并及时清理终态。若后续实测表明轮询开销显著，再评估底层批量能力，不在 LWD 伪造批量结果。

元数据 RTT 因此不必串行叠加到每一帧，但 UP_READY 和 DOWN_ACK 不能省略。后续若实测证明需要批量 ACK 等新的线协议，再按实际兼容目标设计版本或能力字段，不在首期预留空扩展。

性能验收必须分别记录 RDMA 时间、grant/request 等待、READY/ACK 往返、窗口等待、D2D/staging 和 event fence，并与静态 HCCL、动态 Host 在相同 payload 分布下比较。若小帧 p99 仍明显回退，先优化批处理与流水，再评审双向 WRITE（需要边 listener 和双边 MD）或 HIXL 更合适的通知能力；不能在实现中悄然改变单边网络约束。

## 8. 动态成员生命周期

### 8.1 每连接状态机

外部状态沿用现有动态成员协议，内部里程碑显式区分：

```mermaid
stateDiagram-v2
    [*] --> DISCOVERED: 边发现云 DP0
    DISCOVERED --> DESCRIBED: v2描述、能力和MD摘要校验
    DESCRIBED --> PRECONNECTING: PREPARE准入、窗口与MD下发
    PRECONNECTING --> PRECONNECTING: 异步建链 / Notify绑定 / ZMQ注册 / MQ与Worker装配
    PRECONNECTING --> READY: HIXL CONNECTED、CloudParams、prefix、心跳全部通过
    PRECONNECTING --> DOWN: 有界失败，撤销注册并回滚半连接
    READY --> DRAINING: 停止新请求与新窗口授权
    DRAINING --> DOWN: 旧IO关闭、D2H与租约排空、资源释放
    READY --> DOWN: 心跳、HIXL、Worker或协议失败
    DOWN --> DISCOVERED: 新session；新boot或MD按新描述重建
```

每 DP READY 的必要条件全部满足后才上报：

1. 云窗口准入成功，边本地窗口和独立 HIXL Client Engine 正常。
2. 边 `connect_async` 已达到 `CONNECTED`，remote_engine 和 arena MD digest 匹配。
3. ZMQ 注册、hint/done MQ、Worker 连接簿和请求归属就绪。
4. 边 Client/session Notify 完成，云可通过 `get_notifies()` 绑定真实 Client。
5. CloudParams、prefix 能力和既有心跳通过。

当前 READY 不宣称包含独立双向数据 probe；实际 UP/DOWN 数据图案和 NPU 可见性仍属于第 13.3 节真机验收门槛。

云 SELF_READY、单 DP READY、边到整云可路由仍是三个不同层级。任一边到某云全部 DP READY 后，只开放本边对该云的路由。

健康连接在 READY 后长期保持，包括空闲期间；发现扫描、心跳、请求批次和窗口复用都不触发重连。新增边只在低负载且有余量的端点上增加 peer，不迁移或重建既有 peer。只有优雅删除、双边 boot/MD 变化或真实连接故障才进入断开与新 session 流程。

### 8.2 新边与新云

```mermaid
sequenceDiagram
    autonumber
    participant E0 as 既有/新边0
    participant E1 as 新边1
    participant C as 新云 DP0及各DP
    participant G as 外部API网关

    C->>C: 各DP初始化HCCL，各TP rank初始化HIXL listener和固定arena
    C->>C: 全DP SELF_READY后发布v2 Descriptor
    par 边0独立预建
        E0->>C: GET + PREPARE，获取各DP MD和窗口
        E0->>C: 逐DP异步建链、Notify绑定、注册控制面
        E0->>E0: 全DP READY后加入本地可用集合
    and 边1独立预建
        E1->>C: 使用自己的boot/session发起GET + PREPARE
        E1->>C: 独立connect_async、Notify绑定和注册
        E1->>E1: 成功后只开放本边路由
    end
    G->>G: 云业务地址和健康检查仍由既有机制维护
```

新云只增加各边到它的运行时 peer；新边只增加它到已发现云的 peer。既有云内 HCCL 组和其他边云连接不参与成员事务。

### 8.3 网络重连与同地址重启

1. 心跳或 HIXL 失败先关闭路由并冻结新 grant，旧 session 进入 DOWN/QUARANTINED。
2. 在途请求和 future 明确失败；已提交 HIXL 操作按连接断开清理，不能换 session 后继续写入旧窗口。
3. 边确认旧 remote_engine 已 disconnect 后，才允许新的异步建链。云确认旧 peer 消失且 RDMA 已停止后，才释放隔离窗口。
4. 仅网络闪断且双边 boot 未变时，使用新 session、原 TP rank 分配和原 arena MD digest 重新 PREPARE，不重新执行最小负载选择；同地址云重启会产生新 cloud boot、descriptor 和 MD digest，可在旧会话完全释放后的全量重连时重新分配。
5. 同名边重启产生新 edge boot 和 session。云在旧 incarnation 未完全 `removed + revoked` 时返回 DRAINING，发现层继续有界扫描等待；旧资源完全释放后才接受新 PREPARE。边本地 IP 可以保持不变，Client 负端口按仍存活的 Engine 分配。
6. 新会话的序号 reset 只发生在已接受的 PREPARE 边界：云完成 HIXL/Worker 与 MQ build 后、ZMQ allow 和新 HELLO 前调用 `lwd_reset_peer_connection`，同时 reset UP/DOWN FIFO、清 pending skip 并解除失败隔离；边在新 peer 建立时执行对应 reset。不能在旧资源仍活跃时提前 reset，也不能在后续 UCX/HIXL adopt 阶段重复清零。
7. 同名同地址但 boot/MD 冲突的并发响应 fail-closed，不按到达先后选择，也不在热路径补链。

云 Server 地址在同 boot 内保持 `addr:(data_port+tp_rank)`。边新 session 使用独立 Client Engine 重新执行异步建链，云先取得新 Client/session 绑定再允许后续业务；旧 Client 未断开、未解绑的资源不能释放或复用。云不导入边 MD。

### 8.4 优雅删除

```mermaid
sequenceDiagram
    autonumber
    participant G as 网关既有运维面
    participant E as 边 Engine/Worker
    participant C as 云 Engine/Worker
    participant H as HIXL

    G->>G: 停止选择目标云，等待有界路由收敛
    E->>E: 摘路由，停止新请求，处理在途请求、abort和usage
    E->>C: RELEASE(session)
    C->>C: 退休归属请求，停止新UP grant和DOWN发布
    C->>C: 等待scheduler和batch queue业务空闲，D2H可仍在途
    E->>H: disconnect(remote_engine)
    H-->>C: 旧peer已停止
    C->>C: early-recv退役，关闭Worker数据面IO并abort FIFO
    C->>C: 取消预投，等待D2H事件完成
    C->>C: 回收窗口、stager和MQ，再revoke ZMQ
    C-->>E: 各DP RELEASED后整session DOWN
    E->>E: 清除本地云视图，关闭该连接的Client Engine和arena
```

删边采用同样的每连接顺序，只回收该 `edge_name/edge_boot_id/session` 的资源。DRAINING/DOWN 不接受 HELLO 或重复 PREPARE 复活。HIXL peer 关闭只停止新 IO，D2H 尚未完成的 UP 窗口继续保持租约，直到 staged event 完成；无法证明旧 RDMA 已停止的区间进入 QUARANTINED。对应 DP 只有在窗口和 peer 资源确实释放后才减少端点租约计数、删除 sticky 分配；后续新边可选择这个低负载位置，既有边不受影响。

### 8.5 异常断链与窗口隔离

- 首期固定 `AutoConnect="0"` 且不设置 `channel_pool.max_channel`，不启用 HIXL 后台心跳或 LRU 链路淘汰。复用现有 `control_plane.peer_liveness_timeout_s`（默认 15 秒）和 HIXL 错误事件驱动连接 DOWN；PREPARE 已建数据面但一直未收到合法 HELLO 的半连接也按该超时回收。请求重试、session 换代和窗口可复用时间由 LWD 决定，健康 peer 不自动重建。
- 云无法确认旧 peer 已停止时，窗口保持 QUARANTINED 并占用容量、产生告警；不能为了释放容量让新 session 复用仍可能被旧 RDMA 写入的区间。
- 云共享 Server Engine 不为单连接故障 finalize；只有进程关闭且全部 peer 停止后，才解注册其 arena。边每个故障/删除连接关闭自己的 Client Engine、arena 和引用。
- 任云 DP 故障仍按当前首期语义将该云从本边可用集合摘除；其他云和其他边的健康会话独立运行。

## 9. 各仓代码落点与中性接口

### 9.1 vllm：公共配置、协议、控制面和队列语义

| 位置 | 目标改动 |
| --- | --- |
| `vllm/config/lwd/topology.py` | 增加 `hixl` 类型和 `LwdHixlDataPlane`；将 `LwdDeployment.validate_shape()` 的 Host-only 动态限制扩展为显式后端分派，校验动态组合、窗口几何、端点和容量；保持 `is_host_comm` 仅表示 Host，`fill_host_qos()` 增加 HIXL 分支并复用现有 RoCE QoS，静态配置和 Host `backend=uct/ucp` 行为不变 |
| `lwd_dynamic_membership/lwd_protocol.py` | 新增严格 v2 Descriptor/PREPARE/transport schema、MD 摘要和窗口描述，保持 v1 线协议 |
| `lwd_sessions.py`、`lwd_runtime.py` | 保存 transport session、选中 TP rank、arena MD digest、窗口 lease 和 QUARANTINED 状态；扩展 READY/RELEASE 条件，旧 session 完全释放前向同名新会话返回 DRAINING |
| `lwd_http.py`、`lwd_cloud_adapter.py` | 在认证后的内部/外部 PREPARE 聚合 DP MD；HTTP event loop 不执行 HIXL/NPU 调用；保持 Worker build、MQ 装配、双向 FIFO reset、ZMQ allow 的顺序 |
| `lwd_edge_driver.py`、`lwd_edge_runtime.py` | 将 `open_host/wait_host` 抽象为 `open_data_plane/wait_data_plane`；保留 Engine step 的零超时非阻塞轮询、全 DP CloudParams 后统一放流、释放开始整云摘路由和远程失败后的本地释放；等待完整 transport session 后再开放路由 |
| `lwd_cloud_runtime.py` | 复用 prepared/registered/waited/ready 和 retire/idle/remove/revoke/released 顺序；每 DP 串行管理 TP rank 最小负载分配、sticky 记录和释放计数；保留 peer-liveness 半连接回收、超时请求失效和 D2H 安全释放 |
| `vllm/v1/lwd_control/lwd_comm/` | 增加窗口 notice 的编码、长度限制、session fencing、有界发送和错误事件 |
| `vllm/distributed/lwd/lwd_transfer_queue.py`、`lwd_data_plane.py` | 继续承载传输无关 FIFO/abort；复用 `reset_connection()` 的双向 baseline/pending-skip/失败隔离 reset 和 `abort_connection()` 的整连接失败；清理 Host 专用类型依赖与注释 |
| `vllm/distributed/lwd/lwd_data_plane.py` | 保留 queue factory 接缝，按显式后端选择，不根据加载失败降级 |

当前运行时材料由 `LwdHixlDPTransport`、`LwdHixlRemoteArena` 和 Worker 内的 `LwdHixlPeer` 承载：前者属于 PREPARE 返回数据，后两者保存校验后的 arena 地址、窗口区间、session、Engine 和 channel。敏感 MD 不进入拓扑 YAML 对象。

现有 `lwd_build_runtime_connection/lwd_wait_runtime_connection/lwd_remove_runtime_connection` 可继续作为 Worker RPC 名称；Host 专用类型和日志改成 data-plane 中性命名，HIXL 额外材料通过上述运行时对象传递。

### 9.2 vllm-ascend：HIXL、NPU 和 staging 适配

本分支已新增 `vllm_ascend/distributed/lwd_data_plane/hixl/`：

| 模块 | 当前实现 |
| --- | --- |
| `lwd_hixl_engine.py` | 官方 `Hixl()` binding 薄封装；边 `IP:-N`、云 `IP:正端口`、`roce:host/device`、`BufferPool="0:0"`、`MEM_DEVICE` arena、异步连接、逐 request 状态查询和 Notify |
| `lwd_hixl_arena.py` | 固定 HBM arena 视图、主 payload 与 aux pack、窗口地址/边界校验 |
| `lwd_hixl_channels.py` | 每 peer 传输状态、窗口占用、有界 pending/seen、source/copy event、逐 request completion 和失败封闭 |
| `lwd_hixl_transfer_queue.py` | 继承公共 FIFO 和发送快照/加扰，实现 UP_GRANT/WRITE、DOWN_READY/READ/ACK、接收解扰、NPU copy 与云 Host staging future |
| `lwd_hixl_runtime.py` | 云共享 Server、边独立 Client、endpoint MD、Notify Client/session 绑定、有界通知队列、后台绑定任务和逐连接释放 |

其他接缝：

- `lwd_data_plane.py::_queue_class()` 增加显式 HIXL 分支，构造 `LwdHixlTransferQueue(..., device="npu")`。
- 边云 Worker 的 runtime RPC 按后端分派；非所属 DP 或非选中 TP rank 返回 `None`，每条连接要求恰好一个云端点，同一 TP rank 可服务多条已分配连接。复用新基线的会话 reset 接缝：云在 HIXL/MQ build 后、ZMQ allow 前 reset 双向 FIFO，边在新 peer build 后 reset；单连接 remove 后调用 `abort_connection()` 清理旧队列和失败状态。
- early-recv、DOWN endpoint 和 `_lwd_up_src_ranks[connection]` 使用 PREPARE 选中的 TP rank，接收后的 TP broadcast 以该 rank 为 source；不能沿用动态 Host 默认写回 TP0 的逻辑，也不能在新连接加入时统一重置为本 DP TP0。动态 early-recv 线程在所有连接失败或删除后仍保留，继续 drain 退役连接并接受后续新会话。
- `LwdHostStager` 在 HIXL 模式使用连接 arena 提供的短期 NPU receive slot，禁止运行中因容量不足另分配未注册 Tensor；单连接删除先停止旧 IO，再取消预投并等待 D2H event，之后才能释放 slot/stager/MQ。分段 D2H 后释放 slot，全 prompt Host request buffer 保持到原 finish-release，按调度窗口 H2D。arrival/consumed、preemption 重算、prefix/refill 和 abort/tombstone 逻辑继续复用。
- `connect_async` 提交后由 Worker `wait_data_plane(..., 0.0)` 轮询状态；pending 时只查询一次并返回 False。CONNECTED 后同步 `send_notify` 由 LWD 单线程 executor 承载，轮询读取 future，不等待 NotifyAck。断开和释放使用有界超时。当前没有独立双向 probe、专用连接管理线程或有界 stream pool，新增 `torch.npu.Stream` 的资源占用须真机检查。
- 生产代码只使用官方 HIXL Python binding，不复用 EPLB 的 `hixl_compat.py` ctypes ABI 适配作为稳定接口。

### 9.3 HIXL/HCOMM：固定基线复用结论

本分支依赖 HIXL `74ee2367` 和 HCOMM `735605de` 的修复版本。近期 HIXL 变更为 tests-only，HCOMM 的 Hybrid RA connect 自愈与 Notify drain 修复不改变上层调用签名或 v2 协议字段；LWD 经 vllm-ascend 后端调用官方 `Hixl()` API，不增加 `base_comm` 适配壳。`base_comm` 仅指 HCOMM 仓内已有基础通信目录。

| 位置 | 已确认的源码能力与验收边界 |
| --- | --- |
| HIXL `src/hixl/engine/endpoint_matcher.cc` | `TryMatchRoceHybrid` 在显式 Hybrid 开关下接受 RoCE host↔device，原生匹配优先 |
| HCOMM `src/base_comm/resources/endpoints/cpu_roce_endpoint.cc` | 910B/950/960 在白名单中；具体产品、固件、HBM MR/P2P 能力仍需真机检查 |
| HCOMM `src/base_comm/resources/endpoint_pairs/channels/host/host_cpu_roce_channel.cc` | 已有 Hybrid capability、QP、payload 与内建 completion MR/tag、按地址区间选择 buffer 和 READ/WRITE 通路 |
| HIXL `src/hixl/cs/hixl_cs_client.cc`、`endpoint.cc` | 已有主动 READ/WRITE、`ChannelFenceOnThread` 和 `exchangeAllMems=true`；LWD 不另建 Host channel |
| 双端发布与回归 | 910B 和 A2/A3 部署匹配的 HCOMM+HIXL 基线；真机回归 host/host、device/device、Hybrid、云内及标准跨侧 HCCL |

只有真机或底层测试复现出具体缺口时，才在对应 HIXL/HCOMM 仓做最小修复并运行其标准构建测试；不能把源码路径存在视为双机能力已通过。D0 首先验证 910B Host NIC 能否 pin 并 DMA 本机 HBM，再验证 Host NIC QP ↔ A2/A3 Device NIC QP。底层不支持时上层明确失败，不能改成 Host DDR 中转后宣称成功。

## 10. 配置与兼容性

### 10.1 云侧示例

```yaml
deployment:
  scene: lwd_cluster
  dynamic_membership: true
  data_plane_comm: hixl
  data_plane_hixl:
    max_peers_per_endpoint: 8

name: cloud-az1-023

gateway:
  enabled: true

coordination:
  enabled: true
  listen_host: 0.0.0.0

qos:
  data_plane: {traffic_class: 136, sl: 4}
  ctrl_plane: {dscp: 48}

dp:
  - {dp_idx: 0, addr: 10.30.0.23, coord_port: 18000, ctrl_port: 18100, data_port: 18200}
  - {dp_idx: 1, addr: 10.30.0.24, coord_port: 18000, ctrl_port: 18100, data_port: 18200}
```

`max_peers_per_endpoint` 是云每个 DP/TP HIXL Server Engine 同时持有的远端 Client/连接窗口租约上限，直接决定云端固定 arena 的启动预留，不是活跃请求数、RDMA channel 数或 TP rank 数。边每连接独立 Client Engine 和一份固定窗口 arena；其数量受云分配、进程资源和实际连接准入约束，不共享云端固定大 arena。动态成员无法预知最终边数，因此首期保留这个显式容量边界。

`dp[].data_port` 是该 DP 的 HIXL base port，TP rank 的实际端口为 `data_port + tp_rank`。同一机器上不同 DP 的 base port 必须预留不重叠的 TP 范围；跨机可以使用相同端口。各 Worker 上报实际单播 `addr` 后，DP0 即可生成完整 Descriptor，不需要手工维护 `endpoints[]`。

首期采用以下固定默认值和自动发现规则，不在普通 YAML 增加对应字段：

| 项目 | 规则 |
| --- | --- |
| UP/DOWN 窗口大小 | UP 按模型 payload 推导并 32 MiB 对齐，DOWN 默认 32 MiB；窗口大小进入 Descriptor 和 capability digest |
| UP/DOWN 窗口数量 | 默认分别为 2/4；边本地数量不上送，云选中端点的区域数量只随 PREPARE 响应用于地址边界校验 |
| 建链、传输与释放超时 | LWD 当前 HIXL `connect_async` 提交超时为 30 秒，Notify/disconnect 有界等待为 5 秒；控制面握手、命令确认与整云释放继续沿用现有配置。不新增 HIXL 专用重复字段 |
| HIXL 活跃 channel | 不在 LWD YAML 暴露 `max_active_channels`；使用 HIXL 默认值，实际资源占用和背压纳入真机检查 |
| HIXL Server 地址 | 云每个 DP/TP 的 `engine_name/listen_info` 使用 Worker 上报的 `addr:(data_port+tp_rank)`；边每连接使用 `IP:-N`，不增加 `engine_addr` 配置 |
| HIXL 连接管理 | 固定 `AutoConnect="0"`，不设置 `channel_pool.max_channel`；由 LWD 显式 connect/disconnect，健康 peer 不做周期性重建 |
| RDMA NIC 资源 | 边固定使用真实 `roce:host` + Host NIC IP，云固定使用真实 `roce:device` + Device NIC IP；双端 HBM arena 均注册为 `MEM_DEVICE`。由 HIXL 内部通信资源生成/选择逻辑承载，不增加 LWD `roce_addr` 配置 |
| `net_instance_id` | HIXL 内部网络实例与路径选择信息；不是 LWD 云名称或连接身份，不进入普通 YAML。目标环境若依赖 DCMI SuperPod 查询，须真机验证 |
| RDMA QoS | 复用现有 `qos.data_plane`，映射到 HIXL `RdmaTrafficClass/RdmaServiceLevel`。HIXL 缺省 TC=136、SL=4；Host/UCX 缺省 TC=138、SL=4。已显式配置的 plane 保持原值，HIXL 运行要求数值 TC/SL |

边侧保留自己的 `name`、本地 DP0、`discovery` 和 `gateway.url`，使用同一个 `data_plane_hixl` 配置块。边是纯 Client，不分配 base data port；其 Host NIC 与 NPU 拓扑由 HIXL 内部资源配置确定。云侧 Device NIC 由 HIXL 自动生成本地通信资源。若目标环境不能生成正确的 Host/Device 通信资源，启动失败；HIXL 高级 nic topo 配置不在 LWD 增加一套平行网络字段。

运行时不把 boot、session、Engine 名、MD、HBM 地址或窗口 offset 写入 YAML。

### 10.2 兼容矩阵

| 场景 | 行为 |
| --- | --- |
| 静态 `device`，标准 A2/A3 ↔ A2/A3 | 原有跨侧 HCCL 路径，保持不变；不支持动态建链，也不切换 HIXL |
| 静态 `device`，其他已支持设备组合 | 原有跨侧 HCCL 路径，保持不变 |
| 静态 `host` | 原有静态 UCX 路径，保持不变 |
| 动态 `host` | 现有 v1 UCX 动态成员路径，保持不变 |
| 动态 `hixl`，910B 一体机边 ↔ A2/A3 云 | 共同选择 v2、能力摘要兼容且 D0 混合通路已通过时使用本文路径 |
| 动态 `hixl`，标准 A2/A3 ↔ A2/A3 | 首期配置拒绝；继续使用原静态 HCCL，不为其新增动态建链 |
| 静态 `hixl` | 首期配置拒绝 |
| 边 `hixl`、云 `host` | 基础传输不兼容，PREPARE 明确拒绝，不自动切换传输 |
| 旧边 + 支持 v1/v2 的新云，配置为 Host | 旧边无版本广告头，新云按 v1 响应并沿用 Host |
| 支持 v1/v2 的新边 + 旧云，配置为 Host | 按旧云实际返回的 v1 描述处理并沿用 Host |
| v2 双方固定字段或基础能力不兼容 | schema 或 capability digest 校验失败，明确拒绝，不建立半兼容数据面 |
| 无共同基础协议 major | 明确拒绝；代码发布版本号本身不参与拒绝判断 |
| HIXL connect/初始化失败 | 配置或连接失败，不回落 UCX/HCCL |
| 非 Ascend Worker | 首期拒绝 HIXL NPU 后端 |

`data_plane_host` 与 `data_plane_hixl` 不能同时作为生效配置出现；HIXL 也不接受 `deployment: sidecar` 字段。

Host 与 HIXL 是两种基础传输，不能自动互换。滚动升级分两步：

1. 先滚动升级边云二进制，升级期间继续显式配置 Host。新边与旧云、旧边与新云都按 v1 Host 建链，现有业务继续走原 Host 路径。
2. 双方都部署支持 v2/HIXL 的版本后，再通过受控 DRAIN 结束旧 Host session，并以新 session 建立 HIXL 数据面。双方按相同 v2 固定字段和基础语义传输。

若要求不摘路由地跨传输切换，需要额外设计 Host/HIXL 双 listener 并行、双栈 session 和流量迁移的过渡期；不能依靠版本协商或失败后的静默 fallback 实现。

## 11. 容量、端口与共存

### 11.1 容量模型

以示例 `up=128 MiB × 2`、`down=32 MiB × 4`：

```text
connection_bytes = 256 + 128 = 384 MiB
max_peers_per_endpoint = 8 时，每个云 DP/TP Server Engine 的业务窗口合计 3072 MiB，无额外 probe/control reserve
边每条连接独立 Client Engine 的业务窗口合计 384 MiB；边 Worker 按其实际连接数累加
```

必须分别核算：

- **peer/连接数**：云单 DP 为连接到该 DP 的边数，每个 TP rank 只承载分配给自己的子集，受 `max_peers_per_endpoint` 和 HIXL channel 上限约束；最小负载分配计入未释放和 QUARANTINED 租约。边每个 Worker 按独立 Client Engine 管理到各云 DP 的连接，不按一个共享 Engine 计算 peer 数。
- **活跃传输通道**：正在 READ/WRITE 的通道，受 HIXL 默认配置和实际 Stream/资源上限约束，不能用 peer 数代替；首期使用有界窗口和实际资源检查，不新增 YAML 字段。
- **HBM arena**：云启动预留、边建链时按连接预留，只包含固定数量的短期传输窗口，不包含请求生命周期的全 prompt embedding；另计模型/KV、发送 snapshot、DOWN 最终 Tensor 和其他 NPU 工作内存。
- **MR 数量与总注册量**：云每 DP/TP Server Engine 一个 LWD 业务 MR；边每个活跃 Client Engine 一个 LWD 业务 MR；HIXL 内建 completion 另计。总量仍需满足 Device 注册上限和实际 HBM 余量。
- **NPU stream/event、QP、FD、ACL context、AICPU**：分别设上限和指标，不假设“一 peer 只消耗一个 QP/FD”。
- **云 Host staging**：全 prompt pinned buffer 与 HIXL arena 是两份不同资源，继续独立做总量限制和背压。
- **共享 RoCE**：910B Host RoCE 上的 HIXL RDMA、A2/A3 Device RoCE 上的 HIXL/云内 HCCL RDMA、控制面和既有存储/业务流量的带宽、TC/SL、PFC/ECN 需联合压测。

按同一几何，200 个单 DP 云全连接仅边侧窗口就约为 `200 × 384 MiB = 75 GiB`，还未计模型和其他资源。因此 200 云只做发现/协议规模测试，不能据此承诺全连接数据面生产流量。

### 11.2 端口和防火墙

- 云每 DP 保留 coord/ctrl listener；每个 DP/TP rank 另有一个 HIXL Engine data listener。data listener 数随云内 DP×TP 端点数增长，不随边数增长，同机端口必须联合唯一。
- 边每连接纯 Client Engine 使用 `IP:-N`，不启动 HIXL listener，不需要开放防火墙入站规则；负端口编号不是 TCP 监听端口。
- HIXL 数据面同时消耗边 Host RoCE 和云 Device RoCE 资源，不能只用管理 TCP listener 数或 A2/A3 Device NIC 数估算全部网络资源；按目标 HDK/HIXL、双端 NIC 和实际 QP 实测并规划。
- HIXL 控制 TCP 的 TLS、证书和 CA 使用安全注入；MD 与凭证不出现在无保护 GET、YAML 示例或日志中。

## 12. 故障语义与观测

### 12.1 fail-closed 规则

- PREPARE 接受、TCP 可达、`connect_async` 已提交、HIXL 心跳正常都不是完整 READY。
- 半连接失败按相反顺序撤销：停止路由/授权、取消本地 future、disconnect 并移除 Worker 数据面、窗口隔离或释放、revoke 控制面、清除 session。
- 窗口几何、seqno、session、arena MD digest、offset/len、payload 长度或 Worker 归属不匹配时拒绝整个异常连接，避免后续帧串路。
- 不在单请求失败时只跳过当前 seqno 后继续写同一窗口；无法证明资源干净时整条连接 DOWN。
- 不承诺 RDMA 重放不会产生重复业务效果。重试由请求层处理，并按现有 request ID/tombstone 去重。

### 12.2 指标与日志

每连接至少提供：

- Engine/peer 状态、session/boot、选中 DP/TP rank、arena MD digest、READY 各里程碑和失败原因。
- 每 DP 各 TP rank 的 PRECONNECTING/READY/DRAINING/DOWN 未释放租约数、sticky 分配数、可准入容量和分配耗时；成员增删不得触发既有连接的 rank 变化。
- UP/DOWN seqno 基线、grant/ready/request/ack 年龄、HIXL req 状态和传输耗时。
- 各状态窗口数、arena 使用量、QUARANTINED 字节数、活跃 channel、stream/event 和队列占用。
- source-ready、HIXL complete、接收/copy event、staging、consumer wait 的分段时延；RDMA→stream 可见性结果单独记录。
- abort/tombstone 命中、迟到/重复 notice、旧 session/MD 拒绝、断链和重连次数。
- 云内 HCCL 与边云 HIXL 并发时的带宽、错误、p99 和资源计数。

日志使用完整 `LwdConnectionKey` 和 request 命名空间；原始 MD、HBM 地址、证书和密钥不落普通日志。

## 13. 验证与验收矩阵

### 13.1 CPU fake backend UT

1. v1/v2 固定字段严格 schema、非法/缺失/未知字段、MD 长度、单一业务 arena 和窗口边界；MD 的 `engine_name/listen_info` 与 Descriptor 中选中端点名称规则、地址和摘要一致，PREPARE 不重复返回地址或摘要。
2. 新边/旧云、旧边/新云和双方都支持多版本的协商；无广告头时选择 v1，有共同版本时选择共同最高版本，无共同 major 时明确拒绝。
3. capability digest 和 descriptor revision 校验；PREPARE 不重复携带 dp_indices/capability digest，并始终覆盖完整 DP。
4. 双边本地窗口数量不同仍建链；云端区域数量随 PREPARE 响应下发并用于地址边界校验，UP grant 和 DOWN request 分别形成背压；窗口字节大小不兼容时拒绝。
5. Host 与 HIXL 后端选择，标准 A2/A3 静态 device/HCCL、其他静态 device/host 配置和运行时回归；动态 HIXL 只接受本文目标混合拓扑。
6. PREPARE 幂等、重复/冲突 session、半连接回滚、旧 boot/MD fencing。
7. UP/DOWN notice 任意合法乱序、重复、迟到、队列满和 TRANSFER_CANCEL；未知 kind 或协议版本拒绝。
8. 每 DP READY、整云路由开放、未 READY 选中 fail-closed、逐边互不影响。
9. retire/idle/remove/revoke/released 顺序及 QUARANTINED 容量账本。
10. UP 在 payload 就绪前授权、DOWN 尽早 request 和多窗口流水仍保持 FIFO、abort、逐 seqno ACK 和窗口释放语义。
11. 每 DP 独立执行最小连接数分配和同级 TP rank 前序 tie-break；并发 PREPARE 原子占位、重试不重复计数、同 boot 重连保持 rank、删边释放低负载位置、其他边不迁移，QUARANTINED 不释放容量。
12. 无手工 endpoints 配置时，各 Worker 上报 DP/TP/addr，DP0 完整聚合；base data port + tp_rank 推导正确，同机端口范围冲突在 SELF_READY 前拒绝。
13. `wait_data_plane(..., 0.0)` 未就绪时只在 Engine step 轮询，不阻塞发现线程；整云全部 DP 收到 CloudParams 后才统一放流，释放开始先摘除整云路由，远程 RELEASE 失败仍完成本地释放并保留必要的 QUARANTINED 账本。
14. 同名新 boot 在旧 session 未完全释放时收到 DRAINING 并正常等待；旧资源释放后，新 session 在 ZMQ allow 前恰好 reset 一次双向 FIFO、pending skip 和失败隔离，remove 后 `abort_connection()` 清除旧队列；peer-liveness 能回收未收到 HELLO 的半连接。

### 13.2 Ascend 队列与窗口 UT

使用 fake HIXL Engine 和可控 NPU event，覆盖：

- UP_GRANT 前不得 WRITE；source-ready 前不得提交 HIXL。
- DOWN_READY/REQUEST 两种先后顺序；ACK 前云源窗口不能复用。
- HIXL COMPLETED 但接收 event 未完成时 recv future 不能成功。
- 云 UP receive window 必须在 D2H staged event 后释放；释放后全 prompt Host buffer 仍保留，preemption 可回退 consumed 并重新 H2D，abort/tombstone 不提前释放或破坏同 seqno 几何。
- `recv_buffer_ready_event`、精确大小、aux、descramble、stage_segments 和消费者 stream 依赖。
- skip/abort 发生在 grant、提交、传输、ACK、staging 各阶段时的租约回收。
- 单连接超时只断开对应 remote_engine；云共享 Server Engine 和其他 peer 保持可用，边仅关闭该连接的 Client Engine。
- pending 连接与 CONNECTED 后 Notify 绑定期间，`wait_data_plane(..., 0.0)` 均不等待网络 ACK；重复轮询不重复发送绑定，删除连接后释放边 Engine 引用。
- early-recv、DOWN 和 `_lwd_up_src_ranks` 只归选中 TP rank；TP broadcast source 与该 rank 一致，同 DP 其他 rank 不错误持有该连接的 HIXL IO。
- 删除或替换连接先关闭旧 HIXL IO 并 abort FIFO，再等待 D2H event 后释放窗口/stager/MQ；所有连接失败或删除后 early-recv 线程仍存活，退役连接可继续 drain，新会话在 ZMQ allow 前恰好 reset 一次。

### 13.3 真实 HIXL/NPU 验收

| 类别 | 必测场景与通过条件 |
| --- | --- |
| 基本传输 | 边 `roce:host`、云 `roce:device`，双端 MR 均为 `MEM_DEVICE`；UP WRITE、DOWN READ 做全窗口图案校验；连续多 seqno、aux 和最大窗口无错位、无旧数据 |
| HBM 直传 | 910B Host NIC 成功 pin/MR 并通过 PCIe/P2P DMA 访问本机 HBM；Host NIC QP ↔ A2/A3 Device NIC QP 正常；双端全量 NPU 校验通过；无一体机 D2H/H2D、Host DDR payload staging 或 HCCL 额外中转 |
| Hybrid 双 MR | 缺失/重复/错误 completion tag、非零 offset、跨 WR 上限、尾块、地址溢出和非法 mem type 正确处理；payload 与内建 completion 两个 MR 均正确交换，READ/WRITE 不依赖 buffer 0；`exchangeAllMems=false` 的 HCCL 回归通过 |
| 可见性 | 高频生产/消费下无固定 sleep；等待 HIXL COMPLETED 后由消费者 event 校验完整数据，双向实际 UP/DOWN 均通过，并记录从 COMPLETED 到完整 NPU 数据可见的延迟，复核 demo 的约 60–200ms 窗口。若当前 event 接缝不能保证消费者看到完整数据，必须先实现确定性的生产同步机制；当前无独立双向 probe，demo 的全量轮询和 fake event 均不作为此项证据 |
| 纯 Client | 同机多边和多云 DP 同时运行；边每连接使用 `IP:-N` 且无 LWD/HIXL 入站 listener；云每 DP 每 TP rank 的 listener/arena 独立 READY，MD 的 `engine_name/listen_info` 与描述一致；Host/Device 通信资源和 Worker 地址上报正确 |
| 端点均衡 | 各 DP 分别验证最小连接数分配、同级前序选择和边数超过 TP 数后的共享；删除高负载 rank 上的边后，新边补到释放位置；既有 peer 的 rank/session 不变且无需重连，网络闪断同 boot 回到原 rank |
| 动态增删 | 同一边 Engine 同时保持多个云 DP peer，新边、新云、不同 DP 数、同机多云、跨机多 DP；100 次增删后 peer/窗口/stream/event/MQ/账本无泄漏 |
| 重启恢复 | 同地址边云重启、新 boot/MD、网络闪断和进程 kill；旧通知不复活 session，旧窗口不被提前复用 |
| 异常注入 | HIXL 超时、stale MD、错误 offset/len、队列满、资源耗尽、传输中 abort；均按连接失败且其他连接可用 |
| 云复用 | 多边同云组 batch，DOWN/abort/usage/request ID 不串边；同机不同云同 dp_idx 不串路 |
| early-recv | prefix hit/refill、preemption rewind、全 prompt Host staging、调度窗口 H2D 和 arrival/consumed 与原 HCCL 路径一致；D2H 后 HBM 窗口可复用且 Host 副本仍可支持重算和 abort |
| HCCL 共存与回归 | HIXL 持续 UP/DOWN 时并发 TP/EP/DP 集合通信，结果正确且原有 HCCL 组不需重建；标准 A2/A3 ↔ A2/A3 静态 HCCL 数据面结果和性能无不合理回退，仍无动态建链 |
| 安全 | 未认证主体不能获取 MD/PREPARE；普通日志无原始 MD/HBM 地址；跨 session notice 被拒绝 |
| 容量 | peer、活跃 channel、arena、MR、QP/FD、stream/event、Host staging 分别达到上限时有界拒绝 |
| 性能 | 在相同小/中/大 payload 分布下对比静态 HCCL、动态 Host 和 HIXL 的 TTFT/TPOT/p99、吞吐及 CPU/NPU 开销；测试不同本地流水深度，记录 RDMA、grant/request 等待、READY/ACK RTT、窗口等待、D2D/staging 和 event fence |
| 滚动升级 | 新旧二进制在 Host 下交叉建链；双方升级后切换 HIXL；不同发布版本实现相同 v2 基础协议时，UP/DOWN 数据与生命周期正确 |
| 性能长稳 | 相同 v2 的不同发布版本分别执行 24 小时多连接长稳与周期性增删，确认窗口、peer 和元数据队列无泄漏 |
| 发现规模 | 200 云仅做有界发现和协议规模验证，不伪称完成200云全连接流量验收 |

真实环境验收还必须记录 HIXL/HDK/toolkit/CANN、芯片、RoCE 拓扑和 QoS 配置，不能用 CPU UT 或 demo 脚本代替上述结果。

## 14. 分阶段落地建议

| 阶段 | 交付门槛 |
| --- | --- |
| D0：混合 HBM 直传前置能力，demo 四相通过、LWD 接缝待真机 | 固定基线已有 HIXL matcher、910B 白名单、payload+内建 completion 和 Device responder 通路；demo 已完成两组机器对的双向原始 HBM READ/WRITE，LWD 仍需验收可见性、无 Host payload 中转和原 HCCL 回归 |
| D1：中性控制面与 v2 协议，当前 CPU 实现 | 配置/协议/fake backend UT；现有 Host 动态路径和静态路径回归；基线无关失败单独记录 |
| D2：单连接 HIXL 数据面，当前 fake 实现、待真机 | 在 D0 混合通路上验收固定 arena、UP/DOWN、future/event 和云侧 Host staging；当前没有独立双向 probe |
| D3：动态生命周期 | 多边多云、增删、重连、异常 fencing、QUARANTINED 和100次增删通过 |
| D4：生产加固 | 认证、容量/背压、HCCL 并发、性能、安全和24小时长稳通过 |

每阶段都保留显式配置门控；前一阶段未通过时不能用默认开启或自动 fallback 掩盖问题。

## 15. 评审重点与最终建议

建议本次重点评审以下设计选择：

1. **单边网络模型**：边纯 Client、UP WRITE、DOWN READ，保留边无 LWD 入站 listener；代价是增加 UP_GRANT、DOWN_READY/ACK 等窗口元数据。
2. **固定共享 arena**：换取新增 peer 不重新注册 MR、不扰动既有连接；arena 只保存有界短期传输窗口，云 UP 在 D2H 后释放窗口，不能保存请求生命周期的全 prompt embedding；代价是启动预留 HBM 和受信边范围。
3. **保留云 UP Device→Host→Device**：HIXL 只替换边云传输，全 prompt Host 副本、early-recv、preemption 重算、abort/tombstone 和 prefix/refill 语义延续；不能通过取消 D2H 或全 Device request staging 优化性能。
4. **每连接固定窗口配额**：便于独立准入、排空和隔离；全局共享动态窗口池与有界云池留到后续容量阶段。
5. **真实数据可见性验收**：HIXL connect/heartbeat 不等于业务可用。当前 READY 不含独立双向 probe；生产前必须完成真实 READ/WRITE 和 NPU 数据校验，尤其验证 COMPLETED 后接收 stream/copy 的设备可见性。
6. **滚动版本与固定基础协议**：共同协议版本和 capability digest 保证正确性；允许实现相同 v2 的边云代码版本不同，并明确 Host 到 HIXL 的受控切换步骤。首期不引入可选功能或空扩展字段。
7. **DP 内最小负载 sticky 分配**：每个 TP rank 提供独立 HIXL endpoint，新连接选择未释放租约最少的 rank，同级取前；释放位置可复用，同 boot 重连保持原 rank，成员增删不迁移既有 peer。代价是每 DP 需要 TP 数量套 listener、端口和 arena，以及每 DP 的分配状态。
8. **复用固定 HIXL/HCOMM 基线**：边每连接 Client 使用 `IP:-N`，云共享 Server 使用 `IP:正端口`；PREPARE 只下发 MD 和窗口分配。依赖版本固定为 HIXL `74ee2367`、HCOMM `735605de`，包含近期 tests-only 与 Hybrid 连接/Notify 修复；上层 API 和协议无需随这些内部修复变更，也不增加 LWD 适配壳。真实硬件能力与通用多 MR 扩展分别验收、评审。
9. **标准 A2/A3 保持静态 HCCL**：A2/A3 ↔ A2/A3 继续使用原 `data_plane_comm: device`，不迁移 HIXL、不增加动态建链；HIXL/HCOMM 混合改造必须回归这条原路径。

综合现有代码接缝和 HIXL 约束，推荐按方案 A 推进：**动态成员控制面保持统一，标准 A2/A3 静态 HCCL 和各侧原生 HCCL 保持原语义；先交付 910B Host RoCE ↔ A2/A3 Device RoCE 的 HBM 直传前置能力，再以独立 peer、固定 HBM arena 和显式窗口协议接入 vllm-ascend。**
