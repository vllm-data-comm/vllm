# LWD HIXL 动态建链实施计划

> 工作目录：`D:/work/AI_infer/main/hixl`。四个仓均在新 worktree 的 `feat/lwd-hixl-dynamic-membership` 上修改；不 commit、不 push、不改原工作树。

## 目标与基线

在 vllm `405a1a4521`、vllm-ascend `b694985879` 上增加动态 HIXL 数据面；HIXL `e390da6b`、HCOMM `d7880ce0e` 已含 Hybrid demo 能力，直接核查复用。实现遵循 `docs/design/lwd_hixl_dynamic_membership.md`：边 `roce:host + MEM_DEVICE`、云 `roce:device + MEM_DEVICE`，UP WRITE、DOWN READ，云 UP 后继续全 prompt Host staging。

## 实施步骤

1. **基线与真实接口**
   - 跑通 vllm 五个轻量 suite 和 Ascend Worker suite，记录基线问题。
   - 核对 HTTP discovery、ZMQ 消息、Worker RPC、官方 `Hixl()` Python binding、NPU staging 的真实签名。
   - 核查 HIXL/HCOMM Hybrid 源码，只在发现可复现缺口时修改底层。

2. **配置、v2 协议和 arena（先 RED 后 GREEN）**
   - `LwdDeployment` 增加显式 `hixl` 和只含 `max_peers_per_endpoint` 的 `data_plane_hixl`，保持静态 Device/Host 与动态 Host 校验。
   - 新增独立严格 v2 Descriptor/PREPARE/transport、共同最高协议选择、MD 与窗口边界校验；v1 schema 不改。
   - 增加运行时传输会话、固定 arena 区间账本和最小负载 sticky TP 分配。覆盖重试、释放、隔离、容量与失败输入。

3. **动态控制面接入（先 RED 后 GREEN）**
   - discovery 根据实际响应选择 v1/v2，PREPARE 聚合各 DP 的选中 rank、原始 MD 与窗口材料。
   - 数据面打开/等待/移除走中性接口；保持零超时 Engine-step 轮询、全 DP 放流、先摘路由、10 秒释放、60 秒命令确认、半连接 liveness 回收。
   - ZMQ 增加有界 HIXL notice，校验协议、session、channel、seqno 和窗口；PREPARE 后、ZMQ allow 前恰好 reset 一次双向 FIFO。
   - 旧 session 完成 `removed + revoked` 前同名新 boot 保持 DRAINING。

4. **Ascend HIXL 后端（先 RED 后 GREEN）**
   - 实现官方 Python binding 薄封装：边每连接 `IP:-N` Client，云每 DP/TP `IP:(data_port+tp_rank)` 共享 Server；单业务 arena/MR、`AutoConnect="0"`、`BufferPool="0:0"`、异步 connect 和零超时状态轮询。
   - 实现每 peer 生命周期、UP_GRANT/WRITE/UP_READY、DOWN_REQUEST/READY/READ/ACK、逐 request 完成查询、source/receive/staging events；Notify 仅绑定 Client/session，业务窗口元数据走 ZMQ。
   - CONNECTED 后用单线程 executor 承载同步 Notify 绑定；边删除时释放自有 Client Engine，云按已绑定 Client 主动 disconnect，复用共享 Server。
   - 云 UP 短期 HBM 窗口分段 D2H 后释放，完整 prompt pinned Host buffer 与按调度 H2D 继续服务 prefix/refill/preemption/abort。

5. **验证与交付**
   - 运行新增 CPU/fake-HIXL/fake-NPU UT、原动态成员与 Worker 回归、四仓受影响 pre-commit。
   - 检查 git status 与 diff，清理运行生成的无关文件；不提交。
   - 最终列出改动、测试命令与结果、新增 AI 测试清单；Windows 无法执行的 CANN/NPU、双机 RDMA、性能与长稳验证单独列明。

## 验证命令

```bash
# vllm，仓内 .venv
.venv/Scripts/python.exe -m pytest --confcutdir=tests/config/lwd tests/config/lwd -q
.venv/Scripts/python.exe -m pytest --confcutdir=tests/v1/lwd_control tests/v1/lwd_control/test_lwd_messages.py -q

# vllm-ascend，使用相邻 vllm worktree 源码；真实 torch 不可用时保留实际阻塞，
# 仅将文件内隔离加载的 CPU/fake 用例标为定向回归，不代替标准 Worker/NPU 回归。
PYTHONPATH=../lwd-hixl-vllm .venv/Scripts/python.exe -m pytest --noconftest tests/ut/worker/test_lwd_hixl_data_plane.py tests/ut/worker/test_lwd_edge_worker_runtime.py tests/ut/worker/test_lwd_cloud_worker_dp_guard.py tests/ut/worker/test_lwd_cloud_early_recv.py tests/ut/worker/test_lwd_host_stage.py -q

# Ascend 标准检查。
bash format.sh ci

# HIXL/HCOMM 仅在修改时按各仓标准构建测试执行；无 CANN/NPU 时明确记录阻塞。
```

## 实施假设

- 首期窗口大小、数量、超时与后端默认值使用设计中的内部固定值，UP 大小沿用现有模型推导，不增加普通 YAML 字段。
- v2 与 v1 是不同数据面协议；Host/HIXL 切换继续走受控 DRAIN，不做双栈热迁移。
- HIXL binding 在真实部署环境提供；CPU UT 通过隔离的 fake binding 测实际业务对象，不把 fake 当生产回退。
- 当前 READY 依赖连接、绑定与控制面里程碑，不包含独立双向数据 probe；实际 READ/WRITE 和 RDMA 完成后的 NPU 数据校验是真机验收项。
- 当前没有独立 RDMA→NPU stream 可见性 fence、专用连接管理线程或有界 stream pool；fake event 不证明设备可见性，真机未通过前不得宣称生产可用。
