# LWD Observer 0.2 — 方案 B 上机预览

## 0.2 新增：四个首输出口径及重计算

0.2 需要两机升级插件、重启 Cloud、重新采集，不能从 0.1 旧数据补算。命令不变。`summary.json` 的 all、dp0、dp1、paired_only（如有）均有 ttft_variants，逐项列出有效样本 n、mean、p90；缺观测为 null 而不是 0。`requests.csv` 逐请求列出同名毫秒值。四项终点都是首次正提交，不能互相加总。

- A `a_request_ms`：Cloud 处理 RequestNotify 至首输出，与原 ttft_ms 一致；E2E 差值仍以 A 为准。
- B `b_from_dispatch_ms`：实际获得正调度量的首次 Prefill 调用 execute_model 入口至首输出。是主机派发，不是 NPU kernel 启动。后续分块等待保留。
- C `c_from_ready_ms`：回看首次入选 Prefill 窗口的末位置及非尾块 lookahead，取 Cloud 首次看到足够累计到达行数的时刻至首输出。不是首包时间；窗口大小取决于当轮剩余预算。APC 或缺水位则不可用。
- D `d_adjusted_est_ms`：A 减 `idle_supply_est_ms`。仅计当前 DP 空调度、无在途 batch、无可用窗口、无暂停/延后/持 KV 等待、所有本地请求均处于正常未抢占 Prefill 且数据不足时，至下一次水位推进、新请求或条件消失的观测区间。多请求同时等时各按自己的时间计算，不能加成设备空闲时间。APC 下不估。其他请求仍在运行时不扣；远端同步、Host 延迟等仍可能混入，不能回答消除供数限制后的反事实。估计为 0 仅表示未观察到此类区间。

重计算看 `recompute.observed`、`requests`、`prompt_positions`、`output_positions`、`positions_before_first`/`positions_after_first`。按同一请求回到 Scheduler 的批次，取调度快照的起始位置及本轮长度，剔除推测草稿槽，和此前返回的非草稿位置并集求交；重复三次计两次额外工作。**这是位置重复执行的 Host 侧证据**，不读模型内容、不验证设备 kernel；草稿槽（含后来被接受者）、只命中缓存而未实际调度的空洞不算，不能覆盖所有重算。`preemptions` 单独按调度快照中报告的抢占 ID 计数（同轮同 ID 合并），不代表重算。`requests.csv` 的 `recompute_observed`、`repeat_batches`、`repeat_prompt`、`repeat_output`、`repeat_before_first`、`repeat_after_first` 可定位受影响请求。首输出前包括首次提交所在批次。排查 TTFT 先看 repeat_before_first，不把 Decode 重算归给首输出。

目标：一边一云（多 DP）、一轮完整无失败的 AISBench。按 vLLM 70f08abdac Cloud 私有方法核对，未在 Ascend 真机验收，不保证其他版本。与旧日志工具无关，不开 DEBUG，不读 Tensor，不保存 token 内容、prompt、nonce。**保留请求 ID**，请用隔离的本地目录、无敏感信息的请求 ID，采集包留内网。不要把不可信请求 ID 的 CSV 直接交给开启公式的表格程序。

## 安装与启用（需要一次 Cloud 重启）

在两台云机上实际启动 vLLM 的 Python 环境内执行；示例假设已激活正确的 venv。离线分析机只需安装同一 wheel，Python ≥3.10。不需要在 Edge 或 Bench 容器安装。插件通过 vllm.general_plugins 入口加载；不设 LWD_OBSERVER_DIR 时 register 直接返回。不要仅为本工具覆盖已有白名单（会丢失 Ascend 及其他插件）。

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps ./lwd_observer-0.2.0-py3-none-any.whl
# 在各 Cloud 启动脚本/容器环境中，使用专属、可写、本机持久卷，不共享两台的目录
export LWD_OBSERVER_DIR=/var/tmp/lwd-observer
# 仅当原本有非空白名单时追加。若原本显式为空，先核对现场插件策略。
if [ -n "${VLLM_PLUGINS:-}" ]; then export VLLM_PLUGINS="$VLLM_PLUGINS,lwd_observer"; fi
# 保留 ERROR、原来的启动命令和其余参数；按原流程重启 Cloud
```

每台机器在相同容器/挂载和相同权限下执行，CLI 也要 export 同一个 LWD_OBSERVER_DIR（或传 --root）。

```bash
lwd-observer status
```

确认活跃状态文件 age 约 0~1 秒，192/193 各出现自己的 dp，按实际 dp 值操作，不按机器名猜。没有新鲜记录就先停，查安装环境、白名单、目录权限、启动错误。每个本地目录只给一套服务使用。服务启动后无需逐轮重启。取消部署：取消 LWD_OBSERVER_DIR，恢复原白名单并重启 Cloud。若加载插件造成启动问题，按此步骤退回。

## 一次采集

先完成冒烟并清空在途；两机用相同的新 session 名，不能重复使用。跨机对比前检查 NTP/PTP 偏差，建议 <1 ms。以下假设 192 是 DP0，193 是 DP1；如果同容器有两个 Engine，则只运行一次并传 --ranks 0 1。

```bash
# 192
lwd-observer start bench01 --ranks 0
# 193
lwd-observer start bench01 --ranks 1
# 两边均确认后再正常执行 AISBench；整个窗口不要有其他请求。
# AISBench 全部完成、云侧无在途后再留 1s 余量，两端分别执行：
# 192
lwd-observer stop bench01 --ranks 0
# 193
lwd-observer stop bench01 --ranks 1
```

如果 start 超时，不要开始 Bench。查看 status 核实目录和实际 DP；有部分响应时对实际记录的 ranks 执行 stop；无人响应或写入器退出时弃用该目录，修复后用全新目录重启，勿将异常采集混入下一轮。正常 stop 等待后台写入及 done 标记。复制两个完整的 bench01 目录（含 .done）到分析机上两个不同位置。

```bash
lwd-observer report 192/bench01 193/bench01 --dp 2 --target 6 --expected 48 --out report01
```

输出目录必须是新目录。summary.json 为汇总，requests.csv 按 Cloud 请求时间排序（不是 Edge 选择顺序），inflight.csv 是每次在途数变化后的阶梯图数据，最后归零。每个请求只允许出现一次。缺 DP、未关闭、重启分段、队列丢失、回调异常、请求数不符、异常结束、未知完成、usage 数目不符等拒绝正常报告。失败的 capture 仅保留原始记录供查验，不自动剔除失败请求。

## 对齐 AISBench（两种方式选一）

1. 如果能拿到 **同一轮全部 48 个成功请求** 的 E2E TTFT 均值（毫秒），可对上面 report 命令追加 `--same-set --mean-ms <全量均值>`。这是人工确认同集合，不会根据条数判断同集合。不要用 stable_stage 30/41 条均值减 Cloud 全量。
2. 若能导出同一轮稳态逐请求数据，追加 `--e2e pairs.csv`，列名 `request_id,ttft_ms`。ID 必须等于 Cloud 解开 LWD Edge 包装后的内部请求 ID，可能与 OpenAI 返回 ID 不同；工具不猜、不按顺序配。`paired_only` 只为匹配行计算 E2E − Cloud；其余 Cloud/DP 统计仍是完整采集。不能提供共同 ID 时只比较全量均值。本版没有自动解析 AISBench 原始目录。

## 指标与边界

- 入口是 `_lwd_handle_request_notify` 调用前，终点是首次非空 `new_token_ids` 所在的 Engine step 返回后、`_lwd_publish_finished_usage` 消费记录前；同步和 batch queue 共用。包含等 UP、排队、模型执行和部分主机处理，不是设备 TTFT。差值不是纯 Edge 耗时。每请求时间用本机 monotonic；跨 DP 时间线用启动采集时的墙钟锚点，结束漂移 ≥50ms 拒报，但无法发现跨机恒定偏差。
- TPOT=(末次非空输出−首次非空输出)/(输出数−1)，单 token 不参与。output_gap_p50_ms 为同请求相邻非空提交的间隔中位数；DSpark 多 token 一次提交，不冒充逐 token ITL。总吞吐与每 DP 吞吐同用全局首请求到最后完成的窗口，不是 AISBench 稳态窗口。
- prompt 是逻辑输入量，scheduled_tokens_total 包含推测等调度工作，不是纯 Prefill。running、waiting 为非空 schedule 返回时对应两个容器长度的算术平均，waiting 不含其他队列；scheduled_reqs 是本次调度映射条目数，不等于纯 Decode Batch。
- inflight_balance 按请求进入至完成的区间积分，active 排除全空闲；at_target 仅统计总在途数等于 --target 的时段，没有则 null。DP2 不均衡度=时间加权 |N0−N1|/(N0+N1)，多 DP 用极差/总数。split_pct 区分方向，any_empty_seconds 是至少一侧无在途的时间，不等于 NPU 空闲。数量分布、时间分布和真实算力占用不可互换。
- 进程内包装实例方法，非稳定公共回调；每 DP 一个后台线程，约 250ms 轮询本地开关，有界队列 8192 个事件，满则丢弃并拒报。只有活动窗口写事件，后台仍有心跳和 GIL 竞争；不宣称零扰动。当前没有原生集中式后端、硬件计时或自动定因。

## 首轮验收

先用单个小请求检查两 DP 都在线（空闲 DP 允许 0），再做原 48/6 全量。应为 48 个成功请求、若每请求 1024 则输出 49152；两 DP 请求和输出之和等于整体、最后在途归零；确认 E2E 配对数。再交错比较未装/启用但不采集/采集中三种状态，保持工作负载与预热一致，报告多轮吞吐与 TTFT 分布。吞吐损失 <1% 是验收目标，非已达成结论。若基线波动超过目标，不下开销通过结论。
