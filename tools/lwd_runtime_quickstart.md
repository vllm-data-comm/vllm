# DSV4.1 运行时差分：先跑 A/B，再补 C

取出脚本即可，不切换服务分支。在服务容器内使用已装好 torch_npu 的环境。
所有目录使用本机绝对路径；每次换新目录。以下函数在每个终端各定义一次。

```bash
git fetch origin debug/lwd-runtime-profiler
P=$(mktemp -d)
git archive FETCH_HEAD tools/lwd_prof.py tools/lwd_runtime_trace.py | tar -x -C "$P"
prof() { uv run --active --offline --no-sync python "$P/tools/lwd_prof.py" "$@"; }
trace() { uv run --active --offline --no-sync python "$P/tools/lwd_runtime_trace.py" "$@"; }
trace npucheck "$P/check" 2>&1 | tee "$P/check.txt"
```

在激活了服务虚拟环境的 vLLM 仓库运行。npucheck 在当前默认可见 NPU 上执行小张量回读和显式同步，请先选定空闲卡。若无同步 API 或关联为零，保留 check.txt；可先跑 Host，不能据此确认同步。若延迟导出，稍后用 trace inspect "$P/check"。CPU 自检 trace selfcheck 需 PyTorch 支持 CallFrom。

## 服务与采集

A 集中式，B 优化前云侧，E 优化前边侧，C 优化后云侧，F 优化后边侧。每台机器分别设定角色。保持模型、图模式、并行配置和原压测脚本，云和集中式参与计算的 rank 数应相同。不要让服务脚本清空 PYTHONPATH、跨容器启动或启动后立即退出。

```bash
R=A
prof run /tmp/host-$R -- bash central.sh
```

把 central.sh 换成实际启动脚本。另一终端定义同样的函数和 R，在预热完、持续有请求进来时依次执行；覆盖多次 prefill 转 decode。检查活动进程数量。detail 需服务 Python 3.12+，不要与其他 profile hook 同时开。

```bash
prof window /tmp/host-$R 30
prof window /tmp/host-$R 3 --detail
```

## 原生轨迹（单独窗口）

在支持 vLLM torch profiler 的服务上，原启动参数追加以下配置示例，每组改用独立可写路径；需该版 Ascend worker 支持 profiler、导出 CPU/NPU 事件及栈。若部署没有开放 profile 接口，使用环境已有的 torch_npu 采集方式导出 trace_view.json，直接从 inspect 开始。

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/native-A","torch_profiler_with_stack":true}'
```

服务预热、请求持续到达时，指定实际服务根 URL。先采一个短窗口，stop_profile 导出可能较慢。不要与 detail 并行。

```bash
trace capture http://127.0.0.1:8000 2
trace inspect /tmp/native-A
```

多个文件会列出候选，按 worker 日志选相同 DP/TP 角色的单个文件，不拼接不同 rank。没有 ProfilerStep 时只用确知的窗口真实步数传 --steps nA nB，不能用压测请求数代替。没有真实步数时先用 inspect。原生解析限定 Chrome X 事件，整份读入内存。仅同线程嵌套或事件自带栈关联；跨线程异步提交、图内部与设备关键路径不能据此证明。frame@ 表示外围帧。次数相同的事件在原生差分中省略，耗时热点看 Host。

## 内网汇总

将 Host 目录汇总为 A B E C F；原生轨迹按角色和 rank 选取后将以下变量指向真实文件。第一次只需前两条。后两条用于优化后。每份报告单独回传，保留原始数据在内网。

```bash
prof report A B --edge E > host-before.txt
trace diff "$TRACE_A" "$TRACE_B" > native-before.txt
prof report A B C --edge E F --bench a.json b.json c.json > host-after.txt
trace diff "$TRACE_A" "$TRACE_B" "$TRACE_C" > native-after.txt
```

用相同固定请求集、并发、输入输出长度、随机种子，在完全关闭采集时运行 vllm bench serve --save-result 得到三个 JSON。压测失败或工作量不匹配时先去掉 --bench 查热点。吞吐上升、延迟下降记为正收益；建议重复三轮确认方向。Host 归一化分母是 execute_model 调用数，含包装层，路径层数不同不能当成实际推理步数。总线程时间含等待；不要将嵌套耗时、多个 rank 的耗时相加推算吞吐损失。
