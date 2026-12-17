# LWD 边云载荷加解扰：全动态因子方案对比

> 状态：方案讨论稿（未评审）。若要合入 `docs/design/`，需按团队规范 7.13 转为英文并补 RFC issue。
>
> 修订记录：2026-12-14——拓扑内容/格式演进中，**凡依赖拓扑内容的因子整组暂缓**（方案 A 及 digest 类因子）。
> 修订记录：2026-12-17——**方案 P（PSK 预共享密钥文件）废弃**：保密性改由 `custom_factor`（拓扑既有字段，未设置回退版本化内置默认常量）承担；custom_factor 与 session/boot 六因子**一步落地为 v4**（不再分两期 bump），实现见 vllm-data-comm/vllm#177 与 vllm-data-comm/vllm-ascend#98。
> 修订记录：2026-12-17——**世代值载体改为 4.5 候选 A**（engine 实例属性 + 显式接线）：`LwdConfig` 的 `session_id`/`boot_id` 字段删除，不再 frozen 盖章；因子集与 v4 协议不变。

## 1. 背景与动机

### 1.1 现行机制（v3）

种子推导因子共 5 个，经 BLAKE2b（域分隔 + 字段分隔）压缩为 64-bit seed，取低 16 位 `k` 原地 XOR 进每个 bf16/fp16 元素的位模式；XOR 自逆，加扰与解扰是同一个算子。定位是**传输态混淆，不是加密**（`lwd_payload_scrambler.py` 模块注释明确声明）。

| 类别 | 因子 | 取值来源 |
|---|---|---|
| 静态 | `device_id` | 拓扑 `feature_ctrl.scramble.device_id`，全局共享 |
| 静态 | `custom_factor` | 拓扑 `feature_ctrl.scramble.custom_factor`，全局共享 |
| 动态 | `channel` | `lwd_up` / `lwd_down` |
| 动态 | `seqno` | 每连接每通道 lockstep FIFO，从 0 递增 |
| 动态 | `num_elements` | 载荷元素数，两端协议要求精确一致 |

### 1.2 多边多云暴露的问题

`lwd_cluster` 场景（全互联族，含 N 边 × 1 云、多边多云）下：

1. **因子集无身份**：channel 只有方向两个常量，seqno 每连接独立从 0 起数，num_elements 由模型与 batch 决定——不同边云对的同向、同序号、同元素数 flight 推导出**完全相同的种子**，同一个 16-bit `k` 跨 pair 复用。
2. **静态因子全局共享**：`feature_ctrl` 是拓扑全局块，所有 pair 共享同一 `device_id`/`custom_factor`，无法按 pair 区分。
3. **重启重放**：对端重启后 `reset_peer_baseline` 把 seqno 归零，同参数 flight 重放同一个 `k`。

### 1.3 新方向与约束

原方向：去掉静态因子，全部改为动态因子。仅靠现有 3 个动态因子（channel + seqno + num_elements）**两端能对齐，但零识别能力**：全部是公开协议状态，种子完全可预测。

**新增约束（本次修订的动因）**：拓扑内容/格式后续会演进。凡**依赖拓扑内容推导**的因子（`ConnectionId`、`digest`/`frontend_digest`、ranks、端口）在演进稳定前都不可靠——轻则种子随拓扑漂移，重则 in-flight 撕裂。

因此路线修订为：

- **保密性**由 **`custom_factor`**（拓扑既有配置字段，运维可经带外途径注入高熵值；未设置回退版本化内置默认常量，零配置开启）承担——只依赖字段本身，与拓扑内容演进无关；
- **身份隔离与轮换**由 **session_id + boot_id（方案 B）**承担——同样与拓扑内容无关；
- 拓扑推导因子（方案 A）**暂缓**，待拓扑格式稳定后再作为零传递加固层评估。

## 2. 候选动态因子总览

| 因子 | 两端可知性 | 身份粒度 | 不可预测性 | 重启行为 |
|---|---|---|---|---|
| `channel` | 协议固定 | 无（方向常量） | 无 | 不变 |
| `seqno` | lockstep FIFO | 无（每连接独立计数） | 可枚举 | 归零（重放风险） |
| `num_elements` | 协议要求精确一致 | 无（模型+batch 决定） | 可推算 | 随 batch 变化 |
| `custom_factor` | 两端读同一拓扑；未设置时双方回退同一内置默认常量 | **部署级**（全局共享，无法按 pair 区分） | 运维注入高熵值则高；未设置回退默认常量，公开可推 | 不变（改值需边云锁步重启） |
| `session_id`（边） | hello/accept 互达 | **边进程世代** | 128-bit 随机 | 换新（自动轮换） |
| `boot_id`（云） | 心跳下发 | **云进程世代** | 64-bit 随机 | 换新（自动轮换） |

其中 `session_id`（v3 由 plane 自抽于 `lwd_control_plane.py`，v4 起由边引擎 `__init__` 抽取，`uuid.uuid4().hex`）在 v3 仅用于 ZMQ 身份去重与握手校验；`boot_id`（`lwd_cloud_engine.py`，`uuid.uuid4().hex[:16]`）是云侧存活 epoch，变化即"云重启"判定。v3 时两者都**止步于控制面进程**，数据面 worker 看不见——方案 B 的工程量即在于此。

## 3. custom_factor：拓扑配置因子（保密性承担方，v4 已落地）

### 3.1 设计

沿用拓扑既有字段 `feature_ctrl.scramble.custom_factor`，**不引入密钥文件与任何新配置面**。未设置（None/空/空白）回退**版本化内置默认常量** `_LWD_DEFAULT_CUSTOM_FACTOR = "lwd-dft01"`（`lwd_payload_scrambler.py:95`）——两端回退值相同，**零配置开启**。`device_id` 移除，`LwdScramble` 配 `extra="forbid"`（`topology.py:266`），残留即解析报错。

```mermaid
flowchart LR
    T["共享拓扑 YAML<br/>feature_ctrl.scramble.custom_factor"] -->|"未设置: 回退内置默认常量<br/>lwd-dft01"| F["custom_factor<br/>(部署级字符串)"]
    F -->|"init 规范化<br/>边云各读同一拓扑"| SA["BLAKE2b (v4)<br/>custom_factor+session_edge+boot_cloud<br/>+channel+seqno+num_elements"]
    SA -->|种子相同| KA["k = 低16位<br/>边云两侧一致"]
```

要点：

1. **默认常量公开且版本化**：换值必须 bump `_LWD_KDF_DOMAIN`，边云锁步轮换；默认值不承担保密，贡献的是**部署身份 + 零配置对齐兜底**——未配置的部署加扰照常生效。
2. **需要保密的部署带外注入**：运维可经挂载文件等带外途径把高熵值喂入该字段（不进 git；读入沿用 `utf-8-sig` + `strip()` 约定，BOM 不属空白，带 BOM 两端即失配）。但字段本身在拓扑 YAML 里，**持拓扑者可得**——与已废弃的 PSK 文件方案"密钥不进拓扑"的定位相反，这是本次修订的明确取舍：以该定位换零配置与最小改动。
3. **不哈希**：KDF 内部还有 BLAKE2b，因子只需确定性字符串；构造时经 `_lwd_canonical_str` 规范化（`lwd_payload_scrambler.py:110`）。
4. **熵量不是瓶颈**：种子最终只取 16-bit `k`，任何 ≥16 bit 真秘密就饱和方案上限——决定安全性的是拓扑文件与注入值的**分发纪律**。

### 3.2 对齐性论证

- 两端读**同一份共享拓扑**，字段值天然一致；未设置时双方回退**同一内置默认常量**——对齐不依赖任何分发动作；
- 值在部署会话内不变 → 种子稳定；只依赖字段本身的存在与值，与拓扑其余内容的演进**解耦**；
- 构造后规范化一次（`__post_init__`，`lwd_payload_scrambler.py:306-313`），空/空白即选默认常量；`lwd_data_plane.py:45` 以 `scramble.custom_factor or ""` 初始化进程级单例。

### 3.3 改动点（已随 v4 落地）

| 位置 | 改动 |
|---|---|
| `topology.py` | `LwdScramble` 仅保留 `enable` + `custom_factor`；`extra="forbid"` 挡掉 `device_id` 残留 |
| `lwd_payload_scrambler.py` | custom_factor 入因子集；`_LWD_KDF_DOMAIN` v3 → v4；未设置回退 `_LWD_DEFAULT_CUSTOM_FACTOR`（版本化，换值须再 bump domain） |
| scrambler 初始化路径（`lwd_data_plane.py`） | init 时 `custom_factor=scramble.custom_factor or ""` 传入进程级单例 |
| `gen_lwd_topology.py` | scramble CLI 参数同步（`custom_factor` 默认 `None`） |
| 测试 | UT：未设置回退默认常量、空串选默认、domain 不匹配 fail-fast |

### 3.4 优劣

**优势**

- **零配置开启**：默认常量回退，未配置的部署加扰照常生效；
- 实现成本最低：字段既有、无新配置面、无跨进程/跨面传递链，无新时序故障面；
- **拓扑演进免疫**：只依赖字段本身，不依赖拓扑其余内容；
- 运维可控轮换：改值 + 边云锁步重启即换掩码。

**劣势**

- **持拓扑者可得**：值就在拓扑 YAML 里（默认值更是完全公开）——防直读之外的保密性完全取决于运维是否带外注入高熵值 + 拓扑文件的分发纪律，防持拓扑者能力**弱于**原 PSK 文件方案；
- 静态不轮换：重启重放仍在（seqno 归零 + 同 factor → 同 `k`），由 session/boot 补；
- 全局共享无法按 pair 区分：多边多云下所有 pair 同 `k`，**任一 pair 被已知明文攻破 = 全部 pair 破**——隔离缺口由方案 B 补；
- 持久落盘（相比 session/boot 只活在进程内存与线上）；
- 仍非加密，已知明文 16-bit 天花板不变。

## 4. 方案 B：session_id + boot_id 握手随机因子（身份与轮换主提供方）

> ConnectionId 暂缓后，本方案独自承担**跨 pair 隔离 + 重启轮换**职责；因子与拓扑内容完全无关。

### 4.1 设计

因子集：`(custom_factor, session_edge, boot_cloud, channel, seqno, num_elements)`（与 custom_factor 组成 **v4 六因子，已一步落地**）。

- `session_edge`：边引擎进程启动时随机生成的 128-bit ID；
- `boot_cloud`：云引擎进程启动时随机生成的 64-bit epoch；
- 二者组合唯一标识 **(边进程世代 × 云进程世代)** 这一对数据面端点，多边多云下任意两个 pair 的因子集必然不同；
- 进程重启自动换新 → 掩码自动轮换，顺带消除 1.2 中的重启重放问题。

```mermaid
flowchart LR
    subgraph E["边端引擎进程"]
        SE["session_id = uuid4().hex"]
    end
    subgraph C["云端引擎进程"]
        BC["boot_id = uuid4().hex[:16]"]
    end
    SE -->|"hello 携带"| HA["握手对齐世代对<br/>(wire 上的 session + boot)"]
    BC -->|"心跳下发"| HA
    HA -->|"on_peer_up:<br/>lwd_register_scramble_peer"| RG["scrambler 世代注册表<br/>connection → (session, boot)"]
    SE -.->|"边心跳每拍重注册<br/>(云重启后的轮换路径)"| RG
    RG --> KA["BLAKE2b → k"]
```

### 4.2 对齐性论证

- 边端知道：自己的 `session_id`（本地生成）+ 对端云的 `boot_id`（心跳携带）；
- 云端知道：对端边的 `session_id`（hello 携带、accept 回显校验）+ 自己的 `boot_id`（本地生成）；
- 逻辑上两端对齐成立。**但前提是握手结果传到数据面 worker**——这是本方案的核心工程量。

### 4.3 改动点（已随 v4 落地）

| 位置 | 改动 |
|---|---|
| scrambler 架构 | 进程级单例保留，构造只绑定 custom_factor；session/boot 经**按连接世代注册表**写入（connection → (session, boot) 映射 + 锁保护）：`register_peer` 重复注册同 pair 幂等静默，pair 变化即轮换并打 INFO（`lwd_payload_scrambler.py:316`） |
| 控制面 → 数据面注册 | `lwd_register_scramble_peer`：双方 `on_peer_up`（握手 accept 路径，边 `lwd_edge_engine.py:494`、云 `lwd_cloud_engine.py:417`）注册 wire 上对齐的世代对；**边心跳每拍重注册**（`lwd_edge_engine.py:514`）——云重启后无新 accept，这是轮换 pair 的路径 |
| fail-loud 门禁 | `seed_for` 对未注册连接抛 `LwdScramblePeerUnregisteredError`；wakeup ordering 保证注册先于该连接任何 flight（docstring 明示：仍查不到 pair 即接线 bug，响亮失败） |
| hint 世代对 | early-recv hint 盖入 (session, boot) 世代对，供 TP worker 进程照 hint 注册（vllm-ascend 侧） |
| 重启刷新 | 边重启：云按新 session 重注册（幂等接口天然支持）；云重启：boot_id 换新，边心跳捕获轮换；注册/轮换打点（便于排查"解出乱码"类问题） |

种子失配**没有内建校验**（bf16 数据无 CRC）——v4 以 **fail-loud 门禁**兜底：未注册连接的 flight 直接抛错，把设计期"静默乱码"的最大风险面转为响亮失败；已注册连接的世代对由幂等注册 + 单一刷新路径保证一致。

### 4.4 优劣

**优势**

- 掩码**不可预测**：不抓到 ZMQ 控制面的 hello/心跳就无法枚举种子（128+64 bit 随机熵）；
- 重启自动轮换：消除 restart replay，且天然区分进程世代；
- **跨 pair 隔离**：按进程对唯一，补上 custom_factor 的隔离缺口；
- 零配置运维：不需要部署期下发任何因子。

**劣势**

- **传递链工程量大**：两条跨进程/跨面通道（边：核→worker；云：握手→数据面），含初始化、重启、门禁三条路径；
- `session_id`/`boot_id` 明文走控制面，抓到即破——提升的是不可枚举性，不是保密性；
- **scrambler 架构变化**（真实成本核心）：进程级单例 → 构造绑定 custom_factor + 按连接世代注册表（映射、幂等刷新、线程安全），传递链只是配套；
- 因子生命周期与进程绑定，观测/调试时需要额外工具才能复算种子（排障成本上升）。

### 4.5 世代值的载体：engine 实例属性 + 显式接线（已采纳）

> `session_edge` / `boot_cloud` 与其余因子有一处本质不同：**进程级状态**——不随任何一次传输旅行，作用域是"进程一生"。因子选完还要选**载体**：engine `__init__` 一次抽取后，spec 工厂、边心跳重注册、云 hint 盖章与未来可能的 worker 侧消费者都要读到同一个值。本节记录评估过的候选与最终选择。

**载体的四条硬约束**（每条独立否决一类候选）：

1. **一次抽取、之后不可变**——必须先于 spec 工厂/心跳/worker spawn 定死；世代对就是"这一代进程"，中途变值等于换身份。
2. **单一事实源**——两处各抽会送出两个不同的 `session_edge`：注册表键对了、因子错了，bf16 无 CRC，静默乱码。
3. **消费者在 plane 之外**——这正是把抽取点放在 engine 的动机：spec 工厂（`lwd_create_control_plane(..., generation=...)` 必填关键字参数）、边心跳重注册（见 4.3）、云 hint 原料 `_lwd_peer_generations` 都拿不到 plane 的实例状态。
4. **不可能来自 YAML**——世代必须每节点族运行期随机；静态可配值全部署共享，跨 pair 隔离失效（`_LwdEntry` 的 `extra="forbid"` 即为此挡板）。

**候选与结论**

| 候选 | 形态 | 结论 |
|---|---|---|
| A. engine 实例属性 + 显式接线 | `self._lwd_session_id` / `self._lwd_boot_id` 挂引擎，消费处传参/持引用 | **已采纳**（接线形态见下） |
| B. plane 自抽（v4 前基线） | 边/云 plane 握手前自抽 uuid、hello 带出 | 对握手/liveness 够用；但约束 3 的消费者全在 plane 外，须补 A 的全部接线——A 的退化形态，非独立选项 |
| C. 进程级单例叶子模块 | 新 generation 模块首次 import 抽 uuid | 违反约束 2：每进程各抽一个，engine 与各 TP worker 值不一致，同一节点多个 `session_edge` → 静默乱码；救它必须再配分发通道，绕回 A/D |
| D. 环境变量 | engine 抽好写 `os.environ`，worker 继承 | 继承是否成立取决于 worker 拉起方式（multiproc/Ray/外部脚本，engine 后写入的值不保证到达 worker）；全局命名空间，并行用例互相污染；世代语义从"进程死即失效"变成"环境死即失效" |
| E. 确定性派生（pid/hostname/时间戳） | 进程属性拼串 | 容器重启 pid 常年为 1、时间戳秒级碰撞——两代撞出同因子即静默乱码；且 `session_id` 已编入 `lwd_edge_identity` 链路身份，"重启必变"的 liveness 语义被降级为"大概率变" |

同族变体：把字段挪进 topology 的 `feature_ctrl.scramble` 仍是 config 承载，只换嵌套位置；且 `LwdScramble` 是 YAML 直接可配的 schema，字段进去即成合法配置项，用户配入静态值反而破坏世代隔离——entry 层位置是三类位置里唯一带 `extra="forbid"` 挡板的。

**选择记录**：v4 首版曾以 LwdConfig 为载体——engine `__init__` 用 `object.__setattr__`（frozen 破例）把世代值盖章进 frozen dataclass，把 VllmConfig 当**广播总线**：凡本就持有 `vllm_config` 的对象零接线可读，值随 VllmConfig 序列化自动铺到每个 worker 进程。其代价：

1. frozen dataclass 破例（`object.__setattr__`，entry.py 注释解释"先盖后冻结"）；
2. 运行态字段混进 YAML 投影对象——`path`/`role`/`instance_id` 是部署给定的，`session_id`/`boot_id` 是进程自抽的，同对象两类语义；
3. frozen dataclass 的相等性/哈希把运行态字段算进去，同 YAML 跨进程构建的 LwdConfig 不再相等（对 config 做相等比较或当 dict key 的场景需注意）。

现已按候选 A 重构，上述三条不再适用：`LwdConfig` 字段删除、回到纯部署投影；世代值活在引擎实例属性上，经**显式接线**流动——engine `__init__` 一次抽取（边 `self._lwd_session_id`、云 `self._lwd_boot_id`）→ `_lwd_assemble` 把属性传给 `_lwd_start_control_plane(generation=...)` → `lwd_create_control_plane` 的**必填关键字参数**进 spec（边 `session_id` / 云 `boot_id`，spec 是 engine→plane 的唯一载体）→ hello/accept 上线；边心跳每拍重注册直接读引擎属性，云 hint 盖章读 `on_peer_up` 注册的世代对（wire 上边的 session + spec 里云的 boot 汇合）。A 的代价如评估所料并已付清：接线数随消费者线性增长（当前 3 处读取全部显式）、worker 触达仍须 hint/注册回调另开通道、engine 与 plane 双存储形态。已知的宽度 nit（边 32 hex / 云 16 hex）保留原样：两值只做相等比较，宽度是历史遗产，代码注释已注明。

## 5. 方案 A：ConnectionId 拓扑推导因子（暂缓：拓扑演进中）

> **暂缓原因**：拓扑内容/格式演进期间，连接三元组与实例清单不稳定——种子随拓扑漂移、热更新 in-flight 撕裂风险。待拓扑格式稳定后，本方案仍是**零传递成本的身份加固层**，届时 KDF 掺一个字段即可，本节内容保留备用。

### 5.1 设计

因子集：`(connection, custom_factor, session_edge, boot_cloud, channel, seqno, num_elements)`（在 v4 基础上叠加）。

`connection = LwdConnectionId(edge_id, cloud_id, dp_idx)`，边云两端从共享拓扑各自推导。且经核实：连接三元组**随每个 `LwdTransferRequest` 显式携带**并自带 `connection` property（`lwd_types.py:68-70`），`lwd_scramble_seed_for(request)` 现场即可读取。

### 5.2 对齐性论证

- `connection`：两端读同一份拓扑，推导规则相同（建组/建链已依赖该值，queue 与请求均持有）；
- 其余因子：现行机制已保证两端一致。

### 5.3 改动点

| 位置 | 改动 |
|---|---|
| `lwd_payload_scrambler.py` | 因子集加 connection，`_LWD_KDF_DOMAIN` 再 bump；`seed_for` 增加 connection 参数 |
| `lwd_transfer_queue.py` | `lwd_scramble_seed_for` 增加 `connection=request.connection`——请求自带三元组，一行改动 |

### 5.4 优劣

**优势**：零新增传递链；按 (边, 云, dp) 唯一隔离。

**劣势**：掩码对持拓扑者公开可算（零熵纯身份）；重启不轮换；**拓扑演进期间不可用（暂缓的根本原因）**。

## 6. 方案对比

| 维度 | custom_factor | session/boot（方案 B） | v4：custom_factor + session/boot（已落地） | 方案 A（暂缓） |
|---|---|---|---|---|
| 两端对齐 | ✅ 同一拓扑，零风险 | ⚠️ 逻辑成立，依赖传递链与门禁 | ✅ 已落地：注册表 + fail-loud 门禁兜底 | ✅ 拓扑推导（稳定后） |
| 多边多云跨 pair 隔离 | ❌ 全局同 k | ✅ 按进程对隔离 | ✅ | ✅ 按 (边, 云, dp) |
| 掩码不可预测性 | ❌ 值在拓扑（默认常量公开；运维高熵时需拿到拓扑） | ✅ 需抓控制面 hello/心跳 | ✅ 缺 session/boot 世代不可枚举 | ❌ 持拓扑即解 |
| 重启掩码轮换 | ❌（改值+锁步重启可手动轮换） | ✅ 自动换新 | ✅ | ❌ |
| **拓扑演进免疫** | ✅ | ✅ | ✅ | ❌（暂缓原因） |
| 实现工程量 | 最小（字段既有 + 默认常量回退，零净增） | 大（传递链 2 条 + 门禁 + 重启刷新 + scrambler 架构改） | B 的成本（已随 v4 一次付清） | 小（暂缓） |
| 时序/故障面 | 无新增 | fail-loud 门禁（未注册即抛错） | 同 B | 无 |
| 部署运维 | 零配置（默认回退） | 零配置 | 零配置 | 低 |
| 安全定位上限 | 防直读（默认值时仅此） | 防枚举 + 防重放 | 前两者之和 + 跨 pair 隔离 | 防跨 pair 复用（均非加密） |

### 6.1 工程量分层（最小改动序）

**固定基线 F**（移除 `device_id`、scrambler 构造简化、UT 重写）≈ 4–6 文件，各去静态方案共担。方案间差异看净增改动：

| 排名 | 方案 | 净增改动 | 新增故障面 |
|---|---|---|---|
| 1 | **custom_factor（v4 已含）** | 基线 F 内：字段既有 + 默认常量回退，零净增 | 无 |
| 2 | 裸 3 动态（只删不加） | 基线 F，零逻辑新增 | 无，但零安全收益，不建议单独做 |
| 3 | session/boot（随 v4 已落地） | F + 跨进程传递链 ×2 + 世代注册表 + fail-loud 门禁 + 重启刷新 + scrambler 架构改动，~6+ 文件，跨两仓库两平面 | 已由 fail-loud 门禁收敛为响亮失败 |
| — | A（ConnectionId） | 暂缓：待拓扑格式稳定后再排（届时净增 ~5 行，因请求自带三元组） | 无 |

### 6.2 关键洞察

1. **custom_factor 的保密上限在分发纪律，不在代码**：值就在拓扑 YAML 里，默认常量更是公开——真正保密需运维带外注入高熵值并管住拓扑文件分发面（拓扑会进 git、同步到更多机器）；默认值下它贡献的是部署身份与零配置对齐，不是保密；
2. **session/boot 的真实成本是 scrambler 架构变化**（进程级单例 → 按连接世代注册表），传递链只是配套；种子失配无内建校验，v4 以 fail-loud 门禁把漏接转为响亮失败；
3. **新增第三个评估轴：拓扑演进免疫性**——custom_factor / session/boot 的因子均不依赖拓扑内容，A 与 digest 类因子整组暂缓；工程量与安全性之外，演进免疫性决定了当前路线的取舍。

### 6.3 落地状态（v4 已一步到位）

1. **v4 已落地**（vllm-data-comm/vllm#177 与 vllm-data-comm/vllm-ascend#98）：custom_factor（默认常量回退）与 session/boot 六因子**一次付清**，`_LWD_KDF_DOMAIN` v3 → v4；原"P 先行 / B 二期"的分期（v4→v5 两次 bump）被一步方案取代——边云锁步升级本来就是硬性要求，分期不降低升级成本，只推迟隔离与轮换收益；
2. **拓扑格式稳定后**再评估方案 A 作为零传递身份加固层（届时再 bump）。

## 7. 全量因子清单与安全分级

### 7.1 全量可用因子清单

按"数据面现场可得 → 部署期分发 → 拓扑推导 → 控制面传递"盘点（截至本文撰写时的代码状态）：

**随传输请求携带**（`LwdTransferRequest`，`lwd_types.py`——两端天然一致，数据面现场可得）：

| 因子 | 说明 |
|---|---|
| `edge_id` / `cloud_id` / `dp_idx`（连接三元组） | **随每个请求显式携带**，请求自带 `connection` property（拓扑演进期间暂缓使用） |
| `peer_rank` | 显式全局对端 rank（device 模式）；与连接三元组信息重叠 |
| `aux_num_elements` / `aux_dtype` | 副载荷（mrope 位置帧）大小与 dtype，与 num_elements 同源 |
| `op`（send/recv） | 与 channel 语义重叠 |

**部署期配置（v4 已采纳）**：`custom_factor`（拓扑 `feature_ctrl.scramble.custom_factor`；未设置回退版本化内置默认常量，公开；运维需要保密时经带外途径注入高熵值）。

**拓扑推导**（两端读同一份共享拓扑各自推导，零传递；**拓扑演进期间整组暂缓**）：

| 因子 | 说明 |
|---|---|
| `ConnectionId` | (edge_id, cloud_id, dp_idx)，queue 与请求均持有 |
| `topology.digest` | 规范形 SHA-256 前 16 hex；**含实例清单，热更新会变**——直接做因子有 in-flight 撕裂风险 |
| `frontend_digest` | 排除实例清单——R7 专为加减节点稳定设计，做版本因子应选它 |
| `hccl_world_size` / `ranks` / `addr` / `ctrl_port` / `data_port` | 与 ConnectionId 同源冗余，无增量区分度 |
| `scene` / `edges_num` / `clouds_num` / `data_plane_comm` | 全局常量，无区分价值 |

**进程随机**（控制面握手/心跳互达，需打通数据面传递，见方案 B）：`session_id`（边进程世代，128-bit）、`boot_id`（云进程世代，64-bit）。

**协议常量**（两端固定，无熵）：`link_version`、`dp_size`、`runner_kind`；模型派生量（hidden size、hash 层数、专家数 K）已被 `num_elements` 聚合。

**不属于因子**：`tensor` / `recv_buffer` / `stage_segments` / `recv_buffer_ready_event`——缓冲区与同步句柄，非两端可推导的标量。

### 7.2 因子安全分级

按"攻击者还原掩码的最低条件"从强到弱：

| 等级 | 因子 | 攻击者需要 | 短板 |
|---|---|---|---|
| **T1 真熵** | `session_id` + `boot_id` | 实时抓取控制面 hello/心跳（不落任何配置文件） | 明文走 ZMQ，抓到即破 |
| **T2 部署期秘密** | `custom_factor`（运维带外注入高熵值时） | 拿到拓扑文件 | 静态不轮换、全局共享、持久落盘；未设置回退默认常量，降为公开可推 |
| **T3 持配置可推身份** | `ConnectionId`、`digest`/`frontend_digest`、ranks、端口、`device_id`、`peer_rank` | 拿到共享拓扑 | 零熵，纯身份；且拓扑演进期间整组暂缓 |
| **T4 流量可推** | `num_elements`、`aux_*`、dtype、模型派生量 | 已知模型 + 观察帧大小 | — |
| **T5 公开协议状态** | `seqno`、`channel`、`op`、`link_version`、`runner_kind`、`scene` | 读代码 + 从 0 枚举 | — |

### 7.3 威胁模型矩阵与方案排序

安全性排序：**v4 = custom_factor + session/boot（已落地）> A（暂缓，按威胁与 v4 各有长短）> 现行 v3 > 裸 3 动态**。

| 威胁 | v4（已落地） | A（暂缓） | 现行 v3 | 裸 3 动态 |
|---|---|---|---|---|
| 只抓数据面的被动观察者 | ✅ 缺 session/boot 世代不可枚举 | ❌ 持拓扑即解 | ⚠️ 看 custom_factor | ❌ 直接可解 |
| 持有拓扑文件的人 | ⚠️ 可得 custom_factor，但缺 session/boot 世代仍不可枚举 | ❌ 秒解 | ❌ custom_factor 就在拓扑里 | ❌ 秒解 |
| 多边多云其他 pair 串通 | ✅ 按进程对隔离 | ✅ 隔离 | ❌ 所有 pair 同 k | ❌ 所有 pair 同 k |
| 重启重放 | ✅ 换代轮换 | ❌ 重放 | ❌ 重放 | ❌ 重放 |
| 已知明文（拿到任一元素明文） | ❌ 16-bit k 当场破 | ❌ 同左 | ❌ 同左 | ❌ 同左 |

最后一行是所有方案共同的**天花板**：逐元素恒定 16-bit `k` 的已知明文脆弱性不因因子选择而改变——这是"传输态混淆"定位的边界；要突破需逐元素位置掺入或加宽 `k`，超出本文范围。

## 8. 结论与建议

约束变化后（拓扑内容演进中），方案取舍从"工程量 vs 安全性"变为"工程量 vs 安全性 **vs 演进免疫性**"：

- **custom_factor**：零配置补上对齐与身份短板（未设置回退版本化默认常量），实现成本最低、无新故障面、拓扑演进免疫；代价是持拓扑者可得（默认值时公开）、全局同 factor（跨 pair 隔离缺口）与不轮换。**方案 P（PSK 密钥文件）废弃**：保密外包给运维纪律的收益抵不过多一个部署物/分发链/轮换动作，且隔离缺口依旧。
- **session/boot（方案 B）**：独自承担跨 pair 隔离与重启轮换，因子不可枚举；代价是传递链 + scrambler 世代注册表 + fail-loud 门禁。
- **方案 A**：暂缓——待拓扑格式稳定后再作为零传递身份加固层，届时净增 ~5 行。

**建议（落地序，v4 已一步到位）**：

1. **v4 已落地**（vllm-data-comm/vllm#177 与 vllm-data-comm/vllm-ascend#98）：因子集 `(custom_factor, session_edge, boot_cloud, channel, seqno, num_elements)`，`device_id` 移除（`extra="forbid"` 挡残留），`_LWD_KDF_DOMAIN` v3 → v4，custom_factor 未设置回退 `_LWD_DEFAULT_CUSTOM_FACTOR`；原"P 先行 v4、B 二期 v5"的分期被一步方案取代——边云锁步升级本就无法避免，分期只推迟隔离与轮换收益；
2. **拓扑格式稳定后**评估方案 A 作为加固层（再 bump）；
3. 共同硬性要求（持续有效）：
   - `_LWD_KDF_DOMAIN` 逐次 bump（v4 → v5 …），因子集/顺序/默认常量任何变更不得复用旧 domain（domain 失配即熔断，比协议版本号更直接）；
   - 边云必须同版本升级——种子失配无内建校验，混跑会静默解出乱码；
   - 已补 UT：custom_factor 未设置回退默认常量、未注册连接 fail-loud（`LwdScramblePeerUnregisteredError`）、跨 pair 种子不同与重启轮换、domain 不匹配 fail-fast。

## 9. 附录：关键代码位置

| 内容 | 位置 |
|---|---|
| 种子推导与 XOR 算子、`_LWD_KDF_DOMAIN`、`_LWD_DEFAULT_CUSTOM_FACTOR` 默认回退、世代注册表（`LwdScramblePeerUnregisteredError`） | `vllm/vllm/distributed/lwd/lwd_payload_scrambler.py` |
| 发送快照加扰 / 接收预投解扰调用点 | `vllm/vllm/distributed/lwd/lwd_transfer_queue.py` |
| 队列按 connection × channel × op 组织、seqno 生命周期 | `vllm/vllm/distributed/lwd/lwd_transfer_queue.py` |
| 传输请求定义（连接三元组随请求携带） | `vllm/vllm/distributed/lwd/lwd_types.py` |
| scrambler 进程级初始化（GPU 边端） | `vllm/vllm/distributed/lwd/lwd_data_plane.py` |
| scrambler 初始化（NPU 边云共用基类） | `vllm-ascend/vllm_ascend/worker/lwd_base_model/lwd_worker_base.py` |
| `feature_ctrl.scramble` 配置定义 | `vllm/vllm/config/lwd/topology.py` |
| 拓扑生成工具 scramble 参数 | `vllm/tools/gen_lwd_topology.py` |
| `session_id` 生成（边引擎实例属性 `self._lwd_session_id`）与 hello/accept 协议 | `vllm/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py`（生成）、`lwd_comm/lwd_control_plane.py`、`lwd_comm/lwd_link_protocol.py`、`lwd_comm/lwd_handshake.py`（协议） |
| `boot_id`（存活 epoch） | `vllm/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py` |
| 全互联场景定义 | `vllm/vllm/config/lwd/topology.py`（`lwd_cluster`） |