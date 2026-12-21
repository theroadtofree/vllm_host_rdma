# LWD 边云载荷加解扰：全动态因子实现方案

> 修订记录：
> - 2026-12-17——v4 定稿：custom_factor + session/boot 六因子一步落地（vllm-data-comm/vllm#177、vllm-ascend#98），世代注册表 + fail-loud 门禁；世代值载体定为引擎实例属性 + 显式接线。
> - 2026-12-18——动态成员 session 对齐锚点修正：边侧注册/心跳重注册改为以"该连接 hello 实际携带的 session"为单一事实源（动态链路即 discovery 每云连接 session），静态路径不变。
> - 2026-12-20——重梳理：按现行实现重组全文，移除方案对比、备选/暂缓方案等历史过程内容；session 双源与对齐规则并入 §3 正文。

## 1. 目标与定位

种子经 BLAKE2b（域分隔 + 字段分隔）压缩为 64-bit seed，取低 16 位 `k` 原地 XOR 进每个 bf16/fp16 元素的位模式；XOR 自逆，加扰与解扰是同一个算子。定位是**传输态混淆，不是加密**（`lwd_payload_scrambler.py` 模块注释明确声明）。

`lwd_cluster` 场景（全互联族，含 N 边 × 1 云、多边多云）下，因子集必须解决三个问题：

1. **跨 pair 隔离**：不同边云对的同向、同序号、同元素数 flight 不得推导出相同种子（同一 `k` 跨 pair 复用 = 任一 pair 被攻破即全部 pair 破）；
2. **重启轮换**：对端重启后 seqno 归零，同参数 flight 不得重放同一 `k`；
3. **拓扑演进免疫**：拓扑内容/格式在演进中，凡依赖拓扑内容推导的因子（ConnectionId、digest、ranks、端口）在稳定前不可靠——轻则种子随拓扑漂移，重则 in-flight 撕裂。

职责分工：

- **`custom_factor`** 承担部署身份与保密上限（拓扑既有配置字段，运维可带外注入高熵值，未设置回退版本化默认常量）——只依赖字段本身，与拓扑内容演进无关；
- **`session_id`（边）+ `boot_id`（云）** 承担跨 pair 隔离与重启轮换——进程世代随机，同样与拓扑内容无关；
- `channel` / `seqno` / `num_elements` 保持动态因子（协议状态，提供帧级区分）。

## 2. v4 因子集

因子集：`(custom_factor, session_edge, boot_cloud, channel, seqno, num_elements)`，BLAKE2b 域分隔常量 `_LWD_KDF_DOMAIN = b"vllm-ascend/payload-scramble/v4"`。

| 因子 | 两端可知性 | 身份粒度 | 不可预测性 | 重启行为 |
|---|---|---|---|---|
| `custom_factor` | 两端读同一拓扑；未设置时双方回退同一内置默认常量 | **部署级**（全局共享） | 运维注入高熵值则高；未设置回退默认常量，公开可推 | 不变（改值需边云锁步重启） |
| `session_edge`（边） | hello/accept 互达 | **边进程世代** | 128-bit 随机 | 换新（自动轮换） |
| `boot_cloud`（云） | 心跳下发 | **云进程世代** | 64-bit 随机 | 换新（自动轮换） |
| `channel` | 协议固定（`lwd_up`/`lwd_down`） | 方向常量 | 可枚举 | 不变 |
| `seqno` | lockstep FIFO | 每连接独立计数 | 可枚举 | 归零（重放风险由 session/boot 补） |
| `num_elements` | 协议要求精确一致 | 模型+batch 决定 | 可推算 | 随 batch 变化 |

`session_id` 由边引擎 `__init__` 抽取（`uuid.uuid4().hex`，挂实例属性 `_lwd_session_id`）；`boot_id` 由云引擎抽取（`uuid.uuid4().hex[:16]`，存活 epoch，变化即"云重启"判定）。

### 2.1 custom_factor 细则

1. **默认常量公开且版本化**：未设置（None/空/空白）回退 `_LWD_DEFAULT_CUSTOM_FACTOR = "lwd-dft01"`（`lwd_payload_scrambler.py:95`），两端回退值相同，**零配置开启**；换默认值必须 bump `_LWD_KDF_DOMAIN`，边云锁步轮换。默认值不承担保密，贡献的是部署身份与零配置对齐兜底。
2. **需要保密的部署带外注入**：运维可经挂载文件等带外途径注入高熵值（不进 git；读入沿用 `utf-8-sig` + `strip()` 约定，BOM 不属空白，带 BOM 两端即失配）。字段在拓扑 YAML 里，**持拓扑者可得**——保密上限在拓扑文件与注入值的分发纪律，不在代码。
3. **不哈希**：KDF 内部还有 BLAKE2b，因子只需确定性字符串；构造时经 `_lwd_canonical_str` 规范化（`lwd_payload_scrambler.py:110`）。
4. **熵量不是瓶颈**：种子最终只取 16-bit `k`，任何 ≥16 bit 真秘密即饱和方案上限。

### 2.2 安全定位边界

逐元素恒定 16-bit `k` 的已知明文脆弱性是所有因子选择共同的天花板——拿到任一元素明文即当场破 `k`。这是"传输态混淆"定位的边界；要突破需逐元素位置掺入或加宽 `k`，超出本文范围。`device_id`（v3 静态因子）已移除，`LwdScramble` 配 `extra="forbid"`（`topology.py:266`），残留即解析报错。

## 3. 世代注册架构

### 3.1 scrambler：进程级单例 + 按连接世代注册表

进程级单例保留，构造只绑定 `custom_factor`；session/boot 经**按连接世代注册表**写入（connection → (session, boot) 映射 + 锁保护）：

- `register_peer` 重复注册同 pair 幂等静默；pair 变化即轮换并打 INFO（`lwd_payload_scrambler.py:313`）；
- `seed_for` 对未注册连接抛 `LwdScramblePeerUnregisteredError`——**fail-loud 门禁**：种子失配没有内建校验（bf16 无 CRC），未注册连接的 flight 直接抛错，把"静默乱码"的最大风险面转为响亮失败；wakeup ordering 保证注册先于该连接任何 flight。

### 3.2 session 的两个来源与对齐锚点（核心规则）

边侧存在**两个不同的 session uuid**，各有职责，不能混用：

| | 引擎世代 `_lwd_session_id` | 每云连接 session |
|---|---|---|
| 生成点 | 边引擎 `__init__`（`lwd_edge_engine.py:151`，`uuid.uuid4().hex`） | discovery 层按 cloud_name 缓存生成（`lwd_discovery.py:317`） |
| 所在进程 | EngineCore | 边 API server（discovery 服务） |
| 范围 | 一个引擎进程一个 | 一个（边进程 × 云）一个 |
| 职责 | 边重启轮换种子；**静态链路** hello 携带 | 云侧 PREPARE/ADOPT 状态机幂等 key、同名边重启排水/替换判定、ZMQ DEALER identity；**动态链路** hello 携带 |

**对齐锚点规则：scrambler 注册的 session 必须且只能是"该连接 hello 实际携带的值"。** 云端从 hello 读、边端 peer-up 记录同一值，心跳重注册只重放记录值：

- **云侧**：`on_hello` 从 hello 读 session 注册（`lwd_control_plane.py` `_register_peer`）；
- **边侧 plane**：accept settle 时注册 `handshake.hello.session_id`（即该连接自己发出去的值，`_register_settled_peers`）；
- **边侧引擎**：peer-up 时把该连接 session 记入 `_lwd_connection_sessions`（`lwd_edge_engine.py:165`），心跳每拍重放记录值（`.get` 兜底回落引擎属性，保持静态路径旧行为）。

静态链路 hello 携带 spec 里的 `session_id`（=引擎属性），动态链路携带 `registration.session_id`（=每云连接 session，云侧 prepare/adopt 匹配所必需、跨进程拿不到引擎属性，故不可替换回引擎属性）——静态链路两值恰好相等，行为不变；动态链路两端都认 hello 上那个值，种子必然一致。

**教训（2026-12-18 已修复的接线缺陷）**：动态链路接入后 hello 换携带每云连接 session，但边侧注册/心跳仍读引擎属性——两边注册到不同 `session_edge`，种子必然失配且 fail-loud 门禁不覆盖（两侧都"注册成功"，只是值不同），动态部署开加扰即全量乱码。任何新增注册路径都要重放 hello 携带值，而不是就近读引擎属性。

### 3.3 传递路径

世代值经**显式接线**流动（`LwdConfig` 不携带 session/boot，避免 frozen 盖章；spec 是 engine→plane 的唯一载体）：

engine `__init__` 一次抽取（边 `self._lwd_session_id`、云 `self._lwd_boot_id`）→ `_lwd_assemble` 把属性传给 `_lwd_start_control_plane(generation=...)` → `lwd_create_control_plane` 的必填关键字参数进 spec（边 `session_id` / 云 `boot_id`）→ hello/accept 上线；边心跳每拍重注册重放 peer-up 记录的该连接 session，云 hint 盖章读 `on_peer_up` 注册的世代对（wire 上边的 session + spec 里云的 boot 汇合）。TP worker 进程（vllm-ascend 侧）经 early-recv hint 盖入 (session, boot) 世代对照 hint 注册。

```mermaid
flowchart LR
    subgraph E["边端引擎进程"]
        SE["session_id = uuid4().hex"]
    end
    subgraph C["云端引擎进程"]
        BC["boot_id = uuid4().hex[:16]"]
    end
    SE -->|"hello 携带(静态=引擎属性<br/>动态=每云连接 session)"| HA["握手对齐世代对<br/>(wire 上的 session + boot)"]
    BC -->|"心跳下发"| HA
    HA -->|"on_peer_up:<br/>lwd_register_scramble_peer"| RG["scrambler 世代注册表<br/>connection → (session, boot)"]
    SE -.->|"边心跳每拍重放 peer-up<br/>记录的连接 session<br/>(云重启后的轮换路径)"| RG
    RG --> KA["BLAKE2b → k"]
```

## 4. 世代因子生命周期

| 阶段 | 机制 |
|---|---|
| 诞生 | 边/云引擎 `__init__` 各抽一次 uuid，挂实例属性，进程一生不可变；动态链路的连接 session 由 discovery 层在 PREPARE 时生成、按 (边进程 × 云) 缓存复用，换引擎进程才轮换 |
| 上线 | hello / accept（`lwd_link_protocol.py`、`lwd_handshake.py`）+ 云心跳下发；hello 携带连接 session（静态=spec.session_id，动态=registration.session_id，`lwd_control_plane.py` `_open_pending_link`/`_pending_hello`） |
| 注册 | 双方 `on_peer_up`：边 `lwd_edge_engine.py:524`（同时把该连接 session 记入 `_lwd_connection_sessions`）、云 `lwd_cloud_engine.py:441`；边端 plane 注册 `handshake.hello.session_id`；边心跳每拍重放记录值 `lwd_edge_engine.py:558` |
| 轮换 | `register_peer` 检测到 pair 变化即换新并打 INFO（`lwd_payload_scrambler.py:313`）；边重启→云按新 session 重注册（幂等接口天然支持）；云重启→boot_id 换新，边心跳捕获轮换 |

## 5. 对齐性论证与门禁

- 边端知道：该连接 hello 携带的 `session_id`（静态=引擎属性；动态=每云连接 session，peer-up 时记录）+ 对端云的 `boot_id`（accept/心跳携带）；
- 云端知道：对端边的 `session_id`（hello 携带、accept 回显校验）+ 自己的 `boot_id`（本地生成）；
- 逻辑上两端对齐成立，**前提是握手结果传到数据面 worker**（hint/注册回调通道，§3.3）。

门禁覆盖面：未注册连接 fail-loud（`LwdScramblePeerUnregisteredError`）；**已注册但值不同**不在门禁内——由 §3.2 的单一锚点规则保证（对齐锚点错了就会"两侧都注册成功"然后静默乱码，这正是已修复缺陷的形态）。UT 已覆盖：custom_factor 未设置回退默认常量、空串选默认、未注册连接 fail-loud、跨 pair 种子不同、重启轮换、domain 不匹配 fail-fast、动态链路 hello 携带 registration session、边引擎记录并重放连接 session。

## 6. 工程决策记录

1. **`_LWD_KDF_DOMAIN` 逐次 bump**：因子集/顺序/规范化/默认常量任何变更不得复用旧 domain（domain 失配即熔断，比协议版本号更直接）；换默认 custom_factor 值同样须 bump。
2. **边云必须同版本升级**：种子失配无内建校验，混跑会静默解出乱码。
3. **宽度 nit 保留**：边 session 32 hex / 云 boot 16 hex——两值只做相等比较，宽度是历史遗产，代码注释已注明。
4. **ConnectionId 因子暂缓**：连接三元组随 `LwdTransferRequest` 显式携带、零传递成本，但拓扑演进期间不可靠；待格式稳定后作为身份加固层再加（届时 KDF 掺一个字段 + domain bump 即可）。
5. **PSK 密钥文件方案废弃**：保密外包给运维纪律的收益抵不过多一个部署物/分发链/轮换动作，且隔离缺口依旧——custom_factor 已覆盖其定位。
6. **部署**：`feature_ctrl.scramble`（`enable` + `custom_factor`，`topology.py`），拓扑生成工具 `gen_lwd_topology.py` 同步；运维示例见 `vllm-ascend/docs/cloud-edge/quick_start.md`。

## 7. 附录：关键代码位置

| 内容 | 位置 |
|---|---|
| 种子推导与 XOR 算子、`_LWD_KDF_DOMAIN`、默认回退、世代注册表（`LwdScramblePeerUnregisteredError`） | `vllm/vllm/distributed/lwd/lwd_payload_scrambler.py` |
| 加扰/解扰调用点、队列按 connection × channel × op 组织、seqno 生命周期 | `vllm/vllm/distributed/lwd/lwd_transfer_queue.py` |
| 传输请求定义（连接三元组随请求携带） | `vllm/vllm/distributed/lwd/lwd_types.py` |
| scrambler 进程级初始化（GPU 边端） | `vllm/vllm/distributed/lwd/lwd_data_plane.py` |
| scrambler 初始化（NPU 边云共用基类） | `vllm-ascend/vllm_ascend/worker/lwd_base_model/lwd_worker_base.py` |
| `feature_ctrl.scramble` 配置定义、全互联场景 | `vllm/vllm/config/lwd/topology.py` |
| 拓扑生成工具 scramble 参数 | `vllm/tools/gen_lwd_topology.py` |
| `session_id` 生成（`_lwd_session_id`）、per-connection session 表（`_lwd_connection_sessions`）、心跳重放注册 | `vllm/vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py` |
| 动态链路每云连接 session 生成（`self._sessions.setdefault`） | `vllm/vllm/v1/lwd_control/lwd_dynamic_membership/lwd_discovery.py` |
| hello 携带 session 的选取（`registration.session_id if ... else self._session_id`）、settle 时注册 `handshake.hello.session_id` | `vllm/vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py` |
| `boot_id` 生成（存活 epoch）、云侧从 hello 注册 | `vllm/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py` |
| hello/accept 协议 | `vllm/vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py`、`lwd_handshake.py` |
| 动态成员 PREPARE/ADOPT 会话状态机（连接 session 的消费方） | `vllm/vllm/v1/lwd_control/lwd_dynamic_membership/`（详见 `lwd_dynamic_membership_no_coordinator.md`） |
