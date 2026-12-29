# LWD Mixed Structured Output

## 1. 范围与目标

本文记录 `feature_ctrl.mixed_structured_output` 的 LWD 实现。社区统一使用
**structured outputs** 表述该功能；本文中的约束解码指它的执行机制。

边持有原始 prompt、原生 tokenizer 和混合词表的可信映射，负责请求级 grammar
编译；云只接收 embeddings 和序列化 grammar，不知道原始 prompt。云使用魔改的
xgrammar 或 LLGuidance 后端对混合 token id 施加 mask，边通过现有 DOWN 的 hidden
states 和有符号重放编码恢复云选中的 token。普通请求仍传 raw-logits rank；受约束位置
传合法 token 集合内的序号。生产链路不传 token id，UP/DOWN 数据面消息类型不变。

实现覆盖 `lwd_cluster`、`edge_share`、静态/动态成员、有/无网关以及 runner V1/V2。
默认关闭；关闭时沿用原生模型、tokenizer、词表和 structured outputs 流程。

## 2. 离线产物与部署位置

`mixed-tokenizer` 预生成的 deployment 至少包含运行时混合 tokenizer、可信字节映射和
grammar profile。LWD 使用的目录布局为：

```text
<model_path>/mixed-tokenizer/
├── runtime/mixed_tokenizer.json
├── trusted/byte_permutation.json
└── tokenizer/
    ├── deployment.json
    ├── mixed_tokenizer.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── grammar_profile.json
```

| 内容 | 边 | 云 | 用途 |
| --- | --- | --- | --- |
| 原始模型 tokenizer | `model_config.tokenizer` 指向原目录 | 不需要原始文本 tokenizer | 边处理 prompt 和编译请求 |
| `runtime/mixed_tokenizer.json` | 从模型目录下的固定位置加载 | 包含在云 deployment 内 | 混合 token 运行时元数据 |
| `trusted/byte_permutation.json` | 仅边加载 | 不下发到云 | 将可信约束编译为混合词表产物 |
| `tokenizer/` deployment | 校验 profile，并构造请求级 replay matcher | 启动时自动设为 `model_config.tokenizer` | 两端从同一 handle 构造确定性的 grammar 状态 |
| 请求级 `mgram_*`/`lgram_*` | 边按需编译 | 经控制面接收、按内容寻址缓存 | 云反序列化并执行 grammar |

两端启动时按角色检查上述固定目录：边需要全部文件，云只需要 `tokenizer/` 下的文件。
目录或文件缺失时拒绝启动，错误列出固定根目录和全部缺失文件。两端随后校验 deployment
manifest、`grammar_profile.json` 的摘要及 profile id。
边的产物写到 `VLLM_CACHE_ROOT/lwd_mixed_structured_output/<profile_id>/edge`；云缓存
位于同一缓存根目录下的 `<profile_id>/cloud`，请求级动态产物不写入模型目录。

native tokenizer 资产在 artifact 的 `source` 中保存 `model_id`、内容 revision 和逐文件
SHA-256。边初始化 planner 时据此恢复 `NativeSourceOptions`，逐个尝试合法的 added-token
policy，并只接受能完整复现该 source identity 的选项；legacy/profile 资产继续走原有加载
路径。这样不会回退到固定 legacy 文件清单，也不会把 `tokenizer.json` 错当成唯一 source
身份。`mixed-tokenizer` 的 `grammar_build profile/grammar` CLI 同样接受
`--tokenizer-kind`、`--added-policy` 等 native 选项。

guidance 编译要求安装 `vllm-data-comm/llguidance`（验证基线为 `44b3822`，包版本
1.9.1）构建的 wheel，其中包含 `LLParserLimits.max_direct_tail_states` 和
`max_direct_tail_depth`。PyPI 1.7.6、1.11.0 均不提供这些 API；当前公共 PyPI 版本约束
不能替代该 fork。部署侧需要提供并分发该私有 wheel，不能仅安装公共包后运行 guidance。

目标 vLLM 自带 `structural_tag.py` 和 `minimax_m3_structural_tag.py`，原生与 mixed
guidance 共用现代 AST 的 grammar 序列化器；legacy `triggers`/`structures` 仍走原有分支。
当前版本的 `SamplingParams.structural_tag` 是 JSON 字符串，请求体不能直接传对象。
legacy structural tag 的 `required_structure=true` 将 `start: (tag_0)* tag_end` 改为
`start: tag_0 tag_end`，要求至少出现一次完整 tag，同时仍允许 tag 前的自由文本；默认
optional 语义继续允许零次 trigger。因此 optional 请求中模型没有输出 trigger 不代表约束
失效，端到端验证应使用 required 语义并检查合法 tag、错误 schema 和错误闭合。

## 3. 配置

在既有 LWD YAML 中增加：

```yaml
feature_ctrl:
  mixed_structured_output: true
```

只需显式配置开关。产物固定从 `<model_path>/mixed-tokenizer` 加载，不提供路径配置项。
其他参数的默认值如下：

| 字段 | 默认值 | 约束 |
| --- | --- | --- |
| `mixed_structured_output` | `false` | 严格布尔值；控制两端能力和原生/mixed 请求路径 |
| `mixed_grammar_wait_timeout_s` | `60.0` | 严格浮点数，范围为 `(0, 300]`；约束边侧编译、上传后 remote grammar 等待及云 grammar 初始化等待，各阶段分别计时 |
| `mixed_max_artifact_bytes` | `33554432` | 可选严格整数，范围为 1 字节至 64 MiB；两端使用同一上传/接收上限 |

边编译 JSON grammar 时，请求级和服务端 `structured_outputs_config` 中的
`disable_any_whitespace` 任一为 true 即使用 compact JSON，因此引擎级配置能直接作用于
mixed planner。

`structured_outputs_config.backend` 保持原生配置，可取 `auto`、`xgrammar` 或
`guidance`。显式后端在两端不一致时请求失败；`auto` 允许每个云 DP 独立锁到不同后端，
所以部署可以出现 guidance-only DP，也可以让不同 DP 分别使用两个后端。

建链握手携带 `mixed_structured_output` 能力。边开、云关会拒绝建链；云开、边关可以建链，
体现云能力大于等于边。云开、边关时可以运行普通请求；该边若需要 structured outputs，
必须开启 mixed 以生成云可执行的 handle。显式后端是否匹配由请求入口校验，不扩展握手
字段。profile 是否一致由该连接的 CloudParams 校验，因为只有 mixed 请求需要该约束。

两端都关闭功能时，新增字段不进入业务路径，普通 structured outputs 仍通过原有 JSON envelope
传输，并由云的原生 tokenizer 和后端处理。

## 4. DP 后端选择与锁

运行时唯一锁状态是云 DP 的 `StructuredOutputManager.backend_name`，与集中式原生行为一致；
显式 `structured_outputs_config.backend` 提供首次请求前即可知的有效后端，不另设锁。
不按整个云实例建立第二把锁，也不在边建立全局锁。

- 云未锁：边按原生 auto 或显式配置编译，云第一个成功初始化的 structured request
  锁定该 DP 的后端。
- 云已锁：边按该连接记忆的 `structured_output_locked_backend` 编译对应 handle。
- 并发竞争：多个边同时选择不同后端时，先到并成功初始化者获胜；另一个请求直接失败，
  错误包含 `locked_backend`，不重试、不切换云、不做跨边锁定协商。
- 新 peer 注册或重新注册时，云随一次 CloudParams 通知当时的有效后端：显式配置立即
  返回 `xgrammar`/`guidance`，`auto` 未锁时返回空，已锁时返回当前锁。同一 peer 的
  重试 HELLO 不重复发送。
- `auto` 首个请求形成 DP 锁后，云在既有 engine poll 中向每个已注册 peer 各补发一次
  CloudParams；同一锁状态不重复广播。锁形成后才注册的 peer 直接取得当前锁，不会再收到
  一次重复补发。补发消息的 `structured_output_lock_update=true`，边只更新该连接的后端，
  不清空已知 handle 或在途上传；注册快照保持 false，仍执行重连清理。
- 云处理 `backend_locked` 错误时，边只更新该 `LwdConnectionId` 的记忆，供后续请求使用。

## 5. 网关与无网关路由

### 有网关

网关沿用现有 `cloud_id + engine_index` 返回值，边将其解析为完整
`LwdConnectionId(edge_id, cloud_id, dp_idx)`。mixed 不改网关 API，也不新增选云字段。

网关指定的 DP 与已知后端、profile 或协议不兼容时，边在编译和上传前拒绝当前请求，
不把请求发给云。边尚未收到锁状态不代表云一定未锁；若云实际状态已变化，云按请求级
失败处理。

### 无网关

既有调度器选择候选云 DP 时增加请求级兼容性过滤：过滤协议/profile 不匹配及显式后端
与已知锁冲突的连接，再执行原生 preferred/round-robin 选择。无兼容连接时直接失败，
请求级错误同时携带每个被过滤连接的协议/profile/后端原因（包括 `locked_backend`），
不再只返回笼统的 `no compatible cloud connection`。
路由固定后，请求、artifact、RangeNotify、abort 和结果都沿用同一连接；发送后不 failover。

`edge_share` 继续由 `_lwd_edge_id_of()` 区分逻辑边；兼容性状态按完整连接保存，不把
不同边到同一云 DP 的状态混成路由字段。

## 6. 消息与传输

只新增两类业务消息，复用现有 ZMQ control plane、IO 线程、engine input queue 和
engine-thread sender；不新增处理线程。

| 消息/字段 | 方向 | 内容 | 必要性 |
| --- | --- | --- | --- |
| `LwdLinkHello/LwdLinkAccept.mixed_structured_output` | 双向握手 | 布尔能力 | 建链时拒绝边开云关 |
| `LwdCloudParamsNotify.structured_output_protocol` | 云→边 | `mixed-grammar-handle-v1` | 请求格式和有符号重放编码能力协商 |
| `structured_output_locked_backend` | 云→边 | 注册快照或 auto 首次锁后的 DP 锁 | 边请求级跟随后端 |
| `structured_output_lock_update` | 云→边 | 默认 false；仅锁补发为 true | 区分锁更新与重连，避免清空在途上传 |
| `mixed_profile_id` | 云→边 | deployment profile id | 防止不同混合词表混用 |
| `grammar_profile_sha256` | 云→边 | grammar profile 摘要 | 校验编译选项和产物约定 |
| `LwdRequestNotify.structured_outputs` | 边→云 | 原生 envelope 或 raw handle | 复用现有请求字段，无冗余副本 |
| `LwdGrammarChunkNotify` | 边→云 | `handle,index,total_bytes,data,request_id,prefix_nonce` | 仅冷 artifact 的有序可靠上传；请求身份隔离重组并用于失败返回 |
| `LwdGrammarStatusNotify` | 云→边 | 请求 id、nonce、错误、锁 | 放行 grammar 或失败当前请求 |

handle 严格为 `mgram_<64位小写SHA-256>` 或 `lgram_<64位小写SHA-256>`，分别表示
xgrammar 和 guidance。边编译后和云重组后共用同一个校验器，按 handle 对应的后端分流：

- `mgram` 文件是 `{"payload": ..., "sha256": ...}` envelope；handle 和 envelope 中的摘要
  都对应 canonical JSON payload，而不是 envelope 文件整体的自哈希。校验器同时核对
  handle、envelope 声明和真实 payload 摘要。
- `lgram` 文件是 LLGuidance prepared 文档，handle 摘要是原始文件字节的 SHA-256。
  接收时校验文件字节与 handle；prepared schema、binding 和内部 payload 摘要继续由
  `lgram_runtime` 在加载时严格校验。

raw handle 不使用 JSON 包装，不额外传 `backend`；后端、cache key 和完整性
校验都来自 handle。

现有 msgspec 固定字段负责协议语义，`extra` 只保留扩展点；当前 mixed 控制消息没有把
必需语义藏在动态字段里。`structured_output_lock_update` 默认 false，未携带该字段的旧云
注册快照仍按重连处理。原生版本校验和 capability fence 继续负责跨版本拒绝。老版本
无法识别新增 tagged message 时按未知消息处理，不尝试降级成另一条 mixed 协议；关闭
mixed 的既有部署不需要发送这些消息。

## 7. 请求时序

```mermaid
sequenceDiagram
    participant G as Gateway (optional)
    participant E as Edge Engine
    participant C as Cloud DP Engine
    participant B as StructuredOutputManager

    C->>E: CloudParams(protocol, profile, lock snapshot) on peer registration
    E->>G: Existing activation/probe, if gateway enabled
    G-->>E: Existing cloud_id + engine_index
    E->>E: Validate/filter route; compile trusted grammar to handle + bytes
    E->>E: Compile and bind a request-local replay matcher from the same handle
    alt Artifact is not known on this connection
        loop Bounded, fair chunk pump with sender backpressure
            E->>C: LwdGrammarChunkNotify
        end
    end
    E->>C: Existing LwdRequestNotify(structured_outputs=raw handle)
    C->>C: Reassemble by request, validate artifact digest, atomic publish and request pin
    C->>B: Native grammar_init(serialized handle)
    opt auto changes an unlocked DP to its first backend
        C-->>E: CloudParams(lock update), once per registered edge
    end
    alt DP backend conflict, missing handle or compile failure
        C-->>E: GrammarStatus(error_code, locked_backend, error)
        E->>E: Fail only this request
    else Grammar is ready
        C-->>E: GrammarStatus(ready)
        E->>C: Existing RangeNotify + embedding UP traffic
        loop Cloud decode and edge replay
            C->>B: Fill grammar mask without modifying rank raw logits
            C->>C: Encode raw rank for full rows or signed allowed-set ordinal
            C-->>E: Existing DOWN hidden states / C2E replay codes
            E->>B: Recreate the request-local mask and advance accepted tokens
            E->>E: Resolve the allowed-set ordinal without transmitting token ids
        end
    end
```

所有 chunk 入队后才发送 RequestNotify。chunk pump 有每步预算并在请求间公平轮转；
发送队列背压只暂停当前进度。RequestNotify 自身遇到背压时只重试 RequestNotify，
不重复发送已经完成的 chunks。

边侧编译在可终止的常驻 `spawn` worker 中执行，EngineCore 不直接调用可能卡死的 Rust
`prepare_grammar()`。worker 按需启动，复用可信 tokenizer 上下文和两个后端的进程内编译器；
普通编译异常返回请求级错误后仍可服务后续编译，超时或管道故障则杀死 worker，下次按需重建。
边引擎 shutdown 会关闭 worker。`mixed_grammar_wait_timeout_s` 默认 60 秒，是编译总 deadline，
auto 的候选后端共享该预算；失败或超时结果不发布缓存，热缓存不经过 worker。
LLGuidance 自身的 direct/nested forced-suffix BFS 也必须执行
`max_direct_tail_states`：此前含 `%json` 的 structural grammar 会绕过普通 grammar 的
256-state 出口，现在超过上限直接返回 preparation error，不能发布部分 lgram。可终止 worker 是
最后的引擎保护，不能替代编译器内部的有界状态搜索。

同一连接首次看到 handle 时上传 raw bytes；之后命中边侧 `(connection, handle)` 记忆时
只发送 handle。没有压缩/解压阶段，冷请求的代价是实际 artifact 大小和分片开销，热请求
增加的是定长 handle 及一次 ready/error 状态消息。具体模型和后端的冷产物大小及网络
耗时必须在目标环境测量，不在本文给出未实测的性能结论。

## 8. 云端加载与混合 batch

云收到 chunk 后只投现有 input queue；engine 线程校验 handle、要求 chunk 连续，并按后端
校验 artifact 摘要，通过临时文件、`fsync` 和 `os.replace` 原子发布。重组状态以
`(connection, handle, request_id, prefix_nonce)` 为 key，同一连接上同 schema 的并发冷请求
拥有独立缓冲区，完整上传仍幂等发布同一内容寻址文件；在途内存限额覆盖所有并发重组。
非法 chunk 被丢弃并记录，同时通过 `LwdGrammarStatusNotify` 返回该 chunk 携带的请求 id 和
nonce；不调用全局 `_lwd_fail()`。旧发送端未携带请求 id 时只记录 chunk 错误，后续
RequestNotify 仍通过 `missing_handle` 等请求状态结束，不新增兼容消息或重传流程。

RequestNotify 到达后按连接和请求 pin artifact，重建只含
`serialized_grammar_handle` 的 `StructuredOutputsParams`，然后进入原生
`StructuredOutputManager.grammar_init()`。后端只接受与自身匹配的 handle；编译可用
线程或 mixed-tokenizer 进程隔离实现。Future 完成和 `poll_ready()` 后才返回 ready。

调度器对每条请求独立检查 remote grammar 状态。未 ready 的 mixed 请求停留在
`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`，普通请求和已 ready 请求继续组成原有 batch；
不存在整批等待某一 grammar 的全局闸门。native GrammarOutput 只包含本步需要 mask 的
请求，其他请求使用完整 mask。超时、abort、请求结束都会取消本地 Future/晚到结果并
释放云 pin；晚到或 nonce 不匹配的 ready/error 不再改变请求状态。

V1 使用 `apply_grammar_bitmask()` 返回的、已经与 logits 行对齐的 bitmask；Ascend V1 在 CPU
应用 mask，DOWN 汇总入口再将它移到 logits 所在设备。通用 V2 使用
`StructuredOutputsWorker` 中本步实际应用的 compact device bitmask，并按
`mask_stride` 映射 speculative 位置。通用 V2 和 Ascend V2 的结构化 step 在 mask 前复制
raw logits，使原位 bitmask 不污染 raw-rank 重放；普通 step 不增加这次复制。Ascend 不另建
共享后端锁，直接复用主线 manager 的 per-DP 状态。

## 9. 缓存、失败与版本边界

云 artifact 默认限制：单文件 32 MiB、在途重组 64 MiB、未 pin LRU cache 256 MiB。
`feature_ctrl.mixed_max_artifact_bytes` 可将单文件上限调至最高 64 MiB；默认在途重组
上限取 `max(32 MiB, 2 × 单文件上限)`，cache 上限取 `max(256 MiB, 单文件上限)`。
边在上传前检查同一上限并返回 `too_large`，无 schema 的 `json_object` 若超过默认值，
需在边云同时调大该字段。正在服务请求的 pin 不参与淘汰；release/连接清理后允许淘汰。
连接重新注册会清除边侧该连接的已知 handle，云侧也清理对应连接的重组和 pin 状态。

云重启或 cache 淘汰后收到未知 handle，返回 `missing_handle` 并失败当前请求，不触发
边重传。显式/锁定后端冲突返回 `backend_mismatch` 或 `backend_locked`，摘要或结构错误
返回 `invalid_artifact`，超限返回 `too_large`，编译异常返回 `compile_error`。边收到
error status 后 abort 对应请求，并通过既有 `FinishReason.ERROR` 输出发送原因；本地
planner 拒绝也进入同一请求级错误输出。上述错误只清理对应请求，不终止其他请求或整个
云 DP；既有传输、认证和引擎不变量错误仍按原有范围处理。

边引擎在 planner 初始化等早期装配阶段失败时，probe manager 可能尚未构造。`shutdown()`
仅在 manager 存在时清理，保留原始 `FileNotFoundError`、`ImportError` 等异常，避免二次
`AttributeError` 掩盖真正的启动原因。

## 10. 重放一致性与验证边界

边云一致性的必要条件是：相同混合 profile 和 grammar 字节、与 handle 一致的后端、
相同 EOS/stop 和 reasoning 状态、相同调度/rollback 语义，以及不被 mask 修改的原始
logits。grammar 只在云侧约束采样；边侧 matcher 只重建合法集合并同步已接受 token，
不进行第二次采样。

黄区已在 `8e2e48a635`、无 shim 条件下验证 B1-B9 修复：xgrammar/guidance 的 c1-c7、
两种后端流式、同 schema 冷启动并发、同机/跨机多边复用 artifact、锁隔离以及 xgrammar
`structural_tag`。普通请求和 thinking + JSON 也已通过。这些结果覆盖单 DP、UCX UCP over
TCP、`lwd_cluster` 动态成员场景，不能外推到其他数据面或多 DP。

Windows CPU 单元测试覆盖配置、握手、消息编解码、显式后端注册可见、auto 首次锁的多 peer
单次补发、锁更新与在途上传并存、DP 锁、两种 artifact 摘要校验、同 schema 并发冷上传的
请求级隔离、编译/上传、ready/error、路由失败原因和生命周期。另有 legacy/现代 AST 的
guidance `structural_tag` 序列化、早期装配失败保留原始异常，以及编译 worker 的进程复用、
超时终止、后续恢复和 shutdown 回收测试。

### B10-B12 本轮结论

- **B11 已定位并修复编译器根因。** 修复前真实 GNU 测试在 `prepare_grammar()` 超过 30 秒；
  修复后同一 structural JSON 用例及完整 `prepare_grammar()` 回归均快速返回明确的状态上限
  错误。边侧可终止的常驻编译 worker 是额外保护，不用超时跳过 grammar 或发布不完整 artifact。
- **B10 已明确 trigger 语义。** required structural tag 的 Rust 回归同时验证合法 tag、
  合法自由前缀、required 下无 trigger 拒绝、optional 下无 trigger 接受、错误 schema 和错误
  闭合拒绝。黄区原有 optional payload 仍需复验模型行为，但不能把“没有触发”直接判为后端
  错误。
- **B12 根因已定位，离散重放已实现，真机修复效果待复验。** 黄区 trace 证明云侧 sampled
  token 合法、边侧 replayed token 不同，而两侧 raw rank 相同。失败点多位于 248320 词表的
  20 万名以后：边云分别执行 LM head 时，深尾部相近 logit 的浮点排序可能交换，边侧按同一
  raw rank 便取到另一个 token。这解释了 `gен`、合法前缀后接任意文本，以及问题与后端无关。

### 有符号合法集合序号协议

复用 `LwdC2eNotify.top_id_ths` 的 int32 元素，不新增 DOWN tensor 或 token id 字段：

- 非负数保持原义，是选中 token 在未 mask logits 中按“logit 降序、token id 升序”的 raw
  rank。普通请求、thinking 自由生成段和真正的 full-mask 行继续使用该模式。
- 负数编码 `-ordinal-1`。`ordinal` 是选中 token 在当前 grammar 允许集合中的下标，集合按
  token id 升序。比如允许集合为 `[68, 70, 77, 265]`，云选中 `77`，其 ordinal 为 2，线上
  编码为 -3；边从本地同一 mask 得到该集合并恢复 `allowed[2] == 77`。该结果不依赖边云
  浮点 logit 或排序是否一致。
- rejected speculative slot (`selected_id == -1`) 仍发送 raw rank 0，不推进 matcher。
- full mask 必须走 raw rank；带 implicit reasoning-end 屏蔽的 mask 不是 full mask，必须走
  ordinal。云发现选中 token 不在允许集合时发送 `INT32_MIN`，边将其作为明确错误处理。

边在 planner 编译成功后，立即从同一 `mgram_*`/`lgram_*` handle 创建请求级 replay
matcher；创建失败则在上传前拒绝请求。边主引擎继续使用原生 HF tokenizer 和原生
`--reasoning-parser qwen3`；`LwdMixedReplay` 仅在传给 replay 后端的配置副本中映射为
`mixed_qwen3`，不修改主引擎配置，也不放宽云侧或集中式后端的 parser 校验。
每个 DOWN token 先由当前 matcher 生成单行 mask，
再解 raw rank 或 ordinal，随后经原生 `accept_tokens()` 同步 grammar 和 reasoning 状态。
worker 对负编码只返回占位值，不允许它成为 Python 负索引；scheduler 在交付前完成恢复。

MTP 下 `top_id_ths` 保留 `1 + num_speculative_tokens` 的完整草稿行宽，而 worker 恢复的
sampled tokens 只包含已接受前缀。scheduler 以 `num_accepted_tokens` 为准，仅回放该前缀并
忽略未接受草稿的 codes；缺失 accepted 元数据时按 recovered token 数兼容处理。raw token
数与 accepted 数不一致或 codes 少于 accepted 数仍是协议错误，记录 request_id 和三类计数后
以 `replay_error` 失败当前请求，不能通过无校验截断掩盖。该处理位于公共 edge scheduler，
V1/V2 model runner 共用。

非法编码、ordinal 越界、raw/full 模式冲突、缺 matcher 或本地 grammar 拒绝都会让当前请求
以 `FinishReason.ERROR` 和 `replay_error` 结束，保留已经验证的合法前缀，不交付占位 token，
也不影响同 batch 的其他请求。finish、abort、远端编译失败和 stale generation 清理都会关闭
对应 matcher。

调试阶段协议保持 `mixed-grammar-handle-v1`，有符号重放编码属于当前调试协议的一部分。
功能关闭时不进入该协议，原生 raw-rank 路径不变。

确定性 CPU 回归覆盖序号编解码、深尾部 logit 交换、full mask、非法选中、rejected slot、
V1/V2 行映射、普通/约束混合 batch、连续 matcher 推进、thinking 状态转换、非法编码的请求级
失败、stale nonce 和 matcher 生命周期。它们不能证明真实 artifact 加载、NPU bitmask 对齐或
端到端一致性。

黄区需在无 shim 的 Ascend 910B/C 上对 xgrammar/guidance × V1/V2 分别执行 choice 顺序与
并发各 300 次，断言输出全部合规，并验证云 sampled 与边 replayed 逐 token 相等；再复验 thinking、required structural_tag、冷启动、
多边和长稳。RDMA/`uct`、多 DP、prefix、abort 与冷 artifact 网络耗时也需目标环境验证。
