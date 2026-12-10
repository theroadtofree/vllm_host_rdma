# LWD 边云消息协议改造方案

更新日期为 2026-12-03。用户维护边端，运营商维护云端。握手沿用链路版本 `1` 的校验，移除 `Hello` 里的业务消息版本 `message_version` 和对应校验。两处 `extra` 都以字典放进消息，收包时和固定字段一起读出 `extra` 里的字段名。认识的字段才解值，未知字段打 ERROR 后跳过。

本轮改的是 ZeroMQ 上的业务控制消息。

## 1. 字段清单与 `extra` 收发设计

### 1.1 按消息类逐字段说明

本表覆盖 10 种业务消息和批内的 `LwdRangeItem`，一共 **81 行**。其中有 **67 个固定字段、11 个 `extra` 容器、3 个放进 `extra` 的可变字段**。`LwdRequestNotify` 有 22 个固定字段，包含 `reasoning_parser_kwargs`。

- **固定**字段直接放在消息或 `item` 上。字段值可以随请求变化，字段名、类型和含义由协议约定。
- **容器**是消息自己的 `extra` 或 `item.extra`。包里这两处都是字典，没有可变字段就放 `{}`。创建消息或 `item` 时，内存里的默认值是 `None`。
- **可变**字段放在对应的 `extra` 字典里。这三个字段在表里每个只列一次。当前云 → 边的 `extra` 都是 `{}`。

`msgspec` 编码顶层消息时会写入 `type`，接收端据此选择消息类。`LwdRangeNotify.items` 的元素类型是 `LwdRangeItem`。表中“必填”表示创建消息时需要给值。

| 消息 / 方向 | 字段 | 类型 / 默认值 | 分类 | 实际作用 |
| --- | --- | --- | --- | --- |
| `LwdRequestNotify` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 要登记的请求 ID。云端用它查这个请求的输入、缓存和回包去向。 |
| `LwdRequestNotify` · 边 → 云 | `num_prompt_tokens` | `int`，必填 | 固定 | 整条输入的 token 数。云端按这个长度建占位，收到输入分段后据此判断还差多少。 |
| `LwdRequestNotify` · 边 → 云 | `max_tokens` | `int`，`16` | 固定 | 这条输出最多生成多少个 token。达到上限后，云端结束生成。 |
| `LwdRequestNotify` · 边 → 云 | `block_hashes` | `list[bytes]`，`[]` | 固定 | 把输入的完整缓存块逐块算成哈希。云端核对块数后，可用这串哈希查哪些开头内容已有缓存。 |
| `LwdRequestNotify` · 边 → 云 | `prefix_nonce` | `int`，`0` | 固定 | 这次请求登记的轮次号。云端记在请求上，缓存准备、补发和回结果时带回对应轮次。 |
| `LwdRequestNotify` · 边 → 云 | `skip_reading_prefix_cache` | `bool`，`False` | 固定 | 设为 `True` 时，云端跳过为这次请求查已有前缀缓存，按未命中处理。 |
| `LwdRequestNotify` · 边 → 云 | `temperature` | `float`，`1.0` | 固定 | 控制云端选下一个 token 有多随机。值越低越倾向选概率高的 token，`0` 表示直接选概率最高的。 |
| `LwdRequestNotify` · 边 → 云 | `top_p` | `float`，`1.0` | 固定 | 把候选按概率从高到低排，累计概率达到这个值就停止纳入候选。`1.0` 表示不做这层筛选。 |
| `LwdRequestNotify` · 边 → 云 | `top_k` | `int`，`0` | 固定 | 只从概率最高的前几个 token 里选。`0` 表示不限制候选数量。 |
| `LwdRequestNotify` · 边 → 云 | `min_p` | `float`，`0.0` | 固定 | 候选概率低于最高概率乘上这个值时，云端把它筛掉。`0.0` 表示不做这层筛选。 |
| `LwdRequestNotify` · 边 → 云 | `seed` | `int` 或 `None`，`None` | 固定 | 为这条请求的随机采样指定种子。`None` 表示请求没有指定种子。 |
| `LwdRequestNotify` · 边 → 云 | `repetition_penalty` | `float`，`1.0` | 固定 | 云端用边端传的值设置重复惩罚。采样规则里，大于 `1.0` 会降低选中重复 token 的概率。 |
| `LwdRequestNotify` · 边 → 云 | `presence_penalty` | `float`，`0.0` | 固定 | 云端看 token 在已生成内容里有没有出现过。正值会给出现过的 token 扣分，出现次数不改变这次扣分。 |
| `LwdRequestNotify` · 边 → 云 | `frequency_penalty` | `float`，`0.0` | 固定 | 云端按 token 在已生成内容里出现的次数调整分数。设为正值时，出现越多，扣分越多。 |
| `LwdRequestNotify` · 边 → 云 | `ignore_eos` | `bool`，`False` | 固定 | 设为 `True` 时，生成模型的结束标记 EOS 后仍可继续，直到碰到其他停止条件。 |
| `LwdRequestNotify` · 边 → 云 | `stop_token_ids` | `list[int]`，`[]` | 固定 | 请求指定的停止 token 列表。满足最少生成长度后，云端生成其中任意一个就结束。 |
| `LwdRequestNotify` · 边 → 云 | `min_tokens` | `int`，`0` | 固定 | 至少生成多少个 token。达到这个数之前，云端过滤 EOS 和请求指定的停止 token。 |
| `LwdRequestNotify` · 边 → 云 | `eos_token_id` | `int` 或 `None`，`None` | 固定 | 边端从 tokenizer 得到的模型结束标记 ID。云端建采样参数时用它认出 EOS。`None` 表示没有传这个 ID。 |
| `LwdRequestNotify` · 边 → 云 | `prefix_hit_tokens` | `int`，`0` | 固定 | 边端发登记消息时记录的已计算 token 数。网关探查命中时，它表示边端准备从哪里开始发输入。当前云端根据缓存预留结果和实际到达的输入安排计算，代码里未见直接读取该字段。 |
| `LwdRequestNotify` · 边 → 云 | `structured_outputs` | `str`，`""` | 固定 | 把输出约束和边端选定的处理后端装成 JSON。云端编译规则，每步只允许选符合规则的 token。空串表示普通请求。 |
| `LwdRequestNotify` · 边 → 云 | `reasoning_ended` | `bool` 或 `None`，`None` | 固定 | 边端判断请求是不是已经结束思考。云端用这个初始状态判断什么时候开始按输出规则限制 token。`None` 表示边端未给初始判断。 |
| `LwdRequestNotify` · 边 → 云 | `reasoning_parser_kwargs` | `str`，`""` | 固定 | 边端把推理解析器参数写成 JSON，云端用同一组参数判断思考段在哪里结束。例如请求可以传入开关控制是否思考。 |
| `LwdRequestNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 装整条请求的可变字段，例如图片占位和 M-RoPE 三轴位置。云端解开后把这些数据挂到请求上。 |
| `LwdRequestNotify.extra` · 边 → 云 | `image_placeholder_spans` | `list[int]`，`[]` | 可变 | 每三个数是一段图片占位的起点、长度和 token ID。例如 `[12, 4, 32000]` 表示从下标 `12` 起的 4 个位置用同一个占位 ID。DSV4.1 云端据此给图片 token 路由并识别 Engram 的图片区域。 |
| `LwdRequestNotify.extra` · 边 → 云 | `mrope_positions` | `bytes`，`b""` | 可变 | 整条输入的三轴位置，每个 token 对应三个 64 位整数。边端为要用 M-RoPE 的多模态请求算一次，云端模型按这些位置处理输入。 |
| `LwdRangeNotify` · 边 → 云 | `seqno` | `int`，必填 | 固定 | 这条连接上的输入批次编号。云端用它把通知和随后到的 UP 数据配对，也会忽略已处理过的旧编号。 |
| `LwdRangeNotify` · 边 → 云 | `items` | `list[LwdRangeItem]`，`[]` | 固定 | 列出这一批的所有 `item`，每个 `item` 对应一段输入。云端按列表里的顺序把 UP 数据分给各请求。 |
| `LwdRangeNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 整条 `LwdRangeNotify` 自己的 `extra`，和 `items` 同一层。本轮发 `{}`。 |
| `LwdRangeItem` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 本段输入属于哪个请求。云端用它找到对应请求。 |
| `LwdRangeItem` · 边 → 云 | `offset` | `int`，必填 | 固定 | 本段在整条输入里的起点。云端据此放置收到的数据，例如从下标 `128` 开始。 |
| `LwdRangeItem` · 边 → 云 | `num_tokens` | `int`，必填 | 固定 | 本段有多少个 token。云端用每段的长度拆分整批 UP 数据。 |
| `LwdRangeItem` · 边 → 云 | `is_refill` | `bool`，`False` | 固定 | 为 `True` 时，这段是应云端要求补发的。云端把标记交给接收侧，区分补发和普通输入。 |
| `LwdRangeItem` · 边 → 云 | `prefix_nonce` | `int`，`0` | 固定 | 本段所属请求的轮次号。云端接收侧用它把补发数据对到当时的请求轮次。 |
| `LwdRangeItem` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 装这个 `item` 的可变字段。云端将收到且认识的字段解成 `LwdExtra`，放回 `item.extra`。解完没有字段时用 `None`。 |
| `LwdRangeItem.extra` · 边 → 云 | `has_mrope` | `bool`，`False` | 可变 | 标记这个 `item` 所属请求有没有 M-RoPE 位置。边端给普通 `item` 填 `True` 或 `False`，云端收到后保留在 `item.extra` 里。推理用的三轴位置随请求登记传来。 |
| `LwdAbortNotify` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 云端要取消的请求 ID。云端取消对应请求，并释放它的缓存预留。 |
| `LwdAbortNotify` · 边 → 云 | `prefix_nonce` | `int`，`0` | 固定 | 带上取消时的请求轮次。云端过滤已处理过或未知轮次的取消，并记住取消先于登记到达的轮次。`0` 是旧消息的默认值。 |
| `LwdAbortNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 取消消息本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdC2eNotify` · 云 → 边 | `hidden_num_elements` | `int`，必填 | 固定 | 这一批 DOWN 隐状态有多少个元素。边端据此准备接收。`0` 表示这批不带 DOWN 隐状态，例如只通知结束或开启诊断直通。 |
| `LwdC2eNotify` · 云 → 边 | `top_id_ths` | `list[list[int]]`，必填 | 固定 | 云端选中的 token 在候选里的排名，按请求分组。边端结合 DOWN 隐状态和这些排名找回真正的 token ID。 |
| `LwdC2eNotify` · 云 → 边 | `num_accepted_tokens` | `list[int]`，必填 | 固定 | 列出这一步每条请求实际接收了几个新 token。普通回包里，边端据此切分结果并判断要交付多少 token。 |
| `LwdC2eNotify` · 云 → 边 | `req_ids` | `list[str]`，必填 | 固定 | 这一批回给哪些请求，按结果的顺序排列。边端据此把 token、结束原因和轮次对到各请求。 |
| `LwdC2eNotify` · 云 → 边 | `finish_reasons` | `list[int]`，`[]` | 固定 | 按请求排列的结束原因。`-1` 表示还在生成，其他值是结束原因编号，例如达到长度上限或报错。 |
| `LwdC2eNotify` · 云 → 边 | `down_seqno` | `int`，`-1` | 固定 | 这一批 DOWN 隐状态的编号。边端用它把结果通知和隐状态配对。诊断直通省掉 DOWN 隐状态时会填 `-1`。 |
| `LwdC2eNotify` · 云 → 边 | `token_ids` | `list[list[int]]`，`[]` | 固定 | 诊断直通时直接带云端已选好的 token ID，边端可直接交付。普通回包通过排名找回 token，字段为空。 |
| `LwdC2eNotify` · 云 → 边 | `prefix_nonces` | `list[int]`，`[]` | 固定 | 与 `req_ids` 一一对应的请求轮次号。有这份列表时，边端跳过属于旧轮次的结果。 |
| `LwdC2eNotify` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 结果通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdCloudParamsNotify` · 云 → 边 | `max_num_batched_tokens` | `int`，必填 | 固定 | 云端每步允许调度的 token 总数。边端收到配置时核对双方的值。 |
| `LwdCloudParamsNotify` · 云 → 边 | `max_num_seqs` | `int`，必填 | 固定 | 云端每步最多一起调度多少条请求。边端收到配置时核对双方的值。 |
| `LwdCloudParamsNotify` · 云 → 边 | `num_speculative_tokens` | `int`，必填 | 固定 | 云端公布每步最多可预猜几个 token，`0` 表示未配置推测解码。边端收到后记录到配置快照，自己的调度预算取本地配置。 |
| `LwdCloudParamsNotify` · 云 → 边 | `dp_coordinator_addr` | `str`，`""` | 固定 | 云端 DP 协调器地址。有地址时边端创建客户端，需要时通知它启动第一轮协同调度。空串表示没有可用地址。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_caching` | `bool`，`False` | 固定 | 云端是否开启前缀缓存。边端启动时核对双方开关，避免一边等缓存准备通知、另一边不开缓存。 |
| `LwdCloudParamsNotify` · 云 → 边 | `hash_block_size` | `int`，`0` | 固定 | 云端用多少个 token 算一个缓存块的哈希。原生前缀缓存开启时，边端用这个粒度重建哈希计算并校验命中长度。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_alignment_tokens` | `int`，`0` | 固定 | 云端要求的输入分段对齐粒度。强制对齐开启且数值大于零时，边端按这个值选段长。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_alignment_required` | `bool`，`False` | 固定 | 是否要求边端按云端给的粒度切输入。开启时，且粒度大于零，边端选段长会用 `prefix_alignment_tokens`。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_use_eagle` | `bool`，`False` | 固定 | 云端报告调度器的 `use_eagle()` 判断结果，包含 MTP 等方式。边端记录这个值，并核对各云 DP 的缓存能力是否一致。 |
| `LwdCloudParamsNotify` · 云 → 边 | `prefix_hash_block_size` | `int`，`0` | 固定 | 给网关前缀探查用的哈希粒度。边端按云实例和 DP 保存这个值，向这朵云探查时用它算输入哈希。 |
| `LwdCloudParamsNotify` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 云端配置通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `request_id` | `str`，必填 | 固定 | 拿到缓存准备结果的请求 ID。边端用它找到正在等待这份结果的请求。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `hit_tokens` | `int`，必填 | 固定 | 云端为本次请求确认可复用的开头 token 数。消息未指定重发起点时，边端从这个位置开始发后续输入。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `nonce` | `int`，必填 | 固定 | 这份缓存准备结果对应的请求轮次。和本地等待中的 `prefix_nonce` 对上时，边端才继续处理。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `error` | `str`，`""` | 固定 | 缓存准备失败的原因。非空时边端结束等待并取消请求，空串时继续应用命中结果。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `replay_start` | `int`，`-1` | 固定 | 云端要求边端从输入的哪个位置开始发。这个值在命中范围里面时，边端会把其后的已命中输入一起发回来。`-1` 表示从 `hit_tokens` 开始发。 |
| `LwdPrefixReadyNotify` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 缓存准备通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdRefillNotify` · 云 → 边 | `request_id` | `str`，必填 | 固定 | 要补发输入的请求 ID。边端找到原输入后，按要求重新算对应的一段 embedding 并发送。 |
| `LwdRefillNotify` · 云 → 边 | `start_row` | `int`，必填 | 固定 | 补发从哪个输入下标开始，包含该下标。 |
| `LwdRefillNotify` · 云 → 边 | `end_row` | `int`，必填 | 固定 | 补发到哪个输入下标之前。比如从 `8` 到 `12`，就补发下标 `8` 至 `11`。 |
| `LwdRefillNotify` · 云 → 边 | `prefix_nonce` | `int`，`0` | 固定 | 这次补发对应的请求轮次。边端核对当前请求，轮次不符就丢弃通知。 |
| `LwdRefillNotify` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 补发通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdGenChainNotify` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 约定表示待更新哈希链的请求 ID。当前可解码，云端业务分发会丢弃这条消息。 |
| `LwdGenChainNotify` · 边 → 云 | `block_hashes` | `list[bytes]`，`[]` | 固定 | 约定携带截至当时的整串块哈希，覆盖输入和已生成 token。当前云端业务分发不应用这份哈希链。 |
| `LwdGenChainNotify` · 边 → 云 | `block_size` | `int`，`0` | 固定 | 约定表示这串哈希中每块有多少个 token。当前云端业务分发不读取这个块大小。 |
| `LwdGenChainNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 哈希链通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdFinishNotify` · 边 → 云 | `request_id` | `str`，必填 | 固定 | 约定表示已结束的请求 ID。当前可解码，云端业务分发会丢弃这条消息。实际结束状态随 `LwdC2eNotify.finish_reasons` 回传。 |
| `LwdFinishNotify` · 边 → 云 | `prompt_tokens` | `int`，必填 | 固定 | 约定表示结束时的输入 token 数。当前对外返回的用量由 API 路径整理。 |
| `LwdFinishNotify` · 边 → 云 | `completion_tokens` | `int`，必填 | 固定 | 约定表示结束时生成的 token 数。当前对外返回的用量由 API 路径整理。 |
| `LwdFinishNotify` · 边 → 云 | `full_block_hashes` | `list[bytes]`，`[]` | 固定 | 约定携带结束时的最终块哈希链，覆盖输入和生成结果中的完整块。当前云端业务分发不应用这份链。 |
| `LwdFinishNotify` · 边 → 云 | `publish_cache` | `bool`，`True` | 固定 | 约定表示请求结束后是否把缓存交给后续请求复用。当前云端业务分发不读取这个开关。 |
| `LwdFinishNotify` · 边 → 云 | `extra` | 字典，内存默认 `None` | 容器 | 请求结束通知本轮没有可变字段，`extra` 发 `{}`。 |
| `LwdCloudHeartbeat` · 云 → 边 | `boot_id` | `str`，必填 | 固定 | 云端进程每次启动时生成的编号。边端收到心跳会刷新连接活跃时间，发现编号变了就判断云端进程重启过。 |
| `LwdCloudHeartbeat` · 云 → 边 | `extra` | 字典，内存默认 `None` | 容器 | 心跳本轮没有可变字段，`extra` 发 `{}`。 |

### 1.2 统一 `extra` 的写法和读法

`extra` 有两处。

- **消息自己的 `extra`** 和消息的固定字段在同一层。例如 `LwdRequestNotify.extra` 和 `request_id` 同层，`LwdRangeNotify.extra` 和 `seqno`、`items` 同层。
- **`item.extra`** 在下一层。`LwdRangeNotify.items` 里每个 `item` 都是一个 `LwdRangeItem`，它的 `extra` 和它自己的 `request_id`、`offset` 同层。

**每条消息、每个 `item` 都要带 `extra` 字典。整份 `extra` 没填就发 `{}`。传了 `LwdExtra`，就按原值发该消息或 `item` 登记的字段，包含 `False`。** 收包时先读出固定字段和 `extra` 的字段名，值暂存在 `msgspec.Raw` 里。认识的字段按定义解码，未知字段打 ERROR 后跳过。

#### 主干与改造后的类对照

```text
主干 4364da5c · 11 个类                  │  改造后 · 12 个类
lwd_messages.py                          │  lwd_messages.py
└─ LwdMessage                            │  ├─ LwdMessage
   ├─ LwdEdgeToCloudMessage              │  │  ├─ LwdEdgeToCloudMessage
   │  ├─ LwdRequestNotify                │  │  │  ├─ LwdRequestNotify  + extra
   │  ├─ LwdRangeNotify                  │  │  │  ├─ LwdRangeNotify  + extra
   │  │  └─ items: list[LwdRangeItem]    │  │  │  │  └─ items: list[LwdRangeItem]
   │  │     └─ LwdRangeItem              │  │  │  │     └─ LwdRangeItem  + extra
   │  ├─ LwdAbortNotify                  │  │  │  ├─ LwdAbortNotify  + extra
   │  ├─ LwdGenChainNotify               │  │  │  ├─ LwdGenChainNotify  + extra
   │  └─ LwdFinishNotify                 │  │  │  └─ LwdFinishNotify  + extra
   └─ LwdCloudToEdgeMessage              │  │  └─ LwdCloudToEdgeMessage
      ├─ LwdCloudParamsNotify            │  │     ├─ LwdCloudParamsNotify  + extra
      ├─ LwdCloudHeartbeat               │  │     ├─ LwdCloudHeartbeat  + extra
      ├─ LwdC2eNotify                    │  │     ├─ LwdC2eNotify  + extra
      ├─ LwdPrefixReadyNotify            │  │     ├─ LwdPrefixReadyNotify  + extra
      └─ LwdRefillNotify                 │  │     └─ LwdRefillNotify  + extra
                                         │  └─ LwdExtra  统一定义 extra 的字段、类型和默认值
```

`LwdExtra` 是代码里填值和取值用的类。

- 边端登记请求时，`LwdEdgeEngineCore` 用 `LwdExtra` 填整条请求的 `image_placeholder_spans` 和 `mrope_positions`。
- 组输入批次时，`LwdEdgeScheduler` 逐个填 `item.extra`。目前 `item.extra` 只带 `has_mrope`。

#### 主干与改造后的函数对照

| 位置 | 主干 | 改造后 |
| --- | --- | --- |
| `lwd_encode_message()` | 接收 `message`，直接编码整包。 | 接收 `message` 和可选的 `extra`。按字段名填好消息和各个 `item` 的 `extra` 字典，再把整包编码一次。 |
| `lwd_decode_edge_to_cloud()` | 云端直接解消息，返回消息对象。 | 云端一次读出固定字段和 `extra` 的字段名，再解认识的值，返回 `(message, extra)`。第二项是消息自己的 `extra` 解出的值。`LwdRangeNotify.items` 里每个 `item` 解出的字段留在自己的 `item.extra`。 |
| `lwd_decode_cloud_to_edge()` | 边端直接解消息，返回消息对象。 | 边端一次读出固定字段和 `extra` 的字段名，再解认识的值，返回 `(message, extra)`。云端发来空字典 `{}` 时，函数返回 `(message, LwdExtra())`。 |
| `lwd_encode_structured_outputs()`、`lwd_decode_structured_outputs()` | 把输出约束写成 JSON，或从 JSON 读回来。 | 继续读写固定字段 `structured_outputs`。 |
| `lwd_encode_reasoning_parser_kwargs()`、`lwd_decode_reasoning_parser_kwargs()` | 把推理解析器参数写成 JSON，或从 JSON 读回来。 | 继续读写固定字段 `reasoning_parser_kwargs`。 |

边云各走原来的解码入口。收发时按字段名处理 `extra`。

#### 发包和收包的调用顺序

```text
主干 4364da5c                           │  改造后
发包                                    │  发包
_lwd_send(peer, message)                │  _lwd_send(peer, message, extra=...)
  ↓                                     │    ↓
lwd_encode_message(message)             │  lwd_encode_message(message, extra=...)
  ↓ 直接编码整包                        │    ↓ 填 extra 字典，整包编码一次
_lwd_sender.send(peer, payload)         │  _lwd_sender.send(peer, payload)

收包                                    │  收包
_lwd_on_payload(peer, payload)          │  _lwd_on_payload(peer, payload)
  ↓                                     │    ↓
_lwd_decode(payload)                    │  _lwd_decode(payload)
  ├─ 云端 lwd_decode_edge_to_cloud()    │    ├─ 云端 lwd_decode_edge_to_cloud()
  └─ 边端 lwd_decode_cloud_to_edge()    │    └─ 边端 lwd_decode_cloud_to_edge()
  ↓ 直接读消息字段                      │    ↓ 一起读固定字段和 extra 字段名，再解认识的值
_lwd_dispatch_message(peer, msg)        │  _lwd_dispatch_message(peer, msg, extra)
```

云端通知在队列满时通过 `_lwd_send_until_queued()` 重试，改造后由它把 `extra` 传给 `_lwd_send()`。心跳直接走 `_lwd_send()`。

#### 收到一个 `extra` 后怎么读

顶层的 `type` 决定用哪个消息类读固定字段。`LwdRangeNotify.items` 里的每一项按 `LwdRangeItem` 读。以当前字段为例，`LwdRequestNotify.extra` 认识图片占位和 M-RoPE 位置，`LwdRangeItem.extra` 认识 `has_mrope`。

整包解码时，`msgspec` 直接读出固定字段和 `extra` 字典。字典里是字段名和 `msgspec.Raw`，`Raw` 引用的是这个值在原始包里的那段数据。下面按名字查，只解认识的值。

```python
fields = part.extra
values = {}

for name, raw_value in fields.items():
    decoder = known_fields.get(name)  # 当前消息或 item 认识的字段及其解码器
    if decoder is None:
        lwd_logger.error(
            "[comm] %s.extra: unknown field %r; skipped", type(part).__name__, name
        )
        continue
    values[name] = decoder.decode(raw_value)
```

`extra` 必须是字典，空字典 `{}` 也有效。缺少 `extra`、类型不是字典，或认识的字段值类型不对，都走原来的解码报错路径。

消息自己的 `extra` 解成 `LwdExtra`，作为第二个返回值，随后把 `message.extra` 设回 `None`。每个 `item` 解出的 `LwdExtra` 直接放回自己的 `item.extra`，没有解出任何字段就用 `None`。这样后续处理拿到的是解出的值，原始包里的 `Raw` 随字典一起释放。

整批消息照常交给 `_lwd_dispatch_message()`。处理函数和主干一样，从消息和 `item` 里取下一步需要的字段。收到 `has_mrope` 就把它留在 `item.extra` 里，当前准备接收数据的函数只取批次编号、请求 ID、起点、长度、轮次和补发标记。以后用到 `item.extra` 里的值，直接从已解好的对象取。

#### 给消息加一个可变字段

比如要给 `LwdRequestNotify.extra` 加一个整数 `new_feature_hint`，在 `lwd_messages.py` 改两处。

1. 在 `LwdExtra` 加字段 `new_feature_hint: int = 0`，这里定义它的类型和默认值。
2. 在 `_LWD_EXTRA_FIELDS` 的 `LwdRequestNotify` 那一项加上字段名。

```python
_LWD_EXTRA_FIELDS = {
    LwdRequestNotify: {
        name: _LWD_EXTRA_FIELD_DECODERS[name]
        for name in ("image_placeholder_spans", "mrope_positions", "new_feature_hint")
    },
    LwdRangeItem: {"has_mrope": _LWD_EXTRA_FIELD_DECODERS["has_mrope"]},
}
```

这条登记同时给发包和收包用。发包时按登记取值填进字典，收包时按 `LwdExtra` 里定义的 `int` 解出值。边端组包时把实际值填进 `LwdExtra`，用 `extra=` 传给 `_lwd_send_to_cloud()`。一条请求只用到这个新字段时，也要传入 `LwdExtra`。云端处理这条通知时，从解出的 `extra.new_feature_hint` 取值。

字段跟着 `item` 走时，就登记到 `LwdRangeItem`，组包时填到对应的 `item.extra`。删字段或改名时，按 1.3 处理。

### 1.3 按收到的 `extra` 字段解码

两个方向的业务消息都带 `extra` 字典，目前只有边发云的消息会往里面填字段。两边收包时一起读出固定字段和 `extra` 的字段名。认识的按定义解值，未知的打 ERROR、跳过字段值。

#### 边发云怎么处理

场景一、二讲的是边发云的 `LwdEdgeToCloudMessage`，包括消息自己的 `extra` 和 `LwdRangeNotify.items` 里的 `item.extra`。边端填字段，云端读字段。

- 边端登记请求时，`LwdRequestNotify.extra` 可以带 `image_placeholder_spans` 和 `mrope_positions`。发输入批次时，每个 `LwdRangeItem.extra` 可以带 `has_mrope`。
- 云端用 `lwd_decode_edge_to_cloud()` 收包。对于 `LwdRangeNotify`，整包解码直接读出消息自己的 `LwdRangeNotify.extra` 和每个 `item.extra` 的字段名，再分别解其中认识的值。

#### 云回边怎么处理

场景三讲的是 `LwdCloudToEdgeMessage` 这一组消息的 `extra`。云端的配置、前缀缓存准备、补发、推理结果和心跳这五种消息都带 `extra`。**这五种消息的 `extra` 目前都是 `{}`，给以后新增字段留位置。** 边端走 `lwd_decode_cloud_to_edge()`，一起读出固定字段和 `extra` 的字段名，再解认识的值。

#### 场景一 · 边发云的 `extra`，云端删了字段，边端仍在发

云端下掉某个功能，或者下掉 Qwen3.6 这样的模型时，可能会从边发云的消息中删掉对应的 `extra` 字段。边端继续发这个字段时，云端按下面的步骤处理。

1. 云端先读 `request_id`、`offset`、`num_tokens` 等固定字段。
2. 云端扫 `extra` 里的字段名，按定义解码它认识的字段。
3. 扫到云端已经删掉的字段时，打一条 ERROR，写清消息类型和字段名。跳过这个字段的值，继续读后面的字段。

请求能正常处理就照常回包，错误日志留在云端。

比如删掉 `LwdRangeItem.extra` 里的 `has_mrope` 时，日志如下。

```text
ERROR [LWD][comm] LwdRangeItem.extra: unknown field 'has_mrope'; skipped
```

字段改名也按场景一处理。边端仍发旧名字时，云端对旧名字打 ERROR，跳过它的值。新名字按没收到处理。等实际有版本要改名时，再决定怎么兼容旧名字。

#### 场景二 · 边发云的 `extra`，云端认识了新字段，边端没发

云端新增了某个功能或模型，并在对应的边发云消息中识别新的 `extra` 字段。这条请求用不上该功能或模型，边端也就不发这个字段。

1. 边端照常发固定字段和这条请求已有的 `extra` 字段。没有任何 `extra` 字段时，就在包里放 `{}`。
2. 云端读完固定字段，只解包里实际带来、且它认识的 `extra` 字段。
3. 包里没有新增字段，云端就继续处理请求。这种缺省情况不报错。

比如云端软件新增了 Qwen4 支持，这条请求仍按 DSV4 运行。边端没发 Qwen4 的专用字段，云端照常读包里带来的字段。

#### 场景三 · 云回边的 `extra`，云端加字段或删字段

**新增字段**。按 1.2 的写法，在 `LwdExtra` 定义字段，再到 `_LWD_EXTRA_FIELDS` 给对应的云回边消息登记。云端组这条回包时填值，通过 `_lwd_send()` 发出。走 `_lwd_send_until_queued()` 的通知把 `extra` 一起传下去。

边端认识这个字段就读它，处理回包时取用。遇到不认识的字段就打 ERROR 日志，记下消息类型和字段名，跳过该字段的值，继续读取回包。

**删除字段**。如果仍受支持的边端少了这个字段也能处理回包，云端就可以删。如果还有边端必须用它，云端就在这类回包的组包代码里继续填，保留原来的字段名、类型和含义。等依赖它的边端退出支持范围，再从回包里删掉。哪个字段必须发，等对应字段加入时再写进这类回包的规则。

## 2. 边云怎么握手、发包和收包

握手从 `LwdLinkHello` 移除 `message_version`，云端去掉对应的校验。业务消息按第 1 章的规则读写 `extra`。

下图从边端注册开始，画到双方收发业务消息。

```mermaid
sequenceDiagram
    participant E as 用户边端
    participant C as 运营商云端

    Note over E,C: 1 握手注册
    E->>C: LwdLinkHello，link_version = 1
    C->>C: _mismatch_reason()<br/>按原有握手规则校验

    alt 握手通过
        C->>C: on_hello() 登记边端会话
        C-->>E: LwdLinkAccept，link_version = 1
        E->>E: on_reply() 核对握手回包
        C-->>E: 首条配置 LwdCloudParamsNotify
        E->>E: lwd_decode_cloud_to_edge() 读配置

        Note over E,C: 2 边端发包
        Note over E: 登记请求时用 LwdExtra 填 LwdRequestNotify.extra<br/>发输入批次时，分别编码 LwdRangeNotify.extra 和各个 item.extra
        E->>E: _lwd_send() 调 lwd_encode_message()<br/>填 extra 字典，整包编码一次
        E->>C: 固定字段 + 边发云的 extra

        Note over E,C: 3 云端收包
        C->>C: _lwd_on_payload() 经 _lwd_decode()<br/>走 lwd_decode_edge_to_cloud()
        Note over C: 一起读出固定字段和 extra 字段名，再解认识的值<br/>每个 item 解出的字段留在自己的 item.extra
        C->>C: _lwd_dispatch_message() 交给云端业务处理

        Note over E,C: 4 云回边
        C->>C: _lwd_send() 调 lwd_encode_message()<br/>本轮云回边的 extra 是空字典 {}
        C-->>E: 前缀准备、心跳或结果通知<br/>固定字段 + 云回边的 extra
        E->>E: _lwd_on_payload() 经 _lwd_decode()<br/>走 lwd_decode_cloud_to_edge()
        Note over E: 一起读出固定字段和 extra 字段名，再解认识的值
    else 握手失败
        C-->>E: LwdLinkReject
    end
```

### 按收发顺序看四步

1. **握手注册。** 边端发 `LwdLinkHello`，云端通过 `_mismatch_reason()` 校验。通过后，`on_hello()` 登记会话并回 `LwdLinkAccept`。边端通过 `on_reply()` 检查回包。

2. **边端发包。** `LwdEdgeEngineCore` 登记时填 `LwdRequestNotify.extra`，`LwdEdgeScheduler` 给批次里的各个 `item` 填 `item.extra`。`_lwd_send()` 调 `lwd_encode_message()`，把各处 `extra` 填成字典，再连同固定字段一起编码发出。

3. **云端收包。** `_lwd_on_payload()` 经 `_lwd_decode()` 调 `lwd_decode_edge_to_cloud()`，一起读出固定字段和 `extra` 的字段名，再解认识的值。`LwdRangeNotify.items` 里每个 `item` 解出的字段留在自己的 `item.extra`，整批消息交给 `_lwd_dispatch_message()`。

4. **云回边。** 云端的五种业务消息都走 `_lwd_send()`。走 `_lwd_send_until_queued()` 重试的通知把 `extra` 一起传下去。本轮这五种消息的 `extra` 都是 `{}`。边端走 `lwd_decode_cloud_to_edge()`，一起读出固定字段和 `extra` 的字段名，再解认识的值。

### 去掉业务消息版本要改的文件

| 文件 | 改法 |
| --- | --- |
| `lwd_link_protocol.py` | 从 `LwdLinkHello` 删除 `message_version`。 |
| `lwd_handshake.py` | 从 `_mismatch_reason()` 删除 `hello.message_version` 的比较。 |
| `lwd_control_plane.py` | `LwdEdgeControlPlane.__init__()` 和 `_open_pending_link()` 创建 `LwdLinkHello` 时都去掉 `message_version`。 |
| `lwd_messages.py` | 删除 `LWD_MESSAGE_VERSION`。 |
