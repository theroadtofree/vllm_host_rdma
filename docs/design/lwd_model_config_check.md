# LWD 边云模型一致性校验（config.json）

## 1. 背景与目标

边把 prefill 卸载到云，两侧必须运行同一个模型，否则云算出的 KV/PREFIX 对边无意义，表现为输出质量静默下降而不是报错。建链握手把"同一个模型"作为硬约束：

- 不在 topo 中增加任何控制字段，校验始终开启；
- 握手字段带默认值，不认识该字段的对端仍能解码消息；
- 不引入清单文件、后台哈希线程或额外工具；
- 校验不通过时走既有握手失败路径（见第 4 节），与协议版本、runner_kind 等握手校验完全一致。

## 2. 为什么只比对 config.json

| 候选 | 问题 |
| --- | --- |
| 整个模型目录逐文件哈希 | 权重几十 GB，启动要后台线程并行哈希；目录混入日志/锁文件即误判；切片与全量目录不同，需要清单文件声明来源 |
| 只比对 config.json | 文件几 KB，启动时同步计算；全量产物与切片逐字节相同（[split_lwd_checkpoint.py](../../scripts/lwd/split_lwd_checkpoint.py) 原样复制到两侧）；固定架构、层数、dtype 等边所依赖的全部结构参数 |

切片场景下权重目录必然不同，而 config.json 是两侧唯一字节一致、又足以标识模型的文件，因此选择后者。哈希针对原始字节，所以仅空白不同的两份 config.json 也视为不同模型。

## 3. 协议与校验

### 3.1 握手字段

`LwdLinkHello` 与 `LwdLinkAccept` 各带一个字段（[lwd_link_protocol.py](../../vllm/v1/lwd_control/lwd_comm/lwd_link_protocol.py)）：

```text
config_hash: str = ""    # "sha256:<hex>"，本侧模型 config.json 的哈希；为空表示本侧未提供
```

链路消息使用 msgspec map 编码，对端即使不认识该字段也能解码消息并按协议版本给出明确结果。

### 3.2 哈希计算

[lwd_model_config.py](../../vllm/v1/lwd_control/lwd_comm/lwd_model_config.py) 的 `lwd_model_config_hash(model)` 返回 `"sha256:" + <64 位 hex>`，`model` 为 `ModelConfig.model`：

| `model` 形态 | 取 config.json 的方式 |
| --- | --- |
| 本地目录（对象存储已物化到此） | 直接读 `<model>/config.json` |
| Hub repo id（`name` 或 `org/name`，不含路径分隔符） | `try_to_load_from_cache(repo_id, "config.json")` 取 HF 缓存里 vLLM 已下载的同一文件 |
| 两者都找不到 | 抛 `FileNotFoundError`，控制面创建失败 |

### 3.3 接入路径

| 位置 | 职责 |
| --- | --- |
| [lwd_base_engine.py](../../vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py) `LwdBaseEngineCore._lwd_start_control_plane` | 每个 DP rank 的引擎进程创建控制面时计算一次哈希，传给 `lwd_create_control_plane(..., config_hash=..., generation=...)` |
| [lwd_control_plane_factory.py](../../vllm/v1/lwd_control/lwd_comm/lwd_control_plane_factory.py) / [lwd_control_plane.py](../../vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py) `LwdControlPlaneSpec.config_hash` | 云、边两种 spec 都携带该哈希，是哈希进入控制面的唯一通路 |
| 边 `LwdEdgeControlPlane` | 启动时每条连接的 `LwdEdgeHandshake` 所持 hello、以及动态成员路径 `_pending_hello` 构造的 hello，都带 `spec.config_hash` |
| 云 `LwdCloudControlPlane` | 构造 `LwdCloudHandshake` 时传入 `spec.config_hash`，用于比对与回显 |

### 3.4 校验规则

边侧校验位于 [lwd_handshake.py](../../vllm/v1/lwd_control/lwd_comm/lwd_handshake.py) 的 `LwdEdgeHandshake.on_reply`，云侧位于 `LwdCloudHandshake` 的 `_mismatch_reason`（静态拓扑）与 `_dynamic_mismatch_reason`（动态成员），两条路径规则相同，均排在 runner_kind 校验之后、identity 校验之前：

| 侧 | 时机 | 规则 |
| --- | --- | --- |
| 云 | `on_hello` | hello 的 `config_hash` 非空且不等于本侧 → 返回 reason，回复 `LwdLinkReject`，不注册该边 |
| 云 | `_accept` | accept 携带云侧 `config_hash`，供边核对 |
| 边 | `on_reply` | accept 的 `config_hash` 非空且不等于 hello 的 → 抛 `LwdHandshakeError`，不登记对端 |

对端哈希为空时无法校验：放行。边侧 accept 无哈希时打 WARNING（`cloud did not advertise a config.json hash`），云侧对无哈希的 hello 直接接受、不打日志。协议版本校验仍然负责阻止其他不兼容的混跑。

reason 文案两侧对称：云侧为 `edge model config.json sha256:A != cloud sha256:B`，边侧为 `cloud model config.json sha256:A != edge sha256:B`。云侧 Reject 消息与 ERROR 日志中的文本相同，便于直接定位到哪一侧的模型目录不同。

## 4. 校验不通过时的处理

与协议版本、runner_kind、拓扑等既有握手校验走同一条失败路径：

1. 云侧：`on_hello` 返回 `LwdLinkReject(reason)`，`_reply` 打 ERROR 日志 `rejected hello from ...` 并把 Reject 发回，该边不注册。边的 HELLO 按 `hello_retry_interval_s` 周期重发，每次都收到同样的 Reject。
2. 边侧：`LwdEdgeHandshake.on_reply` 把 Reject 转成 `LwdHandshakeError`（accept 哈希不一致时直接抛出）；`LwdEdgeControlPlane` 在握手未完成时调用 `_fail_handshake(reason)`，打 ERROR 日志、记录失败原因并置位停止事件，IO 线程退出。
3. `wait_until_ready` 读到失败原因后关闭控制面并抛出 `LwdHandshakeError`；`LwdEdgeEngineCore` 启动时在该调用处得到异常，引擎初始化失败、进程退出。

即配置错误在启动期直接暴露，而不是带着错误的模型继续服务。

## 5. 测试

| 文件 | 覆盖 |
| --- | --- |
| [test_lwd_model_config.py](../../tests/v1/lwd_control/test_lwd_model_config.py) | 只哈希 config.json（权重、tokenizer 不参与）；格式为 `sha256:` + 64 位 hex；config.json 字节变化（含空白）引起哈希变化；找不到 config.json 时抛 `FileNotFoundError` |
| [test_lwd_handshake.py](../../tests/v1/lwd_control/test_lwd_handshake.py) | 云侧一致时 accept 回显哈希并注册、不一致时 Reject 且 reason 带两侧哈希、无哈希的 hello 放行；边侧不一致抛 `LwdHandshakeError` 且不登记对端、无哈希的 accept 放行 |
| [test_lwd_control_plane_multi_link.py](../../tests/v1/lwd_control/test_lwd_control_plane_multi_link.py) | 真实 ZMQ 链路上哈希随 hello/accept 双向传递；模型不一致时边在 `wait_until_ready` 快速失败 |
