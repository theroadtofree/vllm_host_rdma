# LWD 边云分布式推理系统

> [!NOTE]
> **本文件定位**: 团队隐形知识的载体. 团队隐性知识(代码位置、设计意图、约定、边界)必须落入本文件, 而不是留在成员脑中口口相传.
> 录入重点是隐形知识, 不是具体操作步骤 —— agent 通用具备的技能(如 git 命令用法)不记录.

LWD (Layerwise Disaggregated) 是基于 vLLM v1 引擎的边云分布式推理系统: 边端 (LwdEdge) 与云端 (LwdCloud) 以独立角色进程协同, 支持 `prefill_only` 协同模式. 控制面在 `vllm/v1/lwd_control`, 观测在 `vllm/v1/lwd_debug`, 配置入口 `vllm/config/lwd.py` (`additional_config` 的 `lwd_config`); NPU 适配依赖 vllm-ascend. 存量代码经整改后逐步合入本仓 main, 不直接沿用旧目录结构.

注: `head_tail` / `embedding_only` 协同模式已不再支持.

## 存量代码与整改

- **老代码基线**: 远端分支 `prefill_only_chunked_prefill_mm`, 相对 main 约 50 文件 / +6.8k 行; 整改后逐步合入 main, 不直接沿用旧目录结构.
- **老代码模块地图**:

  | 位置 | 职责 |
  | --- | --- |
  | `vllm/config/lwd.py` | `LwdConfig` (role/mode/层切分), 入口为 `additional_config` 的 `lwd_config` |
  | `vllm/v1/lwd_control/control_cloud_scheduler/` | 云侧引擎与 arrival 驱动调度 (`LwdCloudEngineCore`, hint/W1/W2, mixed prefill/decode) |
  | `vllm/v1/lwd_control/control_edge_scheduler/` | 边侧引擎/调度/assemble (`LwdEdgeEngineCore`, RangeNotify, UP send watermark, abort 路由) |
  | `vllm/v1/lwd_control/control_communication/` | 边云 pub/sub 控制面通信 |
  | `vllm/v1/lwd_comm/data_comm/` | host-host UCX 传输核心 (UHC1): `data_plane_comm=host` 时承载边云数据帧 |
  | `vllm/distributed/lwd/` | 公共数据面类型、future、加扰与 host UCX 装配；按 `cuda`/`npu` 使用 `torch.accelerator`，NPU 不再保存第二份 host 实现 |
  | `vllm/v1/worker/lwd_edge/`、`vllm/model_executor/models/lwd/` | 设备无关边侧执行核心、GPU V1 worker/runner 与专用模型 loader；仅保留 embed、lm_head 和模型必要的多模态编码模块，无 decoder、零层占位或 KV；DSV4/DSV4.1 复用原生多模态 wrapper |
  | `vllm/v1/worker/gpu/lwd/edge_model_runner.py` | GPU V2 薄生命周期适配；原生 V2 构造 + 专用 edge loader，不进入完整 model-state/sampler 加载 |
  | `vllm/v1/lwd_debug/` | 观测日志 |
  | `vllm/v1/core/sched/phase_scheduler.py` | prefill_only 对照实验臂, 非 LWD 部署使用 |
  | `tools/lwd_check_budget.py`, `log_analyze_tools/lwd_*` | kernel 预算检查 / 日志分析工具 |

- **控制面通信已替换**: 老的 pub/sub `control_communication/` 已由 `vllm/v1/lwd_control/lwd_comm/` (ROUTER/DEALER) 取代, 引擎接入在 `control_scheduler/lwd_base_engine.py`; 设计见 `docs/design/lwd_control_plane.md`. `docs/refactor/lwd_control_*.md` 描述的是替换前的结构.
- **host 数据面 (`deployment.data_plane_comm: host`)**: 边云不共享 HCCL world, 各侧是独立 torch world —— 拓扑里不写 `hccl_world_size` 与 `dp[].ranks`, 只由云侧 DP 的 `data_port` 建链 (edge 只连不听). 配置块 `deployment.data_plane_host`: `up_buffer_size` 省略即按模型 (`hidden_size`/hash 层/`max_num_batched_tokens`) 推导并 32MiB 对齐, `down_buffer_size` 默认 32, `deployment` 选 `in_process|sidecar`; 跨面 QoS 在 `qos.{data_plane,ctrl_plane}`, host 模式未配 qos (或其某个面) 时由 `LwdTopology.from_dict` 填默认值: `data_plane.{traffic_class:138,sl:4}` (138 是 RoCE TC 字节 = DSCP 34<<2 | ECN 2, TCP 握手 socket 也用同一字节作 IP_TOS), `ctrl_plane.dscp:48` (CS6); 已写的面保持原样, device (HCCL) 模式一律不改 (LWD 不标记; 数据面 TC/SL 由 HCCL 自己的 `HCCL_RDMA_TC`/`HCCL_RDMA_SL` 决定). 启动期每个进程打一条 `[LWD][qos] comm=host data_plane traffic_class=138 (dscp=34 ecn=2) sl=4 | ctrl_plane dscp=48 (tos=192)` 说明生效值, 完整快照仍在 `[LWD][config] resolved=...`. 该模式下 `data-plane groups` 不建组 (`initialize_model_parallel` 与 `init_ascend_model_parallel` 直接走原生路径), `lwd_check_parallel_config` 改为校验 `data_parallel_size == len(instance.dp)`. 设计见 `docs/design/lwd_host_data_plane.md`.
- **动态成员（方案 B，扫描/按需）**: `vllm/v1/lwd_control/lwd_dynamic_membership/` 承载 CloudDescriptor/PREPARE/READY/DRAINING/DOWN 协议和连接生命周期；`dynamic_membership=true` 时边有 `discovery` 且显式配置 `dp` 走原有 CIDR×最多16端口扫描预建，边无 `discovery`、省略 `dp` 且 `gateway.enabled=true` 时由网关选中 `(cloud_name, dp_idx)` 后走 `lwd_connection_pool.py`/`lwd_on_demand.py` 的请求级单 DP 建链；云端按原始 `dp` 有无选择扫描或按需，扫描云开启 gateway 也保持全云协商。`LwdConfig.from_topology()` 按角色统一归一化内部 `membership_mode`，`on_demand_membership` 只读取该标记，resolved DP 显式保留按需模式；云侧不伪造 `discovery`。边连接池代码固定 32 槽、15 秒统一请求期限和 5 秒 drain，使用需求合并、pin 与未 pin LRU 驱逐；每个云 DP 的本地 session 固定最多 64 条活动连接（含 DRAINING），第 65 个新 session 返回 503 `CAPACITY_EXCEEDED`，DOWN 后释放名额；均不提供用户配置。按需 scoped descriptor 用 `cloud_dp_size` 保留全局 DP 数，EngineCore 启动握手重置原生 `data_parallel_size` 后仍从 resolved config 保留该值，不得把本地 DP 列表长度当全局规模或 clamp 错误的全局 dp_idx；云控制面、PREPARE 和 Host listener 统一用 `LwdConfig.local_dp()` 按全局 dp_idx 查找本地 DP。每个选中 DP 管理本地独立 session，边只连接该 DP，不调用 DP0 或拉取全云清单。`lwd_identity.py` 统一自动实例名、按当前全局 DP 解析 supervisor 已切分设备、无 DP 配置解析及 `ctrl/coord/data = 30000/30100/16666 + 第一个物理 rank`；按需边云名称和 DP 地址统一来自原生启动元数据的 `VLLM_HOST_IP/get_ip()`，`source_ip` 只绑定 prefix HTTP 源地址；单条 CLI `--lwd-coord-ports dp_idx:port,...` 覆盖 coord，优先级 `CLI > 推导`，非扫描 YAML 不配置 `dp`。实例级 `name + dp_idx` 标识连接，只有本启动命令管理 DP0 时才能自动派生名称，远端 DP0 且省略 name 必须 fail-fast，不新增 launcher 信息交换。所有 LWD 云场景的成员 HTTP 与 direct probe/activate 分 app/socket：云侧前者绑定 `dp.addr:coord_port`，后者绑定 `coordination.listen_host:coord_port`，同 IP 合并监听；边侧成员 HTTP 与 direct probe/activate 都访问 `dp.addr:coord_port`，不再提供 `coord_url` 覆盖。按需云在本 DP EngineCore READY 前，gateway health 和业务请求都返回 503 `NOT_READY`，不等待其他 DP 或任何边云建链。按需边请求不被缓存的 silent 路由挡在网关激活前，旧 incarnation 的判定、释放与重建由 `ensure_link` 统一负责；已完成握手的按需链收到 PREPARE session 缺失/撤销拒绝时，按 link slot 定位连接并把建链 session 回传连接池，停止旧 HELLO、释放旧运行时，后续请求即使 descriptor 不变也重新 PREPARE；迟到的旧 session 通知不得影响新链，扫描和静态模式保持周期 HELLO 与原有拒绝处理。扫描和静态模式保留 silent/draining admission gate。边云 Engine/Scheduler、ZMQ/Host 只保留必要接缝，GPU/Ascend Worker 复用公共 Host 实现实际 build/wait/remove；支持 `lwd_cluster/edge_share + host + in_process` UCX，动态 `edge_share` 仍使用独立边 Engine 和 `edge_name` 路由。外部 API 网关负责选云、prefix 和 usage，无独立 Coordinator 或云间发现；静态 HCCL/Host sidecar 及其他静态场景不走该模块。静态 Host `in_process` 的 `edge_share` 计划成员化复用这里的成员协议/会话与边侧驱动，但保留静态 YAML、数值身份、共享 Engine 和 `client_index` 路由，且要求云侧 coordination 已启用，见 `docs/design/lwd_static_edge_share_membership.md`。跨机按需云使用同一显式 `name`，本机 `coordination.listen_host` 不参与共享 config/capability digest，其余共享配置必须一致；非 MoE 跨机 DP 采用原生 internal LB（DP0 API + 远端 `--headless`），headless 仍启动本节点 LWD HTTP app。真实 UCX、同机多云、跨机多 DP、双网卡监听与长稳不能由轻量 UT 代替验证。设计见 `docs/design/lwd_dynamic_membership_no_coordinator.md`、`docs/design/lwd_gateway_on_demand_links.md`.
- **数据面与两段 PP**: 边云共享一个 HCCL world (**仅 `data_plane_comm: device`**), rank 即拓扑里的全局 rank (`hccl_world_size`、`dp[].ranks`); 建组由 `vllm/distributed/lwd/` 的 `LwdParallelGroupsSpec` 从拓扑推导, ascend 侧通道与 MC2 组在 `vllm_ascend/distributed/lwd_data_plane/`; 设计见 `docs/design/lwd_data_plane.md`. 老分支借 `[边0, 云0]` 两段 PP 组表达边云 (pp=2 + `_LWD_FULL_HEAD_TAIL` 改写首/尾 rank + 各处 `not enable_lwd` 的 PP 守卫), 已去除: 各侧按 pp=1 集中式运行, 代码里不再有首/中/尾 rank 的概念, 迁移老代码时不要把这些写法带回来.
- **UP host staging 与 arrival**: `RangeNotify` 只产生 early-recv hint; D2H 完成后的 cumulative arrival 才推进 per-request W1, 云调度器以 W2 限制 native prefill 窗口. 每请求全 prompt pinned host buffer 由 ascend 侧 stager 持有到请求结束, 无总容量 cap; 固定 pending=10、early-recv/slots=2. 云侧 preemption 采用最小重算: 保留 W1, runner 在 native update 前按新 computed rewind host consumed 或对 self-hit 前跳, visible-set 将 preempted 置 waiting 队头. 全 prompt M-RoPE、DSV4 tail、abort/tombstone 及 event 顺序见 `docs/design/lwd_host_staging.md`.
- **Prefix caching/refill**: nonce/READY 协商 H, reservation 固定并 pin 快照且 fail-closed; 重准入以 arrival 对齐后的 H′ 对比 staging floor S, H′<S 时按预算切 refill 且 dispatch 时才公告, self-hit 直接前跳. hash/cache 仅覆盖 prompt; MM 仅处理 chunk 相交 feature, prefix MTP guard 要求 continued prefill 使用权威 embeddings. LWD lookup 的 `shared_prefix_boundary=0`; native Mamba fine-grained junction 机制默认关闭. 详见 `docs/design/lwd_host_staging.md`.
- **接入接缝**: 老代码经 `lwd_resolve_engine_cls` (engine 类按角色分流) 与 `lwd_serve_guard` (serve 入口注入云侧调度器) 两个钩子接入 vLLM; 另对 `v1/engine/core.py`、`v1/core/sched/scheduler.py`、`v1/worker/gpu_model_runner.py`、`distributed/parallel_state.py` 有侵入式改动.
- **已知缺口**: 老代码 docstring 引用的设计文档 `docs/refactor/prefill_only_migration.md` 分支上并不存在, 整改时需补齐.
- **迁移/替换要一次做到位**: 替换一个模块后, 全仓 grep 旧设计的名字与术语 (类名、函数名、注释里的旧概念, 如 publish/HELLO/接收线程/`wire_version`), 残留的转发层、没人覆写的空默认实现、只为旧结构存在的辅助函数、过时注释, 与替换放在同一个 commit 里清掉, 不留到以后. 例: 控制面替换后删掉了 `_lwd_shutdown_comm` (失败清理已由基类 `shutdown` 统一承担) 与转发层 `_lwd_on_message`.

## LWD MRV2 模块地图（实现候选）

- `vllm/v1/worker/gpu/lwd/`：公共 V2 runner/state、按连接窗口注入、DOWN builder、MTP、penalties 与纯 torch 辅助组件。历史 V1 模块保持原位，未整体切换到这些新组件。
- 多连接路由使用完整 `LwdConnectionId`；runner 从请求的逻辑 edge 身份解析本实例唯一连接。UP 按连接选择 `_lwd_up_src_ranks` 的真实 endpoint，lookahead 只广播本连接行；DOWN 返回带 connection 的 payload 列表，worker 继续使用 `lwd_down_carriers`。
- UCX/host staging 沿用 `LwdWorkerBase._init_lwd_data_plane()` 与现有 stager，不恢复旧 HCCL 专用初始化。原生 waiting queue 与 structured output 已在新主线存在，MRV2 只补 lookahead 到达约束，不恢复旧队列。
- Ascend 云端通用 Mamba hybrid 在 `lwd_cloud_model/v2/model_state.py` 组合 LWD 与 `AscendMambaHybridModelState`；DSV4.1 使用 `LwdAscendCloudEngramModelState` 组合 LWD 与 `EngramModelState`，基础 eager、DSpark 与 PIECEWISE/FULL 已接入但尚未真机验证，DSpark adaptive verification 仍拒绝；其他模型专用 state 的选择不变。
- Ascend 边端只保留 V1/V2 原生 NPU runner 的薄生命周期适配；embed/unembed、MM、Hash/Engram、UP/DOWN 与 watermark 公共核心位于 vllm 仓 `vllm/v1/worker/lwd_edge/lwd_edge_execution.py`。V2 不继承 V1 runner，空 KV 配置不进入通用 cache 分配。GPU 边侧由 vllm 仓 `LwdEdgeWorker` 按原生开关选择 V1/V2，专用 builder 不构造 decoder。
- `control_scheduler/lwd_base_engine.py` 与 `lwd_comm/`：engine/worker runner_kind 一致性检查及边云握手版本校验；缺省按 V1 处理，V1/V2 不混用。
- 正式接口：`ModelState.compute_sample_logits()`/`capture_sample_logits()` 统一 logits 计算与捕获；runner 通过 `create_model_state()`、`create_speculator()` 和 state 类型映射选择实现，模型专用 state 优先，原生工厂不判断 `lwd_config`；异步输出通过 `AsyncModelRunnerOutput.get_model_runner_output()` 获取内部对象，EP fault 查询保持原生行为。
- 当前状态：聚焦 CPU UT 已覆盖核心行为；新主线 910B/C 上的 eager/PIECEWISE/FULL、MTP、多连接、UCX/host 与 prefix/abort 场景尚未完成验证。设计见 `docs/design/lwd_model_runner_v2.md`。进入 PR 前必须补 RFC issue，暂不宣称新主线已支持 MRV2。

## LWD 多模态（视频）

- 边云视频输入的改动、部署须知与已知限制见 `docs/design/lwd_multimodal_video.md`; 范围限 Qwen3.6/3.8 (`Qwen3_5ForConditionalGeneration`) 与 GLM-5.3-Flash (`Glm5NextForConditionalGeneration`).
- 帧数由模型专属 loader 的 `fps` + `max_frames` 决定 (`num_frames` 对 Qwen3-VL/GLM 无效); `max_pixels` 对视频是**整段预算**, 每帧像素约等于 `max_pixels / 帧数`.
- `limit_per_prompt` / `media_io_kwargs` / `mm_processor_kwargs` / `video_pruning_rate` 都在 MM-ABI 指纹里 (`lwd_comm/lwd_mm_identity.py`), 边云必须一致, 否则多模态请求被拒; ABI 版本为 `mm1`, 边云必须同版本.
- 边侧没有 KV 缓存: 云侧前缀命中靠 prefix READY 记录的 `hit_tokens` 上报成 `prefill_stats`, 客户端 `cached_tokens` 才有值; 命中数是 LWD 哈希块大小的整数倍, prompt 短于一个块不可能命中.
- 未支持: EVS (`--video-pruning-rate` 显式拒绝; GLM 无剪枝实现), 边侧 encoder 的背压/排队 (只有每次 forward 的 vision token 上限 + 视频逐条编码 + 1 GiB 字节缓存 + 请求期准入: 按 `out_hidden_size`/deepstack/dtype 定量, 与已提交集合 (存活 PREFILL 请求 + 等 prefix READY 的请求 + `batch_queue` 里未执行完的批) 一起放不下就以 `mm_budget_exceeded` 拒绝, 不看缓存状态 (重复/共享媒体按全价计); 仍按 config 估算, 存活请求引用的条目仍不淘汰), audio.

## LWD 命名约定 (团队规范 7.5 的细化)

- **一个概念一个词, 跨类名/字段/方法/异常/日志/报错文案保持一致.** 例: 控制面里"对端完成握手、可以发送"统一叫 registered (`_registered_peers`, `LwdPeerNotRegisteredError`), 不混用 ready/connected/up; 只有成对的回调 `on_peer_up`/`on_peer_down` 例外.
- **复用配置框架的词汇, 不自造近义词.** `vllm/config/lwd/topology.py` 里 link = 一对实例 (`instance_links`), connection = 同序号的一对 DP (`LwdConfig.connections`); 参数名与配置字段同名 (`send_queue_max`, 不缩成 `queue_max`).
- **字段名/参数名跟着类型名走 (vLLM 惯例).** `SchedulerConfig` -> `scheduler_config`; `LwdConfig` -> `lwd_config`; 同一作用域里不让两个不同对象都叫 `config`.
- **Spec 与 Config 分工.** Config = 用户可写的配置 (YAML/CLI); Spec = 由配置推出、交给运行时组件的描述 (如 `LwdControlPlaneSpec`), 用户不直接写.
- **名字描述对象本身, 不描述当前实现的局限.** 例: 控制面参数叫 `LwdControlPlaneSpec` 而非 `LwdLinkSpec` (一边多云后一个控制面含多条链路); 值对象的 docstring 不写"远端"之类只在部分调用处成立的限定.
- **改名后全仓 grep 旧名, 设计文档和报错文案一起改.**

## 分支模型

- **正式分支仅两条, 均 protected**: `main` (集成分支) 与 `prefill_only_chunked_prefill_mm` (存量老代码基线, 只读参照). 新增正式分支需 committer 评审.
- **PR 工作分支**: `<type>/<topic>`, type ∈ feat/fix/refactor/docs/ci/test/chore. 合入后自动删除 (vllm 与 vllm-ascend 均已开启 delete_branch_on_merge).
- **调试分支**: `debug/<topic>`, 可直推远端供机器 checkout, 不提 PR. 每周四评审会过一遍分支清单, 创建者负责清理: 任务已结束 (修复已整改成 PR 进 main, 或调试放弃) 的删除; 仍在用的当场说明保留理由.
- **演示分支**: `demo/<topic>`, 短期存在; 需长期保留的在评审会说明.

> [!CAUTION]
> **团队规范原文**: 见 [流程与评审](lwd_team_standards.md) 和 [代码与提交](lwd_team_code_standards.md)。规范内容仅由 committer 通过评审维护，日常编码/文档任务不得修改。

---

## LWD CI

- CI 检查与 workflow 集中在 [`vllm-data-comm/ci-infra`](https://github.com/vllm-data-comm/ci-infra)（设计文档 `docs/design/lwd_ci.md`），本仓只放调用文件；改检查规则去 ci-infra 提 PR，两个仓同时生效
- 每项检查两个属性：跑在哪条线 × 必须通过/纯粹检查。必须通过（PR 标题、commit+signoff、pre-commit）卡合入；纯粹检查（入参数、函数长度、类名前缀、新文件路径、patch 使用、RFC 关联、bugfix 无测试）只写进 PR 的 checklist 评论，由 committer 评审时判断
- 本轮只接快线；慢线（LWD 单测、mypy）等 main 完成 mm 分支迁移、测试能代表代码后再接，跟踪在 [ci-infra#4](https://github.com/vllm-data-comm/ci-infra/issues/4)
- 每次 merge 上游后，重跑 `ci-infra` 仓的 `scripts/disable_inherited_workflows.sh vllm-data-comm/<repo>`，停用上游新带来的 workflow
- 本地跑检查：clone ci-infra 后 `uv run python -m lwd_checks.<module> --help`

---

## vLLM 开发工作流

> 本节译自上游 vLLM 的 AGENTS.md 并按本仓语境裁剪; merge 上游时注意核对上游变化, 勿直接用上游原文覆盖本节.

- **严禁使用系统 `python3` 或裸 `pip`/`pip install`.** 所有 Python 命令必须经 `uv` 与 `.venv/bin/python`.

### 环境搭建

```bash
# 安装 uv(如尚未安装):
curl -LsSf https://astral.sh/uv/install.sh | sh

# 统一用 uv 管理 Python 环境:
uv venv --python 3.12
source .venv/bin/activate

# 确保 pre-commit 及其 hooks 已安装:
uv pip install -r requirements/lint.txt
pre-commit install
```

### 安装依赖

```bash
# 优先用预编译产物做可编辑安装:
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto

# 昇腾上实际编译
# 按需设置VLLM_VERSION_OVERRIDE
cd /vllm-workspace/vllm
VLLM_TARGET_DEVICE=empty pip install -v -e .
cd ../vllm-ascend
pip install -v -e . --no-build-isolation --no-deps

```

C/C++ 或 CUDA 改动请遵循[增量编译工作流](docs/contributing/incremental_build.md).

### 测试

> 前置: 完成环境搭建与依赖安装.

```bash
# 安装测试依赖(非 x86_64 平台用 cuda.in):
uv pip install -r requirements/test/cuda.in

# 运行单个测试文件:
.venv/bin/python -m pytest tests/path/to/test_file.py -v
```

新增测试时:

- **先设计后动手.** 先回答四个问题: 模块是干什么的, I/O 契约是什么, 要防住哪个失效, 哪个层级抓住它最便宜(单测优先于集成, 集成优先于 e2e).
- **先复用后新建.** 优先扩展现有测试文件、`conftest.py` fixture 与 helpers; 附近没有合适 suite 时才新建文件.
- **测行为, 带意图.** 通过公开 API 断言可观察结果, 测试名或 docstring 要能说明动机; 跳过琐碎接线; flaky 测试比没有测试更糟.
- **保持最小.** 一个测试只测一个行为, 用能触发它的最小 setup; 测试 diff 淹没代码改动时砍范围.
- **`tests/` 下不放一次性 kernel 基准.** kernel 性能工作放 `benchmarks/kernels/`, 正确性在现有 pytest suite 里证明.
- **影响模型的变更要跑模型评估.** 用 `tests/evals/` 或 `vllm bench`, 结果附进 PR, 不要等评审人来要.

模型相关的具体要求见 [`docs/contributing/model/tests.md`](docs/contributing/model/tests.md).

### 运行 lint

> 前置: 完成环境搭建.

```bash
# 对暂存文件跑全部 pre-commit hooks:
pre-commit run

# 对所有文件:
pre-commit run --all-files

# 跑单个 hook:
pre-commit run ruff-check --all-files

# 按 CI 的方式跑 mypy:
pre-commit run mypy-3.12 --all-files --hook-stage manual
```

首次运行会联网下载并构建

外网正常时, 用上面的命令; 外网不通时, 用下面的命令:

```bash
SKIP=actionlint,update-dockerfile-graph \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
pre-commit run --files <files>
```

`uv tool install pre-commit` 同理加 `UV_DEFAULT_INDEX`

Python 代码行宽上限 88 字符, 拿不准就交给 pre-commit 检查.

docstring 用 [Google 风格](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)(`Args:`/`Returns:`/`Raises:` 段), 不用 reStructuredText/Sphinx 字段(`:param:`、`:return:`、`:rtype:`).

### 编码风格

- 与现有代码风格保持一致
- 注释克制: 冗余注释一律删除, 优先可读的自解释代码; 必须写时保持简短直接.
- 默认读者熟悉 vLLM.
