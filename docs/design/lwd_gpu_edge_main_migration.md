# GPU 边侧迁移 main 并支持 Model Runner V1/V2：设计

> 状态：公共 host、共享执行核心与 GPU V1/V2 薄适配已实现并完成 CPU UT；Qwen3.6-27B 与 DSV4.1 已完成**文本场景**真机精度和长短序列性能对照，DSV4/DSV4.1 多模态专用 wrapper 已完成模型级回归，其余组合、多模态真机与故障场景待回归。
>
> 目标目录：`D:\work\AI_infer\main\main_gpu`。
>
> 目标分支：vllm 与 vllm-ascend 均使用 `main_support_gpu`。
>
> 本文基于以下实际代码：
>
> - vllm main：`7182eb8d86`；vllm-ascend main：`d38608acb`。
> - 已跑通的 GPU 边侧参考：vllm `support_gpu` 的 V1 实现。
> - main 已有 MRV2 候选：`docs/design/lwd_model_runner_v2.md` 及其实现。
>
> 本文补充 GPU 边侧的 V1/V2 迁移方案，不替代既有 MRV2 云端设计。第 9.4 节记录本次已完成的模型级真机结果；该结果不扩展为 MRV2 全能力或所有 V1/V2 组合均已验证。

## 1. 背景与目标

当前已验证的方案是：边侧 GPU、云侧 NPU，使用 host UCX 数据面；边侧只运行 embed 和 lm_head，云侧运行 decoder 与采样，DOWN 通过 hidden state 和采样 rank 在边侧回放。该方案目前只支持 Model Runner V1。

迁移到 main 时需要同时满足：

- GPU 边侧支持原生 V1 和原生 V2 runner 选择，不新增 LWD 专用 runner 开关。
- V1/V2 共用同一套 embed、unembed、MM、Hash/Engram、UP 水位线和传输逻辑。
- V1/V2 不共用原生构造与完整模型加载流程，避免 V1 初始化或 V2 model state 经 MRO 混入。
- 边侧模型只包含 embed、lm_head 及必要的视觉模块，不引入 decoder layer、零层占位、KV cache 或额外 head。
- UP/DOWN 数据路径不传输原始 prompt token ids；继续使用 rank-replay。Hash expert ids 和 Engram hashes 仍按既有布局作为 id 派生数据发送。
- 保留 main 已有的多连接、完整 `LwdConnectionId`、host staging、动态扩缩容、prefix/refill、preemption、abort 和传输失败隔离语义。
- NPU->NPU 的 HCCL 与 host UCX 路径继续可用；host 公共代码上移后，NPU 调用公共实现，不保留第二份实现。

## 2. 当前代码事实

### 2.1 已跑通的 V1 参考实现

`support_gpu` 的边侧主要由以下部分组成：

- `vllm/v1/worker/lwd_edge/lwd_edge_worker.py`：GPU worker，直调 EMBED/UNEMBED，跳过原生 warmup。
- `vllm/v1/worker/lwd_edge/lwd_edge_gpu_model_runner.py`：V1 GPU runner 及边侧执行逻辑。
- `vllm/model_executor/models/lwd/`：DSV4/DSV4.1、Qwen3.5 边侧模型和 `LwdEdgeModelLoader`。
- `vllm/distributed/lwd/host/`：GPU/NPU 共用 host UCX IO、链路、队列和块策略。

当前限制是 `LwdEdgeWorker.init_device()` 明确拒绝 V2；因此 V2 不是简单删除一个 `ValueError` 就能支持。

### 2.2 main 已有 MRV2 候选

main 已存在：

- vllm `vllm/v1/worker/gpu/lwd/` 中的云端 runner、input assembler、DOWN builder、MTP 和 model state。
- Ascend `worker/lwd_edge_model/lwd_edge_execution.py` 中的 V1/V2 共享执行 mixin。
- Ascend `worker/lwd_edge_model/v2/model_runner.py` 中的 NPU V2 薄 runner。
- `runner_kind` 的 engine/worker 一致性检查和边云握手校验。

这套候选以 NPU 为主要目标，既有文档未将 MRV2 全能力标记为已完成真机验收。GPU 迁移应复用其执行边界和版本协议，但不能直接依赖 Ascend 模块；第 9.4 节的模型级结果也不能替代各 runner 与图模式的逐项验收。

### 2.3 不能直接复用原生 V2 完整加载链

GPU V2 原生 `GPUModelRunner.load_model()` 不只加载模型，还会创建 model state、sampler 及后续完整执行所需组件。LWD 边侧模型并不提供完整 decoder 执行语义，DSV 边侧模型也不满足原生 `forward()` 接口检查。

因此 GPU V2 需要保留原生 V2 构造与必要生命周期，但使用专用 edge loader 加载模型；不能通过补一个无意义的 `forward()` 来欺骗原生接口检查。

## 3. 候选方案比较

### 方案 A：共享执行核心 + V1/V2 薄生命周期适配（推荐）

将边侧业务执行提取到 vllm 的设备无关 mixin，V1/V2 各自继承对应原生 runner。两个 runner 复用同一个专用 edge loader 和执行核心，但分别处理构造、加载、空 KV 和版本声明。

优点：

- 业务逻辑只有一份，V1/V2 不会出现精度与生命周期漂移。
- GPU/NPU 都可以复用，上移后 Ascend 不再持有重复业务实现。
- V2 不需要构造完整的 sampler/model-state 主流程。
- 与 main 现有 MRV2 版本协议兼容。

代价是需要先完成公共代码抽取，并认真处理 V2 原生接口差异。

### 方案 B：分别复制 GPU V1 和 V2 runner

V1 保留现有实现，V2 在 `gpu/lwd/` 下复制一份并修改加载与 KV 接口。

优点是初期改动直观；缺点是 MM、Engram、水位线、失败处理和传输时序会形成两份实现，后续修复需要重复同步。不推荐。

### 方案 C：V2 直接调用原生完整 `load_model()`

让 V2 继承原生加载、sampler 和 model state，再补充 LWD 覆盖。

优点是表面改动较少；缺点是完整模型生命周期与边侧职责不匹配，可能产生多余内存与 warmup，并且 DSV 边侧模型会被原生接口检查拒绝。不推荐。

## 4. 推荐架构

```mermaid
flowchart TD
    API[OpenAI request] --> Scheduler[LWD edge scheduler]
    Scheduler --> Worker[LwdEdgeWorker<br/>V1/V2 选择与批类型分发]

    subgraph Common[vllm：设备与 runner 版本无关]
        Exec[LwdEdgeExecutionMixin<br/>embed/unembed/MM/Engram/watermark]
        Loader[LwdEdgeModelLoader<br/>只构建 edge 模型]
        Host[公共 host UCX<br/>链路/IO/队列/块策略]
    end

    V1[LwdEdgeGPUModelRunner<br/>原生 V1 生命周期]
    V2[LwdEdgeGPUModelRunnerV2<br/>原生 V2 构造与有限生命周期]

    Worker --> V1
    Worker --> V2
    V1 --> Exec
    V2 --> Exec
    V1 --> Loader
    V2 --> Loader
    Exec --> Host

    Host -->|UP embeddings + id-derived segments| Cloud[NPU cloud decoder/sampler]
    Cloud -->|DOWN hidden + sampling ranks| Exec
    Exec --> API
```

核心原则：

- 共享的是业务执行，不是原生 runner 构造。
- loader、传输格式和模型语义在 V1/V2 间完全一致。
- V2 不继承 V1 runner。
- vllm 公共代码不 import `vllm_ascend`、`torch_npu` 或 NPU 专用类型。
- 云侧不因为本次 GPU 迁移而重写；仅把必须上移的 host 公共调用切换到 vllm。

## 5. 模块与目录设计

### 5.1 vllm：设备无关执行核心

建议新增：

```text
vllm/v1/worker/lwd_edge/
    lwd_edge_execution.py
    lwd_edge_worker.py
    lwd_edge_gpu_model_runner.py
```

`lwd_edge_execution.py` 承载：

- embed/unembed 直调；
- `select_token_batch()` 的 rank-replay；
- MM feature 收集、refill 恢复与请求结束释放；
- Engram 全 prompt 的边侧保存和逐 chunk hash；
- UP payload 构造、发送 inflight 与按连接 watermark；
- DOWN 接收完成、stream 可见性和 `record_stream()`；
- host/device 传输失败语义；
- 命名 pinned staging 与设备 H2D。

实现以 main 当前 `LwdEdgeExecutionMixin` 的行为为基础，并吸收 `support_gpu` 已验证的 `torch.accelerator`、GPU DOWN `future.wait()` 和设备上下文修复。不能简单用任一旧文件覆盖 main。

### 5.2 vllm：V1 GPU runner

`LwdEdgeGPUModelRunner` 继承 V1 `GPUModelRunner` 与共享执行 mixin：

- `load_model(load_dummy_weights=False)` 使用专用 `LwdEdgeModelLoader`；
- 加载后只执行一次 Hash 表读取与 UP layout 固定；
- `get_supported_tasks()` 固定返回 `("generate",)`，不依赖模型是否有原生 `forward()`；
- `get_kv_cache_spec()` 返回空；
- `runner_kind = "v1"`；
- 保持已验证的 host `in_process`、GPU TP=1、PP=1、DP=1、BF16 边界。

### 5.3 vllm：V2 GPU runner

建议放在既有 MRV2 公共目录：

```text
vllm/v1/worker/gpu/lwd/edge_model_runner.py
```

`LwdEdgeGPUModelRunnerV2` 继承原生 V2 `GPUModelRunner` 与共享执行 mixin：

- 原生 V2 构造只提供必要的 runner 基础设施；
- `load_model()` 与 V1 一样使用专用 edge loader，不调用原生完整 `load_model()`；
- 不创建 cloud model state、原生 sampler、MTP speculator 或图管理器作为边侧执行依赖；
- `get_supported_tasks()` 直接返回 `("generate",)`，因此不访问未创建的 model state；
- `runner_kind = "v2"`；
- V1/V2 共用同一个模型对象、权重和 Hash/Engram 状态初始化函数。

V2 的空 KV 接口单独适配。当前 V2 接口包含 `is_profiling` 等参数时，override 必须保持兼容：接受这些参数，保存空配置并令 `kv_caches=[]`；只要 `kv_cache_config` 含 tensor 或 group 就 fail-fast。不能把空 KV 配置再送入通用 cache 分配。

worker 的直调边界必须保证原生 V2 的 model-state、sampler 和完整 `execute_model()` 路径不会被调用。若未来把该 runner 接入原生执行路径，应先补齐设计，而不是静默复用不存在的 model state。

### 5.4 vllm：专用模型与 loader

将 `vllm/model_executor/models/lwd/` 的现有实现迁移到 main：

- `LwdEdgeModel` 只保留 embed、lm_head、logits processor 和权重加载接口；禁止在加载结束后按完整语言模型做后处理；
- Qwen3.5 复用模型接口，但不创建 decoder layers；
- DSV4/DSV4.1 多模态模型复用各自原生 wrapper 的 `embed_multimodal`、`embed_input_ids`、视觉塔、aligner 和 delimiter 参数，语言子模型仍只包含 embed 与 lm_head；
- DSV4 纯文本配置继续使用原有轻量 `LwdEdgeModel`，不强制构造多模态 wrapper；
- 外层 VL 权重 mapper 统一映射 checkpoint，嵌套语言模型不再重复改写 `embed.weight`/`head.weight`；
- `LwdEdgeModelLoader` 同时识别 DSV4 的条件生成架构，并继续通过 `get_model_loader()` 委托实际权重 IO，不复制 default loader。

V1 和 V2 必须使用同一个 builder 注册表。未知 architecture 必须在加载时明确报错。

### 5.5 vllm：公共 host 数据面

目标公共目录：

```text
vllm/distributed/lwd/host/
```

上移时采用三方对照，而不是整目录覆盖：

1. main 当前 Ascend host 实现：保留动态扩缩容、连接身份、失败隔离、最新 host staging 行为。
2. `support_gpu` 公共实现：吸收 GPU 后端、`torch.accelerator` 设备解析和已修复的 stream 语义。
3. vllm 现有 `vllm/v1/lwd_comm/data_comm/`：继续作为 UCX 传输核心，不重复搬移。

公共实现按 `cuda`/`npu` 初始化后端，设备 index、stream 创建、D2H/H2D 和 event 语义使用设备抽象。NPU 侧只保留注册与必要底层适配，云侧直接调用上移后的公共代码。

### 5.6 Ascend：薄适配

Ascend 的 V1/V2 NPU edge runner：

- 继续继承各自原生 NPU runner；
- 改为继承 vllm 的共享执行 mixin；
- 保留 NPU 模型构建、NZ warmup、图相关和硬件 worker 初始化中确实属于 NPU 的部分；
- 不再持有另一份 MM、Engram、UP/DOWN 或 watermark 业务实现。

`LwdCloudWorker` 与云端 V2 runner 不因 GPU 上移而重写；只替换公共 host 调用的 import/初始化入口。

## 6. Worker 与版本选择

GPU worker 使用 main 既有 `VLLM_USE_V2_MODEL_RUNNER` / `use_v2_model_runner()` 决议：

```text
False -> LwdEdgeGPUModelRunner
True  -> LwdEdgeGPUModelRunnerV2
```

worker 只负责：

- 校验 GPU host 配置；
- 构造选中的 runner；
- 初始化 host UCX 与 comm service；
- 将 EMBED/UNEMBED 分发给共享执行核心；
- 在无 LWD batch 时返回当前 watermark；
- 跳过完整模型 warmup 和 graph capture；
- 在 shutdown 时按顺序释放 comm service、host channels 和原生资源。

版本协议复用 main 现有机制：worker 返回实际 `runner_kind`，engine 校验所有 rank 一致，边云握手双方也必须一致。缺省按 V1 处理；V1/V2 不匹配时 fail-closed，不做静默降级。

## 7. 支持矩阵与边界

| 边侧 | 云侧 | 数据面 | 目标状态 |
| --- | --- | --- | --- |
| GPU V1/V2（边云版本必须一致） | NPU 同版本 | host UCX | Qwen3.6-27B、DSV4.1 **文本场景**真机精度正常，长短序列性能与 main 基本一致；多模态完成模型级回归，图片输入真机及其他版本和场景待回归 |
| NPU V1 | NPU V1 | HCCL 或 host UCX | 公共代码上移与 CPU UT 完成，真机待回归 |
| NPU V2 | NPU V2 | HCCL 或 host UCX | 保留 main 候选并补验证 |
| V1 | V2 | 任意 | 握手拒绝 |
| V2 | V1 | 任意 | 握手拒绝 |

首期 GPU 边侧边界：

- host `in_process`；sidecar 不在本次范围。
- TP=1、PP=1、DP=1、BF16。
- Qwen3.5/Qwen3.6 与 DSV4/DSV4.1 使用已迁移的专用 builder。
- 边侧不做 CUDA graph capture；云端 V2 的 eager/PIECEWISE/FULL 验证沿用既有 MRV2 文档，不把“边侧 V2 支持”误写成所有图模式已验证。

## 8. 数据与生命周期不变量

以下协议在 V1/V2 间不得改变：

- `LwdConnectionId` 是 UP inflight、watermark、窗口和 DOWN payload 的完整键。
- RangeNotify 只负责 early-recv hint；D2H/staged 完成后的累计 arrival 才推进 W1。
- UP payload 布局仍为 embeddings、可选 expert-id 段、可选 Engram 段。
- 原始 prompt ids 保留在边侧；跨 chunk Engram lookback 只在边侧读取已保存 prompt。
- DOWN 只传输 hidden state、rank、计数与必要元数据；边侧通过 `compute_logits()` 和 `select_token_batch()` 回放 token。
- 请求结束、abort、preemption 和 refill 释放或重建同一份 MM/Engram/发送状态。
- host staging、seqno 和 watermark 的正确性优先于性能优化；不得为绕过慢链路改变传输语义。

## 9. 验证设计

### 9.1 CPU UT（新增清单需人工审查）

1. V1/V2 worker 按既有开关选择正确 runner，且 `runner_kind` 与实际一致。
2. V1/V2 都接受原生 `load_dummy_weights` 调用；dummy 模式使用 `load_format="dummy"`。
3. V1/V2 使用同一个 `LwdEdgeModelLoader` 和 builder，模型与 Hash/Engram 状态只初始化一次。
4. V2 不调用原生完整 `load_model()`，不依赖 model state/sampler；`get_supported_tasks()` 仍返回 generate。
5. V1/V2 空 KV 配置通过；非空 tensor/group fail-fast。
6. 相同输入下共享执行核心的 embedding、UP layout、rank-replay 和 watermark 一致。
7. 多连接下 watermark、发送失败与请求释放按完整 `LwdConnectionId` 隔离。
8. V1/V2 不匹配的 engine/worker/边云握手均失败。
9. GPU/NPU host 后端的设备 index、stream、event 和 shutdown 行为回归。
10. 既有 V1 测试全部迁移并运行，不能通过删除测试掩盖接口变化。
11. DSV4/DSV4.1 多模态 builder 必须经真实 `ModelConfig` 和 `LwdEdgeModelLoader` 构造，保留原生视觉编码与 embedding merge，且不创建 decoder。
12. 使用真实 safetensors checkpoint 走完整 `loader.load_model()`，逐参数校验视觉、aligner、delimiter、有效词表 embedding 与 lm_head 权重。
13. DSV4 纯文本配置仍构造轻量语言模型，DSV4.1 保留原生多模态 wrapper；未知 architecture 继续 fail-fast。
14. LWD 模型测试目录必须接入现有 CPU Buildkite 步骤，确保后续改动实际触发回归。

### 9.2 真机 ST

GPU->NPU 的 V1/V2 分别覆盖：

- Qwen3.6 与 DSV4.1，greedy 单请求、短序列、长序列和 bench 并发；
- chunked prefill、混合 batch、abort、prefix/refill 和 preemption；
- host staging 耗尽、发送失败、重连和请求级失败隔离；
- 与集中式或已验证 V1 的逐请求精度对照；
- UP/DOWN 实际带宽、TTFT、吞吐和内存基线。

NPU->NPU 必须回归：

- HCCL 与 host UCX；
- V1/V2；
- 多连接与不同 source-rank endpoint；
- prefix、abort 和传输失败场景。

真机验证前若发现链路吞吐异常，应先独立测量网络与 UCX 带宽，不修改调度器或 gate 来掩盖数据面问题。

### 9.3 本次实现与验证记录

- 公共 host 数据面位于 `vllm/distributed/lwd/host/`，公共类型、future 与加扰位于其上一级；Ascend 通过兼容入口直接复用，HCCL 专用实现仍由 Ascend 持有。
- 边侧执行核心位于 `vllm/v1/worker/lwd_edge/lwd_edge_execution.py`；GPU V1/V2 分别继承对应原生 runner，并共用 `LwdEdgeModelLoader` 与模型专用 builder。
- 普通 Windows Python UT 已覆盖 host 后端构造、真实小模型 builder、V1/V2 dummy 加载、空 KV、非空 KV 拒绝、无 V2 model-state/sampler、worker 版本选择与边云版本握手。
- vllm 的 host、模型和 V1/V2 合并回归为 16 passed，版本握手为 7 passed；Ascend 数据面与边侧回归为 156 passed，云侧 worker restart 为 4 passed。
- Ascend 回归另有一条与本次无关的既有失败：`test_edge_share_shared_engine_owns_every_logical_edge` 的测试数据让不同地址的 cloud 使用不同 `ctrl_port`，被公共拓扑校验拒绝。本次未通过修改业务校验或测试数据掩盖它。
- 两仓均执行变更文件 pre-commit；未运行 WSL。真机结果见第 9.4 节，不再记为“未执行 GPU/NPU 真机 ST”；第 9.2 节其余组合和故障场景仍需按矩阵回归。

### 9.4 文本场景真机验证结果

以下**文本场景**结果来自实际部署环境中的两仓联合真机验证，由验证执行者提供；本文不补造未提供的日志、截图或性能数值。

| 模型 | 场景 | 精度 | 短序列性能 | 长序列性能 |
| --- | --- | --- | --- | --- |
| Qwen3.6-27B | 文本 | 正常 | 与 main 基本一致 | 与 main 基本一致 |
| DSV4.1 | 文本 | 正常 | 与 main 基本一致 | 与 main 基本一致 |

本结果覆盖当前实际部署的文本配置，不扩展标记为多模态、V1/V2 全组合、NPU->NPU HCCL、sidecar、多连接、prefix/refill、preemption、abort、重连及其他故障场景均已验收；这些项目仍按第 9.2 节回归。

### 9.5 DSV4/DSV4.1 多模态修复与回归

问题只出现在 vllm 的 GPU 专用 edge loader：旧 DSV builder 仅创建文本 embedding/lm_head，丢失视觉塔和原生 `embed_multimodal` 接口；带视觉塔的 DSV4 配置还会被 `ModelConfig` 转成 `DeepseekV4ForConditionalGeneration`，旧注册表没有该 architecture。Ascend 原生视觉模型与云端执行不需要为此复制一份修改。

修复后的 DSV4/DSV4.1 使用原生多模态 wrapper，保留视觉编码、aligner、delimiter 和 embedding merge；语言子模型继续使用无 decoder 的 `LwdEdgeModel`。真实 safetensors 回归覆盖完整加载与 post-load，并检查外层 VL mapper 不会重复改写语言权重名称。

新增或扩展的测试清单（需人工审查）：

| 测试 | 覆盖行为 |
| --- | --- |
| `test_deepseek_builders_construct_only_embed_and_head` | DSV4 纯文本轻量路径与 DSV4.1 无 decoder 语言子模型 |
| `test_deepseek_multimodal_builder_encodes_and_merges_images` | 两种模型经真实配置和 loader 构造，实际执行视觉前向、原生 `embed_multimodal` 与 embedding merge |
| `test_deepseek_multimodal_loader_loads_real_checkpoint` | 两种模型从真实 safetensors 完整加载，逐参数校验视觉及有效词表权重，覆盖 `embed.weight`/`head.weight` 映射 |

修复前，同一新增回归分别复现 `No dedicated LWD edge builder for DeepseekV4ForConditionalGeneration` 与 `AttributeError: 'LwdEdgeModel' object has no attribute 'embed_multimodal'`。修复后执行：

```bash
./.venv/Scripts/python.exe -m pytest \
  --confcutdir=tests/model_executor/models/lwd \
  tests/model_executor/models/lwd/test_lwd_edge_builders.py \
  tests/model_executor/models/lwd/test_lwd_edge_model.py -v
# 9 passed

./.venv/Scripts/python.exe -m pytest \
  --confcutdir=tests/v1/worker \
  tests/v1/worker/lwd_edge/test_lwd_edge_worker.py \
  tests/v1/worker/lwd_edge/test_lwd_edge_execution.py \
  tests/v1/worker/gpu/lwd/test_edge_model_runner.py -v
# 11 passed
```

Windows 本机运行使用 `PYTHONPATH=.test-shims` 提供缺失的外部依赖入口，仅将无 accelerator 环境下的 `torch.accelerator.empty_cache` patch 为 no-op；模型构造、真实权重 IO、post-load 和数值断言均保留。测试目录同时接入现有 CPU LWD Buildkite 步骤。

Ascend 定向 UT 受本机 NPU 依赖阻塞，不能记为通过：常规测试配置探测需要匹配的 vllm 版本与 `deepseek_v4` 配置模块，独立视觉测试还缺 `vllm_ascend._build_info` 或 `torch_npu`；`test_lwd_edge_mm_refill.py` 收集 8 条后在 setup 阶段全部因缺 `_build_info` 报错，并非业务断言失败。

**GPU edge -> NPU cloud 的 DSV4/DSV4.1 图片输入真机精度与性能仍待复测**，上述模型级 GREEN 不替代端到端验收。

## 10. 实施顺序与功能提交边界

每个功能提交必须包含对应 UT、必要日志和 DCO sign-off，不把多个独立功能混成一个提交。

1. `docs(lwd): design GPU edge V1 and V2 migration`
   本文档及模块现状说明。

2. `refactor(lwd): move the host data plane into vllm`
   上移公共 host 数据面；NPU 切换公共调用；保留 main 的动态连接与失败语义。

3. `refactor(lwd): share edge execution across devices and runner versions`
   抽取共享执行 mixin，Ascend V1/V2 改用公共实现，跑 NPU 回归。

4. `feat(lwd): add the V1 GPU edge worker and model loading`
   迁移 GPU V1、专用模型与 loader，恢复已验证路径。

5. `feat(lwd): add the V2 GPU edge runner lifecycle`
   新增 V2 runner、worker 选择、空 KV 与版本一致性测试。

6. `docs(lwd): update the GPU edge migration module map`
   完成实现后同步两仓 `AGENTS.md`、模块地图和真机验证状态。

7. `fix(lwd): preserve DeepSeek multimodal edge execution`
   修复 DSV4/DSV4.1 GPU 边侧原生多模态接口、视觉权重加载与真实 checkpoint 回归，并将模型测试接入 CPU CI。

临时诊断、无关调度试验及其 revert 不纳入迁移提交。

## 11. 评审关注点

- 是否接受“V2 原生构造 + 专用 edge loader，而不进入完整 model-state/sampler 加载链”的边界。
- 是否接受边云 V1/V2 必须一致，而不是本期支持混合 runner 版本。
- 公共 host 上移是否完整保留 main 的动态扩缩容和失败隔离，避免旧分支覆盖新功能。
- 是否同意先抽取公共执行并验证 NPU，再接 GPU V1/V2，以减少两路同时回归的风险。
- 是否需要按架构改动规模创建 RFC issue，并让两仓后续 PR 关联同一 RFC。
