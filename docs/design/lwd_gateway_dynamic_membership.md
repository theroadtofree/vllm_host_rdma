# LWD 动态成员方案 A：独立 Coordinator 与有界云池

> 状态：**设计草案，尚未实现**。本文的新 YAML、HTTP 接口、成员协议、运行时拓扑和端口合并均为目标设计，当前代码不能直接加载或执行。
>
> 基线：vllm `980cb90cf6a7430352ac7190b721dc954a8c204e`；vllm-ascend `03f15c5acb4ef3eba5a5364278d8657aaaacf864`。
>
> 适用范围：`scene=lwd_cluster`、`deployment.data_plane_comm=host`、UCX `in_process`、保留外部 API 网关。HCCL device 数据面的动态建组不在本文范围内；sidecar 的按连接拆除需要另行适配。

## 1. 目标、边界与核心结论

外部 API 网关继续只负责每个 prefill 请求的选云、prefix cache 和用户用量，不承担 LWD 成员管理。**网关通过自身已有的云配置/发现机制得知云业务地址，该配置不在本方案范围内；不存在云或 Coordinator 向网关注册上游的环节。** 本方案新增 LWD 自有的高可用 Coordinator，只负责名称目录、云池分配、成员计划和容量准入，不进入推理数据路径。

必须满足：

- 新增边时，除新边自身外，其他边云不修改 YAML、CLI、环境变量或拉起脚本，也不重启。
- 新增云时，除新云服务自身外，其他边云不修改配置或拉起脚本；既有进程不重启。
- 控制面和数据面均在真实请求前预建，请求热路径不发现成员、不建链。
- 云提供可分配的地址范围；边只连接所属云池，不为了选 prefix 临时连接全部云。
- 监听尽量集中在云侧，边不监听 LWD 入站端口。
- 云复用组 batch 后必须按边身份正确拆回 DOWN、abort 和 usage。

核心原则：

1. 动态 YAML 复用现有通用配置，只保存本节点 `name` 和本实例 `dp[]`；云服务保存自己的完整 `dp[]`。
2. 同一云服务的所有机器使用**完全相同的 `name` 和完整 `dp[]`**，运行时将该 `name` 作为 `cloud_name`。
3. 云服务只依赖自身共享配置即可启动，不依赖边清单或边在线；本服务全部 DP 的 Engine/Worker、coord/ctrl/data listener 自检查完成后才进入 `SELF_READY`，此后 DP0 才成功响应边侧 GET。
4. 只有云 DP0 响应动态发现并提供 Descriptor、PREPARE/STATUS/RELEASE 等成员建链接口；所有 DP 都保留各自网关业务 HTTP listener，处理 `/v1/chat/completions`、prefix 和 usage。
5. 边从云 DP0 获取描述，在内存中构建 `(edge_name, cloud_name, dp_idx)` 连接，不回写拓扑 YAML。
6. READY 是**每边、每云、每 DP 的连接属性**：某边到某云全部 DP READY 后，该边即可把该云列入本地可用集合；云不等待、也不需要感知其他边 READY。
7. 边在自身未完成必要预建时不开放请求；网关若选中该边本地未 READY 的云，边 fail-closed，不在热路径补链。网关选云和边连接视图是不同事实，不能由云代替边做准入。
8. 不使用边/租户 IP 段做身份或准入校验；边身份由认证身份与 `edge_name` 绑定，边 IP 只作为易变的网络属性。

## 2. 名称身份与请求归属

### 2.1 删除全量数值实例拓扑

动态模式不再要求：

- `instance_id`；
- 全量 `edges[]/clouds[]` 及其中的数值 `id`；
- `edges_num/clouds_num`；
- 全量 `instance_links`；
- 实例 ID 从 0 连续、实例数与清单一致、所有实例 DP 数相同等静态校验。

`dp_idx` 仍保留，但它是某朵云内部全局唯一的 DP 编号。同一云服务所有机器保存完整 `dp[]`，编号覆盖 `0..D-1`；各进程按自己的 DP rank 使用对应条目，不裁剪本机子集。不同云服务可有不同 DP 数。

动态协议连接键为：

```text
LwdConnectionKey(
    edge_name: str,
    cloud_name: str,
    dp_idx: int,
)
```

请求使用 `(edge_name, request_id)` 作为逻辑命名空间，不能只使用 request ID，否则多边复用云时会混淆。

名称不是认证凭证。仍需校验名称非空、长度和字符集；同一在线名称不能绑定两个不同 boot/incarnation；重名冲突必须拒绝。取消的是全量数值拓扑强校验，不是取消身份冲突、协议版本和安全检查。

静态模式保留旧数值 `LwdConnectionId` 和线协议；动态模式使用字符串名称连接键及显式协议版本，不能混用 int/string 映射键。

### 2.2 云复用时拆 batch 回边

```text
请求进入云DP
  → RequestContext.connection = (edge_name, cloud_name, dp_idx)
  → 本DP可将多个edge_name的请求组成一个计算batch
  → 每个batch row仍保存自己的ConnectionKey和request_id
  → DOWN builder按edge_name/ConnectionKey分组
  → 使用该连接的DOWN send IO和seqno
  → 边按cloud_name/dp_idx/session校验，再按request_id归还本地请求
```

- 不能用云侧 batch 行号、裸 `dp_idx` 或数组位置决定回哪个边。
- 同一个云 DP 可同时服务多边；每边 DOWN carrier、MQ、future、abort 和 seqno 独立。
- 日志、指标、abort、usage 均使用同一名称身份，避免控制面和数据面使用两套标识。

## 3. 云描述与运行时建链

### 3.1 CloudDescriptor 是建链事实源

云根据自身共享配置生成描述，直接把本服务的 `name` 作为 `cloud_name`，不另设云名称字段；由 DP0 coord 返回：

```json
{
  "protocol_version": 1,
  "cloud_name": "cloud-az1-023",
  "boot_id": "cloud-boot-uuid",
  "config_revision": "shared-cloud-config-sha256",
  "coord_addr": "10.30.0.23",
  "coord_port": 18000,
  "capability_digest": "model-block-qos-protocol-digest",
  "dp": [
    {"dp_idx": 0, "addr": "10.30.0.23", "ctrl_port": 18100, "data_port": 18200},
    {"dp_idx": 1, "addr": "10.30.0.24", "ctrl_port": 18100, "data_port": 18200}
  ]
}
```

描述接口的 URL 使用 Coordinator 下发的目标云 DP0 地址，请求不带 body，也不经过 API 网关：

```http
GET /v1/lwd/descriptor HTTP/1.1
Host: 10.30.0.23:18000
Accept: application/json
```

成功响应的 body 就是上面的 JSON，并携带 `ETag: "descriptor-sha256"`。该 ETag 是后续 PREPARE 的 `descriptor_revision`，由 DP0 对规范化后的完整描述计算；不能把 JSON 字段拼接顺序当作摘要算法。

| 字段 | 含义 | 必要性 |
| --- | --- | --- |
| `protocol_version` | CloudDescriptor 的线协议版本，不是 vLLM 或模型版本 | **必需**：边云据此确认字段和语义兼容；不支持时必须拒绝，不能按猜测解析 |
| `cloud_name` | 云服务名称，直接取该云共享 YAML 的本节点 `name` | **必需**：作为逻辑云身份，区分同 IP 的不同服务，并构成连接键和请求归属 |
| `boot_id` | 云服务本次启动的随机标识，每次整体重启都改变 | **必需**：区分同名云的不同 incarnation，隔离旧 socket、旧会话和迟到消息 |
| `config_revision` | 同云共享配置的规范化摘要，同云所有机器必须一致 | **必需**：检查共享配置是否一致，并识别 DP 拓扑或能力配置变化；它不是运行时成员版本 |
| `coord_addr` | 提供本描述的云 DP0 对外协调地址 | **保留**：虽然首次 GET 已经知道该地址，它用于自描述、成员记录和发现结果一致性校验；不是其他 DP 的地址 |
| `coord_port` | 云 DP0 的协调 HTTP 端口，供后续 PREPARE/STATUS/RELEASE 使用 | **保留**：与 `coord_addr` 一起固定本次会话的协调入口；不表示每个 DP 的网关业务端口 |
| `capability_digest` | 对模型、层切分、数据面能力、QoS 和协议能力等规范化后计算的兼容性摘要 | **必需**：在分配连接资源前发现不兼容，避免建立无法正确传输或执行的链路 |
| `dp` | 本云服务完整 DP 数组，每项描述一个 DP 的 ZMQ/UCX 建链数据 | **必需**：边据此得到 `D=len(dp)` 并逐 DP 建链，无需在边 YAML 复制云端 DP 清单 |
| `dp[].dp_idx` | 云内全局 DP 编号，与原生 `data_parallel_index` 对应 | **必需**：标识连接、选择目标 DP，并防止跨机或同机多 DP 串路 |
| `dp[].addr` | 该 DP 的控制面和 Host 数据面所在地址 | **必需**：边分别向各 DP 所在机器发起 ZMQ/UCX connect；它不是 HTTP `coord_url` |
| `dp[].ctrl_port` | 该 DP 的 ZMQ ROUTER 控制面端口 | **必需**：边的 DEALER 用它建立预控制链；一个 listener 可接受多条边连接 |
| `dp[].data_port` | 该 DP 的共享 UCX listener 端口，UP/DOWN 复用 | **必需**：边在真实请求前建立双向数据通道；它不是每边新增一个端口 |

`config_revision` 描述“共享配置输入是否相同”，`descriptor_revision`（ETag）描述“边本次实际拿到的完整描述是否相同”，后者还覆盖 `boot_id` 和实际 DP 连接数据。二者用途不同，不能互相替代。

Coordinator 只返回边所属池及云 DP0 coord 地址，不复制 DP 的 ZMQ/UCX 拓扑。边从 `dp[]` 得到 `D=len(dp)`，不配置云端 DP 数量，也不需要 `cloud_dp_size`、`expected_dp` 或节点聚合字段。

**边侧描述不包含各 DP 的 `coord_port/coord_url`。** 这些 HTTP 地址由网关自身已有的云配置/发现机制维护，只供网关转发真实 prefill 请求，边不直接访问，Coordinator 也不收集或发布这些地址。边只从描述获取 `dp[].addr/ctrl_port/data_port` 来预建 ZMQ/UCX。若未来支持无网关直连模式，再按需向边暴露各 DP 的 probe/activate 地址。

### 3.2 预建链流程

云自启动使用 `BOOTING -> SELF_READY` 门控：同云各机器只凭共享配置启动本机 DP，DP0 等待原生 DP 组、本服务全部 Engine/Worker、各 DP coord/ctrl/data listener 和内部控制面自检完成。此过程不需要任何边在线，也不以 Coordinator 可访问作为本地启动前提。`SELF_READY` 前 DP0 对 GET 返回 `503 NOT_READY`，不得返回可被误用的部分描述；完成后才返回完整 CloudDescriptor。该状态只表示“云自身可接受建链”，与任何边的 READY 状态以及网关是否已配置该云无关。

```mermaid
sequenceDiagram
    autonumber
    participant C as 云服务共享配置/Engine
    participant O as LWD Coordinator
    participant D as 云DP0 coord
    participant E as 边运行时拓扑构建器
    participant X as 边ZMQ/UCX

    C->>C: 同云所有机器读取相同name和完整dp[]
    C->>C: 每DP绑定coord/ctrl/data，仅DP0开放动态建链路由
    D->>O: 注册cloud_name、DP0 coord和能力摘要
    O-->>E: 下发本池云DP0 coord及pool_epoch
    E->>D: GET /v1/lwd/descriptor
    D-->>E: 返回全部DP的ZMQ/UCX连接数据与能力摘要
    E->>E: 校验boot/revision/协议/端口和本地容量
    E->>D: PREPARE(edge_name, descriptor revision, 全部DP)
    D-->>E: 接受并记录整云连接会话
    E->>X: 按描述与各DP建立DEALER及UP/DOWN connect IO
    X-->>E: 每个真实连接分别READY
    E->>E: 本边到该云全DP READY后加入本地可用集合
    E->>O: 仅上报本边在该云的READY状态
```

边本地只保存可重建、可按版本替换的运行时对象：

```text
CloudRuntimeView(
    cloud_name,
    boot_id,
    config_revision,
    descriptor,
    connections = {
        (edge_name, cloud_name, dp_idx): RuntimeConnection(...)
    },
)
```

DP0 配置完整不代表其他 DP 已 READY。边必须与每个 DP 分别完成控制面、UP/DOWN UCX、MQ/Worker 和心跳检查；配置返回、PREPARE 接受和全 DP READY 是三个阶段。Coordinator 的 READY 记录只用于描述对应边的进度和容量，不是云向其他边开放连接的前置条件。

### 3.3 DP 数量变化

单朵云一次 boot 内的 `dp[]` 和 `D` 不可变。改变 DP 数量时，只重启该云：

1. 该云所有机器同步修改共享 `dp[]`，以新 `boot_id/config_revision` 启动。
2. 旧 incarnation 由网关自身配置/健康检查机制停止分配新请求，再执行 DRAIN；该网关操作不在本方案内。
3. 新 incarnation 全部 DP 进入 `SELF_READY` 后，各边独立清理旧 boot 连接，按新描述重新 PREPARE 和逐 DP 建链。
4. 每边只根据自身到该云的全 DP READY 结果更新本地可用集合，不等待其他边。

其他边云不修改 YAML。第一阶段不要求单云在线增删 DP。

## 4. 同机多云与跨机多 DP

### 4.1 统一规则

物理机器数量不等于云数量。动态模型只有两层：

| 层级 | 标识 | 职责 |
| --- | --- | --- |
| 云服务 | 全局唯一 `cloud_name` | 网关选云、云池、容量以及 prefix/usage 的逻辑服务单位；同名即同一服务 |
| 云 DP | 云内唯一 `dp_idx` | Engine/Worker、ZMQ/UCX 和组 batch 单位；DP0 同时是唯一动态成员协调入口 |

- 一个云服务的所有机器使用相同完整配置，包括本服务 `name`（运行时作为 `cloud_name`）、完整 `dp[]`、各 DP 的 coord/ctrl/data 端口和通用能力配置。
- 所有 DP 都保留 coord HTTP listener，继续处理本网关业务路由 `/v1/chat/completions`、`/health` 和 usage SSE，保持现有 prefix 查询、DP 选择和 usage 热路径，不增加 DP0 转发。
- 只有 `dp_idx=0` 开放 `/v1/lwd/discovery`、`/v1/lwd/descriptor`、`/v1/lwd/connections/*` 路由。其他 DP 对这些路径返回404或明确的“请访问DP0”，但仍响应本网关业务请求及 ZMQ/UCX 连接。
- 按 URL 路径和协议版本分流，不读取 prompt body 猜测消息类型。DP0 描述地址为 `dp[0].addr + dp[0].coord_port`；`boot_id` 由 DP0 为本次启动生成，描述版本由共享配置生成。
- 同机不同服务必须使用不同名称；同名响应按同一服务处理。相同名称、boot 和描述版本的重复响应去重，同名但描述冲突 fail-closed 并告警。
- 跨机只改变各 DP 的 `addr`，不改变 `(edge_name, cloud_name, dp_idx)` 连接身份。
- 网关自身配置中的多个 DP 业务地址仍归属同一个逻辑云服务，不会形成多个云服务身份。

### 4.2 一台机器运行多个云服务

同一台机器最多运行16个云服务，每个服务的 DP0 占一个固定协调端口槽位。

```mermaid
flowchart LR
    E["边<br/>edge_name=edge-xxx"]
    G["外部API网关"]
    subgraph H["同一机器 10.30.0.10"]
        CA["云服务A DP0<br/>cloud_name=cloud-a<br/>coord=18000 ctrl=18100 data=18200<br/>动态路由 + 网关业务"]
        CB["云服务B DP0<br/>cloud_name=cloud-b<br/>coord=18001 ctrl=19100 data=19200<br/>动态路由 + 网关业务"]
    end
    E -->|"经Coordinator定向PREPARE"| CA
    E -->|"经Coordinator定向PREPARE"| CB
    G -->|"按instance_id/engine_index选择业务coord"| CA
    G -->|"按instance_id/engine_index选择业务coord"| CB
```

```yaml
# cloud-a 服务配置
name: cloud-a
coordination: {enabled: true, listen_host: 0.0.0.0}
dp:
  - {dp_idx: 0, addr: 10.30.0.10, coord_port: 18000, ctrl_port: 18100, data_port: 18200}
```

```yaml
# cloud-b 服务配置
name: cloud-b
coordination: {enabled: true, listen_host: 0.0.0.0}
dp:
  - {dp_idx: 0, addr: 10.30.0.10, coord_port: 18001, ctrl_port: 19100, data_port: 19200}
```

- 拉起配置保证同机不同服务的名称及所有 DP 的 coord/ctrl/data 端口不冲突；启动 fail-fast。
- Coordinator 按服务名称和 DP0 coord 注册，不能把同 IP 不同服务合并。
- 每服务独立分池、建链和退出；同 IP、同 `dp_idx` 也不混淆。
- 各 DP 的 `coord_url` 由网关自身已有的云配置维护，不进入边侧描述，也不由云 DP0 或 Coordinator 向网关注册。
- 一个服务重启或 DRAIN 只影响自己；宿主机故障影响其上所有服务，资源按全部服务总量核算。
- 新增服务只使用自己的服务配置和未占用槽位，不要求其他边云修改配置。

### 4.3 一个云服务跨两台机器，共 2 DP

两台机器加载同一份完整配置；原生 DP 启动参数决定本进程 DP rank：

```yaml
name: cloud-az1-023
coordination: {enabled: true, listen_host: 0.0.0.0}
dp:
  - {dp_idx: 0, addr: 10.30.0.23, coord_port: 18000, ctrl_port: 18100, data_port: 18200}
  - {dp_idx: 1, addr: 10.30.0.24, coord_port: 18000, ctrl_port: 18100, data_port: 18200}
```

不同机器 IP 可以复用相同端口。DP1 的18000端口仍处理网关业务，但不响应动态建链路由。

```mermaid
sequenceDiagram
    autonumber
    participant B as 机器B：云DP1
    participant A as 机器A：云DP0
    participant E as 边
    participant O as LWD Coordinator
    participant G as 外部API网关（已有云配置）

    A->>A: 读取同一完整配置，绑定DP0 coord/ctrl/data
    B->>B: 读取同一完整配置，绑定DP1 coord/ctrl/data
    A->>A: DP0/DP1全部就绪后整云进入SELF_READY
    E->>A: 获取全部DP的ZMQ/UCX描述，不获取各DP coord_url
    E->>A: 向DP0 PREPARE整云连接
    A-->>E: 返回同一boot/revision/session
    E->>A: 与DP0建立ZMQ/UP/DOWN
    E->>B: 与DP1建立ZMQ/UP/DOWN
    E->>E: 校验两个真实连接全部READY并更新本地可用集合
    E->>O: 仅上报本边全DP READY
    G->>A: 按自身配置选择DP0时直连DP0处理prefix/usage
    G->>B: 按自身配置选择DP1时直连DP1处理prefix/usage
```

- DP0 必须等待原生 DP 组完成全 DP 启动和自检，使整云进入 `SELF_READY` 后才成功返回描述；DP1 缺失时保持 `BOOTING`，GET 返回 `503 NOT_READY`。此后每条边独立建链，云不等待其他边 READY。
- 其他 DP 不开放 Descriptor/PREPARE 动态路由，但保留网关 `/v1/chat/completions`、`/health` 和 usage SSE。
- 真实请求热路径不经过 DP0 转发另一 DP 的 HTTP、prefix 或 UCX 数据。
- 第一阶段任一 DP 所在机器或 DP0 协调入口故障，按整个云服务故障处理：网关按自身配置/健康检查停止选择该云，所有边拆除该云全部 DP 连接；恢复后由 DP0 以新 boot/revision 提供描述，各边独立重建。

### 4.4 DP 身份来源与本机配置选择

不是由进程在完整 `dp[]` 中按 IP 猜测身份，而是由原生 DP 启动器分配全局 DP rank：

1. 启动参数确定 `data_parallel_size=D`、本机 DP 数量和全局起始 rank。单机多 DP 通常从0启动全部 DP；跨机可采用 `node_rank` 推导或显式起始 rank，例如机器A承担全局DP0、机器B承担全局DP1。
2. `CoreEngineProcManager` 对每个本地 EngineCore 计算 `global_index=start_index+index`，将 `dp_rank=global_index` 传给 `EngineCoreProc.run_engine_core()`。
3. EngineCore 将它保存为 `parallel_config.data_parallel_index`。云 Engine/控制面使用 `dp[data_parallel_index]`，Host 数据面只保留 `connection.dp_idx == data_parallel_index` 的连接，并且只有 TP rank0 创建 listener/IO。
4. 独立非 MoE DP 会把 `data_parallel_rank` 重置为0，因此 LWD 必须使用保留原始全局编号的 `data_parallel_index`，不能读取重置后的 `data_parallel_rank`。

动态设计保持以下不变量：

```text
本进程data_parallel_index == 所选配置项dp_idx
本地监听地址/端口 = dp[data_parallel_index].addr/coord_port/ctrl_port/data_port
```

云 HTTP 服务当前在 EngineCore 创建前由父进程统一启动，不能只依赖子进程的 `data_parallel_index`。跨机共享完整配置时，启动层必须显式把本机 DP 范围传给 HTTP 服务：

```text
start = parallel_config.data_parallel_rank
count = parallel_config.data_parallel_size_local
local_dp_indices = [start, start + count)
```

HTTP 服务只为 `local_dp_indices` 绑定 coord listener；EngineCore 和 Host 再分别按自己的 `data_parallel_index` 选择配置。这样机器A只绑定DP0，机器B只绑定DP1，不需要为两台机器裁剪 YAML。启动时必须校验配置中的 `dp[i].addr` 属于本机且全局 rank 不重叠、不遗漏。

## 5. PREPARE、状态机与真实请求

### 5.1 PREPARE

边直接调用目标云 DP0，不经过 API 网关：

```http
POST http://10.30.0.23:18000/v1/lwd/connections/prepare
```

```json
{
  "protocol_version": 1,
  "pool_epoch": 19,
  "edge_name": "edge-xxx",
  "edge_boot_id": "edge-boot-uuid",
  "cloud_name": "cloud-az1-023",
  "cloud_boot_id": "cloud-boot-uuid",
  "descriptor_revision": "descriptor-sha256",
  "dp_indices": [0, 1],
  "session": "connection-session-uuid",
  "capability_digest": "model-block-qos-protocol-digest",
  "membership_proof": "Coordinator签名计划"
}
```

POST body 的字段全部必填。它们都是运行时协议值，不写入边云成员 YAML。

| 字段 | 含义 | 必要性 |
| --- | --- | --- |
| `protocol_version` | PREPARE 请求的线协议版本 | **协议兼容**：必须与云支持的版本匹配；即使 GET 已成功，也不能假定 POST 的字段语义相同 |
| `pool_epoch` | Coordinator 已下发的云池计划版本 | **成员 fencing**：证明本次准入针对哪一版池计划；旧版本不得覆盖调池、退出或重启后的新状态 |
| `edge_name` | 请求建链的边名称，取边 YAML 的本节点 `name` | **路由与归属必需**：作为 `LwdConnectionKey` 的边身份，用于准入、资源记账、DOWN 拆回、abort 和 usage 归属 |
| `edge_boot_id` | 边进程本次启动生成的随机标识 | **边重启隔离**：区分同名边的不同启动实例，避免旧会话、旧心跳或迟到重试污染新连接 |
| `cloud_name` | 边希望连接的目标云服务名称 | **目标绑定必需**：必须与 GET 返回的 `cloud_name` 相同，防止把响应或请求误用到同机另一服务或其他云 |
| `cloud_boot_id` | 目标云本次启动标识，必须等于 GET 返回的 `boot_id` | **云重启 fencing**：若云已重启则拒绝旧建链请求，边必须重新 GET，不能复用旧地址和旧资源 |
| `descriptor_revision` | GET 成功响应的 ETag，即规范化 CloudDescriptor 的摘要 | **拓扑一致性必需**：把 PREPARE 精确绑定到已读取的 DP 地址、端口和能力描述，防止建链过程中混入另一版拓扑 |
| `dp_indices` | 本次要求预建的云内全局 DP 编号列表 | **整云原子准备**：第一阶段必须等于描述中的完整 `[0..D-1]`，不支持只建部分 DP；显式清单可发现漏读、截断或错误聚合 |
| `session` | 边为这一轮“整云全 DP 建链”生成的 UUID | **幂等必需**：同一轮网络重试复用该值，DP0 返回已有会话状态而不重复分配；换 boot、描述或重新发起建链时使用新 session |
| `capability_digest` | GET 返回的能力摘要 | **准入复核必需**：DP0 在分配资源前重新比较本云能力，不能只信任边在 GET 后自行作出的兼容判断 |
| `membership_proof` | Coordinator 对本次池计划签发的可验证证明，绑定边、云和 `pool_epoch` | **授权与一致性必需**：云无需在每次 PREPARE 同步调用 Coordinator，也能验证该计划确实由 Coordinator 签发；它不能由裸 `pool_epoch` 替代 |

`pool_epoch` 只是版本号，`membership_proof` 才提供该版本的来源和授权证明；二者均不替代 mTLS 身份认证。同一个 `session` 重试时，其余字段必须逐字保持相同；若内容不同，DP0 应返回冲突而不是改写原会话。POST 不重复携带各 DP 地址和端口，因为这些事实已经由 `descriptor_revision` 指向的 GET 描述唯一确定。

语义：

- 不含用户 prompt，不调用模型，不生成 token。
- 不调用现有 `/v1/lwd/probe`，不创建 prefix reservation，不写用户 usage。
- 明确指定云名称和 boot，不经过推理负载均衡。
- 云只接受 `SELF_READY` 后的 PREPARE，校验认证身份与 `edge_name` 的绑定、池版本、描述版本、协议和容量；不校验边/租户 CIDR。
- 同一连接、session 和描述版本重复调用返回当前状态，不重复分配。
- `202 PRECONNECTING` 不代表 READY；边通过同一 coord 查询状态，直到 READY 或有界超时。
- PREPARE 只发送 DP0；每个 DP 的真实连接就绪结果由边汇总上报。

### 5.2 连接状态机

```mermaid
stateDiagram-v2
    [*] --> DISCOVERED: 获得池内云coord地址
    DISCOVERED --> DESCRIBED: 获取并校验CloudDescriptor
    DESCRIBED --> REGISTERED: PREPARE准入、ZMQ注册与参数交换完成
    REGISTERED --> PRECONNECTING: 按云DP描述创建UP/DOWN、MQ、Worker状态
    PRECONNECTING --> READY: 双向UCX + MQ/Worker + 心跳全部就绪
    PRECONNECTING --> DOWN: 有界超时或失败，回滚半连接
    READY --> DRAINING: 本连接退出并停止接收新请求
    DRAINING --> DOWN: 在途请求与usage drain完成，按连接释放
    READY --> DOWN: 心跳/链路故障，在途请求按故障语义失败
    DOWN --> DISCOVERED: 仅接受新boot/revision和新session
```

三种状态不能混淆：

- **云 `SELF_READY`**：本云全部 DP 已启动并完成 listener/内部控制面自检，可以接受边建链；与边状态无关。
- **边到云 READY**：本边到该云的全部 DP 连接均 READY，边据此将该云加入本地可用集合；云不等待其他边。
- **边初始可服务**：新边已连接本池当前计划内所有云的全部 DP，才开放自己的请求入口。运行中新增的云仍逐边独立预建；网关选中本地未 READY 云时 fail-closed。

### 5.3 真实请求不经过成员控制面

```mermaid
sequenceDiagram
    participant U as 用户
    participant E as 边
    participant G as 外部API网关（已有云配置）
    participant C as 本池且与该边READY的云/DP

    U->>E: Chat Completions
    E->>G: 使用本池URL
    G->>G: 按现有机制选云、prefix cache和用量处理
    G->>C: 转发真实请求
    C-->>G: 复用启动消息 instance_id=云name / engine_index=dp_idx / prefix_nonce
    G-->>E: 透传启动消息
    E->>E: 校验instance_id/engine_index属于本池READY集合
    E->>C: RequestNotify携带edge_name和连接会话
    C-->>E: 按ConnectionKey拆分并返回DOWN
    C-->>G: usage_start/真实usage/结束
    G-->>E: 既有usage SSE
```

边收到本地未 READY 或非本池云时，必须拒绝并上报成员视图不一致，不能临时建链或静默转发其他云。边身份继续复用现有 `X-Edge-Cloud-Edge-Id` 请求头，动态协议版本把它的值定义为边 `name`，静态模式仍是十进制数值 ID；网关只透传，不解析 `edge_name` 的 LWD 语义，只按自己的路由池和已有云配置选云。

网关按 `(instance_id, engine_index)` 管理业务上游，其中 `instance_id` 等于云 `name`，`engine_index` 等于 `dp_idx`；选中后直接访问该 DP 的 `coord_url`，不经过 DP0 中转，因此相对现有实现不增加 HTTP 往返、prompt 拷贝或 prefix/usage 转发。DP0 的发现、PREPARE 和成员状态处理必须异步、有界并限速，不能与网关业务共享 event loop 时长时间阻塞，避免动态建链影响 prefix 查询和选云热路径。

## 6. Coordinator 架构与云池

### 6.1 组件职责

```mermaid
flowchart LR
    subgraph Own["LWD 自有管理面"]
        CO["LWD Coordinator 集群<br/>名称目录 / 云池 / 容量 / 计划<br/>逐边READY / DRAIN / fencing"]
        DB[("一致成员目录<br/>pool_epoch / plan_revision / lease")]
        CO --- DB
    end

    GC[("网关自身已有云配置/发现<br/>不属于本方案")]
    GW["外部 API 网关<br/>pool路由 + prefill选云<br/>prefix cache / usage"]
    GC --> GW

    subgraph Edge["边：edge_name + 通用配置"]
        EM["成员客户端"]
        EP["按云描述PREPARE / 本边READY上报"]
        EC["ZMQ DEALER + UCX connect"]
        EM --> CO
        CO -->|"本池云coord地址与gateway.url"| EP
        EP --> EC
    end

    subgraph Pool["一个逻辑云池，最多K朵云"]
        CA["云A<br/>cloud_name + 完整DP列表"]
        CB["云B<br/>可有不同DP数"]
    end

    CA -->|"注册自身摘要和DP0 coord"| CO
    CB -->|"注册自身摘要和DP0 coord"| CO
    EP -->|"直连云coord获取DP描述"| CA
    EP -->|"直连云coord获取DP描述"| CB
    EC <-->|"预建控制面与UP/DOWN"| Pool
    Edge -->|"真实请求走本池URL"| GW
    GW -->|"按自身云配置选云"| Pool
```

Coordinator 负责名称目录、租约、云池分配、容量准入、候选云计划、逐边 READY 记录和 DRAIN 协调。云 DP0 只提交自身名称、发现地址和能力摘要，不提交各 DP 网关业务地址。Coordinator 不生成或保存云 DP 的 ZMQ/UCX 拓扑，不处理真实请求选云、prompt、prefix 内容、用户 usage 或 UCX 数据转发。网关云配置由网关自身维护，真实请求热路径没有 Coordinator RPC。

### 6.2 固定逻辑云池

预先在网关配置有限数量的池路由：

```text
/lwd/pools/00/v1/chat/completions → pool 0 的已有云上游
/lwd/pools/01/v1/chat/completions → pool 1 的已有云上游
...
/lwd/pools/49/v1/chat/completions → pool 49 的已有云上游
```

- 每池最多 `K` 朵云，每边只属于一个池。
- 边从 Coordinator 获得 `pool_id`、本池 `gateway.url` 和云 DP0 coord 地址列表。
- 边逐云获取描述，按各自 `D` 建链。
- 网关在池内执行原有 prefix/cache/load 选云；池内云业务地址由网关自身配置维护。
- 新增边复用现有池；新增云加入有余量的池；无关池无感知。
- 超出预配置池范围时需扩展网关路由模板，但不改既有边云配置。

代价是 prefix 选择范围收敛到本池，不能先在全部云找全局 prefix winner 再临时建链。

### 6.3 新云加入与逐边 READY

```mermaid
sequenceDiagram
    autonumber
    participant C as 新云DP0
    participant O as LWD Coordinator
    participant E as 目标池内各边（相互独立）

    C->>C: 全DP启动和自检后进入SELF_READY
    C->>O: RegisterCloud(cloud_name, DP0 coord, 能力摘要)
    O->>O: 分配云池并生成签名计划
    O-->>E: 只下发新云DP0 coord地址和pool_epoch
    E->>C: 各自获取不含各DP coord_url的完整CloudDescriptor
    E->>C: 各自PREPARE并与各DP建立ZMQ/UP/DOWN
    E->>E: 各自按本边全DP READY更新本地可用集合
    E->>O: 各自ReportReady(pool_epoch, descriptor_revision, 全DP)
    O->>O: 分别记录每条边的进度
```

某边建链失败只影响该边的本地可用集合和重试，不阻塞其他边。Coordinator 只记录各边进度，云无需收集其他边的 READY 状态。

新增边必须与本池当前计划内所有云的全部 DP READY 后才 ACTIVE 并开放请求入口。Coordinator 串行化同池计划版本，避免成员计划丢更新；既有边独立后台预建新云，无需因其他边的进度而停止服务。

## 7. 完整目标配置与启动入口

### 7.1 配置复用原则与边侧配置

动态模式继续使用现有 `lwd_config.path/role` 启动入口和拓扑 YAML 的通用块，不另建一套平行配置体系。除本文统一删除 `deployment.mode` 外，静态模式的其余解析和行为保持不变；动态模式只取消全量实例清单投影。

下表覆盖本文边云 YAML 示例中的字段及动态改造直接使用的现有可选字段。“必需”以本文的 `lwd_cluster + host + API网关` 部署形态为准，不改变其他静态 scene 的既有语义。

| 字段 | 必需性与默认值 | 含义、用途和约束 |
| --- | --- | --- |
| `lwd_config.path/role` | 启动入口必需 | 这是 `--additional-config` 中的入口字段，不是节点 YAML 内部的键；`path` 指向节点 YAML，`role=edge/cloud` 决定本节点角色。只有静态模式继续要求 `instance_id` |
| `deployment.mode` | **删除，不再允许配置** | 当前 `LwdDeployment.mode` 被限定为只能取0，没有第二种模式，不提供有效选择；目标 YAML、静态模式和动态模式都删除它 |
| `deployment.scene` | 必需；本文固定 `lwd_cluster` | 选择边云集群拓扑语义；`edge_share` 不属于本文动态成员设计范围。它与已删除的 `mode` 不是同一个字段 |
| `deployment.dynamic_membership` | 动态部署必需为 `true`；缺省按静态模式 | 显式选择动态成员解析，防止把漏写 `edges/clouds` 的静态配置误判为动态配置 |
| `deployment.data_plane_comm` | 必需；本文固定 `host` | 使用 Host/UCX 数据面，边云是独立通信域；本文不支持 `device/HCCL` 动态建组 |
| `deployment.data_plane_host.deployment` | 可选，默认 `in_process`；本文只用该值 | UCX transport 运行在 Engine 进程内；`sidecar` 的按连接拆除不在首期范围 |
| `deployment.data_plane_host.up_buffer_size` | 可选，单位 MiB | 边到云 UP 单块缓冲区大小；省略时按模型和 `max_num_batched_tokens` 推导并向上32 MiB对齐。显式值用于覆盖推导，同一条链两边必须一致，并直接决定连接内存 |
| `deployment.data_plane_host.down_buffer_size` | 可选，默认32 MiB | 云到边 DOWN 单块缓冲区大小；同一条链两边必须一致，并计入每连接内存 |
| `feature_ctrl.enable_early_recv` | 可选，默认 `false`；示例显式关闭 | 是否启用 early-recv；它只影响接收调度，不代表连接 READY，也不能替代动态建链状态检查 |
| `feature_ctrl.scramble.enable` | 可选，默认 `false` | 数据面加扰开关，与成员发现和身份认证无关；示例关闭，启用时继续使用既有加扰参数和安全约束 |
| `name` | **必需，新增的本节点身份字段** | 边云共用同一个 YAML 键；按 `role` 映射为运行时 `edge_name/cloud_name`。同云所有机器相同，同机不同云服务必须不同 |
| `coordinator.url` | 方案 A 边云必需 | LWD Coordinator 的客户端入口，只用于注册、计划、READY和租约；不是外部 API 网关地址，也不进入推理数据路径 |
| `gateway.enabled` | 本文边云均为 `true` | 保留外部 API 网关的真实请求、prefix和usage流程；不表示由网关承担成员管理 |
| `gateway.url` | 方案 A 边侧启动时可省略 | 边访问本池的真实 prefill URL，由 Coordinator 按池下发；云侧不配置。静态模式仍按现有规则要求完整 URL |
| `gateway.connect_timeout` | 可选，默认10秒 | 边连接外部 API 网关的 HTTP 超时，不是云发现或 UCX 建链超时 |
| `coordination.enabled` | 本文边云均为 `true` | 启用既有 prefix/usage 协调；云各 DP 保留业务 listener，只有 DP0 额外注册动态成员路由 |
| `coordination.listen_host` | 云侧可选，默认 `0.0.0.0`；边侧省略 | 云协调 HTTP listener 的绑定地址；具体端口来自各 DP 的 `coord_port`，不新增统一监听端口 |
| `coordination.tenant_key_file` | 边启用协调时必需，除非既有 `placement_only=true` | 租户密钥文件路径，用于既有网关安全流程；文件内容不进入 YAML，也不是边唯一标识 |
| `coordination.consumer_id` | 可选 | 网关 consumer/租户身份，可被多个边共用；不能替代 `name` 做 DOWN 回边或连接路由 |
| `coordination.connect_timeout/probe_timeout` | 可选，现有默认分别10秒/25秒 | 既有协调客户端连接和探测超时；不用于替代方案 A 的成员计划或方案 B 的 CIDR 扫描控制 |
| `coordination.instance_id` | 动态模式不要求用户填写 | 仅为兼容旧内部接口；需要时由云 `name` 派生，不能再复制一份独立云身份 |
| `qos`、`control_plane`、`observability` | 可选，沿用现有默认值 | 原样复用 QoS、ZMQ控制面和观测配置；本文示例未展开，动态成员协议不新增同义字段 |

`dp[]` 仍复用现有 `LwdInstance/LwdDP` 模型。边只配置自己的 DP0，云配置本服务完整 DP 列表，不是把其他成员写进 YAML。

| `dp[]` 字段 | 必需性与默认值 | 含义、用途和约束 |
| --- | --- | --- |
| `dp_idx` | 每个 DP 必需 | 云内全局 DP 编号，必须唯一并从0连续；与原生 `data_parallel_index` 对应。边本实例只使用0 |
| `addr` | 每个 DP 必需 | 本实例 DP 的单播 IP；云用它发布 ctrl/data 地址。进程按 DP rank 选配置，不靠遍历 IP 猜身份 |
| `worker_count` | 可选，默认1 | 该 DP 的 TP/worker 数，必须与原生启动参数一致；只用于本侧执行和 peer-state，不放入边侧 CloudDescriptor |
| `ctrl_port` | 云每个 DP 必需；边省略 | 云 ZMQ ROUTER 控制面监听端口，多条边共享；边从 GET 描述获取云端值 |
| `data_port` | 云每个 DP 必需；边省略 | 云共享 UCX listener 端口，UP/DOWN复用；边只主动 connect，不监听 |
| `coord_port` | 云每个 DP 必需；边省略 | 该 DP 的网关业务 HTTP 端口；DP0另外提供动态路由，其他 DP 不提供。边描述不包含各 DP 的该字段 |
| `coord_url` | 云侧可选 | 本 DP 对外的 HTTP 地址；省略时由 `addr/coord_port` 推导，显式值用于 DNS、NAT或外部端口映射。网关通过自身已有配置获得该地址；不返回给边，也不由云或 Coordinator 向网关注册 |

Host 模式仍不配置 `hccl_world_size` 或 `dp[].ranks`。`deployment.mode` 的删除不是仅在动态模式忽略：后续实现必须删除 `LwdDeployment.mode`、固定 `ge=0,le=0` 校验、配置快照/摘要中的该键以及所有读取分支，并同步更新测试和配置样例；不能保留默认 `0` 作为隐藏兼容层。

云侧 `name` 就是 `CloudDescriptor.cloud_name`，边侧 `name` 就是连接键中的 `edge_name`，不允许再配置第二份可能不一致的名称。现有网关线协议继续复用 `instance_id/engine_index`：动态模式下 `instance_id` 携带云 `name`，`engine_index` 携带 `dp_idx`；静态模式的 `cloud-<数值id>` 行为不变。`coordination.instance_id` 不要求用户另行填写，动态运行时如需旧字段则由云 `name` 派生。`boot_id/config_revision/pool_epoch/session` 都是运行时生成或下发的值，不进入成员 YAML。

```yaml
deployment:
  scene: lwd_cluster
  dynamic_membership: true
  data_plane_comm: host
  data_plane_host:
    deployment: in_process
    up_buffer_size: 128
    down_buffer_size: 32

feature_ctrl:
  enable_early_recv: false
  scramble: {enable: false}

name: edge-xxx

coordinator:
  url: http://10.20.0.20:9000/v1/lwd/coordinator

gateway:
  enabled: true
  # 复用现有url字段，由Coordinator按pool填充

coordination:
  enabled: true
  tenant_key_file: /etc/lwd/tenant.key
  consumer_id: enterprise-a  # 可选；不是边唯一标识

# 复用本实例现有DP配置；不包含任何云端DP列表
dp:
  - {dp_idx: 0, addr: 10.10.0.31}
```

### 7.2 云侧配置

```yaml
deployment:
  scene: lwd_cluster
  dynamic_membership: true
  data_plane_comm: host
  data_plane_host:
    deployment: in_process
    up_buffer_size: 128
    down_buffer_size: 32

feature_ctrl:
  enable_early_recv: false
  scramble: {enable: false}

name: cloud-az1-023

coordinator:
  url: http://10.20.0.20:9000/v1/lwd/coordinator

gateway:
  enabled: true

coordination:
  enabled: true
  listen_host: 0.0.0.0

dp:
  - {dp_idx: 0, addr: 10.30.0.23, coord_port: 18000, ctrl_port: 18100, data_port: 18200}
  - {dp_idx: 1, addr: 10.30.0.23, coord_port: 18301, ctrl_port: 18101, data_port: 18201}
```

边只保留本实例的 `dp[]`，没有其他云服务的 DP 清单；云也没有边清单。同一云服务所有机器共享同一云侧配置。每个 DP 都配置自己的 `coord_port/coord_url`，供本 DP 提供网关业务 listener；`dp[0]` 同时提供动态发现。父进程按本机全局 DP 范围绑定这些 HTTP listener，只有 DP0 注册动态建链路由。边侧 `CloudDescriptor` 不返回各 DP 的 `coord_port/coord_url`；这些业务地址由网关自身配置维护，云 DP0 注册 Coordinator 时也不提交。

### 7.3 Coordinator 自有配置

Coordinator 只维护策略和目录，不复制云 DP 拓扑。云服务只与 Coordinator 管理面交互，不与其他云交互；网关的云业务地址配置完全独立：

```yaml
membership:
  allowed_cloud_cidrs: [10.30.0.0/16]
  registration_lease_seconds: 30

pools:
  route_base_url: http://10.20.0.10:8080/lwd/pools
  pool_count: 50
  max_clouds_per_pool: 4
  max_edges_per_pool: 19
  max_preconnecting_per_edge: 1
```

这些字段都属于 Coordinator 部署策略，示例数值不是协议硬编码默认值。它们不复制到边云成员 YAML，也不保存逐边或逐云连接清单。`allowed_cloud_cidrs` 限定的是**云注册来源**，不是边的地址；边和租户没有固定 IP 段，因此没有 `allowed_edge_cidrs`，也不按边来源 IP 准入。

| 字段 | 必需性 | 含义、用途和约束 |
| --- | --- | --- |
| `membership.allowed_cloud_cidrs` | 必需 | 允许向 Coordinator 注册的云地址范围，作为云侧网络准入的一层限制；不能替代 mTLS，也不包含或约束边地址 |
| `membership.registration_lease_seconds` | 必需，示例30秒 | 边云注册租约的有效期；超时用于标记故障成员、停止下发失效计划和回收其准入容量，不是 HCCL/UCX 执行超时 |
| `pools.route_base_url` | 必需 | 外部 API 网关预配置池路由的基础 URL；Coordinator 据此向边下发本池 `gateway.url`，不负责转发请求或维护云上游 |
| `pools.pool_count` | 必需，示例50 | 预配置逻辑云池数量，决定可用池路由范围；增加单个边云不修改它，超出容量时才做管理员级扩容 |
| `pools.max_clouds_per_pool` | 必需，示例4 | 每池最多接入的逻辑云服务数，即连接上限中的 `K`；同机多个云服务分别计数 |
| `pools.max_edges_per_pool` | 必需，示例19 | 每池 ACTIVE/JOINING 边的准入上限，用于限制云单 DP 连接数；实际准入还必须结合各云 DP 数和内存取更小值 |
| `pools.max_preconnecting_per_edge` | 必需，示例1 | 每边允许同时进行的整云 PREPARE 会话数，用于限制建链资源峰值；不是限制 READY 后的连接总数 |

网关根据自身已有的云配置/发现机制获得各 DP `coord_url`；新增或删除云时的网关配置、路由传播和健康检查属于网关既有运维流程，与 LWD 的边云 PREPARE/READY 正交。

### 7.4 启动入口

目标接口只传 `path/role`，不再传 `instance_id`：

```bash
vllm serve /models/model \
  --additional-config '{
    "lwd_config": {
      "path": "/etc/lwd/node.yaml",
      "role": "edge"
    }
  }'
```

当前 `LwdConfig` 仍要求 `instance_id`，实现时仅动态模式省略该字段，并从 YAML 读取本节点 `name`；静态 CLI、静态 `instance_id` 和其余静态 YAML 行为保持现状，但 `deployment.mode` 按7.1从静态和动态配置中统一删除。动态本地实例继续复用 `LwdInstance/LwdDP`，其中 `LwdInstance.name` 为必需项，数值 `id` 不再作为动态路由身份。

| 内容 | 存放位置 | 新增边云时是否变化 |
| --- | --- | --- |
| 本节点 `name` 和本实例 `dp[]`；云服务保存完整 `dp[]` | 新边自己的 YAML；新云服务所有机器共享配置 | 只在新边或新云服务自身创建 |
| Host、网关、安全等通用字段 | 各节点相同模板 | 否 |
| 云池、租约、云端地址范围和池路由策略 | Coordinator 自有配置 | 不因单个成员增减变化 |
| 云 DP 描述、连接、READY、路由 | 运行时内存 | 会变化，但不回写 YAML |
| 全量 edges/clouds/links、实例数和连续 ID | 动态模式删除 | 不再存在 |

## 8. 16 个云服务槽位与固定防火墙端口

目标方案中，每个实际 DP 都保留 coord/ctrl/data 三个 listener；只有 DP0 的 coord 额外开放动态建链路由，其他 DP 的 coord 仍处理网关业务：

| 监听 | 数量 | 作用 | 是否随边数增加 |
| --- | ---: | --- | --- |
| `coord_port` | 每云DP 1 | 所有 DP 处理网关真实请求、prefix/health/usage；DP0 另外处理 Descriptor/PREPARE/STATUS/RELEASE | 否 |
| `ctrl_port` | 每云DP 1 | 共享 ZMQ ROUTER，接受多条边 DEALER | 否 |
| `data_port` | 每云DP 1 | 共享 UCX listener，接受各边 UP/DOWN | 否 |
| 边 LWD listener | 0 | 边全部出站 | 否 |

每台物理机器为最多16个云服务预留16个 **DP0 动态发现槽位**：

```text
discovery_ports = [18000, 18001, ..., 18015]
服务槽位 s = 0..15，对应dp[0].coord_port = 18000+s
S(h) = 机器h上的云服务数，S(h) <= 16
```

非 DP0 的网关业务 coord 使用另一组固定规划端口，不占用上述发现槽位。跨机共享配置仍包含每个 DP 的 `coord_port`；各机器只绑定本机全局 DP 范围内的监听，不能因为读取完整配置就绑定其他机器的 DP。不同机器 IP 可复用相同端口。

**16只限制每机云服务数和 DP0 发现槽位数，不是全机 LWD listener 总数。** 设 `D(h)` 为本机实际承载的所有云服务 DP 总数：

```text
P(h) = 3 × D(h)
```

| 部署形态 | DP0所在机器 | 其他机器 |
| --- | ---: | ---: |
| 单云服务、单机4DP | `4 coord + 4 ctrl + 4 data = 12`，只有DP0 coord开放动态路由 | 无 |
| 同机两个云服务，各1DP | 合计 `2 coord + 2 ctrl + 2 data = 6` | 无 |
| 同机16个云服务，各1DP | 合计 `16 coord + 16 ctrl + 16 data = 48` | 无 |
| 单云服务跨两机，每机1DP | `1 coord + 1 ctrl + 1 data = 3` | DP1机器同样3个；其coord只处理网关业务 |

防火墙固定放开16个 DP0 发现端口，以及按规划预分配的其他 DP coord、ctrl/data 端口集合；未使用槽位没有 listener。方案 A 由 Coordinator 直接返回 DP0 coord，边不需要扫描这些端口。

同一网络命名空间内所有云服务的 `(listen_addr, port)` 必须联合唯一。云即使没有边，也按本机全局 DP 范围预绑定各 DP 的 coord/ctrl/data listener；启动时校验全局 rank 不重叠、不遗漏，且所选 `dp[i].addr` 属于本机。

## 9. 容量与背压

当前 Host 模式每连接有 UP/DOWN 两个池，每池 `BLOCKS_PER_CHANNEL=4`：

```text
每连接池内存 MiB = 4 × (up_buffer_size + down_buffer_size)
```

以 `up=128 MiB, down=32 MiB` 为例，每连接为 `640 MiB`。

```text
边连接数 = Σ D(c)，c属于本池云
云单DP连接数 = 与该DP建链的ACTIVE边数
```

所有云 DP 数相同为 `D` 时，每边最多 `K×D` 条连接；`K=4,D=4` 约 10240 MiB。当前每 rank 12 GiB 预算下，云单 DP 19 条连接为 12160 MiB，20 条为 12800 MiB并超限。

1000边、200云、每池4云但只有50池时，平均每池20边，云单 DP 已超过预算，因此必须同时限制每池云数、边数和 DP 数。不同云 DP 数不同则按求和结果准入。

以上只覆盖连接池。当前每请求全 prompt pinned staging 没有总容量 cap，云 TP0 汇聚各边 Host IO；生产前还需补 staging 总量限制/排队，并实测 TP0 CPU、拷贝带宽、early-recv 和 p99。

## 10. 删除、故障与安全

### 10.1 两阶段退出

1. 由网关既有配置/运维流程停止选择待删除云的全部 DP；该动作不属于 LWD 云或 Coordinator 的职责。
2. 等待网关路由收敛，并保留有界迟到请求宽限期；云继续接受已转发请求。
3. 宽限期后连接置 DRAINING；过晚请求明确失败并可重试。
4. 等待在途请求、abort 和 usage drain 完成。
5. 按 `ConnectionKey` 释放 UCX UP/DOWN、listener token、hint/done MQ、early-recv/stager、scheduler account 和内存账本；仍被其他边使用的共享 listener 保留。
6. 云名称进入 DOWN，Coordinator 更新云池计划；各边根据自身状态独立回收连接。

周期 HELLO 不得复活 DRAINING/DOWN；需要撤销准入、停止 HELLO、从 poller/路由移除，并用池版本、boot 和 session 拒绝迟到消息。

### 10.2 删除边与故障

- 边先停止 API 新请求并等待在途完成，再提交 DRAINING/DOWN。云只回收该 `edge_name` 的资源。
- 异常退出通过租约、边云心跳和 UCX 断开清理。
- 云故障由网关原生健康检查摘除；在途请求不承诺无损。
- 云重启使用新 `boot_id` 和描述版本，整云进入 `SELF_READY` 后各边独立重建；只有对应边到该云全 DP READY 才恢复其本地可用状态。健康接口不能把“端口已监听”当成“边云连接 READY”。
- Coordinator 故障时，网关既有云配置、已建连接和在途请求继续，新成员计划变更暂停。
- 某边故障或建链失败只回收该边的容量和会话，不影响其他边，也不阻塞新云与其他边建链。

### 10.3 安全与 fencing

- 边云控制入口使用 mTLS 或等效平台身份认证，将认证主体与 `edge_name/cloud_name` 绑定；**不配置或校验边/租户 CIDR**，来源 IP 只用于连接和诊断。Coordinator 可单独用 `allowed_cloud_cidrs` 限制云注册来源，但不能代替身份认证。
- 名称只用于路由，不是认证凭证。
- PREPARE 使用 Coordinator 签名计划。
- 动态模式不复用“空 expected_edge_ids 即全部允许”的测试语义。
- UHC1 token 由带长度边界的 `edge_name/cloud_name/dp_idx/channel` 计算；它只是路由键。需要认证时，由安全会话派生一次性挑战绑定 UCX 握手。
- 所有命令携带 `pool_epoch/descriptor_revision/session`，旧消息不得覆盖新状态。
- 密钥通过凭证文件或安全注入提供，不写入 YAML 示例或成员计划。

## 11. 当前代码基础与缺口

### 11.1 可以复用

- 网关真实请求已存在于 `vllm/v1/lwd_control/control_edge_scheduler/lwd_gateway_client.py` 和 `lwd_gateway_activation.py`，保留启动消息和 usage SSE。
- ZMQ 已是云 ROUTER、边 DEALER；`LwdEdgeControlPlane.add_link()` 和 `LwdCloudControlPlane.allow_edge()` 支持运行期增加连接。
- Host 数据面已是每个云 DP 一个共享 UCX listener，UP/DOWN 共用 `data_port`，边只 connect、不 listen，见 `vllm/vllm/distributed/lwd/host/lwd_host_channels.py` 和 [Host 数据面设计](lwd_host_data_plane.md)。
- Host 初始化和运行时增链已按本进程 `dp_rank` 过滤云 DP，并使用每个 DP 自己的 `addr/data_port`，可作为跨机 DP 的底层基础。
- 静态配置已按 `(addr, ctrl_port/data_port/coord_port)` 检查冲突，可迁移为同机多服务联合端口校验。
- 多连接调度、MQ 和 DOWN 已有按连接拆分的结构，可迁移到名称连接键。

### 11.2 必须补齐

| 当前行为 | 证据位置 | 目标改动 |
| --- | --- | --- |
| 配置要求 `path/role/instance_id` 和全量实例清单 | `vllm/config/lwd/entry.py`、`topology.py` | 动态模式读取本节点 `name`；同云所有机器读取相同完整 `dp[]`，边无云端 DP 配置 |
| 静态校验要求所有实例具有相同 DP 数 | `LwdTopology.validate_layout()` | 动态模式按各云描述分别校验 `dp_idx=0..D-1`，不同云可有不同 DP 数 |
| 连接和请求身份使用数值 edge/cloud ID | `LwdConnectionId`、`lwd_id_adapter.py`、握手与 gateway 消息 | 动态协议引入 `LwdConnectionKey` 和 `(edge_name, request_id)`；静态协议保留 |
| 边可见连接来自全量 YAML | `lwd_gateway_activation.py`、edge engine | 从云 DP0 完整描述构建运行时连接，本地 READY 校验网关结果 |
| 云父进程为实例全部 DP 绑定 `coord_port`，无法区分跨机本机 DP 范围 | `lwd_cloud_control.py`、`vllm/v1/engine/utils.py` | 按启动参数传入本机全局 DP 范围，保留各 DP 网关业务 listener；只有 DP0 注册动态建链路由并返回不含各 DP `coord_url` 的完整描述；整云 `SELF_READY` 前 GET 返回503 |
| Host 初始化要求至少一条连接，listener 在遍历连接时创建 | `lwd_host_channels.py` | 云按完整 DP 配置和本进程 DP rank 预绑定 listener，允许零边启动 |
| 边控制面要求启动时有云 endpoint | `LwdEdgeControlPlaneSpec` | 允许空初始连接，按描述增量 `add_link()` |
| UCX IO 创建成功后即加入服务路由 | `lwd_base_engine.py` | 等待每 DP 双向 readiness、MQ/Worker 和心跳后才 READY，再由各边独立汇总整云状态 |
| 空 allowlist 有放开语义 | `lwd_control_plane.py`、`lwd_handshake.py` | 动态模式显式名称准入、成员版本和 session fencing |
| Host 主要支持全量销毁，`_ALLOCATED_MB` 只增加 | `lwd_host_channels.py` | 按名称连接删除、token 反注册、MQ/stager/路由清理和账本归还 |

方案 A 还需实现独立高可用 Coordinator、云池和逐边 READY/计划管理。不能把现有 `/v1/lwd/probe` 或 topology watch 当作这些能力已经存在；网关自身云配置和健康检查不需要在本方案重新实现。

## 12. 改造点与实施顺序

### 12.1 vllm 公共部分

- 配置：复用现有通用块、本节点统一 `name` 和 `LwdInstance/LwdDP`；同云共享完整 DP 配置、动态模式校验；删除 `LwdDeployment.mode` 及其校验、摘要和消费分支，静态配置也不再接受该字段，其余静态行为兼容。
- 运行时拓扑：DP0 `CloudDescriptor` 解析、按名称和 DP 构建连接、描述版本 fencing；相同 IP 不合并不同云，同名只归属一个服务。
- 网关客户端：真实请求协议和启动消息字段保持，动态模式复用 `instance_id=云name`、`engine_index=dp_idx`；边身份复用 `X-Edge-Cloud-Edge-Id`，请求内部归属使用 `edge_name`。
- 云协调：所有 DP 保留各自网关业务 coord listener；仅 DP0 注册 Descriptor/PREPARE/STATUS/RELEASE 等动态路由，边描述不包含各 DP `coord_url`；按本机全局 DP 范围绑定监听，动态处理异步、有界、限速。
- 控制面：空初始连接、名称握手、remove/revoke、周期 HELLO 防复活。
- 边云 engine/scheduler：注册、创建、READY 分离；先摘流量再清理 account；各 DP 真实连接就绪后才由各边独立汇总。
- Host 装配：云零连接预绑定共享 listener，按名称连接 readiness/remove 和账本归还。

### 12.2 vllm-ascend 公共部分

- `lwd_cloud_worker.py`：按名称连接 build/status/drain/remove RPC，所有 TP 更新连接簿，TP0 管理 Host IO，early-recv 动态增删 MQ。
- Host 目录：复用 vllm 装配和兼容导入，不复制成员逻辑；验证跨机 DP rank 与本地 listener 对应关系。
- `lwd_host_stage.py`、early-recv/stager：按名称连接清理，补 pinned staging 总容量限制和背压。
- runner/DOWN builder：batch row 保留 `ConnectionKey`，按 `edge_name` 分组回边，不能依赖裸 DP、机器地址或 batch 行位置。

### 12.3 方案 A 特有组件

- 独立高可用 Coordinator、一致名称目录、容量分池和逐边计划管理。
- 每云服务由 DP0 注册自身摘要和 DP0 发现地址，不注册网关业务地址。
- Coordinator 与边云客户端支持租约、计划查询、本边 READY 上报、断线重连、备份恢复和 fencing。
- 控制组件不处理 prompt、prefix 内容、用户 usage 或 UCX 数据，也不进入外部 API 网关进程；网关云配置保持独立。

### 12.4 分阶段实施

| 阶段 | 公共交付 | 方案 A 特有交付 |
| --- | --- | --- |
| P1 | 本地名称、同云共享完整DP配置、各DP业务coord、DP0唯一动态路由、本机DP范围绑定、云零边启动、同机16服务隔离 | 无 |
| P2 | 运行时拓扑、PREPARE、每DP双向READY、按连接回收 | 注册与有界池 |
| P3 | 名称路由、真实请求READY校验、两阶段退出 | 逐边计划、READY记录与独立重试 |
| P4 | 安全、容量、同机多云/跨机2DP故障、长稳 | Coordinator高可用 |
| P5 | 性能和规模优化 | 动态容量调优 |

实现涉及新成员协议、名称路由、控制面和数据面生命周期，超过500 LOC 的可能性高；实现前需要按团队规范创建 RFC，并关联两仓 PR。

## 13. 工作量评估

### 13.1 估算口径

以下为工程量级估算，不是承诺排期。`1人周=5人日`，包含两仓开发、自测、自动化测试、RFC/PR 评审修改和文档；真机长稳只计值守、分析和修复人力，不把单纯等待折算成人周。

范围是 P1–P4 可验收版本，包含同机最多16个云服务和单云跨机2DP。前提：开发人员熟悉 vLLM、LWD、UCX 和昇腾环境；NPU 联调环境稳定；原生多节点 DP/API 启动能力可用；复用成熟一致性存储，不自行发明共识算法；外部 API 网关已有云配置/发现、健康检查和池路由能力，否则网关厂商工作量另计。

200云指逻辑云服务，不是物理机器数。验收包含目录、容量和协议规模测试。不包含 P5 共享内存池等性能重构、DP0 自动容错接管、sidecar 动态拆除和大规模生产发布。

### 13.2 公共改造

| 公共工作包 | 主要内容 | 工作量（人周） |
| --- | --- | ---: |
| 配置与名称协议 | 复用通用块与 `LwdInstance/LwdDP`，本节点 `name` 映射运行时 `edge_name/cloud_name`，同云共享完整 `dp[]`，静态兼容、同名去重和冲突校验 | 2–3 |
| DP0描述与运行时拓扑 | DP0动态发现、各DP业务coord保留、本机DP范围绑定、边按描述增量建链、版本 fencing、同IP多服务识别 | 3–4 |
| 连接建立与READY | 云零边预绑定、边空启动、DP0 PREPARE、每DP真实连接就绪、逐边全DP汇总与回滚 | 3–5 |
| 请求和batch名称路由 | `(edge_name, request_id)`、网关结果校验、云复用DOWN拆回、abort/usage/seqno隔离 | 2–3 |
| 回收、容量与安全 | 两阶段DRAIN、按连接释放、MQ/stager/账本清理、staging背压、认证和fencing | 3–4 |
| 公共自动化测试与文档 | 两仓UT、同机多云、跨机2DP、并发增删、异常分支、配置和运维文档 | 2–3 |
| **公共实现小计** | | **15–22** |
| 公共真机验证 | 多边多云、同机多云、跨机2DP、云复用batch、100次增删、DP故障、长稳和性能回归 | **5–7** |
| **公共部分合计** | | **20–29** |

### 13.3 方案 A 特有工作量

| 工作包 | 主要内容 | 工作量（人周） |
| --- | --- | ---: |
| Coordinator与边云客户端 | DP0注册自身、租约、计划查询、本边READY上报、断线重连和接口兼容 | 1–2 |
| 一致目录与云池 | 名称占用、原子计划版本、容量准入、固定云池和池内计划串行化 | 2–3 |
| 高可用与fencing | 一致存储、主备/多数副本故障切换、旧计划隔离、运行持久化 | 2–3 |
| 部署与专项测试 | 监控告警、备份恢复、升级、Coordinator故障、逐边独立READY和无关池隔离测试 | 1–2 |
| **方案 A 特有小计** | | **6–10** |

总工作量为 **26–39人周**，三人核心团队参考自然排期约 **10–15周**。排期已考虑联调串行依赖与评审等待，不是简单的人周除以人数；NPU 排队或生产发布会继续拉长。估算包含 Coordinator、逐边 READY 记录与有界云池，不包含网关云配置/发现机制的开发工作量。

本方案已有有界云池，不需要再做全连接转云池改造。长期新增成本主要是 Coordinator 集群部署、监控、备份和升级。

## 14. 验收矩阵

### 14.1 名称、配置和运行时拓扑

1. 静态和动态 YAML 均不含 `deployment.mode`；`LwdDeployment` 不再定义该字段，传入时按未知字段拒绝；动态 YAML 不含 `instance_id`、全量 edges/clouds/links、实例数或边侧云端 DP 数量副本。
2. 新增边云前后，所有既有边云 YAML、CLI、环境变量和拉起脚本哈希不变，既有进程不重启。
3. 边云都通过本节点 `name` 配置身份，边保留本实例 DP0，云保存完整 `dp[]`；同一云所有机器配置哈希一致且 `name/dp[]` 相同；不同云可有不同 DP 数。
4. 云只凭自身共享配置启动；任一 DP 或 listener 未就绪时 DP0 GET 返回 `503 NOT_READY`，全部 DP 自检进入 `SELF_READY` 后才返回完整描述。Coordinator 和云均不配置、校验边/租户 CIDR，认证主体与 `edge_name` 绑定。
5. 边只通过 DP0 coord 获取完整描述并 PREPARE，描述不含各 DP `coord_url`，生成连接数等于该云 `len(dp)`；其他 DP 无动态建链路由，但保留网关业务 HTTP listener。
6. 云修改 DP 数并整体重启后，所有机器同步新共享配置，边清理旧 boot 连接并按新描述重建，其他云与边配置不变。
7. 相同 `cloud_name/boot_id/config_revision` 的响应去重；同名但描述冲突 fail-closed，非法名称、旧 boot、旧描述和迟到 HELLO 被 fencing。
8. 同机云服务使用不同名称和固定 DP0 发现槽位，即使同 IP、同 `dp_idx` 也分别建链，互不串 DOWN。
9. 跨机2DP两台机器使用同一完整配置；父进程分别按本机全局 DP 范围绑定DP0/DP1监听，EngineCore分别选择对应配置；DP0返回两个DP的ZMQ/UCX连接数据，边分别向两台机器建链，网关按自身已有配置看到一个逻辑云及两个DP业务上游。
10. 网关通过自身已有配置/发现机制维护云业务地址；云和 Coordinator 不向网关提交云信息，云 YAML 不含网关目录或其他云配置。

### 14.2 云复用和真实请求

- 两个不同 `edge_name` 的请求在同一云 DP 组 batch，DOWN 分别回到正确边，不串 request ID、seqno、abort 或 usage。
- 同一边访问同机不同云的相同 `dp_idx`，或访问跨机云的不同 `dp_idx` 时，连接和结果均不混淆。
- PREPARE 不调用模型、不创建 prefix reservation、不产生用户 usage。
- 真实请求热路径无成员控制面 RPC、无 UCX 建链，跨机 UP/DOWN 不经过 DP0 转发；仍由外部网关选云、prefix 和 usage。
- 网关选中某 DP 后直连其 coord，不增加 DP0 HTTP 中转；并发动态发现/PREPARE 时 prefix 查询和选云延迟满足既有性能基线。
- 网关返回未 READY 或非本池 Cloud/DP 时由该边 fail-closed，不临时补链；其他边的 READY 和请求不受影响。

### 14.3 端口、生命周期和性能

- 每台机器最多16个云服务；实际 LWD listener 数为 `3×本机DP数`，边数增加不变，边无 LWD 入站 listener；16仅指DP0动态发现槽位数。
- 同机不同云服务的 coord/ctrl/data 端口均在启动前联合校验，冲突时 fail-fast。
- 跨机2DP的两台机器各有1个coord、1个ctrl和1个data，均不绑定另一 DP 的端口；DP1 coord只处理网关业务，不开放动态建链路由。
- 删除先由网关既有运维流程停止选择该云全部 DP，再 drain；100次以上增删后 UCX token/IO、ZMQ identity、MQ、stager、路由和 `_ALLOCATED_MB` 无泄漏。
- 同机一个云服务重启不影响另一个；跨机任一 DP 故障时整云由网关健康检查摘除，恢复后以新 boot 进入 SELF_READY，各边独立重建和恢复本地 READY。
- 记录 TTFT/TPOT/p99、prefix 命中率、usage 完整性、Host 内存、staging 和云 TP0 开销。

### 14.4 方案 A 专项

- 200个逻辑云服务注册后每边连接数为本池 `ΣD`，无关池无计划、无 PREPARE、无 socket；同机服务按不同 `cloud_name` 计量。
- 各边独立上报本边到某云的全 DP READY；一条边失败或离线不阻塞其他边与该云建链，已 READY 的边可正常使用该云。
- 新边未连齐本池当前计划内所有云的全部 DP 前不得 ACTIVE；后续新增云由各既有边独立后台预建。
- Coordinator 重启/多数副本故障时，既有连接和请求行为符合设计，不全量重建。
- 新边激活与新云加入并发时，同池计划串行化防止丢更新；各边按各自连接进度独立更新本地可用集合。

## 15. 方案结论

方案 A 用一套独立高可用 Coordinator 提供名称事实源、容量准入和有界连接拓扑，不接管网关云配置。外部 API 网关继续按自身已有云配置选云；每条边独立预建并判断自己与目标云是否 READY，READY 后即可使用该云，未 READY 时由该边 fail-closed。相较全连接，该方案更适合作为200云规模的长期生产形态，主要代价是新增控制服务的部署和运维。
