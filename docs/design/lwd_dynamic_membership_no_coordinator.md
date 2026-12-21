# LWD 动态成员方案 B：无独立总管、云自治与边侧发现

> 状态：**方案 B 主路径已实现并通过轻量 Python UT，尚未完成生产验收**。本文同时记录目标协议与当前实现；第13章给出实际代码映射、已交付范围和未交付边界，不能用 UT 通过替代真实 UCX、同机多云、跨机多 DP 或长稳验证。
>
> 基线：vllm `e475022d887fa90d05954b5f8ca5a7acad7db001`；vllm-ascend `9ec3a40643d940400870719871f420e13ce4442e`（动态成员配套提交 `b694985879af8008307bce2a0825d600e06b3ee1` 已合入）。开发分支：`feat/lwd-dynamic-membership`。
>
> 适用范围：`scene=lwd_cluster/edge_share`、`deployment.data_plane_comm=host`、UCX `in_process`、保留外部 API 网关。动态成员只支持这两种 scene 的 Host 组合；动态 `edge_share` 沿用与 `lwd_cluster` 相同的独立边 Engine、名称身份和发现建链，不启用旧共享 Engine。静态 HCCL/Host 保持原有拉起方式。HCCL device 数据面的动态建组和 sidecar 的按连接拆除不在本文范围内。

## 1. 目标、边界与核心结论

外部 API 网关继续只负责每个 prefill 请求的选云、prefix cache 和用户用量，不承担 LWD 成员管理。**网关通过自身已有的云配置/发现机制得知云业务地址，该配置不在本方案范围内。** 本方案**不新增独立 Coordinator，云也不连接其他云**：云只完成自身启动和连接服务，边主动发现云并发起全部建链。

目标约束：

- 新增边时，除新边自身外，其他边云不修改 YAML、CLI、环境变量或拉起脚本，也不重启。
- 新增云时，除新云服务自身外，其他边云不修改配置或拉起脚本；既有进程不重启。
- 控制面和数据面均在真实请求前预建，请求热路径不发现成员、不建链。
- 边只探测云侧候选地址的固定16个协调端口；边/租户自身 IP 不固定，云不得配置或校验边 CIDR。
- 监听尽量集中在云侧，边不监听 LWD 入站端口。
- 第一阶段暂时允许每边连接全部已发现云；第二阶段再讨论有界连接。
- 云复用组 batch 后必须按边身份正确拆回 DOWN、abort 和 usage。

核心原则：

1. 动态 YAML 复用现有通用配置，只保存本节点 `name` 和本实例 `dp[]`；云服务保存自己的完整 `dp[]`。
2. 同一云服务的所有机器使用**完全相同的 `name` 和完整 `dp[]`**，运行时将该 `name` 作为 `cloud_name`。
3. 云服务只依赖自身配置自启动，不读取其他云或边清单；本服务全部 DP 的 Engine/Worker、coord/ctrl/data listener 自检查完成后进入 `SELF_READY`，DP0 此后才成功响应边侧 GET。
4. 云 YAML 不配置 `discovery` 或云间 `membership`，云不主动连接其他云；边侧 `discovery.cloud_cidrs` 描述的是**云候选地址**，不是边自己的地址段。
5. 边从云 DP0 获取描述，在内存中构建 `(edge_name, cloud_name, dp_idx)` 连接，不回写拓扑 YAML。
6. READY 是**每边、每云、每 DP 的连接属性**：某边到某云全部 DP READY 后，该边即可将该云加入本地可用集合；云不等待、也不需要感知其他边 READY。
7. 边只在某朵云的全部 DP 预建完成并进入本地 READY 集合后开放该云路由，不等待其他云；网关若选中该边本地未 READY 的云，该边 fail-closed，不在热路径补链。云只处理自己与该边的会话，不代替边决定是否接收请求。
8. 边/租户 IP 不参与身份校验。生产安全目标是使用 mTLS 或等效平台身份认证绑定 `edge_name`；当前实现尚未交付该认证绑定，详见13.4。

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

名称不是认证凭证。仍需校验名称非空、长度和字符集；同一在线名称不能绑定两个不同 boot/incarnation；重名冲突必须拒绝。取消的是全量数值拓扑强校验，不是取消身份冲突、协议版本和安全检查。无总管方案不提供自动名称分配中心，边云都使用本机 YAML 的同一个 `name` 字段，运行时按角色映射为 `edge_name/cloud_name`。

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

描述接口的 URL 使用 CIDR 固定端口发现得到的目标云 DP0 地址，请求不带 body，也不经过 API 网关：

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

CIDR 发现只回答“哪些地址和槽位有云 DP0 coord”，不生成 DP 拓扑。边从 `dp[]` 得到 `D=len(dp)`，不配置云端 DP 数量，也不需要 `cloud_dp_size`、`expected_dp` 或节点聚合字段。

**边侧描述不包含各 DP 的 `coord_port/coord_url`。** 这些 HTTP 地址由网关自身已有的云配置/发现机制维护，只供网关转发真实 prefill 请求，边不直接访问。云不向网关注册，边也不中转这些地址。边只需要 `dp[].addr/ctrl_port/data_port` 来预建 ZMQ/UCX。若未来支持无网关直连模式，再按需向边暴露各 DP 的 probe/activate 地址，不改变本文的网关模式接口。

### 3.2 预建链流程

云自启动使用 `BOOTING -> SELF_READY` 门控：同云各机器只凭共享配置启动本机 DP，DP0 等待原生 DP 组、本服务全部 Engine/Worker、各 DP coord/ctrl/data listener 和内部控制面自检完成。此过程不需要任何边或其他云在线。`SELF_READY` 前 DP0 对 GET 返回 `503 NOT_READY`，不得返回可被误用的部分描述；完成后才返回完整 CloudDescriptor。该状态只表示“云自身可接受建链”，与任何边的 READY 状态以及网关是否已配置该云无关。

```mermaid
sequenceDiagram
    autonumber
    participant C as 云服务共享配置/Engine
    participant D as 云DP0 coord
    participant E as 边运行时拓扑构建器
    participant X as 边ZMQ/UCX

    C->>C: 同云所有机器读取相同name和完整dp[]
    C->>C: 每DP绑定coord/ctrl/data，仅DP0开放动态建链路由
    D->>D: SELF_READY后提供完整CloudDescriptor(boot_id, config_revision)
    E->>E: 通过云CIDR和16个固定端口发现DP0 coord
    E->>D: GET /v1/lwd/descriptor
    D-->>E: 返回全部DP的ZMQ/UCX连接数据与能力摘要
    E->>E: 校验boot/revision/协议/端口和本地容量
    E->>D: PREPARE(edge_name, descriptor revision, 全部DP)
    D-->>E: 接受并记录整云连接会话
    E->>X: 按描述与各DP建立DEALER及UP/DOWN connect IO
    X-->>E: 每个真实连接分别READY
    E->>D: 上报该边在该云的全DP READY
    E->>E: 将该云加入本边本地可用集合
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

DP0 配置完整不代表其他 DP 已 READY。边必须与每个 DP 分别完成控制面、UP/DOWN UCX、MQ/Worker 和心跳检查；配置返回、PREPARE 接受和全 DP READY 是三个阶段。云记录 READY 只用于维护该边的会话，不以其他边的状态作为准入条件。

### 3.3 DP 数量变化

单朵云一次 boot 内的 `dp[]` 和 `D` 不可变。改变 DP 数量时，只重启该云：

1. 该云所有机器同步修改共享 `dp[]`，以新 `boot_id/config_revision` 启动。
2. 旧 incarnation 由网关自身配置/健康检查机制停止分配新请求，再执行 DRAIN；该网关操作不在本方案内。
3. 新 incarnation 的全部 DP 完成自检并进入 `SELF_READY` 后，DP0 才成功响应 GET。
4. 各边独立清理旧 boot 连接，按新描述重新 PREPARE 和逐 DP 建链；只有本边全 DP READY 后才将该云放入本地可用集合。

其他边云不修改 YAML。第一阶段不要求单云在线增删 DP。若网关已可选中新 incarnation，而某边尚未完成建链，只由该边 fail-closed；其他边不受影响。

## 4. 同机多云与跨机多 DP

### 4.1 统一规则

物理机器数量不等于云数量。动态模型只有两层：

| 层级 | 标识 | 职责 |
| --- | --- | --- |
| 云服务 | 全局唯一 `cloud_name` | 网关选云、本地连接记录、容量以及 prefix/usage 的逻辑服务单位；同名即同一服务 |
| 云 DP | 云内唯一 `dp_idx` | Engine/Worker、ZMQ/UCX 和组 batch 单位；DP0 同时是唯一动态建链协调入口 |

- 一个云服务的所有机器使用相同完整配置，包括本服务 `name`（运行时作为 `cloud_name`）、完整 `dp[]`、各 DP 的 coord/ctrl/data 端口和通用能力配置。
- 所有 DP 都保留 coord HTTP listener，继续处理本网关业务路由 `/v1/chat/completions`、`/health` 和 usage SSE，保持现有 prefix 查询、DP 选择和 usage 热路径，不增加 DP0 转发。
- 只有 `dp_idx=0` 开放 `/v1/lwd/discovery`、`/v1/lwd/descriptor`、`/v1/lwd/connections/*`。其他 DP 对这些路径返回404或明确的“请访问DP0”，但仍响应本网关业务请求及 ZMQ/UCX 连接；没有任何云间成员协议路由。
- 按 URL 路径和协议版本分流，不读取 prompt body 猜测消息类型。DP0 描述地址为 `dp[0].addr + dp[0].coord_port`；`boot_id` 由 DP0 为本次启动生成，描述版本由共享配置生成。
- 同机不同服务必须使用不同名称；同名响应按同一服务处理。相同名称、boot 和描述版本的重复响应去重，同名但描述冲突 fail-closed 并告警。
- 跨机只改变各 DP 的 `addr`，不改变 `(edge_name, cloud_name, dp_idx)` 连接身份。
- 同一云服务的多个 DP 不是多个云服务，也不分别响应动态发现；网关自身配置中的多个 DP 业务地址仍归属同一个逻辑云服务。

### 4.2 一台机器运行多个云服务

同一台机器最多运行16个云服务，每个服务的 DP0 占一个固定发现端口槽位。

```mermaid
flowchart LR
    E["边<br/>edge_name=edge-xxx"]
    G["外部API网关"]
    subgraph H["同一机器 10.30.0.10"]
        CA["云服务A DP0<br/>cloud_name=cloud-a<br/>coord=18000 ctrl=18100 data=18200<br/>动态路由 + 网关业务"]
        CB["云服务B DP0<br/>cloud_name=cloud-b<br/>coord=18001 ctrl=19100 data=19200<br/>动态路由 + 网关业务"]
    end
    E -->|"动态发现/PREPARE"| CA
    E -->|"动态发现/PREPARE"| CB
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
- 边对**云候选 IP 段**的每个地址探测固定16个协调端口，只有各服务 DP0 响应 `/v1/lwd/discovery`；不配置或校验边自身 IP 段。
- 发现结果按 `cloud_name` 归并，不能只按 IP 去重；同 IP、同 `dp_idx` 的不同服务也分别建链。
- 每服务独立启动、接受边建链和退出；各 DP 的 `coord_url` 由网关自身已有的云配置维护，云不向网关注册，边侧描述也不返回这些地址。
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

不同机器 IP 可以复用相同端口。DP1 的18000端口仍处理网关业务，但不响应动态发现和 PREPARE。

```mermaid
sequenceDiagram
    autonumber
    participant B as 机器B：云DP1
    participant A as 机器A：云DP0
    participant E as 边
    participant G as 外部API网关（已有云配置）

    A->>A: 读取同一完整配置，绑定DP0 coord/ctrl/data
    B->>B: 读取同一完整配置，绑定DP1 coord/ctrl/data
    A->>A: 等待DP0/DP1全部就绪，整云进入SELF_READY
    E->>A: 探测DP0地址的固定coord槽位
    A-->>E: SELF_READY后返回全部DP的ZMQ/UCX描述，不返回各DP coord_url
    E->>A: 向DP0 PREPARE整云连接
    A-->>E: 返回同一boot/revision/session
    E->>A: 与DP0建立ZMQ/UP/DOWN
    E->>B: 与DP1建立ZMQ/UP/DOWN
    E->>E: 校验两个真实连接全部READY并更新本地可用集合
    E->>A: 上报该边全DP READY
    G->>A: 按自身配置选择DP0时直连DP0处理prefix/usage
    G->>B: 按自身配置选择DP1时直连DP1处理prefix/usage
```

- DP1 缺失时整云保持 `BOOTING`，DP0 的 GET 返回 `503 NOT_READY`；全部 DP 启动和自检后进入 `SELF_READY`，才能成功返回描述并接受 PREPARE。此后每条边独立建链，云不等待其他边 READY。
- 其他 DP 不响应动态发现，不开放 Descriptor/PREPARE 路由，但保留网关 `/v1/chat/completions`、`/health` 和 usage SSE。
- 非 DP0 机器不会被当成额外云服务，也不需要额外节点名称或去重记录。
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
  "edge_name": "edge-xxx",
  "edge_boot_id": "edge-boot-uuid",
  "cloud_name": "cloud-az1-023",
  "cloud_boot_id": "cloud-boot-uuid",
  "descriptor_revision": "descriptor-sha256",
  "dp_indices": [0, 1],
  "session": "connection-session-uuid",
  "capability_digest": "model-block-qos-protocol-digest"
}
```

POST body 的字段全部必填。它们都是运行时协议值，不写入边云成员 YAML。方案 B 没有全局成员版本或多数派证明；链路防串由双边 boot、描述版本和 session 承担。

| 字段 | 含义 | 必要性 |
| --- | --- | --- |
| `protocol_version` | PREPARE 请求的线协议版本 | **协议兼容**：必须与云支持的版本匹配；即使 GET 已成功，也不能假定 POST 的字段语义相同 |
| `edge_name` | 请求建链的边名称，取边 YAML 的本节点 `name` | **路由与归属必需**：作为 `LwdConnectionKey` 的边身份，用于认证绑定、资源记账、DOWN 拆回、abort 和 usage 归属；不根据来源 IP 推断 |
| `edge_boot_id` | 边进程本次启动生成的随机标识 | **边重启隔离**：区分同名边的不同启动实例，避免旧会话、旧心跳或迟到重试污染新连接 |
| `cloud_name` | 边希望连接的目标云服务名称 | **目标绑定必需**：必须与 GET 返回的 `cloud_name` 相同，防止把响应或请求误用到同机另一服务或其他云 |
| `cloud_boot_id` | 目标云本次启动标识，必须等于 GET 返回的 `boot_id` | **云重启 fencing**：若云已重启则拒绝旧建链请求，边必须重新 GET，不能复用旧地址和旧资源 |
| `descriptor_revision` | GET 成功响应的 ETag，即规范化 CloudDescriptor 的摘要 | **拓扑一致性必需**：把 PREPARE 精确绑定到已读取的 DP 地址、端口和能力描述，防止建链过程中混入另一版拓扑 |
| `dp_indices` | 本次要求预建的云内全局 DP 编号列表 | **整云原子准备**：第一阶段必须等于描述中的完整 `[0..D-1]`，不支持只建部分 DP；显式清单可发现漏读、截断或错误聚合 |
| `session` | 边为这一轮“整云全 DP 建链”生成的 UUID | **幂等必需**：同一轮网络重试复用该值，DP0 返回已有会话状态而不重复分配；换 boot、描述或重新发起建链时使用新 session |
| `capability_digest` | GET 返回的能力摘要 | **准入复核必需**：DP0 在分配资源前重新比较本云能力，不能只信任边在 GET 后自行作出的兼容判断 |

同一个 `session` 重试时，其余字段必须逐字保持相同；若内容不同，DP0 应返回冲突而不是改写原会话。POST 不重复携带各 DP 地址和端口，因为这些事实已经由 `descriptor_revision` 指向的 GET 描述唯一确定。

该 `session` 同时随 `LwdLinkRegistration` 进入该动态链路的 hello，并成为**双端 payload scrambler 注册的 `session_edge`**——云从 hello 读、边 peer-up 记录并每拍心跳重放（见《LWD边云载荷加解扰：全动态因子方案》§3）：两边注册的必须就是这个值，而不是边引擎进程的世代属性，否则加扰种子失配、输出全乱码。

语义：

- 不含用户 prompt，不调用模型，不生成 token。
- 不调用现有 `/v1/lwd/probe`，不创建 prefix reservation，不写用户 usage。
- 明确指定云名称和 boot，不经过推理负载均衡。
- 云只接受 `SELF_READY` 后的 PREPARE。当前实现校验协议、双边 boot、描述版本、完整 DP 和能力摘要，不校验边/租户 CIDR；认证主体与 `edge_name` 的绑定是尚未交付的生产安全要求，见13.4。
- 同一连接、session 和描述版本重复调用返回当前状态，不重复分配。
- `202 PRECONNECTING` 不代表 READY；边通过同一 coord 查询状态，直到 READY 或有界超时。
- PREPARE 只发送 DP0；每个 DP 的真实连接就绪结果由边汇总上报。
- 边对本轮发现快照中的所有云发 PREPARE，与云是否已进入网关上游无关；后续新发现的云按相同流程后台预建。

### 5.2 连接状态机

```mermaid
stateDiagram-v2
    [*] --> DISCOVERED: 云CIDR固定端口发现DP0 coord
    DISCOVERED --> DESCRIBED: 获取并校验CloudDescriptor
    DESCRIBED --> REGISTERED: PREPARE准入、ZMQ注册与参数交换完成
    REGISTERED --> PRECONNECTING: 按云DP描述创建UP/DOWN、MQ、Worker状态
    PRECONNECTING --> READY: 双向UCX + MQ/Worker + 心跳全部就绪
    PRECONNECTING --> DOWN: 有界超时或失败，回滚半连接
    READY --> DRAINING: 本连接退出，等待在途请求结束
    DRAINING --> DOWN: 在途请求与usage drain完成，按连接释放
    READY --> DOWN: 心跳/链路故障，在途请求按故障语义失败
    DOWN --> DISCOVERED: 仅接受新boot/revision和新session
```

以下状态不能混淆：

- **云 `SELF_READY`**：本云全部 DP 已启动且 listener/内部控制面自检通过，只说明可接受建链。
- **连接 READY**：一条 `LwdConnectionKey` 的控制面、双向 UCX、MQ/Worker 和心跳均可用。
- **边对某云可服务**：本边到该云的全部 DP 均已 READY，该云进入本地可用集合；其他云仍独立预建，未 READY 时被网关选中只由该边 fail-closed。
- **网关云配置**：网关通过自身已有的配置/发现机制维护云业务地址，属于方案外独立流程。它不与边云 READY 合并成同一种状态，也不要求云或边提供其他成员的就绪证明。

### 5.3 真实请求不经过动态控制面

```mermaid
sequenceDiagram
    participant U as 用户
    participant E as 边
    participant G as 外部API网关
    participant C as 网关可选且与该边READY的云/DP

    U->>E: Chat Completions
    E->>G: 使用全局URL
    G->>G: 按现有机制选云、prefix cache和用量处理
    G->>C: 转发真实请求
    C-->>G: 复用启动消息 instance_id=云name / engine_index=dp_idx / prefix_nonce
    G-->>E: 透传启动消息
    E->>E: 校验instance_id/engine_index属于本地READY集合
    E->>C: RequestNotify携带edge_name和连接会话
    C-->>E: 按ConnectionKey拆分并返回DOWN
    C-->>G: usage_start/真实usage/结束
    G-->>E: 既有usage SSE
```

边收到本地未 READY 的云时，必须拒绝并上报网关上游与本地连接视图不一致，不能临时建链或静默转发其他云。边身份继续复用现有 `X-Edge-Cloud-Edge-Id` 请求头，动态协议版本把它的值定义为边 `name`，静态模式仍是十进制数值 ID；网关只透传，不解析 `edge_name` 的 LWD 语义，只按自己的全局路由池和上游地址选云。

网关按 `(instance_id, engine_index)` 管理业务上游，其中 `instance_id` 等于云 `name`，`engine_index` 等于 `dp_idx`。网关将请求直接转发到被选 DP 自己的 `coord_url`，该 DP 按现有路径完成 prefix 查询、`prefix_nonce` 和 usage SSE。动态建链不引入 DP0 中转、额外 HTTP 往返或 prompt 拷贝。DP0 上额外的发现和 PREPARE 处理必须异步、有界并限速，PREPARE 返回202后在后台建链，避免与 DP0 的网关业务共享 event loop 时发生阻塞。

## 6. 无独立总管架构与云发现

### 6.1 组件职责

成员能力只包含以下两部分，不包含云间发现、云间成员交换或共识协议：

1. **云发现**：只有边根据云候选 CIDR 和固定16个 coord 端口探测云 DP0；云 YAML 不配置 `discovery`。
2. **本地建链状态**：每朵云只保存连接到自己的边会话；每边只保存自己发现的云及各 DP 连接状态。二者都不声称掌握全局成员。

外部 API 网关的云业务地址来自网关自身已有的配置/发现机制，不属于成员能力，也不由云或边上报。网关原有选云、prefix cache、用户用量和健康检查流程保持不变。

```mermaid
flowchart LR
    GW["外部API网关<br/>全局上游 + prefill选云<br/>prefix / usage"]
    GC[("网关自身已有云配置<br/>方案外独立维护")]
    GC --> GW

    subgraph E["边：edge_name + 云发现配置"]
        DISC["云CIDR×固定16端口发现"]
        DESC["直连云DP0获取完整描述"]
        PRE["独立PREPARE / READY"]
        EC["已发现云的ZMQ/UCX连接"]
        DISC --> DESC --> PRE --> EC
    end

    subgraph C0["云0：云间无连接"]
        D0["DP0动态建链路由<br/>本地连接簿"]
        L0["完整cloud配置 + 各DP监听"]
        D0 --- L0
    end
    subgraph C1["云1：云间无连接"]
        D1["DP0动态建链路由<br/>本地连接簿"]
        L1["完整cloud配置 + 各DP监听"]
        D1 --- L1
    end

    DISC --> D0
    DISC --> D1
    DESC --> D0
    DESC --> D1
    EC <-->|"逐边逐云预建ZMQ/UP/DOWN"| L0
    EC <-->|"逐边逐云预建ZMQ/UP/DOWN"| L1
    E -->|"真实请求仍走网关"| GW
    GW -->|"选择业务DP并直连其coord"| L0
    GW -->|"选择业务DP并直连其coord"| L1
```

图中没有云到云、云到网关注册或边到网关注册的箭头。云 DP0 只为本服务生成描述、接受 PREPARE 和记录本地会话，不承担其他云的目录、租约或选云。网关是否已有某云配置与某边是否已和该云 READY 是两个独立事实；一边完成 READY 即可使用该云，不等待其他边。

### 6.2 云 CIDR + 固定协调端口发现

- 只有边展开 `discovery.cloud_cidrs`，对其中每个候选地址逐一访问 `discovery.coord_ports`；允许配置1–16个端口，默认槽位为 `18000–18015`，不扫描其他端口。这里的 CIDR 是**云端候选地址**，不是边自己的地址。
- 只有云 DP0 响应 `/v1/lwd/discovery`，返回本服务 `cloud_name/boot_id/coord_addr/coord_port/config_revision`；边再向该 DP0 获取完整描述。响应不包含其他云信息，也不包含成员版本。
- 同一 IP 的16个不同协调端口最多对应16个不同云服务，不能只按 IP 去重。
- 相同 `cloud_name` 就是同一个服务；相同名称、boot、描述的响应去重，同名但状态冲突时拒绝并告警。
- 跨机云的非 DP0 机器不响应动态发现，因此不会被当成额外云服务。
- 探测使用有界并发和超时；已 READY 云使用已有心跳。整轮扫描失败才指数退避，空槽位和未 READY 云按 `scan_interval_s` 重试。
- 新云必须落在边通用发现模板已覆盖的云端 CIDR 和固定协调槽位内；超出网段需要管理员扩展通用发现与防火墙策略，而不是修改既有成员专属拓扑。
- 边只发起出站 HTTP/ZMQ/UCX 连接，不监听 LWD 入站端口；云只接受这些连接，不因发现而连接其他云。

200朵云宜使用精确的小网段或通用地址清单模板，不能扫描超大网段替代目录：

```text
单轮最大探测尝试数 = 候选云IP数 × len(discovery.coord_ports)，后者最多16
```

必须限制单轮地址数和总任务数，并设置并发、超时和退避。空槽位不建 ZMQ/UCX 连接，探测不进入真实请求热路径。这里删除的是边/租户固定地址段，不是边用于寻找云的候选地址范围；如果未来连云候选 CIDR 也不提供，则必须另配 DNS、平台目录等发现源，不能靠真实请求发现。

### 6.3 发现伪代码

```text
for addr in bounded_addresses(discovery.cloud_cidrs, max_addresses):
    for coord_port in discovery.coord_ports[0:16]:
        submit_bounded_probe(addr, coord_port)

for response in completed_probes:
    validate_tls_identity_and_protocol(response)
    key = response.cloud_name
    if key already has same boot_id and descriptor_revision:
        deduplicate response
    elif key has conflicting live incarnations:
        reject the conflicting response and alert
    else:
        replace local view only after old incarnation is fenced
        schedule independent GET / PREPARE / connection establishment
```

该伪代码表达本地语义，不是最终接口。边不得让旧 boot 响应覆盖较新的本地视图；同名不同 boot 同时存活时不能按到达先后静默选择，而应 fail-closed。云通过 `edge_boot_id/descriptor_revision/session` 拒绝旧会话，边通过 `cloud_boot_id/descriptor_revision` 拒绝旧云描述。这里的本地替换和 fencing 不构成全局成员版本。

## 7. 云自治与逐边 READY

### 7.1 本地状态与连接记录

云 DP0 只维护本云启动状态以及连接到本云的会话：

```text
LocalCloudState = BOOTING | SELF_READY | DRAINING | DOWN
LocalEdgeSession(edge_name, edge_boot_id, session, descriptor_revision,
                 dp_states, lease)
```

边为每朵已发现云维护独立视图：

```text
EdgeCloudView(cloud_name, cloud_boot_id, config_revision,
              descriptor_revision, session, dp_states)
ConnectionKey(edge_name, cloud_name, dp_idx)
```

关键要求：

- 云从 `BOOTING` 进入 `SELF_READY` 只依赖本服务全部 DP 启动和自检，不需要边或其他云在线。
- `SELF_READY` 后 DP0 成功响应 GET 并接受 PREPARE；该状态只表示云自身可接受建链，不表示任何边已 READY，也不改变网关配置。
- 云当前根据 `edge_name/edge_boot_id` 和 session 管理本地连接，不创建全局 `ACTIVE/JOINING` 边集合；生产环境还需将认证主体与 `edge_name` 绑定，该认证尚未交付。
- 每条边独立发现、PREPARE、重试、READY 和回收；某边失败不阻塞其他边与同一朵云建链。
- 无全局成员 epoch、云成员日志、多数派提交或跨边上线事务。云不收集其他边的状态，也不据此决定自身是否接受建链。
- 同一云服务多个 DP 共享一个 boot 和描述，但每个 DP 的真实连接分别检查；只有 DP0 提供动态 HTTP 路由。

### 7.2 新云加入与逐边预建

```mermaid
sequenceDiagram
    autonumber
    participant C as 新云DP0及各DP
    participant E0 as 边0
    participant E1 as 边1

    C->>C: 仅凭本云共享配置启动全部DP并自检
    C->>C: 进入SELF_READY，DP0才开始成功响应GET
    par 边0独立预建
        E0->>C: 发现DP0，GET完整CloudDescriptor并PREPARE
        E0->>C: 分别连接全部DP的ZMQ/UP/DOWN
        E0->>E0: 本边到该云全DP READY，加入本地可用集合
        E0->>C: 上报本边该session的全DP READY
    and 边1独立预建
        E1->>C: 发现DP0，GET并PREPARE
        E1->>C: 分别连接全部DP的ZMQ/UP/DOWN
        alt 边1建链完成
            E1->>E1: 将该云加入本地可用集合
            E1->>C: 上报本边该session的全DP READY
        else 边1尚未完成或失败
            E1->>E1: 该云不进入本地可用集合，有界重试
        end
    end
```

边0 READY 后即可接受网关对该云的选择，与边1的进度无关。边1尚未 READY 时，只由边1对网关选中该云的请求 fail-closed，并继续后台预建；既不在热路径补链，也不影响边0或云上的其他健康会话。

网关的云业务地址配置和健康检查由网关既有流程独立推进，不参与上述建链时序。云只报告自身状态及本地会话状态，无需掌握全部边的 READY 情况。

### 7.3 新边加入

1. 新边只配置自己的 `name`、本实例 DP0、**云候选 CIDR**、最多16个 coord 端口（缺省16个）和全局 `gateway.url`。
2. 边后台持续执行有界发现，对响应去重并取得各云完整描述，形成运行时本地视图；零云不阻塞 Engine 自启动，但没有可用云时请求 fail-closed。
3. 对每朵已发现云逐一直连 DP0 PREPARE，再分别连接所有 DP，失败时有界重试。
4. **每朵云的全部 DP READY 后即开放该云路由**，不等待首轮其他云；后续发现的云也在后台预建，未 READY 前不进入该边本地可用集合。
5. 既有云只增加来自该边的运行时连接；其他边和其他云不修改配置或重启。

第4步以“边到单云”为准入边界，不是其他边或其他云的准入条件。运行后若网关选中另一朵尚未进入本地 READY 集合的云，只由该边 fail-closed；其他边已 READY 的连接照常服务。

### 7.4 网关配置边界

- 网关根据自身已有的云配置/发现机制得到各 DP 的业务地址，这是方案外的独立运维面；云不发现网关，边也不向网关提交云描述。
- 云 YAML 只包含本云服务启动和监听所需的信息，不包含网关目录地址、上游注册参数或其他云信息。边 YAML 只包含全局 `gateway.url` 和云发现参数。
- 新增边不改变网关的云配置。新增云所需的新业务地址配置由网关既有运维流程处理，不要求其他边云修改 YAML、CLI、环境变量或拉起脚本。
- 网关健康检查反映云业务服务是否可用；边云连接健康由本边和本云的心跳、会话状态判断。两者各自执行，不相互替代。
- 优雅删云时，先由网关既有运维流程停止选择该云，再进入第11章的 DRAIN；故障删云由网关既有健康检查处理。

### 7.5 并发与故障原则

- 新边激活和新云加入没有全局串行化点；每边以双边 boot、描述版本和 session 防止旧连接覆盖新连接。
- 同一 `edge_name` 的新旧 boot 不得同时复用云资源；云先 fence 旧会话再接受新会话，冲突时 fail-closed。
- 同名云不同 boot 的响应不能按扫描到达顺序合并；边清理旧 incarnation 后才接受新描述，发现冲突时告警。
- 各边独立有界重试；一边建链失败只影响该边的可用集合，不使其他边回滚健康连接。
- 云或边重启后使用新 boot/session，旧心跳和迟到响应不能复活 DOWN 或 DRAINING 会话。
- 首期不实现 DP0 自动容错接管；DP0 或任一 DP 故障按该云故障处理，各边独立执行本地 fencing 和恢复。

## 8. 完整目标配置与启动入口

### 8.1 配置复用原则与边侧配置

动态模式继续使用现有 `lwd_config.path/role` 启动入口和拓扑 YAML 的通用块，不另建一套平行配置体系。除本文统一删除 `deployment.mode` 外，静态模式的其余解析和行为保持不变；动态模式只取消全量实例清单投影。

下表覆盖本文边云 YAML 示例中的字段及动态改造直接使用的现有可选字段。“必需”以本文的 `lwd_cluster/edge_share + host + API网关` 部署形态为准，不改变其他静态 scene 的既有语义。

动态 `edge_share` 仅保留 scene 字段兼容，不继承静态共享 Engine 语义：每个动态边使用独立 Engine 和自己的 `edge_name`，通过发现与所有云预建连接；不配置一对一 `instance_links`，不使用 frontend attach，也不以请求 `client_index` 作为边身份。静态 `edge_share` 继续保留共享边 Engine、一对一 links 和 `client_index` 路由；静态 `lwd_cluster`（包括单对边云布局）的 HCCL rank/channel 推导也不变。

| 字段 | 必需性与默认值 | 含义、用途和约束 |
| --- | --- | --- |
| `lwd_config.path/role` | 启动入口必需 | 这是 `--additional-config` 中的入口字段，不是节点 YAML 内部的键；`path` 指向节点 YAML，`role=edge/cloud` 决定本节点角色。只有静态模式继续要求 `instance_id` |
| `deployment.mode` | **已删除，不允许配置** | `LwdDeployment` 不再定义该字段；静态和动态 YAML 传入时都按未知字段拒绝，不保留默认值或兼容分支 |
| `deployment.scene` | 必需；本文支持 `lwd_cluster` 或 `edge_share` | 动态两种 scene 都使用独立边 Engine、名称身份、发现和全连接，不启用静态 `edge_share` 的共享 Engine。它与已删除的 `mode` 不是同一个字段 |
| `deployment.dynamic_membership` | 动态部署必需为 `true`；缺省按静态模式 | 显式选择动态成员解析，防止把漏写 `edges/clouds` 的静态配置误判为动态配置 |
| `deployment.data_plane_comm` | 必需；本文固定 `host` | 使用 Host/UCX 数据面，边云是独立通信域；本文不支持 `device/HCCL` 动态建组 |
| `deployment.data_plane_host.deployment` | 可选，默认 `in_process`；本文只用该值 | UCX transport 运行在 Engine 进程内；`sidecar` 的按连接拆除不在首期范围 |
| `deployment.data_plane_host.up_buffer_size` | 可选，单位 MiB | 边到云 UP 单块缓冲区大小；省略时按模型和 `max_num_batched_tokens` 推导并向上32 MiB对齐。显式值用于覆盖推导，同一条链两边必须一致，并直接决定连接内存 |
| `deployment.data_plane_host.down_buffer_size` | 可选，默认32 MiB | 云到边 DOWN 单块缓冲区大小；同一条链两边必须一致，并计入每连接内存 |
| `feature_ctrl.enable_early_recv` | 可选，默认 `false`；示例显式关闭 | 是否启用 early-recv；它只影响接收调度，不代表连接 READY，也不能替代动态建链状态检查 |
| `feature_ctrl.scramble.enable` | 可选，默认 `false` | 数据面加扰开关，与成员发现和身份认证无关；示例关闭，启用时继续使用既有加扰参数和安全约束 |
| `name` | **必需，新增的本节点身份字段** | 边云共用同一个 YAML 键；按 `role` 映射为运行时 `edge_name/cloud_name`。同云所有机器相同，同机不同云服务必须不同 |
| `gateway.enabled` | 本文边云均为 `true` | 保留外部 API 网关的真实请求、prefix和usage流程；不表示由网关承担成员管理 |
| `gateway.url` | 边侧必需；云侧省略 | 边访问全局 API 网关的真实 prefill URL，不是云 DP0 地址；成员发现和 PREPARE 不经过该 URL |
| `gateway.connect_timeout` | 可选，默认10秒 | 边连接外部 API 网关的 HTTP 超时，不是云发现或 UCX 建链超时 |
| `coordination.enabled` | 本文边云均为 `true` | 启用既有 prefix/usage 协调；云各 DP 保留业务 listener，只有 DP0 额外注册动态成员路由 |
| `coordination.listen_host` | 云侧可选，默认 `0.0.0.0`；边侧省略 | 云协调 HTTP listener 的绑定地址；具体端口来自各 DP 的 `coord_port`，不新增统一监听端口 |
| `coordination.tenant_key_file` | 边启用协调时必需，除非既有 `placement_only=true` | 租户密钥文件路径，用于既有网关安全流程；文件内容不进入 YAML，也不是边唯一标识 |
| `coordination.consumer_id` | 可选 | 网关 consumer/租户身份，可被多个边共用；不能替代 `name` 做 DOWN 回边或连接路由 |
| `coordination.connect_timeout/probe_timeout` | 可选，现有默认分别10秒/25秒 | 既有协调客户端连接和探测超时；不直接充当 CIDR 扫描超时，后者由 `discovery` 单独控制 |
| `coordination.instance_id` | 动态模式不要求用户填写 | 仅为兼容旧内部接口；需要时由云 `name` 派生，不能再复制一份独立云身份 |
| `discovery` | **仅边侧配置** | 云候选地址和固定 DP0 协调端口的发现策略，详见8.2；云不发现或连接其他云，云 YAML 不配置该块 |
| `qos`、`control_plane`、`observability` | 可选，沿用现有默认值 | 原样复用 QoS、ZMQ控制面和观测配置；`control_plane.peer_liveness_timeout_s` 默认15秒，是云 DP 检测边失联并排空的独立超时；`control_plane.handshake_timeout_s` 只用于长启动握手，不复用为删链或发现线程等待 Engine 命令确认的超时 |
| `control_plane.peer_liveness_timeout_s` | 可选，默认15秒 | 云 DP 在多长时间未收到某边的认证 HELLO 或业务帧后，将该边置为 DRAINING，并释放 Host、ZMQ、hint/done MQ 和 staging；边释放命令与远程状态轮询最多10秒，不复用1800秒启动超时 |

`dp[]` 仍复用现有 `LwdInstance/LwdDP` 模型。边只配置自己的 DP0，云配置本服务完整 DP 列表，不是把其他成员写进 YAML。

| `dp[]` 字段 | 必需性与默认值 | 含义、用途和约束 |
| --- | --- | --- |
| `dp_idx` | 每个 DP 必需 | 云内全局 DP 编号，必须唯一并从0连续；与原生 `data_parallel_index` 对应。边本实例只使用0 |
| `addr` | 每个 DP 必需 | 本实例 DP 的单播 IP；云用它提供 ctrl/data 地址。进程按 DP rank 选配置，不靠遍历 IP 猜身份 |
| `worker_count` | 可选，默认1 | 该 DP 的 TP/worker 数，必须与原生启动参数一致；只用于本侧执行和 peer-state，不放入边侧 CloudDescriptor |
| `ctrl_port` | 云每个 DP 必需；边省略 | 云 ZMQ ROUTER 控制面监听端口，多条边共享；边从 GET 描述获取云端值 |
| `data_port` | 云每个 DP 必需；边省略 | 云共享 UCX listener 端口，UP/DOWN复用；边只主动 connect，不监听 |
| `coord_port` | 云每个 DP 必需；边省略 | 该 DP 的网关业务 HTTP 端口；DP0另外提供动态路由，其他 DP 不提供。边描述不包含各 DP 的该字段 |
| `coord_url` | 云侧可选 | 本 DP 对外提供网关业务的 HTTP 地址；省略时由 `addr/coord_port` 推导，显式值用于 DNS、NAT或外部端口映射。由网关自身已有配置/发现机制维护，不返回给边，也不由云注册 |

Host 模式仍不配置 `hccl_world_size` 或 `dp[].ranks`。`deployment.mode` 已在静态和动态路径统一删除：`LwdDeployment` 不再定义该字段，原固定 `ge=0,le=0` 校验、配置快照/摘要和读取分支也已移除；传入该字段按未知字段拒绝，不保留默认 `0` 的隐藏兼容层。

云侧 `name` 就是 `CloudDescriptor.cloud_name`，边侧 `name` 就是连接键中的 `edge_name`，不允许再配置第二份可能不一致的名称。现有网关线协议继续复用 `instance_id/engine_index`：动态模式下 `instance_id` 携带云 `name`，`engine_index` 携带 `dp_idx`；静态模式的 `cloud-<数值id>` 行为不变。`coordination.instance_id` 不要求用户另行填写，动态运行时如需旧字段则由云 `name` 派生。`boot_id/config_revision/descriptor_revision/session` 都是运行时生成或协议交换的值，不进入成员 YAML。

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

# 只描述云端候选地址，不是边/租户自己的IP段
discovery:
  cloud_cidrs: [10.30.0.0/24]
  coord_ports: [18000, 18001, 18002, 18003, 18004, 18005, 18006, 18007, 18008, 18009, 18010, 18011, 18012, 18013, 18014, 18015]
  max_addresses: 256
  connect_concurrency: 32
  missing_retry_max_seconds: 60
  remove_missing_after_s: 60

gateway:
  enabled: true
  url: http://10.20.0.10:8080/v1/chat/completions

coordination:
  enabled: true
  tenant_key_file: /etc/lwd/tenant.key
  consumer_id: enterprise-a  # 可选；不是边唯一标识

# 复用本实例现有DP配置；不包含任何云端DP列表
dp:
  - {dp_idx: 0, addr: 10.10.0.31}
```

### 8.2 云侧配置

以下就是云自启动所需的完整成员相关配置：只有自身 `name`、完整 `dp[]` 和通用能力，没有 `discovery`、`membership`、边地址范围或网关目录配置。云仅凭这些字段启动；网关自身已有的云信息独立配置，不进入这份 YAML。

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

gateway:
  enabled: true

coordination:
  enabled: true
  listen_host: 0.0.0.0

dp:
  - {dp_idx: 0, addr: 10.30.0.23, coord_port: 18000, ctrl_port: 18100, data_port: 18200}
  - {dp_idx: 1, addr: 10.30.0.23, coord_port: 18301, ctrl_port: 18101, data_port: 18201}
```

方案 B 特有 YAML 字段如下。除 `cloud_cidrs` 外均可省略；表中写的是当前实现默认值，示例可覆盖这些默认值。

| 字段 | 必需性与默认值 | 含义、用途和约束 |
| --- | --- | --- |
| `discovery.cloud_cidrs` | **仅边侧必需** | 允许探测的**云候选地址**范围，应使用精确的小网段或通用地址模板；不是边/租户 CIDR，不是安全准入条件，也不是人工维护的云成员清单 |
| `discovery.coord_ports` | 仅边侧可选，默认 `18000..18015` | 每个候选云 IP 要探测的 DP0 协调端口槽位；允许1–16项、不得重复，**不要求写满16项**。各服务 `dp[0].coord_port` 必须从该集合分配，不扫描其他端口 |
| `discovery.max_addresses` | 仅边侧可选，默认 `1024`，示例256 | 单轮允许展开的最大候选云 IP 数；配置展开数超过上限时直接拒绝，避免无界探测 |
| `discovery.connect_concurrency` | 仅边侧可选，默认 `32` | 发现 HTTP 请求的最大并发数，只限制探测任务，不是 ZMQ/UCX 连接数或真实请求并发 |
| `discovery.connect_timeout` | 仅边侧可选，默认 `0.5` 秒 | 单次 discovery/descriptor HTTP 请求的超时；Engine 的 UCX/ZMQ 建链等待使用 `control_plane.handshake_timeout_s`，本地释放命令与远程 DOWN 轮询单独限制为最多10秒，均不与该短 HTTP 超时混用，也不进入真实请求热路径 |
| `discovery.scan_interval_s` | 仅边侧可选，默认 `5` 秒 | 完整扫描成功后的下一次扫描间隔；未 READY 云和空槽位按该周期重试，不为每个地址创建独立定时器 |
| `discovery.missing_retry_max_seconds` | 仅边侧可选，默认 `60` 秒 | 整轮扫描异常后的指数退避上限，不是单次连接超时，也不是云缺席删除阈值 |
| `discovery.remove_missing_after_s` | 仅边侧可选，默认 `60` 秒 | 云在完整成功扫描中持续缺席多久后执行正常 release；恢复出现即清零，扫描失败不计时。release 在后台执行；对端不可达时完成本地强制释放，只有本地资源回收失败才保留下一轮指数退避重试 |

云侧不存在 `membership.allowed_edge_cidrs`、`allowed_cloud_cidrs` 或云间租约字段。生产安全目标是由认证主体绑定 `edge_name`，当前认证缺口见13.4；边身份不按来源 CIDR 校验，不为云间成员协议新增配置。

边云都保留本实例 `dp[]`，没有其他成员清单；边只有自己的 DP0，云保存本服务完整 `dp[]`。每个 DP 的 `coord_port/coord_url` 留在云侧共享配置中，供本 DP 启动业务 listener；网关根据自身已有配置访问这些业务服务，不从云或边动态获取，也不放进返回边的 CloudDescriptor。同一云服务所有机器共享同一云侧配置，云 DP0 的 listener 只接受边建链和本云管理，不承担云间通信。

### 8.3 启动入口

动态接口只传 `path/role`，不再传 `instance_id`：

```bash
vllm serve /models/model \
  --additional-config '{
    "lwd_config": {
      "path": "/etc/lwd/node.yaml",
      "role": "edge"
    }
  }'
```

动态 `LwdConfig` 已允许省略 `instance_id`，并从 YAML 读取本节点 `name`；静态 CLI、静态 `instance_id` 和其余静态 YAML 行为保持现状，但 `deployment.mode` 按8.1从静态和动态配置中统一删除。动态本地实例继续复用 `LwdInstance/LwdDP`，其中 `LwdInstance.name` 为必需项，数值 `id` 不再作为动态路由身份。

| 内容 | 存放位置 | 新增边云时是否变化 |
| --- | --- | --- |
| 本节点 `name` 和本实例 `dp[]`；云服务保存完整 `dp[]` | 新边自己的 YAML；新云服务所有机器共享配置 | 只在新边或新云服务自身创建 |
| Host、网关、安全等通用字段 | 各节点相同模板 | 否 |
| 云候选 CIDR、16个协调端口和发现退避 | 边侧通用模板；云侧不配置 | 不因单个成员增减变化 |
| 云业务地址 | 网关自身已有配置/发现机制，方案外 | 由网关既有流程独立维护，不属于边云 YAML |
| 云 DP 描述、本地连接簿和 READY | 各边云各自的运行时内存 | 会变化，但不回写 YAML，也没有全局成员日志 |
| 全量 edges/clouds/links、实例数和连续 ID | 动态模式删除 | 不再存在 |

## 9. 16个云服务槽位与固定防火墙端口

目标方案每个 DP 都保留 coord/ctrl/data listener，但 coord 上只有 DP0 开放动态建链路由：

| 监听 | 数量 | 作用 | 是否随边数增加 |
| --- | ---: | --- | --- |
| `dp[i].coord_port` | 每云DP 1 | 所有DP处理网关 `/v1/chat/completions`、prefix、usage 和健康检查；仅DP0另处理发现、Descriptor/PREPARE/STATUS/RELEASE，不提供云间成员交换 | 否 |
| `ctrl_port` | 每云DP 1 | 共享 ZMQ ROUTER，接受多条边 DEALER | 否 |
| `data_port` | 每云DP 1 | 共享 UCX listener，接受各边 UP/DOWN | 否 |
| 边 LWD listener | 0 | 边全部出站 | 否 |

每台物理机器为各云服务的 DP0 预留16个发现槽位：

```text
discovery.coord_ports = [18000, 18001, ..., 18015]
服务槽位 s = 0..15，对应dp[0].coord_port = 18000+s
S(h) = 机器h上的云服务数，S(h) <= 16
D(h) = 机器h实际承载的DP总数
```

跨机云不同机器可以复用相同 `coord_port`；DP1 即使与 DP0 使用相同端口号，也不响应动态发现。同机多个 DP 必须使用不同 coord 端口，非 DP0 的网关业务 coord 从另一组预先规划的固定端口集合分配，不能占用其他服务的 DP0 发现槽位。

**16是每机云服务数/DP0发现探测端口数，不是全机监听总数。** 每个实际 DP 都有 coord/ctrl/data 三个 listener：

```text
P(h) = 3 × D(h)
```

| 部署形态 | DP0所在机器 | 其他机器 |
| --- | ---: | --- |
| 单云服务、单机4DP | `4 coord + 4 ctrl + 4 data = 12` | 无 |
| 同机两个云服务，各1DP | 合计 `2 coord + 2 ctrl + 2 data = 6` | 无 |
| 同机16个云服务，各1DP | 合计 `16 coord + 16 ctrl + 16 data = 48` | 无 |
| 单云服务跨两机，每机1DP | DP0机器 `1 coord + 1 ctrl + 1 data = 3` | DP1机器同样3个listener，但不开放动态建链路由 |

防火墙固定放开16个 DP0 发现端口、按规划分配的其他 DP 网关业务 coord 端口，以及所有规划内 ctrl/data 端口；未使用槽位没有 listener。方案 B 只对每个候选**云 IP** 探测16个固定发现端口，不扫描其他 DP 的业务端口。

同一网络命名空间内所有云服务的 `(listen_addr, port)` 必须联合唯一。云即使没有边，也预绑定本机实际承载 DP 的 coord/ctrl/data listener；动态建链路由由 DP rank 决定是否开放。边侧描述不包含这些 DP 的 `coord_url`；网关通过自身已有配置/发现机制访问各 DP 的业务地址，不需要云或边上报。

## 10. 容量、全连接限制与背压

当前 Host 模式每连接有 UP/DOWN 两个池，每池 `BLOCKS_PER_CHANNEL=4`：

```text
每连接池内存 MiB = 4 × (up_buffer_size + down_buffer_size)
```

以 `up=128 MiB, down=32 MiB` 为例，每连接为 `640 MiB`。

```text
边连接数 = Σ D(c)，c属于该边已发现且尚未拆除的云
云单DP连接数 = 本云本地连接簿中该DP正在预建或READY的边数
```

所有云 DP 数相同为 `D`、云数为 `C` 时，每边为 `C×D` 条连接：

- `C=200,D=1` 约125 GiB。
- `C=200,D=4` 约500 GiB。

当前每 rank 12 GiB 预算下，云单 DP 19条连接为12160 MiB，20条为12800 MiB并超限。放宽连接拓扑不等于删除内存准入；首期全连接只能用于小规模验证，按当前实现无法承载200云全连接流量。云根据本地连接簿逐连接准入，边也根据本地视图准入；二者没有全局容量账本，不能据此承诺全局资源最优分配。

以上只覆盖连接池。当前每请求全 prompt pinned staging 没有总容量 cap，云 TP0 汇聚各边 Host IO；生产前还需补 staging 总量限制/排队，并实测 TP0 CPU、拷贝带宽、early-recv 和 p99。

## 11. 删除、故障与安全

本章描述完整生产方案的**目标流程**，不是本轮交付清单。当前已接通主动 RELEASE、调度排空、单链资源释放和云侧按边存活超时的自动回收；真实进程故障时序、统一优雅删边入口和认证仍未完成验收或交付，实际边界以13.4为准。

### 11.1 两阶段退出

1. 由**网关既有运维流程**停止选择该云，这是方案外动作；云收到本地退出命令后停止接受新的边 PREPARE，并继续处理已建立会话上的在途请求。
2. 等待网关路由收敛，并保留有界迟到请求宽限期；继续接受已转发请求。
3. 宽限期后本地连接置 DRAINING；过晚请求明确失败并可重试。
4. 等待在途请求、abort 和 usage drain 完成。
5. 按 `ConnectionKey` 释放 UCX UP/DOWN、listener token、hint/done MQ、early-recv/stager、scheduler account 和内存账本；仍被其他边使用的共享 listener 保留。
6. 本云进入 DOWN 并停止描述/会话服务；各边通过 RELEASE、心跳或 UCX 断开独立清理本地视图，没有云间成员 epoch 提交。

周期 HELLO 不得复活 DRAINING/DOWN；需要撤销准入、停止 HELLO、从 poller/路由移除，并用双边 boot、描述版本和 session 拒绝迟到消息。

### 11.2 删除边与故障

- 目标流程是边先停止 API 新请求并等待在途完成，再向各云 RELEASE/DRAINING；云只回收该 `edge_name/edge_boot_id/session` 的资源，不影响其他边。当前尚未提供统一执行该流程的优雅删边运维 API。
- 异常退出通过本地会话、边云心跳和 UCX 断开清理。当前云 DP 按 `control_plane.peer_liveness_timeout_s` 检查认证 HELLO/业务帧的 `last_seen`，超时后只将该边连接置为 DRAINING，并复用 Host、ZMQ、hint/done MQ 和 staging 回收路径；真实进程失联时序仍待验收。
- 云故障由网关原生健康检查摘除；在途请求不承诺无损。
- 云重启先生成新 `boot_id` 并完成整云 `SELF_READY`，再成功响应描述；各边按新描述独立 PREPARE 和建链，只有本边全 DP READY 才恢复该云的本地可用状态。云健康接口表示云自身业务是否可用；每条边根据本地会话和连接心跳独立判断该云是否可用。
- 某边建链失败不会暂停其他边的已有健康连接，也不存在一个多数派故障开关；网络分区恢复后各边独立重试，通过 boot/session 防止重复资源串用。
- 网关自身配置/发现的传播可能有延迟，退出需要网关停止选择、保留有界宽限期，再执行本地 DRAIN；在此期间到达的请求按上述迟到请求规则处理。

### 11.3 安全与 fencing

- **生产安全目标，尚未交付**：边云控制入口使用 mTLS 或等效平台身份认证，将认证主体与 `edge_name/cloud_name` 绑定；不配置或校验边/租户 CIDR，边来源 IP 只用于连接和诊断。当前名称和云候选 CIDR 都不是认证凭证，后者仅用于发现云。
- 当前 PREPARE 校验协议、双边 boot、`descriptor_revision`、完整 `dp_indices`、session 和能力摘要，不使用成员版本或多数派证明；**尚未校验认证身份与 `edge_name` 的绑定**。资源准入另按现有本地连接账本执行，不属于身份认证。
- 动态模式不复用“空 expected_edge_ids 即全部允许”的测试语义。
- UHC1 token 由带长度边界的 `edge_name/cloud_name/dp_idx/channel` 计算；它只是路由键。生产认证落地时，还需由安全会话派生一次性挑战绑定 UCX 握手；当前尚未交付。
- 所有连接命令携带双边 boot、`descriptor_revision/session`，旧消息不得覆盖新状态。
- 密钥通过凭证文件或安全注入提供，不写入 YAML 示例或建链消息。

## 12. 第二阶段：从全连接收敛到有界连接

第一阶段只打通云自治、边主动发现和小规模预建链。第二阶段可以复用名称连接键、云描述、PREPARE、READY、端口和回收代码，但不能复用已经不存在的云内嵌成员日志。

有两种方向：

1. **受限的无总管分池**：在边云通用模板中预配置固定池数、每池云数上限和确定性哈希规则，边按 `edge_name` 计算池及对应 `gateway.url`，云按 `cloud_name` 计算池。网关使用自身按池划分的既有入口和云配置，本方案不修改其选云算法；边仍须扫描云元数据以识别池归属，但只与本池云建链。该方向能限制连接数，但难以做全局容量均衡。
2. **推荐：转向方案 A 的有界云池**：由 Coordinator 分配池、做容量准入并串行化成员计划，各边只按计划与目标云独立预建。它解决连接规模和均衡调池；某边到目标云 READY 后即可使用该云，未涉及的边不参与该连接的状态收集。

无论选择哪个方向，对不再属于本池的连接都必须执行“停止新请求 → drain → 按连接回收”，不能先拆链再改路由；目标是将每边连接数从 `ΣD(all clouds)` 收敛到 `ΣD(pool clouds)`，再按实测引入共享内存池或更灵活的每边投影。

## 13. 当前实现与代码映射

本章描述两仓 `feat/lwd-dynamic-membership` 分支的实际代码。实现集中在独立动态成员目录，旧 Engine、ZMQ、Host 和 Ascend Worker 只保留必要接缝；方案 A 仅有设计文档，没有进入本轮实现。

### 13.1 配置、协议与云自治

| 代码位置 | 已实现职责 |
| --- | --- |
| `vllm/config/lwd/entry.py`、`topology.py` | `deployment.dynamic_membership` 显式选择动态模式；本地 `name/dp[]/coordination/discovery`；云完整 DP、边本地 DP0、云无 discovery、边无监听端口、`lwd_cluster/edge_share` 的 Host UCX `in_process` 限定；`deployment.mode` 已从静态和动态模型及样例中删除。动态云允许 `gateway.enabled=true` 且不配置 `gateway.url`，动态边启用网关仍必须配置全局 URL。动态 `edge_share` 不加载全量一对一 links 或 frontend attach，保持独立边 Engine |
| `lwd_dynamic_membership/lwd_protocol.py` | `LwdCloudDescriptor`、`LwdConnectionKey`、`LwdPrepareRequest`、`LwdDPReport`；严格字段、名称/端口/完整 DP 校验、描述摘要和按边命名空间包装 request ID |
| `lwd_dynamic_membership/lwd_sessions.py` | 云 `PRECONNECTING/READY/DRAINING/DOWN` 本地会话，边逐云逐 DP READY 视图；双边 boot、descriptor、session fencing；同名新 boot 等旧会话释放后接管；释放后的原 session 由 STATUS 幂等返回 `200 DOWN`，新 PREPARE 后旧 session 不能再查询或复活 |
| `lwd_dynamic_membership/lwd_runtime.py` | `LwdCloudStartup` 收齐全部预期 DP 后才开放云描述；`lwd_local_dps` 按全局起始 rank 和本机 DP 数选择共享配置条目 |
| `lwd_dynamic_membership/lwd_http.py` | 复用各 DP 的 coord HTTP listener；只有 DP0 提供 discovery、descriptor 和外部 PREPARE/STATUS/RELEASE，其他 DP 只提供内部连接命令/回报。UCX 建链不在这个 HTTP event loop 中执行 |
| `vllm/v1/engine/utils.py` | 先等待原生所有 Engine READY，再逐个调用 `dynamic_membership_startup.mark_dp_ready()`；DP0 在整云自检完成前对 GET 返回 `503 NOT_READY` |

外部 DP0 路径为 `/v1/lwd/discovery`、`/v1/lwd/descriptor`、`/v1/lwd/connections/{prepare,status,release}`。内部 DP 路径为 `/v1/lwd/internal/connections/{prepare,release,ready,released}`：DP0 把每个 DP 的 PREPARE/RELEASE 转发给本 DP coord，各 DP 的 READY/RELEASED 结果再异步回报 DP0。该 HTTP 路径只传控制元数据，不传 prompt、prefix 内容、usage 或 UCX 数据。

### 13.2 边侧发现与真实运行时接缝

- `lwd_dynamic_membership/lwd_discovery.py`：仅在边后台线程展开 `cloud_cidrs × coord_ports`，有界并发获取 DP0 描述，按 `cloud_name` 去重；逐云 PREPARE、重试、READY 和 release。扫描失败只增加退避，不删除成员；PREPARE 对已接受会话幂等，旧会话 DRAINING 只记录 INFO 并等待下一次扫描，真正的建链和本地释放失败分别指数退避；release 在独立后台线程执行，不阻塞发现循环，重连 READY 后记录旧、新 session。
- `lwd_dynamic_membership/lwd_edge_driver.py`：HTTP 在发现线程，连接命令通过 WAKEUP 进入 Engine 线程；Host open 后由 Engine 每次 step 以零超时短轮询 Worker readiness，发现线程不阻塞等待 UCX 建链。发现层并行提交同一云所有 DP，只有每个 DP 都完成 ZMQ 注册和 CloudParams 交换后才逐个开放路由并完成对应 future；部分 DP READY 不放流。连接/激活命令等待 Engine 确认最多60秒，若启动握手配置更短则沿用短值；释放命令与远程 DOWN 轮询最多等待10秒；对端不可达时抛出独立远程释放结果，由发现层完成本地强制释放。
- `lwd_dynamic_membership/lwd_edge_runtime.py`：从描述构造本边到云各 DP 的 `LwdDPConnection`，实际执行 Worker Host build/wait、ZMQ 注册、CloudParams/prefix 校验和 seat-pool 路由开放。启动日志分别打印 discovery HTTP、长握手、Engine 命令确认和 release 超时。
- `lwd_dynamic_membership/lwd_cloud_adapter.py`、`lwd_cloud_runtime.py`、`lwd_membership_reporter.py`：云 Engine 执行 Worker build/wait/remove、MQ 装配、请求归属排空、ZMQ allow/revoke，以及跨机 DP READY/RELEASED 回报；每个 DP 按认证帧 `last_seen` 和 `control_plane.peer_liveness_timeout_s` 检测失联边，经现有 DP report 通道推进 DRAINING/DOWN 和资源回收。PREPARE 已创建 Host 资源但一直未收到合法 HELLO 的半建链也按同一超时回收，复用 retire/expire/remove/revoke 和超时回报，不强删仍可能 busy 的资源。已经 DRAINING 的连接也持续参与失联判断；控制通道因撤销或不可达被移除后仍保留该 peer 的待回收身份，新 PREPARE 授权接受新 incarnation 时才清除上一 incarnation 的断连判定，避免新数据面在新 HELLO 前被误回收；相同 registration 的幂等重试不清除当前 incarnation 的有效断连判定。确认对端死亡后清理无法再完成的 seqno/C2E 并同步 abort 活跃请求，但保留迟到 ADD tombstone，随后仍复用 Host/D2H 安全回收。
- `vllm/v1/lwd_control/control_edge_scheduler/`、`control_cloud_scheduler/`：动态事件接入、按连接调度与路由摘除、请求终止/排空、probe/gateway/heartbeat/prefix 状态清理；外部 API 网关仍处理真实请求的选云、prefix 和 usage。动态 `lwd_cluster/edge_share` 统一以本机 `edge_name` 路由；只有静态 `edge_share` 的共享 Engine 使用请求 `client_index`，该旧行为保留不变。
- `vllm/v1/lwd_control/lwd_comm/`：动态握手使用字符串名称、双边 boot、descriptor/session；边 DEALER 可零云启动，云 ROUTER 动态 allow。HELLO 校验、session 更新和 peer 注册与 Engine 侧 revoke 共用状态锁，网络回复在锁外发送，避免已撤销会话被并发 HELLO 复活；ZMQ 单链删除通过 IO 线程 Event 同步，最多等待30秒。静态数值身份和静态握手路径保留。
- `vllm/distributed/lwd/host/lwd_host_channels.py`、`ucx_io.py`、`vllm/v1/lwd_comm/data_comm/`：云按本进程 DP 预绑定共享 UCX listener，允许零边启动；边只主动 connect；按连接 open/wait/remove，并归还内存账本。单链 remove 只关闭 IO 并注销 listener token，不 unbind 共享 listener；只有进程级 `lwd_destroy_host_channels()` 才关闭 listener。Host sender、UCT/UCP IO/supervisor/accept 或 daemon dispatcher 未在 join 超时内退出时，关闭操作抛错并保留 link、控制连接、共享内存和内存账本，后续重试完成全部线程退出后才释放；部分 IO 已关闭的连接可重入清理。bind/unbind 均记录地址、端口和原因。动态功能不要求 HCCL 动态建组。
- `vllm-ascend/vllm_ascend/worker/lwd_edge_model/lwd_edge_worker.py` 和 `lwd_cloud_model/lwd_cloud_worker.py`：TP0 执行实际 Host build/wait/remove；云各 TP 更新连接簿。会话替换时 endpoint 先关闭旧 Host IO、取消预投 receive 并丢弃缓存 FIFO，再等待 D2H 事件安全释放 early-recv/stager，最后回收 MQ；新会话重新建立 FIFO 并解除失败隔离。动态模式下全部连接永久失败时 early-recv 线程保留以接受后续新会话；若线程已退出，等待循环持续执行退役连接 drain，直到 D2H 完成或超时，避免只检查一次就释放 busy 资源。非所属 DP/TP 返回 `None`，Engine 要求恰好一个 Worker 拥有该 Host endpoint。

### 13.3 生命周期与删除语义

第一阶段按“**每边到某云全部 DP READY 后，独立开放该云路由**”运行，不等待其他边，也不要求首轮所有已发现云都 READY 后才开放 API。边自身没有任何可用云时，请求 fail-closed；网关选中某边尚未 READY 的云时，只由该边拒绝，不在请求热路径补链。零云启动不会伪造可用路由。

持续缺席删除的语义是：

1. 只有完整扫描成功，才计算本轮哪些已发现云缺席；扫描失败不推进缺席计时，也不删除任何云。
2. 云重新出现在成功扫描中即清除缺席计时；连续缺席达到 `remove_missing_after_s` 后，复用正常 release 路径。已 READY 的云每轮成功扫描还向 DP0 核对当前会话状态（`/v1/lwd/connections/status`）：返回 `DOWN`/`DRAINING` 或 409（会话未知/被 fence）时视同会话失效，复用同一 release 路径并以新 session 重新 PREPARE；返回 `READY` 或无法确定时不改变成员状态，心跳静默本身也不直接触发 release。
3. release 开始时立即摘除该云所有 DP 的路由，并让整朵云在入口准入中不可用，不能等某一个 DP 本地释放完成后才摘其他 DP；只终止发往该云的请求，并在后台执行。对端不可达或 DOWN 等待超时只放弃远程确认，本地成员和资源仍完成释放；本地资源回收失败才保留视图并指数退避重试，期间该云保持不可调度。
4. 同名云新描述先释放旧 incarnation，再以新 session 建链；旧 STATUS/HELLO/DP 回报受 tombstone 和 fencing 保护。
5. 公开 RELEASE 对已 `DRAINING`/`DOWN` 会话仍返回 `202` 和当前状态，但不重复向各 DP 下发释放命令；DP 内部收到已释放 session 或已被新 session 替换的旧 session 释放命令时幂等忽略，迟到命令不能终止云 Engine。

实际删链顺序为：整云摘路由/seat pool → 终止归属请求 → 等 scheduler 和 batch queue 空闲 → Worker 标记 early-recv 退役并关闭 Host 单链 → 取消预投 receive、abort 并清除缓存 FIFO → 等 D2H 完成后释放 stager/MQ → ZMQ 单链 remove（IO 线程 Event 同步，最多30秒）→ 清 probe/gateway/heartbeat/prefix 与 CloudParams → 请求云 DOWN。云侧正常 RELEASE 同样先退休请求并等待 C2E/seqno 空闲，再关闭 Host 和清 FIFO，安全回收 early-recv/stager 后 revoke ZMQ，收齐各 DP RELEASED 后才进入 DOWN。若云已按 peer-liveness 确认边死亡，即使连接早已进入 DRAINING，也会清除该边无法再完成的 pending seqno 和 C2E、同步 abort 活跃请求并继续原有安全释放；`retired_pending_add` 不在此时删除，迟到的旧 ADD 仍由 nonce tombstone 拦截，其他边的 seqno/C2E 保持不变。控制通道撤销或不可达只删除活跃路由，不删除该 peer 的待回收身份；即使旧会话已经进入 DRAINING，后续 poll 仍可据此执行上述超时回收，新 PREPARE 授权接受新 incarnation 时，清除该边上一 incarnation 的断连判定，使新数据面能够等到自己的首个合法 HELLO；相同 registration 的幂等重试必须保留当前 incarnation 的有效断连判定。边侧连接/激活命令等待 Engine 确认使用独立上限 `min(60s, handshake_timeout_s)`，不再让 discovery 线程阻塞1800秒；该上限不缩短 Engine 内部实际 UCX 建链等待。边侧 Engine 的释放命令和远程 DOWN 等待最多10秒；远程不可达不阻塞本地强制释放。D2H 未安全完成时保持 DRAINING，不能超时强行复用仍可能 busy 的 slot。释放后若仍有旧连接的迟到 UP send watermark，边只忽略该连接的结算，不访问已删除的 scheduler account，也不等待已不可达的云返回 ACK；其他健康云的水位线仍按原路径结算。

边重启后的 **PREPARE 是该连接新会话唯一的序号 reset 边界**。旧会话尚未 DOWN 时，DP0 对同名边的新 boot/session 返回 `DRAINING + 旧 session`；边发现层将其视为正常等待，记录 INFO 并继续扫描，不增加建链失败次数或进入指数退避。等待由云侧 peer-liveness 回收兜底，边不另设超时强删 `previous_session`，以免绕过 Host/D2H 安全边界；旧会话完成 DOWN 后，下一轮扫描重新 PREPARE。旧会话完成 `draining + removed + revoked` 后，云 Engine 在 Worker Host build、MQ wiring 完成后、ZMQ 放通新会话前，要求唯一 endpoint Worker 完成 reset：清除公共 UP/DOWN FIFO 基线、pending skip 和 `abort_connection()` 永久失败隔离，再允许新 HELLO，并等待 UCX ready。旧 early-recv/stager 已在此前的 remove 阶段安全回收；动态云 UCX adopt 不再额外注册旧 peer-restart reset，避免第二次 reset 把新会话序号重新归零。新会话全 DP READY 后记录 `reconnect cloud=... -old_session=... +new_session=...`。DP0 的旧会话 READY/RELEASED 回报必须匹配当前 request，不能误改新会话状态。

云不可用时，入口准入和探测后的路由拒绝均通过原生 `FinishReason.ERROR` 返回 `RequestError(code="cloud_unavailable", retryable=True)`，`message` 保留实际 gate/route 原因，不再只留下笼统的 `Request failed`。入口拒绝直接完成响应；调用方随后会统一入队的路径仍先记录原因并走一次 abort 结算，避免重复完成请求。真正的 preconnect/release 失败 WARNING 记录 `elapsed`、`attempt`、`retry_in` 和异常，旧会话 DRAINING 等待只记录 INFO；边云启动日志分别汇总发现、长握手、Engine 命令确认、release 或 peer-liveness 超时。

### 13.4 验证范围与未交付边界

代码级验证为不依赖 NPU/UCX 设备的轻量 Python UT：动态配置、HTTP、扫描/重试、状态机、Worker/Engine 边界、单链释放、名称路由，以及原静态八种布局和 HCCL ranks/world 回归。动态 `edge_share` 另有边云本地配置和 `edge_name` 身份回归，静态 `edge_share` 另有 `client_index` 身份回归；动态 scene 兼容不改变静态共享 Engine 语义。测试位于 `vllm/tests/config/lwd/test_dynamic*.py`、`test_topology*.py`、`vllm/tests/v1/lwd_control/test_lwd_handshake.py`，以及 `vllm-ascend/tests/ut/worker/test_lwd_edge_worker_runtime.py`、`test_lwd_cloud_worker_dp_guard.py`。

黄区目标环境已在两云两边拓扑完成基线、加边、加云、减边、减云、重启云和连续三次重启边共8个场景，均通过 chat 与小 bench；该结果覆盖了小规模真实 UCX 增删和重启路径，但不替代下述生产验收。

尚未完成生产验收或仍未交付的项目：

- 同机多云、跨机多 DP、并发增删、200云发现规模、在途删除与多机长稳。
- 动态 HTTP/ZMQ/UCX 的 mTLS 或等效认证主体绑定；当前名称和 CIDR 都不是认证凭证，不能将现有实现直接视为完整安全方案。
- 全 prompt pinned staging 的总容量上限、背压和200云全连接容量改造。
- 统一优雅删边运维 API 尚未提供。云侧边失联检测与 DRAINING 回收已有轻量 UT，其他真实进程失联与网络故障时序仍属于上述生产验收范围，不能据此宣称所有故障和运维删除场景均已验收。
- DP0 自动容错接管、sidecar 动态拆链、单云在线增删 DP 和第二阶段有界云池。

## 14. 实施记录与后续顺序

P1–P3 的主路径已落到上述模块：本地名称配置、DP0 动态 HTTP、云自启动、边有界发现、名称握手、Host/ZMQ 预建、逐云 READY、请求归属和按连接回收。后续按以下顺序推进，不再重复新建平行配置体系或独立 Coordinator：

| 阶段 | 后续工作 |
| --- | --- |
| P4a | 在目标环境执行同机多云、跨机2DP、真实 UCX、静态 HCCL/Host 拉起回归；修复只能在真实进程/设备暴露的问题 |
| P4b | 补成员入口认证与授权、staging 总容量/背压和统一删边入口；边异常消失后的云侧自动回收已实现，转入 P4c 做真实故障验收 |
| P4c | 执行并发增删、故障注入、长稳、性能、容量和200云发现规模验收；按结果收敛资源预算 |
| P5 | 按第12章选择受限无总管分池，或转向方案 A 的有界云池，避免全连接内存随云数线性膨胀 |

本分支已超过500 LOC 的架构改动；进入 PR 前仍需按团队规范创建 RFC issue、关联两仓 PR，并由 committer 评审。本文的工作量估算保留用于完整生产方案规划，不表示本轮已经投入或剩余工时的精确统计。

## 15. 工作量评估

### 15.1 估算口径

以下是对**完整生产方案**的原始工程量级估算，不是本轮实际投入、剩余精确工时或承诺排期。`1人周=5人日`，包含两仓开发、自测、自动化测试、RFC/PR 评审修改和文档；真机长稳只计值守、分析和修复人力，不把单纯等待折算成人周。

首期范围是 P1–P4 的**方案 B 第一阶段**可验收版本，包含同机最多16个云服务和单云跨机2DP，支持小规模全连接、逐边 READY、本地状态 fencing 和故障恢复；第二阶段有界云池单列。前提：开发人员熟悉 vLLM、LWD、UCX 和昇腾环境；NPU 联调环境稳定；原生多节点 DP/API 启动能力可用；外部 API 网关沿用自身已有的云配置/发现机制和健康检查能力，本方案不改造其功能，因此不计网关厂商开发工作量。

200云指逻辑云服务，不是物理机器数。验收包含发现、容量和协议规模测试，不包含200个云服务的全连接 NPU 真机流量测试。不包含 P5 共享内存池等性能重构、DP0 自动容错接管、sidecar 动态拆除和大规模生产发布。

### 15.2 公共改造

| 公共工作包 | 主要内容 | 工作量（人周） |
| --- | --- | ---: |
| 配置与名称协议 | 复用通用块与 `LwdInstance/LwdDP`，本节点 `name` 映射运行时 `edge_name/cloud_name`，同云共享完整 `dp[]`，静态兼容、同名去重和冲突校验 | 2–3 |
| DP0描述与运行时拓扑 | 仅DP0提供动态描述、各DP保留网关业务coord、整云SELF_READY门控、边按ZMQ/UCX描述增量建链、版本 fencing、同IP多服务识别 | 3–4 |
| 连接建立与READY | 云零边预绑定、边空启动、DP0 PREPARE、每DP真实连接就绪、全DP汇总与回滚 | 3–5 |
| 请求和batch名称路由 | `(edge_name, request_id)`、网关结果校验、云复用DOWN拆回、abort/usage/seqno隔离 | 2–3 |
| 回收、容量与安全 | 两阶段DRAIN、按连接释放、MQ/stager/账本清理、staging背压、认证和fencing | 3–4 |
| 公共自动化测试与文档 | 两仓UT、同机多云、跨机2DP、并发增删、异常分支、配置和运维文档 | 2–3 |
| **公共实现小计** | | **15–22** |
| 公共真机验证 | 多边多云、同机多云、跨机2DP、云复用batch、100次增删、DP故障、长稳和性能回归 | **5–7** |
| **公共部分合计** | | **20–29** |

工作量的大头不是扫描云 CIDR，而是两仓共有的连接生命周期、名称路由、资源回收和真机验证。DP0 唯一动态协调入口消除了节点聚合成本；保留各 DP 网关业务 listener 则避免改动 prefix 热路径，但不能省掉这些公共工作。

### 15.3 方案 B 特有工作量

| 工作包 | 主要内容 | 工作量（人周） |
| --- | --- | ---: |
| 云CIDR×16固定端口发现 | 仅边侧 `discovery`、有界并发、指数退避、空槽位处理、同IP多服务、同名去重和旧boot处理 | 2–3 |
| 本地视图与会话恢复 | 各边独立发现快照、云本地连接簿、同名新旧boot fencing、分区后独立重试，不做云间共识 | 1–2 |
| 方案B专项测试 | 并发发现、网络分区、重复/迟到响应、未READY选中fail-closed、滚动重启和升级 | 1–2 |
| **方案 B 首期特有小计** | | **4–7** |

方案 B 首期总工作量为 **24–36人周**，三人核心团队参考自然排期约 **9–14周**。该估算包含各边独立预建和未 READY 时的本地拒绝逻辑，不新增独立总管，也不改造网关的云配置/发现机制。

若第二阶段只做第12章的确定性无总管分池，另需约 **3–5人周**，累计 **27–41人周**，主要限制是难以进行全局容量均衡；若转向方案 A，则复用公共改造并按其有界云池范围另估，不把两个方案的总工作量直接相加。

排期已考虑联调串行依赖与评审等待，不是简单的人周除以人数；NPU 排队或生产发布会继续拉长。方案 B 少了独立总管和云间一致性运维，但第一阶段仍受全连接内存上限约束。

## 16. 验收矩阵

本章是完整生产方案的**目标验收矩阵**，不是本轮完成清单；已验证的轻量 UT 与未验证项见13.4。

### 16.1 名称、配置和运行时拓扑

1. 静态和动态 YAML 均不含 `deployment.mode`；`LwdDeployment` 不再定义该字段，传入时按未知字段拒绝；动态 YAML 不含 `instance_id`、全量 edges/clouds/links、实例数或边侧云端 DP 数量副本。
2. 新增边云前后，所有既有边云 YAML、CLI、环境变量和拉起脚本哈希不变，既有进程不重启。
3. 边云都通过本节点 `name` 配置身份，边保留本实例 DP0，云保存完整 `dp[]`；同一云所有机器配置哈希一致且 `name/dp[]` 相同；不同云可有不同 DP 数。
4. 云 YAML 不含 `discovery`、`membership`、边 CIDR 或其他云地址；边 YAML 的 `discovery.cloud_cidrs` 只含云候选地址，PREPARE 不按边来源 IP 做准入。
5. 云只凭自身配置完成启动，零边时也可进入 `SELF_READY`；任一 DP 或 listener 未就绪时 DP0 GET 返回 `503 NOT_READY`，全部 DP 自检进入 `SELF_READY` 后才返回完整描述并接受 PREPARE。
6. 边只通过 DP0 coord 获取描述并 PREPARE，描述只含各 DP 的 `addr/ctrl_port/data_port`，不含各 DP `coord_port/coord_url`；其他 DP 不开放动态建链路由。
7. 云修改 DP 数并整体重启后，所有机器同步新共享配置，边清理旧 boot 连接并按新描述重建，其他云与边配置不变。
8. 相同 `cloud_name/boot_id/config_revision` 的响应去重；同名但描述冲突 fail-closed，非法名称、旧 boot、旧描述和迟到 HELLO 被 fencing。
9. 同机云服务使用不同名称和固定协调槽位，即使同 IP、同 `dp_idx` 也分别建链，互不串 DOWN。
10. 跨机2DP两台机器使用同一完整配置；DP0返回两个DP的ZMQ/UCX连接数据，边分别向两台机器建链；网关看到一个逻辑云及其两个DP业务上游。
11. 网关通过自身已有配置/发现机制维护云业务地址；云 YAML 不包含网关目录参数，云和边均不向网关提交云信息。新增云时，其他边云 YAML、CLI、环境变量和拉起脚本不变。

### 16.2 云复用和真实请求

- 两个不同 `edge_name` 的请求在同一云 DP 组 batch，DOWN 分别回到正确边，不串 request ID、seqno、abort 或 usage。
- 同一边访问同机不同云的相同 `dp_idx`，或访问跨机云的不同 `dp_idx` 时，连接和结果均不混淆。
- PREPARE 不调用模型、不创建 prefix reservation、不产生用户 usage。
- 真实请求热路径无动态发现/建链 RPC、无 UCX 建链，跨机 UP/DOWN 不经过 DP0 转发；仍由外部网关选云、prefix 和 usage。
- 网关直接访问被选 DP 的 `coord_url`，prefix 查询、启动消息和 usage 不经过 DP0 中转；对比静态基线，不增加 HTTP 往返和 prompt 拷贝。
- 网关返回本地未 READY Cloud/DP 时 fail-closed，不临时补链；日志和指标能区分本地视图落后与真实链路故障。

### 16.3 端口、生命周期和性能

- 每台机器最多16个云服务，协调探测只使用 `discovery.coord_ports` 中配置的最多16个端口；实际 listener 数为 `3×本机DP数`，边数增加不变，边无 LWD 入站 listener。
- 同机不同云服务分别校验自身配置；跨服务实际 bind 同一 `(listen_addr, port)` 时启动 fail-fast，不依赖跨服务配置联合校验。
- 跨机2DP的两台机器各有1个coord、1个ctrl和1个data listener；只有DP0响应动态发现和PREPARE，DP1仍处理本网关业务。
- 删除时先由网关既有运维流程停止选择该云，再执行 DRAIN；100次以上增删后 UCX token/IO、ZMQ identity、MQ、stager、路由和 `_ALLOCATED_MB` 无泄漏。
- 同机一个云服务重启不影响另一个；跨机任一 DP 故障时由网关既有健康检查摘除，恢复后以新 boot 进入 SELF_READY，各边独立重建并按本边 READY 恢复可用状态。
- 记录 TTFT/TPOT/p99、prefix 命中率、usage 完整性、Host 内存、staging 和云 TP0 开销。

### 16.4 方案 B 专项与限制验证

- 每个候选云 IP 只探测 `discovery.coord_ports` 中配置的最多16个端口，有地址数、总任务数、并发和退避上限，不探测其他端口，不进入请求热路径；云不主动连接其他云。
- 同机多云和跨机多DP同时存在时，发现结果按 `cloud_name` 正确归并，本地连接记录仍按逻辑云服务计数，非 DP0 不产生额外云服务。
- 每条边到每朵云全 DP READY 后即独立开放该云路由，不等待其他云或其他边；某边失败不影响其他边的健康连接，网络恢复后不重复分配会话资源。
- 同名云或边的新旧 boot 并发出现时 fail-closed，不按响应到达先后串用连接；旧 session、旧 HELLO 和迟到描述不能复活已删除状态。
- 边0与新云 READY、边1尚未 READY 的并发用例中，边0可正常处理该云请求，边1对该云请求 fail-closed 并后台预建；云和其他边不因边1而暂停服务。
- 小规模真机验证全连接；200云仅做发现/协议规模测试，不按当前池内存实现宣称可承载全连接流量。

## 17. 方案结论

方案 B 不增加独立 LWD 总管，也不让云互连：云只凭自身完整配置启动，整云 `SELF_READY` 后提供 DP0 描述；边通过云候选 `CIDR×16固定协调端口` 主动发现，并独立预建全部控制面和数据面。它能做到新增边云不修改其他节点配置、热路径不建链，以及云复用时按名称正确回边。

网关沿用自身已有的云配置/发现机制，边云不向其提交云信息。READY 以每条边到目标云的连接为边界：某边 READY 后即可使用该云；某边未 READY 时只由该边 fail-closed，不阻塞其他边。第一阶段的主要限制是全连接池内存规模和 DP0 单点；面向200云生产流量时，第二阶段应收敛到有界连接，需要容量均衡和统一计划时可转向方案 A。
