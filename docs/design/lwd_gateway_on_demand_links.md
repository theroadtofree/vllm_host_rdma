# LWD 网关驱动的按需建链（on-demand connection pool）

> 状态：**边云代码已实现；网关侧选路约束和真实环境验收仍需部署方完成**。
>
> 基线：vllm `a962cdd315`；实现分支 `feat/lwd-gateway-on-demand-links`；vllm-ascend `4388c8589` 保持 main，未修改。
>
> 2026-12-25 黄区已在昇腾单边双云环境验证零链接启动、首请求建链、连接复用、长上下文、池满驱逐和模式选择，并确认激活失败返回 503、多 DP 不再发生 device-ids 二次切分。本轮 silent 路由下的云重启恢复与完整多 DP 启动修复已通过轻量回归，仍须按第 12.2 节做真机复验；GPU 边、真实 UCX 参数一致性、双网卡监听和 100+ 次重建长稳也仍属于目标环境验收。
>
> 适用范围：`scene=lwd_cluster`、`deployment.dynamic_membership=true`、`deployment.data_plane_comm=host`（UCX `in_process`）的边端。动态成员是前提；**边端有 `discovery` 且保留显式 `dp` 是扫描预建，无 `discovery` 且省略 `dp` 是网关按需建链；云端没有 `discovery`，统一按原始 `dp` 的有无选择扫描或按需，即使扫描云开启 gateway 也保持全云协商**。按需模式要求 `gateway.enabled=true`；`edge_share` 和静态拓扑的连接/路由保持现有行为。9.4 的成员 HTTP 与 probe/activate 分监听适用于所有 LWD 云场景，并包含无网关 direct 协调地址 bug 修复，可独立合入。

## 1. 目标与核心结论

现有方案 B（`lwd_dynamic_membership_no_coordinator.md`）在边启动后由后台线程扫描 `discovery.cloud_cidrs × coord_ports`，发现全部云并为每朵云预建**全部 DP** 的控制面与数据面，边维护全连接视图。实验室里全连接可行，现网云 DP 多、边多时会放大连接数、Host UCX 内存和扫描成本。

本设计增加一种边端运行模式：**网关选中具体云 DP 后，边只为这个 `(cloud_name, dp_idx)` 按需建立一条链接，链接数有代码固定上限，超限时按 LRU 拆除老链接**。目标：

1. **链接粒度是单个 DP，不是整朵云**：第一个被网关路由到的 `(cloud_name, dp_idx)` 触发一条链接；边不需要连接该云其余 DP。生产上只维持少量热连接，实验室仍可使用扫描全连接模式。
2. **选云元组与动态扫描模式一致**：统一使用 `(cloud_name, dp_idx)`。动态模式下直接复用现有线字段 `cloud_id` 作为云 `name`、`engine_index` 作为 `dp_idx`；`cloud_membership` 不重复该元组，只补充现有响应没有的建链字段。
3. **不增加用户配置块**：`deployment.dynamic_membership=true` 始终开启；边端以 `discovery` 区分扫描与按需，云端的原始显式 `dp` 表示扫描、原始省略 `dp` 表示按需。连接数上限、等待和驱逐超时先作为代码常量，由实现和真机容量评估确定，不要求部署人员配置一个没有实际选择空间的参数。
4. 运行时仍需一个连接池来执行固定上限、需求合并、pin 和 LRU 驱逐；它不是新增的用户配置概念。首版边端固定最多持有 `32` 条 edge→cloud DP 连接，达到上限后先优雅 drain、再 release 最久未使用的连接，不为超过上限而偷偷扩容。每个云 DP 固定最多接受 `64` 条活动连接，超限拒绝新 session。
5. 最大程度复用现有方案 B 的协议和生命周期：`CloudDescriptor`、PREPARE/STATUS/RELEASE、`LwdConnectionKey`、ZMQ 动态 allow/revoke、Host UCX per-connection open/wait/remove。按需模式由网关选中的 DP 返回**自身完整建链信息**，边直接访问该 DP 的协调 HTTP；不扫描、不经过 DP0、不获取全云 DP 清单，也不新建 Coordinator。
6. 网关仍负责选云、prefix 和 usage；但**现有单流网关契约不足以完全消除容量满时的 TTFT 问题**，文档第 8 章列出网关必须/推荐具备的能力和限制。
7. **实例名称自动生成**：动态扫描和按需模式都支持省略边/云 `name`。名称采用“角色 + 规范 IP + DP0 第一个物理 rank”，保持进程重启后的身份稳定；每个 DP 不单独命名，仍由实例级 `name + dp_idx` 唯一标识。自动派生要求本启动命令管理 DP0；DP0 位于远端时必须显式配置统一的实例名。
8. **非扫描模式必须省略整个 `dp`**：根据原生 DP 启动元数据生成端点，云 DP 的 `ctrl/coord/data` 端口分别按 `30000/30100/16666 + 第一个物理 rank` 生成。`coord_port` 新增单条 CLI 覆盖项 `--lwd-coord-ports dp_idx:port,...`，供启动脚本和网关使用同一份显式 DP 端口规划；优先级为 `CLI > 默认推导`。扫描模式只自动命名，保留现有显式 `dp` 和端口规则。
9. **复用原生 launcher 的 DP 元数据**：各 DP 从原生启动上下文识别 `dp_idx`、本地物理 rank、总 DP 数和 DP0 rendezvous 地址，独立生成本 DP 端点；LWD 不增加 DP 间名称协商、bootstrap 或 launcher 信息交换代码。原生上下文不向远端进程提供 DP0 第一个物理 rank，因此 **DP0 不在本地且省略 `name` 时启动 fail-fast**；这种跨机部署须显式配置同一个实例名，不能用本地 DP 的 rank 伪造云身份。
10. **所有 LWD 云场景统一拆分 HTTP 监听**：动态成员接口监听 `dp.addr:coord_port`，probe/activate 监听 `listen_host:coord_port`；两类服务使用相同数值端口、不同 app/socket，不再混用目的网络。

核心原则：

- 触发源是网关返回的选中 DP，不是后台周期扫描。
- 边/云名称是实例身份，不是进程身份；不把 PID 纳入默认名称。
- 建链对象是 `LwdConnectionKey(edge_name, cloud_name, dp_idx)`；拆除也可以按单条连接进行，不需要拆整云。
- 链路建立、等待、拆除不在请求热路径的 Engine 线程上执行；请求只注册等待者并受有界超时保护。
- 网关选中的 DP 不可用时，不回退到其他云/DP，也不静默丢弃 gateway 的路由结果。
- 严格上限：`CONNECTING` 和 `READY` 都占槽位；被驱逐链接本地资源释放完成后才允许新链接占用槽位。

## 2. 现有实现与需要调整的假设

### 2.1 可直接复用

| 能力 | 代码位置 |
| --- | --- |
| 窗口化网关调用：启动消息解析、`cloud_id/engine_index` 绑定 | `vllm/v1/lwd_control/control_edge_scheduler/lwd_gateway_activation.py:237`、`lwd_gateway_client.py:67` |
| PREPARE、逐 DP 建链与激活 | `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_discovery.py:426`、`lwd_edge_driver.py:258` |
| Host build/wait、ZMQ add_link、路由开放 | `lwd_dynamic_membership/lwd_edge_runtime.py:84`、`lwd_edge_driver.py:67` |
| 连接 key、session fencing、会话状态 | `lwd_dynamic_membership/lwd_protocol.py:72`、`lwd_sessions.py` |
| 按连接摘路由、排空与回收 | `lwd_edge_runtime.py:230`、`lwd_edge_scheduler.py` |
| 云会话 HTTP、逐 DP 状态机与 peer-liveness 兜底 | `lwd_dynamic_membership/lwd_http.py`、`lwd_cloud_runtime.py`、`lwd_cloud_adapter.py` |
| 网关云选择的启动消息格式 | `lwd_comm/lwd_prefix.py:427`（`LwdProbeResult`）、`control_cloud_scheduler/lwd_gateway_control.py:222` |

### 2.2 必须调整的现有假设

| 现有行为 | 位置 | 问题 | 调整 |
| --- | --- | --- | --- |
| 动态边必须配置 `discovery` | `vllm/config/lwd/topology.py:800-830` | 按需模式没有扫描 | `dynamic_membership=true` 时，有 `discovery` 走扫描预建，无 `discovery` 走按需建链；无 `discovery` 时要求 `gateway.enabled=true`，不再新增配置块 |
| 动态拓扑强制配置 `name` 和 `dp`，`local_instance()` 也有相同断言 | `vllm/config/lwd/topology.py:666-674,791-799` | 两种动态模式都要求手写名称，按需模式还要求手写完整 DP 清单 | `name` 在两种动态模式下都可省略；扫描模式必须显式配置 `dp`，非扫描模式必须省略 `dp`。配置解析与运行期实例解析分离，在原生 DP 元数据可用后生成 resolved local instance |
| 动态拓扑通过 DP 是否配置 `ctrl/data/coord` 端口推断边/云角色 | `vllm/config/lwd/topology.py:805-838` | 完全无 `dp` 时没有端口可供推断 | 本地角色以 `LwdConfig.role` 为准；拓扑文件只做角色无关校验，`LwdConfig.from_topology()` 增加角色校验。无 `dp` 不再靠端口猜角色 |
| Host 动态拓扑禁止 `dp[].ranks`，云控制 HTTP 又早于 Worker 初始化 | `vllm/config/lwd/topology.py`、`control_cloud_scheduler/lwd_cloud_control.py` | 无法从 YAML 或已初始化 Worker 取得第一个物理 rank；但生成端口必须先于 socket bind | 消费原生 DP 启动元数据，在 LWD 层增加 DP 级身份识别：读取本地 DP→物理设备映射、总 DP 数和 DP0 地址，在 `_bind_control_sockets` 前完成本地 DP 和端口解析；DP0 rank 仅在本机管理 DP0 时可用于自动命名，否则要求显式 name。不修改 launcher、不增加 DP 间交换协议 |
| 原生 CLI 没有 LWD 每-DP 协调端口参数 | `vllm/entrypoints/common/cli_args.py:284-295`、`vllm/engine/arg_utils.py:1267-1271`、`vllm/v1/engine/utils.py:1391-1395` | `--port` 是业务 API 端口；`--data-parallel-rpc-port` 是原生 DP 握手固定端口；均不能转义成 LWD `coord_port` | 非扫描云新增单条 `--lwd-coord-ports dp_idx:port,...`，在 supervisor 拆分前校验原始命令的完整本地 DP 集合，各 DP 再按 `ParallelConfig` 读取自身覆盖值；不修改原生 launcher |
| 动态模式下网关返回的 `(cloud_id, engine_index)` 必须已在本地 `_targets` 中 | `lwd_gateway_activation.py:179-229` | 按需模式第一条链接尚未建立，会被判 “unconfigured Cloud/DP” | 按需模式由 `(cloud_name, dp_idx)` + `cloud_membership` 触发连接池；链接就绪后再登记 target 并做严格校验 |
| 请求入口 gate 在调用网关前要求存在 adopted 云 | `lwd_edge_engine.py:810`、`lwd_edge_engine.py:1290` | 零链接的边第一个请求到不了网关 | 按需模式入口 gate 放行到网关；网关激活后的准入 gate 严格校验目标 DP 链接 |
| `_lwd_route_request` / `_lwd_preferred_connection` 在 preferred 不可用时回退 | `lwd_edge_scheduler.py`、`lwd_edge_engine.py:1080` | 会绕过网关选中的 DP | 按需模式精确匹配 `(cloud_name, dp_idx)`，不可用就失败可重试，不回退 |
| **云侧 PREPARE 必须覆盖云的全部 DP** | `lwd_sessions.py:165`（`request.dp_indices != tuple(range(len(descriptor.dp)))`） | 单 DP 链接会被直接拒绝 | 扫描的 DP0 全云 descriptor 仍要求全量 DP；按需的单 DP scoped descriptor 只接受 `dp_indices=(本 DP 的 dp_idx,)` |
| **会话协调集中在 DP0** | `lwd_http.py:201-224`、`lwd_sessions.py`、`lwd_membership_reporter.py` | 非 DP0 只有 internal 路由，无法由选中 DP 独立协商 | 动态云每个 DP 都提供公开 `connections/prepare/status/release` 并管理本地单 DP session；扫描仍只使用 DP0 的全云 session，按需不调用 DP0 |
| **边侧 `_cloud_ready` 要求云的每个 DP 都 ready** | `lwd_discovery.py:417-424` | 只建一个 DP 永远不算云就绪 | 按链接/DP 判断 ready；扫描模式仍按云的完整 DP 集判断，按需模式按单个 `(cloud, dp)` 判断 |
| 边侧 driver 以 `cloud_name` 缓存 descriptor/request，release 遍历 descriptor 的全部 DP | `lwd_edge_driver.py:281-286,387-400` | 同一云多个 DP 会互相覆盖；释放单个 DP 时错误地 drain 全云 | driver 按链接 `(cloud_name, dp_idx)` 或 session 缓存；release 只遍历 `request.dp_indices` |
| `note_cloud_params` 等待 descriptor 的全部 DP，再一次性开全部路由 | `lwd_edge_driver.py:207-233` | 单 DP 子集永远等不齐 | 只等待/打开 `request.dp_indices` 对应的连接 |
| `start_control` 把 `len(request.dp_indices)` 当作握手 `cloud_dp_size` | `lwd_edge_runtime.py:173` | 云侧握手要求云的全局 DP 数（`lwd_handshake.py:259`），scoped descriptor 的 `len(dp)` 又恒为 1 | descriptor 增加可选 `cloud_dp_size`；扫描缺省仍取 `len(dp)`，按需显式携带原生 `data_parallel_size`，握手使用该值 |
| `_lwd_make_connection()` 用 `descriptor.dp[key.dp_idx]` 取端点 | `lwd_edge_runtime.py:43-58` | scoped descriptor 只有 DP j 一项时，j>0 会越界或取错 DP | 按 `endpoint.dp_idx == key.dp_idx` 查找，不再把列表下标当作全局 DP 序号 |
| release 一开始就 abort 该连接在途请求 | `lwd_edge_runtime.py:230-236` | 驱逐老链接会打断健康请求 | 增加非 abort 的优雅 drain 模式：先摘路由，等在途完成；仅 drain 超时后 abort |
| 发现循环同时负责会话状态核对和“扫描缺席删除” | `lwd_discovery.py:223,280` | 按需模式没有扫描循环 | 抽出可周期调用的单链接状态核对；按需模式不做缺席删除，改为超限 LRU 驱逐 |
| 云启动消息只有 `cloud_id/engine_index`，没有边建链所需地址 | `lwd_comm/lwd_prefix.py:481`、`lwd_gateway_control.py:268` | 边不知道选中 DP 的协调入口和 ZMQ/UCX 端点 | 动态模式下启动消息附带可选 `cloud_membership`，只补充 8 个必要字段；边结合外层选中元组构造 scoped descriptor |

**不改变**：外部网关主请求协议、扫描模式的 DP0 discovery/descriptor 接口、PREPARE/STATUS/RELEASE 的 HTTP 路径和 JSON 字段、ZMQ/UCX 数据面格式、云侧按连接释放与 peer-liveness。按需模式不调用 discovery/descriptor 接口。

## 3. 总体架构

```mermaid
flowchart LR
    subgraph E["边 Engine 进程"]
        GW["网关激活 manager\n(LwdGatewayActivationManager)"]
        LP["按需连接池\nLwdOnDemandConnectionPool\n固定上限 / 需求合并 / LRU"]
        RT["LwdEdgeRuntimeConnector\n(Engine 线程)"]
        RT2["LwdEdgeRuntimeAdapter\nHost / ZMQ / 路由"]
        SCH["Edge Scheduler\n准入 / 路由 / 在途统计"]
        GW -->|"外层选中元组 + 精简 membership"| LP
        LP -->|"PREPARE(dp_indices=[j])"| RT
        RT --> RT2
        RT2 --> SCH
        SCH -->|"route ready / drain"| LP
    end
    subgraph G["外部 API 网关"]
        GWG["选云 / 选 DP / prefix / usage"]
    end
    subgraph C["云 X"]
        DPJ["被选中的 DP j\n业务与协调 HTTP / ZMQ ROUTER / UCX listener\n本地 PREPARE/STATUS/RELEASE"]
        DPK["其他 DP k\n本边不获取信息、不建链"]
        DP0["DP0\n本地启动时提供自动命名的首个物理 rank\n不参与本次协商"]
    end
    U["用户"] --> GW
    GW -->|"POST 一次"| GWG
    GWG -->|"选中 (X, j)"| DPJ
    DPJ -->|"startup: cloud_id=X, engine_index=j\n+ cloud_membership{8 个必要建链字段}"| GW
    GW --> LP
    LP -->|"直接 PREPARE(dp_indices=[j]) / STATUS / RELEASE"| DPJ
    RT2 <-->|"仅 DP j: ZMQ DEALER / Host UCX"| DPJ
    DPK -.->|"无连接"| RT2
    DP0 -.->|"无 HTTP 调用"| LP
```

连接池运行在边 Engine 进程的 probe runtime asyncio event loop 中，通过现有 WAKEUP 队列向 Engine 线程提交 `LwdEdgeCommand`；Engine 线程仍负责所有 Host/ZMQ/调度器变更。HTTP（PREPARE、STATUS、RELEASE）和生命周期阻塞调用通过 `asyncio.to_thread()` 在线程中执行，不进入 Engine 线程和请求热路径。

## 4. 触发：网关选 DP → 启动消息带回选中 DP 自描述 → 边按需建链

### 4.1 选中标识与 `cloud_membership`

**动态扫描场景和按需场景使用同一个逻辑元组**：

```text
LwdConnectionKey(edge_name, cloud_name, dp_idx)
```

当前网关启动消息沿用历史字段名：

- `cloud_id`：动态模式下由云控制面填入 `lwd_config.instance.name`（字符串云名）；
- `engine_index`：由云控制面填入 `dp.dp_idx`；
- `instance_id`：动态模式下等于 `cloud_id`（`lwd_gateway_activation.py:216-225` 已校验）。

也就是说**现网代码返回的不是数值 cloud id，而是“云名 + DP 序号”**；只是字段还叫 `cloud_id/engine_index`。外层 `LwdProbeResult.to_control_message()` 已产生 `type/protocol/request_id/instance_id/block_size/hit_blocks/hit_tokens/alignment_tokens`，以及可选 `cloud_id/engine_index/mm_abi`；`lwd_gateway_control.py` 已追加 `prefix_nonce`。这些字段和既有版本协商全部继承，不因按需建链改形。

最小扩展示例如下，**只有 `cloud_membership` 是新增字段**：

```json
{
  "type": "edge_cloud_probe",
  "protocol": "lwd-v1-mm1",
  "request_id": "...",
  "instance_id": "cloud-10.30.0.20-r0",
  "cloud_id": "cloud-10.30.0.20-r0",
  "engine_index": 1,
  "block_size": 16,
  "hit_blocks": 0,
  "hit_tokens": 0,
  "alignment_tokens": 0,
  "prefix_nonce": 123,
  "cloud_membership": {
    "cloud_dp_size": 4,
    "coord_port": 30108,
    "dp_addr": "10.30.0.23",
    "ctrl_port": 30008,
    "data_port": 16674,
    "boot_id": "selected-dp-boot-id",
    "config_revision": "shared-cloud-config-revision",
    "capability_digest": "..."
  }
}
```

新增字段的必要性：

| 字段 | 必要性 |
| --- | --- |
| `cloud_dp_size` | scoped `dp` 只有一项，ZMQ/Host 握手仍需要云全局 DP 数，不能用 `len(dp)=1` 代替 |
| `dp_addr` | ZMQ/Host UCX 的选中 DP 地址，同时派生成员 HTTP 的 `coord_addr` |
| `coord_port` | 选中 DP 的 PREPARE/STATUS/RELEASE 成员 HTTP 入口 |
| `ctrl_port` | ZMQ 控制面端口，现有业务响应无法提供 |
| `data_port` | Host UCX 数据面端口，现有业务响应无法提供 |
| `boot_id` | PREPARE 和传输握手需要选中 DP 的启动代际做重启 fencing |
| `config_revision` | 现有 `LwdCloudDescriptor` 的必填版本输入；保留它可直接构造 scoped descriptor 并继续现有 descriptor 校验 |
| `capability_digest` | `LwdLocalCloud._check_descriptor` 和 ZMQ 握手直接校验，不能省略 |

以下草案字段删除，避免同一事实在两处漂移：

| 删除字段 | 替代来源 |
| --- | --- |
| `cloud_name` | 外层 `cloud_id`，并要求等于 `instance_id` |
| `dp_idx` | 外层 `engine_index` |
| `coord_addr` | 固定从 `cloud_membership.dp_addr` 派生 |
| `protocol_version` | 外层 `protocol` 已负责版本协商；构造现有 scoped descriptor 时固定填 `protocol_version=1` |

规则：

- 按需模式下 `cloud_membership` 必填。边使用外层 `cloud_name=cloud_id`、`dp_idx=engine_index`，加上述 8 个字段和派生的 `coord_addr=dp_addr`、`protocol_version=1`，构造只含选中 DP 的 `LwdCloudDescriptor`；endpoint 只携带 `dp_idx/dp_addr/ctrl_port/data_port`，按需请求不消费其他字段。
- 边按现有规范化 JSON/SHA256 规则计算 `descriptor_revision`，无需再 GET `/v1/lwd/descriptor`，也不在 membership 中重复传输 revision。`boot_id` 是选中 DP 的启动代际，`config_revision/capability_digest` 是云共享配置与能力版本；扫描模式的 `boot_id` 仍是现有全云启动代际。
- `LwdProbeResult` 保存可选 membership，`to_control_message()` 只将它加入 SSE `delta.content`；`to_headers()` 保持不变，避免把大对象复制到响应头。网关只需透传 content JSON。
- 边校验外层 `cloud_id` 为非空字符串且等于 `instance_id`、`engine_index` 为非负整数，以及 membership 字段完整性、地址/端口合法性和 `0 <= engine_index < cloud_dp_size`，再向 `dp_addr:coord_port` 发 PREPARE。构造后的 descriptor 仍执行现有 cloud/DP、boot/revision/capability 校验。
- 旧消息缺省兼容；旧云缺少该字段时，按需模式请求失败并给出明确日志，不退回扫描。

### 4.2 为什么只连一个 DP 是可行的

现有控制面与数据面本来就是**按 DP 逐连接**的：

- `LwdEdgeRuntimeAdapter.build_connection` 以 `(cloud_name, dp_idx)` 为 runtime key；
- Host UCX build/wait 和 ZMQ `add_link` 都是一条 `LwdConnectionId(edge_name, cloud_name, dp_idx)`；
- 云侧 `LwdCloudMembershipRuntime` 是每个 DP 一个实例，本来就在处理 `dp_idx in request.dp_indices` 的过滤；
- 云业务 HTTP 入口每个 DP 都能独立接收网关请求并返回带 `cloud_id/engine_index` 的启动消息。

**当前不能只连一个 DP 的原因不是传输层，而是成员层把“整云原子 session、DP0 统一协调”写死了**：

1. `LwdLocalCloud._check_descriptor` 强制 `request.dp_indices == tuple(range(len(descriptor.dp)))`；
2. 公开成员 HTTP 和 session 集中在 DP0，其他 DP 不能独立接受 PREPARE；
3. 边侧 `_cloud_ready`、`note_cloud_params`、driver release 都按 descriptor 的全部 DP 集合工作；
4. descriptor 用 DP 列表下标表示全局 `dp_idx`，无法表达只含 DP1 的稀疏视图；
5. 如果网关选中未建链的 DP，当前 `_resolve_connection` 会报 “unconfigured Cloud/DP”。

因此本设计把**链接粒度改为 `(edge_name, cloud_name, dp_idx)`**，按需模式由选中 DP 管理本地单 DP session，并给 descriptor 增加云全局 `cloud_dp_size`（第 9 章）。扫描预建模式仍由 DP0 一次建立某云的全部 DP，现有全云 session 语义不变。

### 4.3 触发时序（首个请求）

```mermaid
sequenceDiagram
    autonumber
    participant R as 边请求入口/Engine
    participant A as 网关激活 manager
    participant G as 外部 API 网关
    participant C as 云 X DP j（业务 + 协调 HTTP）
    participant P as 按需连接池
    participant W as 边 ZMQ/Host

    R->>A: submit(request)
    A->>G: 单流 POST（现有协议）
    G->>C: 选云 X / DP j 并转发
    C->>C: 处理 prefix probe，生成 startup + prefix_nonce
    C-->>G: SSE startup: cloud_id=X, engine_index=j, cloud_membership
    G-->>A: 透传 startup
    A->>A: 校验 startup，解析 (cloud_name, dp_idx)
    A->>P: ensure_link(cloud_name=X, dp_idx=j, membership)
    alt 该 (X, j) 已 READY
        P-->>A: 已就绪（更新 LRU；随后 manager 获取 pin）
    else 该 (X, j) 不存在/已被驱逐
        P->>P: 由 membership 构造单 DP scoped descriptor
        P->>P: 占位；若超上限先 drain+release LRU 受害者（见第 6 章）
        P->>C: 直接 POST DP j /v1/lwd/connections/prepare（dp_indices=[j]）
        C-->>P: DP j 本地 session accepted
        P->>W: 仅 DP j 的 Host build/wait + ZMQ add_link
        W-->>P: DP j 的 CloudParams/路由就绪
        P->>C: DP j 本地 READY / STATUS（现有会话路径）
        P->>P: 单 DP READY，登记可服务连接，touch
        P-->>A: ready
    end
    A->>A: 校验 gateway 选中项等于刚就绪的 (X, j)
    R->>R: 准入/路由到 (X, j)，发送 RequestNotify
    R->>C: 控制面/数据面正常传输
```

关键语义：

- 云侧 gateway app 的 prefix probe 是对云端本地 prefix cache 的查询（`control_cloud_scheduler/prefix/lwd_probe_answer.py`），**不要求边云 ZMQ/UCX 链路已存在**；云返回 startup 后等待边发送 `RequestNotify`。因此“先由网关返回选中 DP，再建链”在现有代码路径上成立。
- 云侧 `wait_gateway_usage` 的 admission 等待固定 30 秒（`_GATEWAY_USAGE_ADMISSION_TIMEOUT_S`）；边从收到 startup 到发出 `RequestNotify` 的等待 + 建链时间必须落在这个窗口内，否则云会返回 usage unavailable，网关结束流。首版从 `ensure_link` 开始进入同一个 15 秒绝对 deadline，容量排队、旧链 drain/release 和新链建链共享该预算，被唤醒不会重新计时；网关前置转发/prefix probe 与外层 probe runtime 也必须有足够余量。
- 等待链路期间，请求保持 SSE 流打开，但等待在 `LwdGatewayActivationManager.job()` 的异步协程中，不阻塞 Engine 线程和 probe runtime 事件循环。
- 等待超时/建链失败：该请求以 retryable `cloud_unavailable`（日志带 `cloud_link_*` 原因）结束，取消/关闭该次 gateway drain；已经开始的后台建链/释放不随单个请求超时取消，可继续完成后供下一次请求命中。尚在容量 FIFO 中的需求在超时/取消时移除，不占连接槽。
- `ensure_link` 返回后由 gateway activation manager 立即取得 pin/reservation，直到 `mark_admitted`、请求 abort/close 或激活失败时释放，避免“刚建好就被别人拆掉”。Engine 线程通过 `loop.call_soon_threadsafe()` 回到连接池 event loop 解除 pin。

### 4.4 扫描全云 `self_ready` 与按需 DP `local_ready` 都不表示边云已建链

现有 `LwdCloudStartup.mark_dp_ready()` 在每个云 DP 的 EngineCore 进入 `CoreEngineState.READY` 后调用；扫描模式由 DP0 收齐云内全部 DP 的启动报告后执行 `set_self_ready()`。它表示云内 Engine/Worker 和本地监听已经完成初始化，**不要求存在任何边，也不要求任何 PREPARE、ZMQ 或 Host UCX 连接已经建立**。这个全云 `self_ready` 语义保持不变。

按需模式直接使用每个 DP 已有的本地 EngineCore READY 状态作为 `local_ready` 发布门槛，扫描模式继续使用 DP0 的全云 `self_ready`。云根据自身原始 `dp` 配置确定采用哪一种启动语义，不需要感知具体边端的模式：

| 状态 | 就绪条件 | 就绪后的含义 |
| --- | --- | --- |
| 扫描云 `self_ready` | 全云 descriptor 已生成，云内全部 DP 的 EngineCore 启动完成 | DP0 可以返回全云 discovery/descriptor 并接受扫描 PREPARE；零边云链接时也成立 |
| 按需 DP `local_ready` | **选中 DP 自己的本地端点已解析且 EngineCore READY 即可**，不等待其他 DP | 该 DP 可以返回自身 membership 并接受本地 PREPARE；零边云链接时也成立 |
| 云侧某边 session `READY` | 扫描是 DP0 全云 session 覆盖全部 DP；按需是选中 DP 本地 session 只覆盖自身 | 只表示这个边与所选 DP 的云侧协商就绪，不改变上述两种启动状态 |
| 边侧连接池连接 `READY` | 扫描是该云全部 DP 建链完成；按需是选中 DP 的 PREPARE、Host build/wait、ZMQ add_link、CloudParams 和路由开放全部完成 | 该边才能把请求发给对应 `(cloud_name, dp_idx)` |

因此按需模式的正确顺序是：**云 DP j 自身启动完成 → 网关可以选择 DP j → DP j 返回自身 membership → 边与 DP j 建链 → 该条边云连接可用**。`local_ready` 只是本地 Engine/Worker 和监听就绪，既不是“所有 DP 都完成建链”，也不是“等待所有 DP 启动后才返回”。实现中本 DP 未 ready 时 `/health` 与 `/v1/chat/completions` 都返回 503 `NOT_READY`，不会创建 prefix/usage registration 或返回 membership；ready 后才接受选云。其他 DP 尚未 ready 不影响本 DP，网关仍应按 DP 健康状态选路。

## 5. 运行模式选择与固定上限

不新增 YAML 配置块或用户可写的 topology 字段。下表是**边端**判定，扫描必须保留显式 `dp`，按需必须省略 `dp`；云端始终不配置 `discovery`，由原始 `dp` 有无决定自身采用全云扫描协商还是单 DP 按需协商，不适用“无 discovery 且无 gateway 即失败”的边端规则：

| `deployment.dynamic_membership` | `discovery` | `dp` | `gateway.enabled` | 模式 |
| --- | --- | --- | --- | --- |
| `false` | 按静态规则 | 按静态规则 | 按静态规则 | 现有静态拓扑，不变 |
| `true` | 配置 | 显式配置 | `true`/`false` 按现有规则 | 现有扫描预建：后台扫描全部云，建立全部 DP 连接 |
| `true` | **不配置** | **省略** | **`true`** | 新按需建链：不扫描，网关选中 DP 后建立单 DP 连接 |
| `true` | 不配置 | 显式配置/省略 | `false` | 启动 fail-fast：无 discovery 又没有网关，无法发现云 |
| `true` | 不配置 | 显式配置 | `true` | 启动 fail-fast：非扫描边不接受 DP 级覆盖 |

按需模式的容量和等待参数直接放在连接池实现中，首版固定为：

```python
LWD_ON_DEMAND_MAX_CONNECTIONS = 32
LWD_ON_DEMAND_REQUEST_WAIT_TIMEOUT_S = 15.0
LWD_ON_DEMAND_DRAIN_TIMEOUT_S = 5.0
LWD_CLOUD_MAX_CONNECTIONS = 64
```

- `LWD_ON_DEMAND_MAX_CONNECTIONS` 是本边同时持有的 edge→cloud DP 连接上限，包含 `CONNECTING` 和 `READY`；`DRAINING` 在本地释放完成前也占槽。首版取 `32`，后续根据真机 Host 内存、建链耗时和网关选路分布调整代码常量，不提供 YAML 配置。
- `LWD_CLOUD_MAX_CONNECTIONS` 是每个云 DP 的本地活动 session 上限，固定为 `64`。`PRECONNECTING/READY/DRAINING` 均占名额，全部 DP report released 并进入 DOWN 后释放；已有 session 的幂等 PREPARE 和旧 boot 的 DRAINING fencing 不新增连接，第 65 个新 session 返回 503 `CAPACITY_EXCEEDED`。云 DP 独立计数，不增加跨 DP 聚合。
- `LWD_ON_DEMAND_REQUEST_WAIT_TIMEOUT_S` 是单次 `ensure_link` 从容量排队、释放到建链完成共享的绝对期限，必须小于云侧 30 秒 usage admission 窗口。
- `LWD_ON_DEMAND_DRAIN_TIMEOUT_S` 是驱逐时等待在途请求完成的优雅窗口，超时后按现有 abort 路径强制回收。
- 首版不做基于空闲时间的周期驱逐，只在超过固定连接数上限时驱逐；如果后续需要，再增加代码策略，不引入配置开关。
- 每连接约 `4 × (up_buffer_size + down_buffer_size)` MiB（`BLOCKS_PER_CHANNEL=4`），固定上限直接限制 Host buffer、ZMQ、Worker MQ/stager 等资源的总连接数。
- 云侧按自身原始 `dp` 配置选择协商方式：扫描云即使 `gateway.enabled=true`，仍由 DP0 提供全云 discovery/descriptor 和全云 session；按需云由每个 DP 提供本地单 DP session。`LwdConfig.from_topology()` 在已知 role 时统一归一化内部 `membership_mode`：边按 `discovery` 有无、云按原始 `dp` 有无选择扫描或按需，按需必须开启 gateway。运行期自动生成的 `name/dp` 进入 resolved snapshot 和本地 digest，resolved DP 显式保留 `membership_mode`，防止模式翻回扫描；该标记不可由 YAML 配置且不进入 digest，见 5.4。

### 5.1 实例名称自动派生：实例级 `name + dp_idx`

当前成员协议只需要**实例级** `edge_name/cloud_name`，DP 由 `dp_idx` 区分。因此不需要给每个 DP 单独生成 `name`，也不把 `name` 扩展成 `{name, dp_idx}` 二元组：

```text
边实例：edge_name
云实例：cloud_name
一条边云连接：(edge_name, cloud_name, dp_idx)
```

省略 YAML `name` 时，统一生成：

```text
edge_name  = edge-<canonical-ip>-r<dp0-first-physical-rank>
cloud_name = cloud-<dp0-canonical-ip>-r<dp0-first-physical-rank>
```

例如 DP0 地址为 `10.30.0.23`、第一个物理 rank 为 `0` 时，云名是 `cloud-10.30.0.23-r0`。IPv4 使用标准点分格式；IPv6 先压缩为规范形式，再把 `:` 替换为 `_`，从而继续满足现有名称正则 `[A-Za-z0-9][A-Za-z0-9_.-]{0,127}`，不使用带 zone id 的地址。

“第一个物理 rank”指该 DP 内**原生 rank 顺序第一个 Worker 实际绑定的物理设备编号**，不是 `dp_idx`、`data_parallel_rank`、进程 PID 或 Host 模式已经省略的全局 HCCL rank。云名只使用 DP0 的值；其余 DP 即使第一个物理 rank 不同，也共享这个实例级云名。两种动态模式都只在当前进程能取得 DP0 第一个物理 rank 时自动派生名称：本启动命令管理 DP0 时直接读取其本地设备映射；DP0 在远端时原生上下文只有 DP0 rendezvous 地址，没有这个 rank，必须显式配置统一 `name`，否则启动 fail-fast。LWD 不新增 launcher 交换逻辑，也不使用本地其他 DP 的 rank 冒充 DP0。

实例名称使用的 IP 与协调 HTTP 地址分开处理：

- **云名及云 DP 的 `dp.addr`**：显式 `dp[i].addr` 优先；省略 `dp` 时使用每个节点自己的 `VLLM_HOST_IP`，最后才复用 `get_ip()` 的本机路由选址。云名固定取 DP0 的该地址。
- **边名及边 DP0 地址**：扫描模式保留显式 `dp[0].addr`；按需模式与云侧使用同一原生启动元数据地址，即 `VLLM_HOST_IP`，未设置时复用 `get_ip()`。`coordination.source_ip` 不参与边名或 DP 地址生成。
- **成员 HTTP 地址**：直接使用对应 DP 的 `dp.addr + coord_port`，与 ZMQ/Host 目的 IP 一致但端口不同。
- **probe/activate 地址**：direct 模式与成员 HTTP 使用同一个入口 `dp.addr:coord_port`，边以 `source_ip` 作为本地源地址；云侧按 5.5 把 probe/activate 监听绑定在 `coordination.listen_host`，与成员监听同 IP 时合并为一个 app/socket。

`0.0.0.0`、`::`、组播地址不能进入名称或 descriptor。多网卡机器应为每个边云节点显式设置 `VLLM_HOST_IP`；边需要为 prefix HTTP 绑定独立源地址时再设置 `source_ip`，两者互不影响。

**默认不使用 IP+PID**。PID 能保证一次启动内区分进程，但重启会改变 `cloud_name/edge_name`，进而破坏网关上游映射、按云名的 prefix 亲和、监控关联和旧 session fencing。IP+第一个物理 rank 在同一机器、同一设备分配下重启保持稳定，同时又能区分同 IP 上占用不同首个物理设备的实例。

已有显式 `name` 保留为兼容覆盖项；本启动命令管理 DP0 的新部署不需要填写，DP0 位于远端的进程必须显式配置同一个实例名。自动方案依赖“一台机器上一个实例的 DP0 首个物理设备不被另一个同角色实例复用”这一部署约束。网关按 `(cloud_name, dp_idx)` 检查活动上游唯一性：同一云名下不同 DP 使用不同协调入口是正常情况，但同一 `(cloud_name, dp_idx)` 对应两个不同活动协调入口时必须隔离并告警；同一入口重启后的新 `boot_id` 按 fencing 处理。扫描边发现同名全云 descriptor 冲突时也必须隔离，按需边则校验同一 `(cloud_name, dp_idx)` 的 boot/端点代际，不能静默合并。云侧发现同一 `edge_name` 对应不同活动边来源时同样拒绝新 session，避免连接 key 被另一边复用；同名同来源的重启仍按 boot fencing 处理。设备共享或 IP 漂移等无法满足该约束的环境需要显式名称覆盖或部署期重新分配。

### 5.2 非扫描模式的 DP、端口生成与 CLI 覆盖

两种动态模式的配置边界如下：

| 配置项 | 扫描预建（原始显式 `dp`） | 网关按需（原始省略 `dp`） |
| --- | --- | --- |
| `name` | 本地 DP0 可省略并自动派生；远端 DP0 须显式配置 | 本地 DP0 可省略并自动派生；远端 DP0 须显式配置 |
| `dp` | 仍按现有规则完整配置 | 必须整个省略，不接受 DP 级 YAML 覆盖 |
| 云 DP 端口 | 仍要求显式配置 | ctrl/data 按物理 rank 生成；coord 支持 CLI 覆盖推导值 |
| `coord_port` CLI | 不使用，继续走现有 YAML | 单条配置 `--lwd-coord-ports dp_idx:port,...` |
| 角色来源 | `LwdConfig.role`，不再依赖端口反推 | `LwdConfig.role`，因为原始配置没有 `dp` |

原生 launcher 已有的 DP 启动元数据在 LWD 控制 HTTP 启动前可用，LWD 直接读取全局/本地 DP rank、`data_parallel_size/data_parallel_size_local/data_parallel_master_ip`、本地 DP 的单播 IP、原生 Worker 顺序及其物理设备编号。可以将其视为本地 `dp_idx -> (addr, physical_device_ids, worker_count)` 映射；它不新增 YAML 字段，也不能等到 Worker 初始化后才从 Worker 反查。自动云名所需 DP0 地址可从本地 DP0 或 `data_parallel_master_ip` 获得，但 DP0 第一个物理 rank 只有本启动命令管理 DP0 时才存在；跨机其他进程省略 `name` 会明确失败。这里不修改原生 launcher，也不增加 LWD 的 DP 间信息交换。

现有原生 CLI 参数不能直接转作 LWD `coord_port`：

- `--port` 是 OpenAI 业务 HTTP 端口；只有 `--data-parallel-multi-port-external-lb` 才由 supervisor 按 `port + local_rank` 为每个子业务服务分端口（`dp_supervisor.py:119-135`）。LWD 成员 HTTP 是另一套监听，不能占用或悄悄改写业务端口。
- `--data-parallel-rpc-port` 是所有节点共享的原生 DP Engine 握手端口（`parallel.py:161-162`、`arg_utils.py:1267-1271`），`CoreEngineProcManager` 已用它创建 handshake 地址；它不是每-DP LWD HTTP 端口。
- `VLLM_DP_MASTER_PORT` 是原生 DP master/rendezvous 端口，`--data-parallel-supervisor-port` 是多端口 external-LB 的聚合健康检查端口，也均不表达 LWD 每-DP 成员入口。

因此只新增一个 LWD CLI 参数，不复用上述端口，也不增加环境变量或 YAML 字段：

```bash
# 单机或单个启动命令管理全局 DP0、DP1，一条参数完成配置
vllm serve ... \
  --lwd-coord-ports 0:30100,1:30108

# 另一台机器管理全局 DP2、DP3；不同机器可以使用相同数值端口
vllm serve ... \
  --lwd-coord-ports 2:30100,3:30108
```

CLI 规则固定为：

1. 参数只出现一次，值为逗号分隔的 `dp_idx:port` 列表，例如 `--lwd-coord-ports 0:30100,1:30108`。每一项显式指定一个**全局 `dp_idx`** 的覆盖，不用列表位置猜 DP。`--data-parallel-rank` 外部启动时只配置当前 DP；内部/hybrid/multi-port launcher 管理几个本地 DP，就在这一条参数中配置几个全局 DP。重复传入该参数、空项或空白字符均拒绝。
2. 完全不配置该参数时，所有 DP 都按物理 rank 推导 coord。**只要配置，就必须恰好覆盖本次原始启动命令管理的全部本地 DP**；在 `validate_parsed_serve_args()` 阶段、multi-port supervisor 拆成单 DP 子进程之前，根据原始 rank/start-rank/local-size 校验完整集合。本地 DP 缺项、配置非本地/超出 `cloud_dp_size` 的 DP、重复 dp_idx、非法整数或非法端口均启动失败。边、静态云和扫描云使用该参数也直接拒绝，避免配置看似生效但实际被忽略。
3. 每个本地 DP 的优先级为 `CLI > 30100 + 第一个物理 rank`。CLI 只覆盖 coord；ctrl/data 固定分别按 `30000/16666 + 第一个物理 rank` 推导，非扫描 YAML 不提供 DP 字段覆盖。
4. 原始 CLI 映射随 `EngineArgs`/`LwdConfig` 保存。原生 supervisor/launcher 已把相同参数或配置交给各 DP；拆分后的子进程只校验并读取自己的全局 `dp_idx` 项，允许映射中保留同一原始命令的兄弟 DP，不重复做本地全集校验。待 `ParallelConfig` 可用后完成当前 DP 的端口解析，不需要为端口列表修改 launcher，也不需要跨 DP 交换端口。
5. 网关按需生产部署应为每个可选 DP 显式配置并登记相同端口；默认推导保留给缺省启动和实验室场景。网关不自行按物理 rank 再推一遍，而是将启动消息返回的最终 `cloud_membership.dp_addr/coord_port` 与登记值核对，详见 8.1。

- **边端无 `dp`**：生成一个本地 DP0，`dp_idx=0`，地址按 5.1 选择，`ctrl/data/coord` 均不监听；`worker_count` 来自原生启动元数据。
- **云端无 `dp`**：每个 DP 只生成自己的 `{dp_idx, addr, worker_count, ctrl_port, coord_port, data_port}`，同时记录原生 `cloud_dp_size=data_parallel_size`。单机和跨机都一样，不生成、不交换其他 DP 的地址和端口。
- **云端保留 `dp`**：属于扫描模式，继续使用现有完整 `dp_idx/addr/ctrl_port/coord_port/data_port` 配置和全云协商；即使开启 gateway 也不切换为按需，不能使用上述 coord CLI。
- 本地生成后校验 `0 <= dp_idx < cloud_dp_size`、地址为单播和实际 bind 检查。扫描模式继续校验全量 `data_parallel_size == len(resolved_dp)` 和 DP idx 连续；按需 scoped descriptor 只有本 DP 一项，用 `cloud_dp_size` 表达全局规模，不要求列表连续或从 0 开始。监听冲突按实际 bind endpoint 判断：ctrl 是 wildcard，data 和成员 coord 是 `dp.addr`，prefix coord 是 `listen_host`；ctrl wildcard 会与同机同地址族的相同数值端口冲突，不能只比较 `(dp.addr, port)`。对外 advertised 地址也必须是具体可达地址。

对每个按需云 DP `i`，令 `r_i` 为其第一个物理 rank，端口规则为：

```python
ctrl_port_i = 30000 + r_i
coord_port_i = cli_coord_ports.get(i, 30100 + r_i)
data_port_i = 16666 + r_i
```

`cli_coord_ports` 是按全局 dp_idx 索引的 CLI 映射。每个 DP 的协调入口固定为 `dp_addr:coord_port`，在 `coord_port` 确定后按 5.5 校验和绑定，不另行派生访问地址。

所有结果必须落在 `[1, 65535]`。除了端口越界，还要检查不同基数区间和本机不同 DP 之间的交叉冲突，例如同一台云主机上 `r_0=0、r_1=100` 时，DP1 自动 `ctrl_port=30100` 会撞上 DP0 自动 `coord_port=30100`；当前 ctrl 的 wildcard bind 使该冲突即使 coord 使用另一块网卡也不能忽略。检测到冲突或端口已被占用时启动失败，明确指出两个冲突端点；部署方可通过 coord CLI 或调整物理设备分配消除冲突，运行时不得自动换端口，否则 membership 中的地址端口会与实际监听不一致。

### 5.3 跨机云实例：每 DP 独立自描述，不做端点聚合

单进程只需要知道本机 DP 的 IP 和设备映射，不需要知道其他机器的 DP 地址。非扫描模式完全无 `dp` 时，每个 DP 都按同一规则独立生成自己的端点和 scoped descriptor：

1. 从本地原生元数据取得 `dp_idx`、第一个物理 rank、Worker 数和 `data_parallel_size`；`dp_addr` 取本节点 `VLLM_HOST_IP`，未设置时复用 `get_ip()`。
2. 按 5.2 推导本 DP 的三类端口，并用本启动命令中该全局 `dp_idx` 的 CLI coord 覆盖项替换推导值；成员 HTTP 与 direct probe/activate 都使用 `dp_addr:coord_port`，只校验和绑定本机 endpoint。
3. 本启动命令管理 DP0 时，可用 DP0 地址和首个物理 rank 自动派生 `cloud_name`；DP0 在远端时，原生上下文不提供该 rank，须由部署为所有节点显式配置同一个 `name`。不增加名称协商、DP0 HTTP 或 launcher 改动。
4. 本 DP 生成自己的 `boot_id` 和 scoped `descriptor_revision`；`config_revision/capability_digest` 使用云共享原始配置与能力的规范化输入，不能把其他 DP 的动态地址作为本 DP 启动的前置条件。
5. 本 DP 自身 EngineCore READY 后，才允许 health 通过并在 startup 中返回自己的 `cloud_membership`、接受边 PREPARE。全过程没有 DP0 HTTP 调用、bootstrap 接口、全量 descriptor 或跨 DP ready 屏障。

这也意味着跨机云不再需要为了建链而交换全量端点。需要跨 DP 一致的是实例级 `cloud_name`、云总 `cloud_dp_size` 以及共享配置/能力版本；后两者来自原生启动参数和共享原始配置，名称则按上述“本地 DP0 自动派生、远端 DP0 显式覆盖”的规则保证。LWD 启动时校验所需元数据完整且类型合法，缺失时 fail-fast。

单机 8 卡、DP2/TP4 的启动示例（YAML 不配置 `dp`）：

```bash
VLLM_HOST_IP=10.30.0.20 vllm serve "$MODEL" \
  --tensor-parallel-size 4 \
  --data-parallel-size 2 \
  --device-ids 0,1,2,3,4,5,6,7 \
  --lwd-coord-ports 0:30100,1:30108
```

两个 DP 共用 `VLLM_HOST_IP`，分别由原生 launcher 取得自己的四张物理卡。LWD 在 EngineCore 已按当前全局 DP rank 切分设备后，只解析该 DP 的本地元数据；不能再用启动前的完整本地 DP 集合对四张卡做第二次切分。两个 DP 的 `coord_port` 在一条 CLI 中配置，网关分别登记 `10.30.0.20:30100` 与 `10.30.0.20:30108` 对应的协调入口。

非 MoE EngineCore 的启动握手会再次执行 `VllmConfig.__post_init__()`，此时原生 `parallel_config.data_parallel_size` 已被重置为 1，而 `data_parallel_index` 仍是当前全局 DP rank。LWD 重新解析启动身份时必须优先读取 resolved `LwdConfig.cloud_dp_size`，只在首次解析时读取原生 CLI 的 DP 总数；每个 EngineCore 仍只解析自己的 `data_parallel_index`。控制面、PREPARE 连接与 Host listener 都通过 `LwdConfig.local_dp(dp_rank)` 按全局下标查找当前 DP，不得把 scoped 单元素列表长度当作全局 DP 数、按 `dp[dp_rank]` 取列表位置，或用 clamp 把越界的全局 rank 静默改成本地 rank。

跨机 2 DP、每节点 TP4 的启动示例（原生 internal LB，稠密模型和 MoE 均可使用）：

```bash
# 节点 0：name: cloud-multi-r0；coordination.listen_host: 172.20.0.20
# 不传 data-parallel-start-rank，避免原生入口把本节点推成 hybrid/external LB
VLLM_HOST_IP=10.30.0.20 vllm serve "$MODEL" \
  --tensor-parallel-size 4 \
  --data-parallel-size 2 \
  --data-parallel-size-local 1 \
  --data-parallel-address 10.30.0.20 \
  --data-parallel-rpc-port 13345 \
  --lwd-coord-ports 0:30100

# 节点 1：name: cloud-multi-r0；coordination.listen_host: 172.20.0.21
# data-parallel-address/rpc-port 与节点 0 相同；headless 仍启动 LWD 两个 HTTP app
VLLM_HOST_IP=10.30.0.21 vllm serve "$MODEL" \
  --headless \
  --tensor-parallel-size 4 \
  --data-parallel-size 2 \
  --data-parallel-size-local 1 \
  --data-parallel-start-rank 1 \
  --data-parallel-address 10.30.0.20 \
  --data-parallel-rpc-port 13345 \
  --lwd-coord-ports 1:30101
```

这里不使用受原生 MoE 限制的 `--data-parallel-rank` external-LB。DP0 节点运行原生业务 API，并等待所有 DP 的原生启动握手完成；DP1 headless 节点不开放业务 API 端口，但同样通过 `CoreEngineProcManager` 启动自己的 LWD gateway/member app，因此两个 DP 都能由网关独立选择。验收时 DP0 检查业务 API 的 `Application startup complete`，headless DP1 检查 EngineCore ready 和 `listen_host:30101` 协调入口，不能要求它监听业务端口。

两条命令的 `--lwd-coord-ports` 只列本进程管理的全局 DP。两个节点显式使用同一个实例 `name`，因为 DP1 无法自动取得 DP0 的第一个物理 rank；各自的 `VLLM_HOST_IP` 指向本机 DP 控制/数据网段，`coordination.listen_host` 指向本机 prefix 网段，所以两份 YAML 仅在本节点地址等本地启动字段上不同，其余模型和 LWD 共享配置必须一致。网关按 `(cloud-multi-r0, 0/1)` 分别登记 `172.20.0.20:30100` 和 `172.20.0.21:30101`，不能把 `data-parallel-address` 当成 DP1 的地址，也不能把网关上游指向 headless 节点不存在的业务 API。

### 5.4 解析顺序与 resolved snapshot

名称和端口生成不是请求期逻辑，也不是 Worker 初始化后的补丁。配置生命周期调整为：

```text
读取 YAML（name 可选；扫描必须显式 dp，非扫描必须省略 dp）与原始 CLI coord 覆盖项
  → LwdConfig.role 做角色及参数适用范围校验
  → supervisor 拆分前校验原始启动命令的完整本地全局 dp_idx 集合
  → VllmConfig/ParallelConfig 与原生本地 DP 元数据可用
  → 各 DP 读取自身 CLI 项，解析共享实例名、本 DP 地址和最终端口
  → 得到不可变 resolved local DP view（name + cloud_dp_size + 本 DP + 最终端口）
  → 计算共享 config/capability 版本和本地 scoped descriptor_revision
  → 绑定本地控制/数据监听，创建本地 session，启动 Engine/Worker
  → 本 DP local_ready 后开放自身成员协商和 gateway 选云
```

云控制面在 `start_lwd_cloud_control_server()` 调用 `_bind_control_sockets()` 之前完成本地端口解析。实现将 `LwdConfig` 生命周期分为“解析原始配置”和“绑定运行期身份”两步，避免无 `dp` 时提前断言，也避免云名尚未生成时把 coordination 身份固定成 `cloud-0`。

自动生成的共享 `name`、本地 `dp` 和 `cloud_dp_size` 进入 resolved topology 的规范化快照、本地 digest 和 `[LWD][config] resolved` 日志。`membership_mode` 是 `init=False` 的内部状态，在 `LwdConfig.from_topology()` 已知 role 时归一化一次：边无 `discovery`、云无原始 `dp` 且开启 gateway 时为 `on_demand`，其他合法动态配置为 `scan`；静态拓扑保持 `None`。`on_demand_membership` 只读取该标记，`with_resolved_local_instance()` 显式保留它，resolved topology 再次进入配置入口时也不重新推断，保证 DP 就位后模式不变。该标记从 canonical digest 中排除，不接受 YAML 输入。`shared_config_revision` 在原始拓扑解析时固定保存，跨 DP 的 `config_revision/capability_digest` 从这份共享原始配置和能力输入计算，避免把各 DP 不同的本地地址、端口或 boot 纳入共享 fencing；跨机按需云计算共享 digest 时排除只决定本节点 HTTP bind 的 `coordination.listen_host`，因此两个节点可使用各自监听地址而保持相同 `config_revision/capability_digest`，但其余共享配置和模型指纹仍必须一致。每个 scoped descriptor 的 `descriptor_revision` 则包含本 DP 局部字段，不要求跨 DP 相同。扫描模式仅在省略 `name` 时补名称，`membership_mode="scan"`，原有显式 DP 的全量 descriptor 和 DP0 协调语义保持不变。

按需云在尚未接收任何边链接时打印 `[LWD][pre-recv] 0 hint MQ(s) created` 是零链接初始化的正常结果，不表示应等待其他 DP 或边先建链，也不能单独用它判断服务卡住。多 DP 是否可服务必须以两个 EngineCore 都完成 assemble、Worker ready、业务 API startup complete/端口监听及逐 DP PREPARE 和推理为准。

### 5.5 全场景 HTTP 分监听与双网段地址规则

**保留独立 `coord_port`，不复用 `ctrl_port` 或 `data_port`，也不增加第四个端口。** 同一个数值 `coord_port` 承载两类独立 HTTP 服务；成员 HTTP 与 probe/activate 分监听是所有 LWD 云场景的统一规则，包括静态/动态拓扑、扫描/按需、direct/gateway，而不是按需模式的特设路径。

| 服务/端口 | 协议与路由 | 云侧 bind | 边侧目的地址 | 边侧源地址 |
| --- | --- | --- | --- | --- |
| 成员 HTTP：`coord_port` | discovery/descriptor、PREPARE/STATUS/RELEASE、云内成员 report | 对应 DP 的 `dp.addr:coord_port` | 扫描为 DP0 `dp.addr`，按需为选中 DP `dp.addr` | 边数据网卡或 OS 路由选择 |
| prefix HTTP：`coord_port` | direct probe/activate | `coordination.listen_host:coord_port` | `dp.addr:coord_port`（与成员 HTTP 相同的入口） | `coordination.source_ip`；缺省由 OS 路由选择 |
| `ctrl_port` | ZMQ ROUTER/DEALER 边云控制面 | 当前代码为兼容 NAT 按地址族绑定 `0.0.0.0`/`::`，并非绑定具体 `dp.addr` | `dp.addr:ctrl_port` | ZMQ 已有源地址规则 |
| `data_port` | Host UCX listener | `dp.addr:data_port` | `dp.addr:data_port` | Host 数据面已有源地址规则 |

两个 HTTP 服务使用两个 FastAPI app 和两组 socket，由同一个云控制生命周期管理。`listen_host` 与 `dp.addr` 是不同的具体单播 IP 时，可以绑定相同数值端口；这不与 ZMQ/UCX 复用 listener，也不增加端口范围。

绑定与兼容规则：

1. **双网卡/双网段**：`listen_host` 和 `dp.addr` 都是具体且不同的单播地址，严格分成两个 app/socket；成员路由只出现在 `dp.addr`，probe/activate 只出现在 `listen_host`。
2. **同一具体 IP**：两个相同 `(IP, coord_port)` socket 不能同时 bind，保留一个 socket，并将两类路由挂到同一 app；网络地址相同，逻辑路由仍分离。
3. **wildcard**：`listen_host=0.0.0.0/::` 会覆盖 `dp.addr` 的同数值端口。启用动态成员时要求配置具体 `listen_host`，否则启动 fail-fast，不能依赖 `SO_REUSEADDR` 重叠绑定。只有 direct 服务时仍可保留现有 wildcard 监听，边照常按 `dp.addr:coord_port` 访问。
4. **无成员服务的静态场景**：只启动原有 prefix/gateway 控制 app；一旦开启动态成员，无论扫描还是按需，都按上述规则增加独立成员 app/socket。

地址语义固定为：

- `LwdCloudDescriptor.coord_addr/coord_port` 是成员 HTTP 入口，`coord_addr` **始终等于对应 DP 的 `dp_addr`**。gateway 启动消息只传 `cloud_membership.dp_addr/coord_port`，构造 descriptor 时派生 `coord_addr`。扫描模式对应 DP0，按需模式对应选中 DP；不从 `listen_host` 推导，也不为成员 HTTP 提供独立 NAT 地址覆盖。边必须能路由到该 `dp.addr:coord_port`。
- direct probe/activate 的目的 URL 固定为 `http://dp.addr:dp.coord_port`，与成员 HTTP 是同一个入口；`LwdDP` 不再提供 `coord_url` 覆盖。`lwd_edge_probe.py` 的初始 `_targets` 和 `lwd_edge_engine.py` 的运行期增量注册都按这个地址构造 URL。扫描与静态 descriptor 的 `dp[]` 每项携带该 DP 自己的 `coord_port`（缺省时省略），边据此为全部云 DP 注册探测目标；按需 scoped descriptor 的顶层 `coord_port` 就是选中 DP 的端口，其 `dp[]` 省略 `coord_port`。
- `coordination.source_ip` 只是边发起 prefix HTTP 时绑定的本地源 IP，不是云侧目的地址。成员 HTTP 不机械复用该源地址，避免把 prefix 网段源 IP 用到 DP 数据网段。
- ZMQ 和 Host UCX 始终使用 `dp.addr + ctrl_port/data_port`，不受 HTTP 分监听影响。

非扫描场景省略 `dp` 后，`dp.addr` 使用原生 vLLM 已有的 **`VLLM_HOST_IP`**：每个物理节点设置本节点在边云控制/数据网段的 IP，同机多个 DP 共用该 IP，再用物理 rank 派生不同端口。`VLLM_HOST_IP` 是环境变量，由 `get_ip()` 读取；未设置时 `get_ip()` 可以自动选路，但双网卡生产环境应显式设置，且通配地址仍拒绝。

以下原生地址不能替代所有 DP 的 `dp.addr`：

- `--data-parallel-address` / `VLLM_DP_MASTER_IP` → `parallel_config.data_parallel_master_ip`：只表示 DP0 原生 DP rendezvous 地址，可提供自动云名的 DP0 地址部分，但不提供 DP0 物理 rank，不代表其他节点的地址，也不替代 probe/activate 的 `listen_host`。
- API 服务 `--host`：是业务 HTTP 监听地址，与边云 ZMQ/Host UCX 的 advertised DP 地址不是同一配置语义。

## 6. 连接池状态机、上限与 LRU 驱逐

### 6.1 单位与状态

以 `LwdConnectionKey(edge_name, cloud_name, dp_idx)` 为键，一条链接对应一个云 DP 的单个 session。扫描模式仍可以创建 `D` 条同云连接（即现有行为），按需模式通常只创建网关选中的一条。

| 池内状态 | 含义 | 是否占固定连接槽位 |
| --- | --- | ---: |
| `ABSENT` | 本地无该 DP 记录 | 否 |
| `CONNECTING` | 已收到需求，正在构造 scoped descriptor、直接 PREPARE（`dp_indices=[dp_idx]`）和 Host+ZMQ 建链 | 是 |
| `READY` | Host/ZMQ 就绪、CloudParams 到达、路由开放 | 是 |
| `DRAINING` | 被选为受害者或正在关闭：先摘路由、drain，再执行本地 release 和远端 RELEASE/DOWN | 是（直到本地释放完成） |
| `WAIT_PREVIOUS_SESSION` | 云返回同一 `(edge, cloud)` 的旧 session DRAINING，本次 PREPARE 失败，等待下一次请求重试 | 否（池条目失败并移除；云端等待 DOWN） |

连接池在同一个 asyncio event loop 串行处理需求、驱逐决策和状态转换；Host/ZMQ 连接命令仍提交到现有 Engine 线程的 `LwdEdgeRuntimeConnector`。这样上限判断、LRU 选择和状态迁移没有并发竞态。`DRAINING` 是代码中的实际池状态，涵盖设计上的 evicting/releasing 阶段。

### 6.2 需求合并与等待者

`ensure_link(cloud_name, dp_idx, membership) -> Future[None]`：

- `READY`：直接更新 LRU 顺序并立即完成（无新建开销）；gateway manager 随后登记短时 pin。
- `CONNECTING`：加入同 key 等待者集合，不重复 PREPARE 或建链。
- `DRAINING`：等待该旧条目完成本地释放后重新进入容量判断；若远端 DOWN 丢失，本地视图仍释放，本次请求收到可重试错误，下一次请求再 PREPARE。
- `ABSENT`：创建需求；有空槽直接建链，否则选择受害者驱逐。
- 多个请求同时命中同一未就绪 DP 时共享一次建链和一次驱逐；建链失败所有等待者收到同一错误。
- `CONNECTING` 和 `DRAINING` 不可被选作新受害者；`READY` 且已有显式 pin 的连接也不可被驱逐。pin 在 `mark_admitted`、abort/close 或激活失败时释放。

### 6.3 上限与驱逐算法

收到新 DP 需求且当前占槽数达到 `LWD_ON_DEMAND_MAX_CONNECTIONS` 时：

1. 计算需要腾出的槽位：至少释放 1 个连接槽，候选受害者为 `READY` 且未 pinned 的连接。
2. 按 **最久未使用** 排序：连接池用 `OrderedDict` 维护顺序，取首个 READY 且未 pin 的条目。
   - `ensure_link` 命中 READY 或新链建成时把该 key 移到末尾；后台心跳、状态检查不更新，pin 本身不改变顺序。
   - 驱逐单位是单个 DP 连接；同一云的其他 DP 连接可以继续服务，不因一个 DP 被选中而整云拆除。
3. 驱逐选中受害者：
   - 立即从服务能力中摘除该连接（`_lwd_serviceable_connections` 移除、`scheduler.lwd_begin_connection_release` 移除路由候选），保证后续请求不会进入新流量；不清除在途请求。
   - 等待该连接在途请求/批队列空闲（现有 `connection_idle` 判定）。超过 `LWD_ON_DEMAND_DRAIN_TIMEOUT_S` 仍有在途请求时，调用现有 `_lwd_abort_dynamic_requests` 撤销剩余请求，再继续释放；这是“先优雅、后强制”的有界兜底，避免老链接长期占用槽位。
   - 本地释放走现有 `LwdEdgeRuntimeAdapter.finish_release`（Worker Host remove、ZMQ remove_link、scheduler finish、probe/heartbeat 清理），再发远端 `/v1/lwd/connections/release`（只含该 session 的 `dp_indices`）并等待 DOWN。远端 DOWN 丢失时本地视图和池槽位仍释放，触发本次驱逐的请求收到 `LwdRemoteReleaseError` 并可重试；后续由云侧 peer-liveness 兜底回收，新 PREPARE 若遇到 DRAINING 则快速失败并等待下一次请求。
4. **建新连接必须等受害者本地释放完成**。不采用“一边释放老链、一边建新链”的并发超限；触发驱逐的请求需要等待，若超过 `LWD_ON_DEMAND_REQUEST_WAIT_TIMEOUT_S` 则请求可重试失败，但后台驱逐/建链流程继续进行。
5. 若所有 READY 链接都 pinned、其他链接处于 `CONNECTING`/`DRAINING` 且无候选，不能超上限建链：该需求进入 FIFO 等待队列；请求侧使用从进入 `ensure_link` 起计算的统一绝对期限，唤醒后按剩余时间继续等待，超时返回可重试错误。禁止通过驱逐 pinned 连接或中断正在建链的 DP 绕过上限。
6. 建链失败时池条目和槽位回滚，所有同 key 等待者收到失败；生命周期保留同一 session 供下一次请求重试，避免已接受的云会话被换 session 冲突。首版没有新增失败冷却配置；Host/ZMQ 失败后的资源回收和连续故障恢复必须按 12.2 做故障注入验证，不能仅凭池状态断言“无半链”。

### 6.4 驱逐的生命周期调整

现有 `LwdEdgeRuntimeAdapter.begin_release` 会立刻 `_lwd_abort_dynamic_requests`，现有 `LwdEdgeConnectionDriver.release` 固定走该路径，无法满足“先停止新请求、等在途完成”的驱逐语义。最小改动：

- `LwdEdgeCommand` 增加释放模式（或新增 `evict` 操作），携带 `abort_requests: bool` 与 `drain_timeout_s`；默认 `abort_requests=True` 保持 `missing`/`session_invalid` 释放的当前即时语义。
- `LwdEdgeRuntimeAdapter.begin_release(..., abort_requests)`：始终摘路由和 `_lwd_serviceable_connections`；`abort_requests=True` 时直接 abort 其请求，`False` 时不 abort，继续由现有 `connection_idle` 检查；drain 超时后由 connector/Engine 调用现有 `_lwd_abort_dynamic_requests` 再继续释放。
- `LwdEdgeRuntimeConnector._release` 记录该连接的释放 deadline，超过 deadline 且仍 busy 时触发强制 abort；其余 `finish_release`、`_released` 幂等、`revoked`/close 逻辑不变。
- `LwdEdgeConnectionDriver.release` 必须只释放 `request.dp_indices` 指定的 DP，不再遍历 descriptor 全部 DP；同一云其他 DP 的独立 session 保持原状。
- 不新增云侧 release 协议：按需模式驱逐结束时向**选中 DP** 发同一个 `POST /v1/lwd/connections/release`，扫描模式仍发 DP0；云已有 `draining → 等待请求空闲 → remove/revoke → DOWN` 状态机。云端只对 `request.dp_indices` 中的 DP 报告 released；远端不可达时由该 DP 的 peer-liveness 兜底回收。

## 7. 请求路径改动（网关激活与准入）

### 7.1 Gateway Activation Manager

在按需模式下：

1. `LwdProbeResult` 增加可选 `cloud_membership`。`activate_gateway` 解析后返回给 manager。
2. 动态按需模式的 `_resolve_connection` 不再要求 `(cloud_id, engine_index)` 必须先在本地 `_targets` 中：先校验 `result.cloud_id` 为云名字符串且等于 `result.instance_id`，`engine_index` 为非负整数，再按 4.1 校验 8 个 membership 字段并构造 scoped descriptor，然后：
   ```text
   await connection_pool.ensure_link(
       cloud_name, dp_idx, membership,
       timeout=LWD_ON_DEMAND_REQUEST_WAIT_TIMEOUT_S,
   )
   connection, result = _resolve_connection(result, edge_id)   # 此时 (X, j) 已登记且 READY
   ```
3. 链接就绪后，`build_connection`/`register_connection` 已把该连接加入 `_targets`；`_resolve_connection` 的 `instance_id`、cloud/DP 精确校验继续生效。若此时连接不存在/不可服务，按错误返回，不回退到其他云/DP。
4. 等待超时/建链失败：返回带原因的 activation error（`cloud_unavailable`/`retryable=True`，日志带 `cloud_link_*` 原因），并取消该次 gateway 流的 drain/关闭响应，避免云侧继续为已放弃请求保留 nonce 到超时。
5. 按需模式没有 `LwdEdgeProbeManager` 的本地多目标 probe/activate 流程；网关模式原本就只走单流 `activate_gateway`，这里不新增 direct 模式逻辑。
6. `_resolve_connection` 对结果的校验统一落到 `LwdConnectionKey(edge_name, cloud_name, dp_idx)`；`_targets` 在按需模式下只是“已 READY 的连接集合”，不参与 gateway 选云。

### 7.2 准入/路由 gate 的拆分

- 入口 `add_request` 的 `_lwd_gate_reason` 在按需模式下不再因“本地无 adopted 连接/无 serviceable 连接”或缓存的 silent 路由直接拒绝；此时请求仍需发往网关取得选云/选 DP 结果，并由 `ensure_link` 判定旧 incarnation 是否失效和重建。入口只做与链路无关的检查（服务关闭、请求基本验证等）。扫描和静态模式继续使用 silent/draining 路由门。
- 网关激活完成后、`_lwd_admit_and_notify` 阶段保留严格校验：目标 `(cloud_id, dp_idx)` 的连接必须已 READY 且 serviceable；否则以 retryable `cloud_unavailable` 拒绝，不回退。
- `_lwd_preferred_connection` 在按需模式下必须返回 gateway 选中的精确 `(cloud_name, dp_idx)`，不做 sibling 回退、不做 round-robin 兜底。调度器 `_lwd_route_request` 在 preferred 不在候选中时应拒绝，而不是 fallback；只影响按需模式。
- 从 `ensure_link` 返回前到 `mark_admitted` 之间要有 pin/reservation，防止所选连接在准入前被另一需求驱逐；准入失败或请求结束时释放 pin。
- 驱逐摘路由后，新请求不可能再被旧云路由；`connection_idle` 继续复用现有 route/account/pending batch/unembed queue/refill 条件。

### 7.3 首请求等待与云侧窗口

- 云侧 `wait_gateway_usage` admission 等待固定 30 秒；首版从 `ensure_link` 起算的请求等待常量取 15 秒。容量等待、drain、release 和建链共享这一绝对 deadline；否则即使后台最终建链成功，云侧也可能已认为请求失败。网关前置调用和客户端超时还需保留余量。
- 超时后边关闭该次 gateway SSE 流，云侧请求因断开/usage admission timeout 回收；连接池不取消已经启动的控制面/数据面建链或释放，但会移除尚未获得容量的 FIFO 等待者。
- `coordination.probe_timeout + PROBE_HEADROOM_S` 是 `runtime.submit` 覆盖 gateway 前置调用和 `ensure_link` 的外层期限，必须大于 15 秒建链预算；云侧 30 秒 admission 和客户端超时是更外层约束，部署时需要一起核对。

## 8. 网关需要具备的必要能力与约束

### 8.1 网关必须提供/保证的能力

| 能力 | 必要性 | 说明/失败后果 |
| --- | --- | --- |
| 选中结果使用 `(cloud_name, dp_idx)` 并能映射到对应 DP 业务入口 | 必须 | 这是动态连接池的 key。动态模式下现有线字段 `cloud_id` 必须是云名、`engine_index` 必须是 `dp_idx`；`cloud_membership` 不重复该元组。若返回数值 cloud id/错误 DP，边无法解析或建错链 |
| 把自动生成的 `cloud_name` 当作稳定云身份，并按 `(cloud_name, dp_idx)` 检查活动 DP 唯一性 | 必须 | 网关从云当前返回的外层 `cloud_id/engine_index` 学习元组，不依赖 YAML，也不按 PID 建映射；同一云下不同 DP 有不同协调入口是正常情况。若两个活动健康上游声明相同 `(cloud_name, dp_idx)` 却指向不同协调入口，必须隔离并告警，不能合并；同一入口重启后的新 `boot_id` 按 fencing 处理 |
| 按 DP 登记并核对成员协调端口 | 按需生产必须 | 网关为每个可选 DP 登记与启动 CLI 一致的 `dp.addr:coord_port`；云返回的最终 `cloud_membership.dp_addr/coord_port` 必须与选中 DP 的登记值一致，否则隔离该上游并告警，禁止网关另行推导或静默改端口。网关配置与云启动配置由同一部署产物生成，避免双份手工漂移 |
| 透传启动控制消息（含新增 `cloud_membership`）和 identity headers | 必须 | 网关必须保持 SSE content JSON 不丢字段、不重排/截断；保留 `X-Edge-Cloud-Edge-Id`、protocol、MM ABI、usage timeout 头 |
| 能按 DP 粒度健康检查/摘除云上游 | 必须 | 网关只应选健康且可路由的 DP；否则边会为宕机 DP 反复触发建链/驱逐，请求永远失败 |
| 对边侧或云侧无法接纳（容量满/超限/建链失败）有可区分的失败语义 | 必须（生产） | 云 DP 第 65 个新 session 返回 503 `CAPACITY_EXCEEDED`；边将其作为可重试建链失败。当前单流契约中边只能在收到 startup 后失败并关闭流，网关容易把它当成云故障。网关需识别边取消和云容量拒绝、不惩罚云健康、不重复计 usage，并允许客户端重试或网关重新选路 |
| 首选边已建立的连接，或在容量受限时把边连接集作为选路约束 | 强烈建议/生产必需 | 否则“网关选新云 → 边拆老链 → 请求等 drain/建链”会周期性发生；容量满且老链有长请求时新请求 TTFT 不可控。见 8.2 |
| 选择与 prefix/usage 的一致性 | 必须 | 同一次请求只能生成一个 startup/prefix_nonce/usage 归属；网关重试/hedge 不得让边看到相互冲突的多个选中结果，也不得重复扣费 |
| 网络边界与消息完整性 | 必须（生产） | 首版边到网关不开启应用鉴权，限定在内网可信链路；边会信任启动消息中的 `dp_addr/coord_port` 并主动连接，必须通过网络 ACL 防止虚假云地址注入、SSRF 和仿冒云 |
| 可观测性 | 推荐 | 至少暴露选云/选 DP、重试、边取消、上游健康、prefix 命中与 usage 归属日志，便于定位容量抖动 |

网关转发 Chat Completions 的业务上游固定为 **`coordination.listen_host:coord_port`**，不能填云业务 API 端口或成员 HTTP 地址。以黄区地址为例：

| 网关上游 | 结果 | 原因 |
| --- | --- | --- |
| `http://76.76.26.188:30100/v1/chat/completions` | 正确 | `coordination.listen_host:coord_port` 上是 gateway/prefix 控制 app，提供健康检查和业务 SSE 契约 |
| `http://188.32.1.2:30100/v1/chat/completions` | HTTP 404 | `dp.addr:coord_port` 上是成员 app，只挂 `/v1/lwd/...`，不处理 Chat Completions |
| `http://188.32.1.2:9755/v1/chat/completions` | 请求被拒绝 | 9755 是云原生业务 API；LWD 云禁止 direct inference，请求必须由边云协同路径驱动 |

网关配置中的“服务 URL”应写成 `http://<coordination.listen_host>:<coord_port>/v1`，生产按需部署的 `coord_port` 与 5.2 的显式 CLI 和 DP 登记值一致。`dp.addr` 仍用于成员 PREPARE/STATUS/RELEASE、ZMQ 和 Host UCX，不得与业务上游互换。边到网关这一段首版不开启应用鉴权，部署前提是内网可信，并用网络 ACL 限制可访问网关、成员协调和数据端口的来源；网关到云的控制消息完整性也依赖这一网络边界。

### 8.2 现有单流网关契约的硬限制

现有流程是：边先 POST → 网关选云并转发到云 DP → 云返回 startup → 边才知道选中项。此时如果边连接池已满，会出现：

1. 网关和云已经为一个最终可能被边拒绝/超时的请求做了 prefix probe、usage registration 和 SSE 转发；
2. 边发现需要驱逐老链，旧连接上还有长请求时，新请求在云侧 30 秒 admission 窗口内可能一直等待；
3. 超过固定请求等待常量后边只能关闭流，网关可能把它误判为云故障；客户端重试又可能被网关选中另一个新云，形成驱逐抖动。

因此要实现真正低延迟的“网关选云后动态建链”，**网关需要提供以下至少一种能力**（本设计建议作为生产前置条件）：

- **两阶段选择（推荐）**：新增网关“只做选择、不转发”的轻量接口/路由，例如 `POST /v1/lwd/select`（或现有入口带 `select_only=true` 控制模式），输入请求元信息、prefix 摘要、边身份，返回 `(cloud_name, dp_idx)` 与选择 token；边完成 `ensure_link` 后再发真正的 Chat Completions（携带选择 token/目标覆盖，网关校验后转发）。这样云侧不会在等待建链期间先保存请求/usage，边也可以在选路前判断容量。
- **边约束选路**：网关入口接受边当前已链接的 `(cloud, dp)` 集合、最大新增连接数等约束头，优先在已链接集合内选路；只有策略允许时才选新 DP，并在容量满时返回可重试错误让边/客户端决策。
- **或网关支持反馈重选**：边把“目标不可接纳/正在驱逐”的明确错误码返回给网关，网关在断路器/冷却后重选并避免把请求转给未建链目标。

如果首期不改网关协议，则只能接受“有界等待后 retryable 失败”的最佳努力语义，不能承诺容量满时的低 TTFT；文档第 10 章把这个作为已知限制。

### 8.3 网关与边的其他边界

- 网关的选路/prefix 策略如果会在同一云的多个 DP 间轮询，边必须为每个被选中 DP 建链接。固定上限小于常用 DP 宽度时会出现频繁驱逐；实现前应结合热点云的目标 DP 数评估代码常量，或使用网关 sticky/prefix 亲和路由。
- 网关自身高可用（VIP/DNS/LB）不由本设计解决；网关不可用时边现有链接也无法承接新请求（请求入口仍依赖网关）。
- 网关不参与成员管理、不关心边的 LRU/pin 状态；但为了容量准确性，网关侧至少需要边的亲和/约束或两阶段选择。

## 9. 云侧与成员协议改动

### 9.1 选中 DP 自描述与本地 ready

- `control_cloud_scheduler/lwd_cloud_control.py` 先按 5.1-5.5 得到共享 `cloud_name/cloud_dp_size` 和本地 resolved DP，再把当前 DP 的 8 个必要建链字段作为 `cloud_membership` 传给 `create_lwd_gateway_control_app`；app 在组装 `LwdProbeResult`/`control_message` 时写入可选字段，外层继续提供 `cloud_id/engine_index`。
- 单机和跨机云都不增加 bootstrap 接口。每个 DP 独立生成本地 `boot_id`、端点和 scoped descriptor；DP0 只在扫描模式继续生成全云 descriptor，其首个物理 rank 仅在本启动命令管理 DP0 时用于自动命名，不参与其他 DP 的按需成员协商。
- 按需模式以本 DP `local_ready` 为发布门槛：本地 resolved endpoint 已安装且 EngineCore READY 后，`/health` 才返回 200，gateway app 才能返回 `cloud_membership`，成员 app 才能接受 PREPARE；此前两者均快速失败/返回 503。扫描云 DP0 的全云 `self_ready` 继续控制扫描 discovery/descriptor，即使该云开启 gateway 也一样；两者都不等待边云建链，云仅根据自身原始 `dp` 配置选择对应语义。
- 本 DP 未 ready 或本地解析失败时，网关健康检查不得把该 DP 标为可选。其他 DP 是否 ready 不影响本 DP 返回自身信息；真正的单 DP 边云连接是否可用仍由 4.4 的连接状态判断。
- `lwd_gateway_control.py` 仍只做现有 HTTP 业务、prefix probe、usage SSE；不感知边连接池、不新增选路、不感知边是否已连接。
- `cloud_membership` 必须携带本 DP 的 `boot_id/config_revision/capability_digest`，边不再从 DP0 descriptor 补全任何身份或版本字段。

### 9.2 scoped descriptor 与每 DP 本地 session

这是支持“选中 DP 直接返回自身信息”的核心协议调整：

1. `LwdCloudDescriptor` 增加可选 `cloud_dp_size`：
   - 扫描旧消息未携带时保持原行为，云全局 DP 数为 `len(dp)`，`dp` 必须完整且 `dp_idx=0..D-1` 连续；
   - 按需消息显式携带原生 `data_parallel_size`，允许 `dp` 只含一个任意 `dp_idx`，要求 `0 <= dp_idx < cloud_dp_size`。边和云的 ZMQ/Host 握手都使用 `cloud_dp_size`，不能使用 `len(scoped_dp)=1`。
   - `LwdDPEndpoint` 携带 `dp_idx/addr/ctrl_port/data_port` 及可选 `coord_port`（该 DP 自己的协调端口，无值时省略）；顶层 `coord_addr/coord_port` 始终专指成员 HTTP，按需 scoped descriptor 的 `dp[]` 省略 `coord_port`，direct probe/activate 回退使用顶层 `coord_port`，详见 9.4。
2. 边由外层 `cloud_id/engine_index`、8 个 membership 字段及 4.1 的派生规则构造 scoped descriptor；选中 DP 在本地使用相同规则构造同一 descriptor。两边按现有规范化 JSON/SHA256 规则各自计算 `descriptor_revision`，因此 PREPARE 的现有 `descriptor_revision/cloud_boot_id/capability_digest` 字段无需增加或改形。
3. 按需 scoped descriptor 的 `boot_id/cloud_boot_id` 表示选中 DP 的启动代际，扫描全云 descriptor 的对应字段仍表示全云启动代际。每个 DP 独立 fencing 自己的 session；一个 DP 重启不伪造或改变其他 DP 的 boot。
4. `LwdLocalCloud._check_descriptor` 按描述形式区分：扫描全云 session 仍要求 `dp_indices=range(D)`；按需本地 scoped session 只接受 `dp_indices=(本 DP 的 dp_idx,)`。cloud name、boot、revision、capability 的现有校验继续生效。
5. 扫描云由 DP0 挂载公开 `/discovery`、全云 `/descriptor` 和全云 connections 路由，其余 DP 保留云内 internal report；按需云由每个 DP 挂载公开 `/v1/lwd/connections/prepare|status|release`，由本地 `LwdLocalCloud` 和本地 ready/report 生命周期处理单 DP session，不挂载扫描 discovery/descriptor。云根据原始 `dp` 配置选择其中一种 app/session 形态，扫描边只访问扫描云 DP0，按需边只访问按需云的选中 DP。
6. `LwdCloudMembershipRuntime` 的逐 DP 状态机基本不变：本地 session 只有一个 DP，`ready_dps == {dp_idx}` 时 READY，`released_dps == {dp_idx}` 时 DOWN。`LwdCloudEngineAdapter.revoke_connection` 继续只操作本地 `(edge_name, dp_idx)`。
7. 同一边同时连接同一云的 DP0、DP1 时，两条 session 分别位于两个 DP 的本地 `LwdLocalCloud`，不需要在 DP0 支持“每边多 session”。每个 DP 内部仍按 `edge_name` 做幂等、DRAINING 和 boot fencing。
8. 每个 DP 的 `LwdLocalCloud` 固定最多持有 64 个活动 session，PRECONNECTING/READY/DRAINING 都计入，DOWN 后释放名额；第 65 个新 session 拒绝并返回 503 `CAPACITY_EXCEEDED`，已有 session 幂等和 fencing 保持原语义。该上限适用于扫描与按需，扫描 DP0 的一个全云 session 计为一条。PREPARE 速率限制和失败退避仍需网关/部署侧配合，避免热门 DP 的重复建链风暴，不新增拓扑配置。

### 9.3 边侧成员视图与 driver

- `LwdEdgeMembership` 的 view/ready 状态从“按 cloud_name 一条 view”改为“按链接 key `(cloud_name, dp_idx)` 一条 view”；扫描模式一次创建该云全部 DP 的 view，按需模式只创建选中的 DP。
- `LwdEdgeConnectionDriver` 的 descriptor/request/activated/command/released 缓存按链接 key 区分，不能再用 `cloud_name` 作为唯一键；按需模式直接使用启动消息构造的 scoped descriptor，descriptor/request 中的协调地址都指向选中 DP。
- `LwdEdgeRuntimeConnector.note_cloud_params` 只等待并打开 `request.dp_indices` 的 key；`_release` 只遍历 `request.dp_indices` 对应的 key。
- `_lwd_make_connection()` 按 `endpoint.dp_idx` 查找端点，不能再用 `descriptor.dp[key.dp_idx]`；`start_control` 的 `cloud_dp_size` 使用 `descriptor.cloud_dp_size or len(descriptor.dp)`。
- `LwdEdgeRuntimeAdapter.begin_release` 只操作目标 key，并支持非 abort drain；STATUS/RELEASE 与 PREPARE 使用同一个选中 DP 协调入口。
- 扫描模式仍然 GET DP0 全云 descriptor、PREPARE `dp_indices=range(D)` 并建立全部 DP；按需模式不调用 discovery/descriptor，每次直接 PREPARE `dp_indices=(dp_idx,)`。两者共享 Host/ZMQ 建链和释放代码，成员协商入口保持区分。

### 9.4 全场景 HTTP 分监听与 direct 地址 bug 修复

当前有两处相互关联的问题：

- 云侧 `start_lwd_cloud_control_server()` 只按 `listen_host` 绑定一批 socket，并把动态成员路由与 probe/activate 挂进同一个 app（`lwd_cloud_control.py:796,877-903`），导致成员 HTTP 也落到 prefix coordination 网段。
- 无网关 direct 的 `LwdEdgeProbeManager.__init__()` 在 `lwd_edge_probe.py:114` 构造目标，运行期增量注册 `_lwd_register_probe_cloud()` 在 `lwd_edge_engine.py:456-478` 使用相同规则；两处都依赖 DP 上的显式 `coord_url` 覆盖，未配置时才回退到 `dp.addr`。probe 和 activate 共用 `_targets/LwdEdgePrefixClient`，所以双网段时两个阶段都会访问错误网络。

两部分作为同一个全场景修复落地：

1. **拆分云侧 app 和 socket**：prefix/gateway 控制 app 不再自动携带成员路由；成员 app 独立挂载 discovery/descriptor/connections/internal report。所有场景按 5.5 将成员 app 绑定 `dp.addr:coord_port`，将 probe/activate 绑定 `listen_host:coord_port`；同一具体 IP 时合并 socket，动态成员遇到 wildcard `listen_host` 时 fail-fast。
2. **固定成员地址**：扫描 descriptor 的顶层 `coord_addr` 使用 DP0 `dp.addr`，按需 scoped descriptor/membership 使用选中 DP `dp.addr`。边侧 discovery/PREPARE/STATUS/RELEASE 和云内成员 report 都只访问该成员入口。
3. **固定 direct 目的 URL**：`LwdDP` 不再提供 `coord_url`，拓扑解析也不再派生或校验该字段；direct probe/activate 的目的 URL 固定为 `http://dp.addr:dp.coord_port`，与成员 HTTP 是同一个入口。`lwd_edge_probe.py` 与 `lwd_edge_engine.py` 直接按 `addr` 和 `coord_port` 构造 URL。
4. **动态 direct 的协调端口**：扫描与静态计划 descriptor 的 `LwdDPEndpoint` 携带每个云 DP 自己的 `coord_port`，边构造连接时优先使用该值，为全部云 DP 注册 `http://dp.addr:coord_port` 探测目标；端点缺省 `coord_port` 时（旧 descriptor 或按需 scoped descriptor），仅 DP0 或按需选中 DP 回退使用顶层 `coord_port`，其余 DP 按无协调入口处理。
5. **保留源地址语义**：`coordination.source_ip` 只绑定边侧 probe/activate HTTP 的本地源地址，不作为目的地址，也不要求成员 HTTP 复用。
6. **保持传输地址不变**：ZMQ 和 Host UCX 仍使用 descriptor/DP 的 `addr + ctrl_port/data_port`。

该修复可以独立于按需连接池先合入，并必须补双网段回归测试：静态和动态 direct 的 probe/activate 与成员 HTTP 都访问 `dp.addr:coord_port`，同一条连接的 ZMQ/UCX 仍访问 `dp.addr`；同时覆盖同 IP 合并监听、动态成员 wildcard `listen_host` 的 fail-fast 和动态 descriptor 路径。

## 10. 故障、边界与风险分析

| 场景/风险 | 行为与后果 | 缓解/设计约束 |
| --- | --- | --- |
| **容量满且所有老链都有在途请求，网关又选中新云/新 DP** | 无空槽；必须先选择 LRU 受害者，停止新流量并等待在途完成，再释放、建新链。新请求 TTFT = 选路/startup + drain 等待 + release + 建链 + 推理；长请求可导致等待超过固定请求等待常量，最终 retryable 失败。超过固定 drain 超时会强制 abort 老请求，老请求客户端需重试 | 这是严格上限下的固有约束，不能靠边单方面消除。要求网关提供 8.2 的亲和/约束或两阶段选择；固定上限需结合热点 DP 宽度评估；监控等待/驱逐耗时；等待预算不得超过云 30s admission 窗口 |
| **所有老链 pinned（等待准入）或仍在建链/释放** | 无法驱逐；新请求排队或超时失败，不能突破上限 | 需求队列 FIFO + 可重试错误；日志暴露 pool full 与 pinned 数量；网关限制单边并发选新云 |
| **网关持续选不同新 DP/云导致抖动** | 每次请求都触发驱逐+建链，甚至刚建完就被下一个请求驱逐；已有请求被 drain，TTFT 和吞吐恶化 | 网关必须做按边/prefix 的亲和或接受边约束；连接池按 LRU 但无法预测网关选择；需要指标告警“连接寿命短于阈值” |
| **驱逐等待超时后强制 abort** | 老请求在数据面/控制面中途被撤销，客户端拿到取消/错误；云侧收到 abort/usage 清理，可能重试到另一云导致重复 prefill 成本和缓存未命中 | 固定 drain 窗口是明确的实现预算；网关重试需幂等并避免重复计费；后续如需保护长请求，可在代码中切换为只排队策略 |
| **建新链失败，但老链已经被驱逐** | 请求失败，连接受损但上限未超；若反复失败会反复驱逐健康老链 | 建链前校验 descriptor/能力，网关负责重试退避和故障 DP 摘除；严格上限下不能先建新再拆旧，除非允许临时 `max+1`（本设计不做）；池槽位回滚，同 session 重试，传输资源回收需故障注入验收 |
| **云侧 usage admission 超时（30s）** | 边等待/建链过慢时，云认为请求未接入，结束 SSE；边即使最后建好链也无法完成该请求，云 prefix reservation/usage registration 被清理或留下短期状态 | 时间预算分层：请求等待 + 建链上限 + drain 预算 < 30s；必要时调整云窗口或采用两阶段选择先建链再转发真实请求；超时后边关闭流并清理 |
| **网关单流已转发后边拒绝/失败** | 网关与云已做 prefix probe/usage 登记；边关闭流，网关可能误判云故障或重试；请求重复到达不同云 | 定义边取消错误码/不惩罚云端健康；网关重试上限与去重；推荐两阶段选择从根源避免；日志关联 gateway request id/edge id |
| **网关选中未建链 DP，边连接其他 DP** | 边不能服务该 DP；若回退到其他云/DP 会破坏网关选路和 prefix/usage 归属 | 按需模式禁止回退；精确校验 `(cloud_name, dp_idx)`；连接池按 DP 建链；网关需 DP 级健康与路由 |
| **选中 DP 成员 coord 不可达 / 防火墙** | 边拿到选中元组和 membership，但无法通过 `dp.addr:coord_port` 直接 PREPARE；请求失败 | 部署要求每个可被网关选择的 DP 数据地址上的成员 HTTP 端口都对边可达；跨网段需路由策略和防火墙放行；启动期 health 检查并快速失败；成员 HTTP 不提供独立的 NAT 地址覆盖 |
| **`cloud_membership` 被伪造/错误** | 边连接错误或恶意 coord/DP 地址，可能泄露请求、SSRF、错误建链 | 首版依赖内网可信边界和网络 ACL，边校验外层 `cloud_id/instance_id/engine_index`、字段完整性和地址合法性；PREPARE 校验 boot/revision/capability；限制边可访问的协调/数据网段 |
| **同云多 DP session 协调混乱** | 若仍把不同 DP 的请求发给 DP0，或本地 session 错用其他 DP 的 boot/revision，会被拒绝或误释放 | PREPARE/STATUS/RELEASE 固定访问 membership 中的选中 DP；每 DP 独立本地 session 和 fencing；同云不同 DP 不共享 session 状态 |
| **释放/重建竞争** | 驱逐释放后立刻选中同一 `(cloud, dp)`；本地已释放但云端仍 DRAINING；新 PREPARE 收到 DRAINING | `WAIT_PREVIOUS_SESSION` 状态等待 DOWN；cloud peer-liveness 兜底；本地槽位可先用于其他云但不能假设旧云已可用 |
| **同一边到达竞争：ensure_link 后连接被驱逐** | 两个请求选同一连接，一个触发驱逐，另一个刚拿到 READY 被拆 | `ensure_link` 返回时登记短时 pin/reservation；驱逐候选排除 pinned；准入失败释放 pin；TOCTOU 复查连接状态 |
| **内存/Worker 资源** | 每条 DP 连接持有 Host UCX buffer、ZMQ、Worker MQ/stager；频繁重建可能造成内存碎片/句柄泄漏 | 固定上限是明确的资源预算；驱逐/重建长稳必须真机检查 `_ALLOCATED_MB`、token、ZMQ identity、MQ/stager 回收；不要把上限只按云数估算 |
| **自动名称冲突或重启后身份漂移** | 同 IP、同首个物理 rank 的两个活动实例会得到同名，边/网关可能合并错误云；使用 PID 则每次重启都改名，网关映射和 prefix 亲和失效 | 默认用 IP+物理 rank，不用 PID；网关隔离同一 `(cloud_name, dp_idx)` 下指向不同活动协调入口的上游，边校验同 key 的 boot/端点代际；禁止设备复用造成身份歧义；IP 变化按新实例处理并清理旧上游，需要稳定身份时使用兼容显式 name |
| **非扫描各 DP 本地生成云名不一致** | 每个 DP 若使用自己的 IP/rank，会把同一云拆成多个 `cloud_name`，网关元组和连接 key 错乱 | 云名只使用 DP0 地址/首个物理 rank；本地管理 DP0 时自动派生，远端管理时显式配置统一 name。缺少 DP0 rank 且省略 name 时 fail-fast，不进行 DP0 HTTP 自举 |
| **物理 rank 元数据缺失或本地映射错误** | 无法生成稳定 name/端口；若等 Worker 初始化再取又会晚于 HTTP bind | LWD 直接读取原生本地 DP→设备映射和 DP0 rendezvous 地址；只做 DP 级识别与校验，缺失、乱序、重复或不一致立即启动失败，不增加 launcher 交换逻辑 |
| **自动端口越界、交叉冲突或已被占用** | `30000+r` 与 `30100+r` 区间可能跨 DP 相撞；若进程静默换端口，membership 和实际监听不一致 | 本地校验三类端口范围及实际 bind endpoint 唯一（包括 ctrl wildcard 冲突），随后实际 bind；冲突 fail-fast 并提示显式端口覆盖，禁止运行时自动改端口 |
| **CLI/网关 coord 映射错位或漂移** | 多机时把本地列表位置当全局 dp_idx、漏配本机 DP，或网关登记端口与云最终监听不一致，会选错/连错 DP | CLI 使用显式 `dp_idx:port` 并校验恰好覆盖本地全局 DP 集合；重复/缺漏/越界 fail-fast；网关按选中 DP 核对 membership 地址端口，不一致即隔离；由同一部署产物生成两侧配置 |
| **协调网段与 DP 数据网段混用** | 成员 HTTP 错用 `listen_host` 会落到 prefix coordination 网段；ZMQ/UCX 若改用 `listen_host` 也会连错数据网络 | 全场景拆分 app/socket：云侧成员 HTTP 绑定 `dp.addr:coord_port`，probe/activate 绑定 `coordination.listen_host:coord_port`，同 IP 合并为一个 app/socket；边侧成员 HTTP 与 direct probe/activate 都访问 `dp.addr:coord_port`，所以 direct 部署需要 `listen_host` 与 `dp.addr` 为同一 IP；`source_ip` 只作边侧本地源地址；ZMQ/UCX 始终使用 DP endpoint addr；补静态/动态回归测试 |
| **双 HTTP 监听地址重叠** | 两个服务在同数值 coord_port 上 bind 相同 `(IP, port)` 会失败；wildcard 会覆盖 dp.addr | 不同具体单播 IP 使用两个 socket；同一具体 IP 合并为一个 socket/app；动态成员遇到 wildcard listen_host 直接 fail-fast，不依赖 SO_REUSEADDR 重叠绑定 |
| **scoped descriptor 被当作全云 descriptor** | 用列表下标取 DP1 会越界；用 `len(dp)=1` 握手会把云总 DP 数报错；扫描的全量校验也会拒绝稀疏 DP | descriptor 显式携带 `cloud_dp_size`，按 `endpoint.dp_idx` 查找；扫描缺省保持 `len(dp)` 和连续校验；按需只接受本 DP 单元素列表 |
| **共享配置版本与 scoped revision 混用** | 各 DP 地址、boot 不同，若强行要求全云 descriptor revision 相同会互相 fencing；若共享 config/capability 又包含本地端点，会产生无意义差异 | `config_revision/capability_digest` 只从云共享输入计算；`descriptor_revision/boot_id` 是 DP 局部版本；启动日志同时打印共享身份与本地 scoped 快照 |
| **无 discovery 且未启用 gateway** | 边无法获得任何云地址或选云结果，启动后永远不能服务 | 拓扑校验 fail-fast：`dynamic_membership=true` 且没有 `discovery` 时必须启用 gateway；有 discovery 时保持现有扫描行为 |
| **网关/云配置不一致** | 外层 `cloud_id != instance_id`、`engine_index >= cloud_dp_size`，或 PREPARE 时 revision/boot 已变化 | 边在直连 PREPARE 前后校验外层选中元组和 descriptor 的 cloud_dp_size/capability/revision/boot；失败快速返回并冷却；网关健康检查应感知 DP 成员变化 |
| **单边/多边公平与云侧风暴** | 多边同时首次请求同一热门云 DP，可能耗尽云资源；达到每 DP 64 条活动 session 后，新连接收到可重试容量失败 | 固定 64 条 session 上限（DRAINING 占名额，DOWN 释放）；网关限制单边并发选新云并做 PREPARE 退避；观测每 DP 活跃边数与容量拒绝 |
| **云/边重启** | 旧 session/控制面 identity 残留，新 boot 被旧 session fencing；边的 LRU 状态在重启后丢失 | 现有 boot/session fencing + peer-liveness；重启后按需重新建链；网关重试需处理 descriptor revision 变化；测试覆盖边重启与云滚动重启 |
| **请求超时/客户端重试与 usage** | 请求在边等待建链期间超时，客户端重试可能被网关选到另一云，旧请求仍短暂占用云资源/usage | 关闭 SSE 触发云清理；网关/云依据 request id/edge_name 去重与幂等；超时预算小于客户端超时；观测看不到双份 usage 才算通过 |
| **LRU 语义与心跳** | 后台心跳/状态检查错误更新 LRU 顺序，会使最久未使用的连接看起来活跃 | 仅在 `ensure_link` 命中 READY 和新链建成时移动 `OrderedDict` 顺序；状态检查和 pin 不更新 |

### 10.1 容量满时的 TTFT 形式化结论

设 `M=LWD_ON_DEMAND_MAX_CONNECTIONS`，当前 M 条连接均 READY 且有在途请求，网关选中未连接的新 DP：

- 若允许驱逐忙碌连接：新请求必须等待被选受害者完成在途（或到固定 drain 超时后强制 abort）→ 本地 release → 新连接建链。等待下界是“最短剩余在途时间”，上界受超时控制；若云侧 30s admission 先到期，请求失败。**无法保证低 TTFT，只能保证有界等待或可重试失败**。
- 若不允许驱逐忙碌连接（严格保护在途）：新请求只能排队直到某连接空闲，TTFT 无上界（除非队列超时）；不驱逐则永远无法接纳新云。
- 若所有 M 条连接都被当前等待者/建链 pin：新请求只能失败或排队，不能超上限。
- 因此在生产上要消除“网关选新云→老链全忙”的常态，必须让网关在选路阶段知道边的连接约束（或在边建好新链前不把真实请求转发给云）；仅靠边端 LRU 只能缓解，不能消除。该约束是第 8.2 节要求网关选路能力的原因。

### 10.2 其他语义保证

- **不回退**：按需模式下网关选中的目标不可用即失败可重试，不把请求发到其他云/DP，避免 prefix/usage/路由归属错误。
- **不超上限**：`CONNECTING`、`READY`、`DRAINING` 占槽，本地释放完成前不启动新连接。
- **建链失败释放池槽位**：同 key 等待者失败，生命周期保留下次重试所需的同一 session；Host build、CloudParams 校验和 open_route 故障后的传输资源状态需要真实故障注入验收。
- **不复活 DRAINING session**：云端拒绝旧 DRAINING session 的复用，本次请求失败后由下一次请求重新 PREPARE。
- **正常驱逐走完整释放**：drain 超时强制 abort 后仍走现有 `finish_release` 和云侧 peer-liveness；远端 DOWN 丢失时按本地已释放、请求可重试处理。
- **云换 incarnation 后重建同 key 连接**：同一 `(cloud_name, dp_idx)` 的 descriptor 发生变化且旧连接已结束 CONNECTING 时，边将旧 incarnation 作废，复用 drain/release 清理旧链，再用新 descriptor PREPARE 和建链。云已撤销旧 session 导致的远端 RELEASE 失败只在该失效路径忽略；其他释放错误继续上抛，不能掩盖资源回收故障。旧连接被 heartbeat 标记 silent 时，按需入口 gate 不得提前返回 503，必须让请求到达 gateway activation 和 `ensure_link`，否则 descriptor 失效分支永远不会执行；只有本次激活或重建实际失败后才返回 retryable 错误。
- **同 descriptor 的 PREPARE session 撤销也触发重建**：云重启后边侧旧 HELLO 被以“session 缺失/已撤销”拒绝时，控制面按接收 frame 的 link slot 找到唯一 `(cloud, dp)`，停止该旧链的周期 HELLO、注销旧 peer，并将建链时的 session 回传按需池。池立即作废旧 READY 链；若 CONNECTING 与撤销相交，则先释放返回的旧 view 并让本次等待失败，后续请求重新 PREPARE。所有失效与复用都比较 session，旧链迟到的拒绝不得释放 replacement；其他协议/capability 拒绝保留原错误语义。扫描/静态链没有该回调，继续周期 HELLO 重注册。
- **激活失败明确结束请求**：网关不可用、上游失败或云进程失效导致 activate 失败时，复用 enqueue 后拒绝路径，向客户端发送一次 `FinishReason.ERROR` 和 `RequestError(code="cloud_unavailable", retryable=True)`，不再把失败表达为空内容 abort。

### 10.3 UCX 与进程重启的部署约束

- **边云 RoCE path MTU 必须一致**。黄区曾出现边侧 1024、云侧 4096 的 `path MTU mismatch`；即使部分长上下文请求能够完成，大 RDMA 帧仍可能被较小 MTU 的网卡单向丢弃。性能和高吞吐验收前，将两侧网卡及交换路径的有效 MTU 对齐，并确认建链和传输日志不再出现 mismatch。
- **边云 `UCX_MAX_RNDV_LANES` 使用相同值**。两侧分别为 4 和 2 时会出现 `ep count negotiated 4 -> 2` 警告并闲置额外 endpoint；统一配置后重新检查协商日志。
- **停机验收必须检查资源真正释放**。不要用容器内 `kill -9` 的进程退出代替完成停机：孤儿 EngineCore、残留 HBM 和旧连接重试可能妨碍下一次启动。计划内重启先停止流量，再重启整个云/边容器；启动前确认旧进程和旧连接消失、HBM 已回落到模型加载前基线，然后按云换 incarnation 的路径验证首次请求重新 PREPARE 和建链。

## 11. 代码改动清单与最小化边界

### 11.1 vllm

| 文件 | 改动 |
| --- | --- |
| `vllm/entrypoints/common/cli_args.py` | 在 `validate_parsed_serve_args()` 中调用 LWD CLI 校验；利用 supervisor 拆分前的原始 rank/start-rank/local-size 验证映射恰好覆盖本命令的本地全局 DP 集合 |
| `vllm/engine/arg_utils.py` | `EngineArgs` 增加单条 `--lwd-coord-ports dp_idx:port,...` 并解析为映射；保留原始映射并随 LWD 配置传递；拆分后的各 DP 在 `ParallelConfig` 就位后只校验和读取自身 dp_idx，允许兄弟 DP 条目；不改写原生 `--port` 或 `data_parallel_rpc_port` |
| `vllm/config/lwd/topology.py` | 动态 `name` 可省略；扫描要求完整显式 DP，非扫描必须省略 DP；`LwdConfig.from_topology()` 按角色归一化内部 `membership_mode`，扫描云开启 gateway 仍保持扫描；resolved 解析显式保留该标记，`on_demand_membership` 只读取归一化结果；标记不接受 YAML 输入且从 digest 排除；无 DP 时不再靠端口推断角色；动态边无 `discovery` 时要求 `gateway.enabled=true` 且拒绝 DP 覆盖；`LwdDP` 不再提供 `coord_url`，direct probe/activate 固定访问 `dp.addr:coord_port`；动态成员遇到 wildcard `listen_host` fail-fast，同 IP 允许合并监听 |
| `vllm/config/lwd/entry.py` | 拆分原始配置解析和运行期 local instance 绑定；以 `LwdConfig.role` 做角色及 CLI 参数适用范围校验；保存 CLI coord 覆盖映射但不把它变成 YAML 字段；resolved name/dp 就位后再生成 coordination 身份，移除 `local_instance()` 对 name/dp 的提前断言；`local_dp(dp_rank)` 按全局 dp_idx 查找 scoped 本地 DP，非本地 DP 明确报错 |
| `vllm/config/vllm.py` | 在 `ParallelConfig` 和原生启动元数据可用后接入身份解析；保证 Engine/Worker 获取 resolved snapshot，而不是空 DP 的原始配置 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_identity.py`（新） | 统一规范 IP、实例名、第一个物理 rank、本地 DP/端口及 `CLI coord > 推导` 覆盖优先级；非扫描不读取 YAML DP 回退；`dp.addr` 使用各节点 `VLLM_HOST_IP` 并同时作为成员 HTTP 与 direct probe/activate 的访问地址（`dp.addr:coord_port`）；本地管理 DP0 时自动派生一致云名，远端 DP0 且省略 name 时 fail-fast；EngineCore/SPMD 已确定本地 DP rank 时只解析当前全局 DP，避免对 supervisor 已切分设备再次按完整 DP 集合切分；启动握手重新解析配置时优先保留 resolved `cloud_dp_size`，不采用已重置的原生 DP=1，也不 clamp 全局 dp_idx；不增加 launcher 交换，生成本地 resolved snapshot 和 digest 输入 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_connection_pool.py`（新） | 按 `(cloud_name, dp_idx)` 的需求合并、固定 32 槽、LRU 驱逐、pin/reservation、FIFO 容量等待和统一 15 秒绝对 deadline；同 key descriptor 变化时将已建旧 incarnation drain/release 后重建，旧 session 已被云撤销的 RELEASE 错误仅在该路径忽略；调用单 DP lifecycle，文件内定义 32/15/5 秒固定常量，不提供 YAML 配置 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_on_demand.py`（新） | 从 gateway 外层选中元组和 8 个 membership 字段构造 scoped descriptor；复用真实 `LwdEdgeConnectionDriver/LwdEdgeRuntimeConnector` 执行 PREPARE→connect→READY 和 drain/release；失败重试复用 session，远端 DOWN 丢失时完成本地视图释放 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_protocol.py` | `LwdCloudDescriptor` 增加可选 `cloud_dp_size`；缺省保持扫描全量连续 DP 校验，显式携带时支持按需单元素稀疏 DP；`LwdDPEndpoint` 携带 `dp_idx/addr/ctrl_port/data_port` 和可选 `coord_port`（扫描/静态端点携带该 DP 自己的协调端口，按需 scoped descriptor 省略），顶层 `coord_addr` 固定为成员 DP addr；定义 8 字段 `cloud_membership`，由外层选中元组与派生规则构造 scoped descriptor；PREPARE/STATUS/RELEASE 字段不变 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_sessions.py` | 扫描全云 descriptor 保持整云 PREPARE 校验；按需 scoped descriptor 只接受本 DP 的单元素 `dp_indices`，每 DP 本地 `LwdLocalCloud` 管理 session/fencing，固定最多 64 个活动 session，DOWN 后释放名额；边侧 `LwdEdgeMembership` 按链接 view/ready |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_http.py` | 提供独立成员 app，不再依附 prefix/gateway app；扫描云 DP0 保留公开 discovery/全云 descriptor/connections，其余 DP 提供 internal report，开启 gateway 不改变这些路由；按需云每个 DP 挂载公开 connections PREPARE/STATUS/RELEASE 并绑定本地单 DP session；云内 report 也走成员 dp.addr；不增加 bootstrap 接口，外部成员 HTTP 路径和既有字段不变 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_runtime.py` | 每个 DP 使用本地 scoped descriptor 和 `cloud_dp_size`；`LwdCloudStartupGroup` 按需在本 DP EngineCore READY 后设置本地 `self_ready`，扫描保留 DP0 全云 ready 聚合 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_membership_reporter.py` | 扫描保留向 DP0 报告；按需 READY/DOWN 直接由选中 DP 的本地 session/reporter 处理，不跨 DP 转发 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_discovery.py` | 抽取可复用的单链接 lifecycle（prepare/connect/ready/release/state check）；扫描模式仍用整云全 DP；按需模式供连接池调用 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_edge_driver.py` | descriptor/request/activated/command/released 改为按链接 key；release 只处理 `request.dp_indices`；`note_cloud_params` 只等子集；`LwdEdgeCommand` 增加非 abort drain 模式 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_edge_runtime.py` | 两种动态模式在成员运行前解析自动 edge name，非扫描模式可生成边 DP0；由 descriptor 构造运行期 DP 时，`coord_port` 取自 descriptor 顶层（DP0 或按需选中 DP），probe 地址与成员 HTTP 都使用 `dp.addr:coord_port`；按 `endpoint.dp_idx` 查找 scoped 端点；`start_control` 使用 `cloud_dp_size or len(dp)`；`begin_release` 支持优雅 drain/强制 abort；按 `discovery` 有无装配扫描 service 或按需连接池 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_cloud_runtime.py` | 适配选中 DP 的本地单 DP session、READY/DOWN 和 release；状态机核心保持不变，不向 DP0 转发按需协商 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_cloud_adapter.py` | 按本地 DP session 回收连接/撤销动态边，确认同云其他 DP 的独立 session 不受影响 |
| `vllm/v1/worker/lwd_edge/lwd_edge_worker.py` | GPU 边实现动态 Host build/wait/remove Worker RPC，复用公共 Host 连接生命周期；build/wait 仅由 TP0 执行，其他 Worker 返回 None；build 后重置 comm service，remove 后 abort 对应连接，与 Ascend Worker 使用同一 Engine 适配接口 |
| `vllm/distributed/lwd/host/lwd_host_channels.py` | 按需零边链接启动时通过 `local_dp(dp_rank)` 选择当前 DP 的 Host listener，DP1 不越界且只绑定自身 `dp.addr:data_port` |
| `vllm/v1/lwd_control/control_edge_scheduler/lwd_gateway_activation.py` | 解析 8 字段 `cloud_membership`，校验外层选中元组；按需模式 `ensure_link(cloud_name, dp_idx, membership)` 并等待；建链后立即 pin 到 `mark_admitted`，abort/close/失败释放；超时清理 gateway drain；结果校验统一到 `(cloud_name, dp_idx)` |
| `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py` | 装配连接池；入口 gate 与就绪后 gate 分离；按需请求不被缓存 silent 路由阻挡，由激活路径执行 incarnation 恢复；按需模式禁止 preferred 回退；pin/reservation 衔接；activate 失败复用 enqueue 后拒绝路径，返回一次 retryable `cloud_unavailable` 错误而非空 abort；增量注册 probe 时按 `http://dp.addr:dp.coord_port` 构造目标，与初始 `_targets` 使用同一规则 |
| `vllm/v1/lwd_control/lwd_comm/lwd_control_plane_factory.py` | 动态云控制面用 resolved `cloud_dp_size` 校验原生全局 DP 数，并通过 `local_dp(dp_rank)` 取得当前 DP 的 ctrl endpoint，避免把 scoped 本地列表当全云拓扑 |
| `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_probe.py` | direct probe/activate 的 `_targets` 按 `http://dp.addr:dp.coord_port` 构造；没有 `coord_port` 的云 DP 不注册 probe 目标 |
| `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py` | 按需模式 preferred 不可用时不回退；release 摘路由语义复用现有方法 |
| `vllm/v1/lwd_control/lwd_comm/lwd_prefix.py` | `LwdProbeResult` 增加可选 `cloud_membership`，仅含 `cloud_dp_size/coord_port/dp_addr/ctrl_port/data_port/boot_id/config_revision/capability_digest`；仅 `to_control_message()` 序列化到 SSE content，`to_headers()` 不变；外层继续提供云名/DP/协议，构造 descriptor 时派生 `coord_addr=dp_addr` 和 `protocol_version=1`；membership 的 `coord_port` 就是选中 DP 的协调端口，成员 HTTP 与 direct probe/activate 共用 `dp_addr:coord_port` |
| `vllm/v1/lwd_control/control_cloud_scheduler/lwd_gateway_control.py` | 启动控制消息写入选中 DP 的 8 字段 `cloud_membership`；health 和 Chat Completions 在本 DP local_ready 前均返回 503 `NOT_READY`，ready 后才响应用于选云的成员信息；外层选中元组与其余字段不变 |
| `vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py` | 云侧动态 PREPARE 连接按当前全局 `_lwd_engine_index` 调用 `local_dp()`，使用本 DP 地址与 data_port，不再按 scoped 列表位置取 DP |
| `vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_control.py` | 在 `_bind_control_sockets` 前解析共享云名和本地 DP/端口；扫描云即使开启 gateway 也保留全云 descriptor、DP0 ready 聚合和 report/forward 路由，按需云才使用单 DP scoped descriptor 和本地 ready；单机与跨机按需都只安装本地 resolved view，不执行 DP0 自举；所有场景拆分 prefix/gateway app 与成员 app，分别绑定 `listen_host:coord_port` 和 `dp.addr:coord_port`，同 IP 合并、动态 wildcard fail-fast；成员 descriptor/membership 使用对应 DP addr，ZMQ/UCX 地址语义不变 |

### 11.2 vllm-ascend

- 数据面复用现有 `lwd_edge_worker.py` Host build/wait/remove 与 `lwd_cloud_worker.py` 按连接资源回收；单 DP 链路走同一套 `LwdEdgeCommand`/Worker RPC。
- 复用原生 launcher 已交换的 DP/Worker 元数据，LWD/Ascend 只读取 `ASCEND_RT_VISIBLE_DEVICES` 对应的原生物理 rank 映射并做 DP 级识别；不修改 launcher、不增加 DP 间名称或端点交换，也不把物理 rank 写回 Host 模式的 `dp[].ranks`。
- 需要回归验证：自动名称/端口与原生 DP 元数据一致；单 DP 连接连续驱逐/重建、同云双 DP 并发 session 之间的资源隔离、early-recv/stager/MQ、Host listener token 和内存账本无泄漏；驱逐期间在途 D2H/early-recv 安全回收。

### 11.3 不新增的东西

不新增 Coordinator、不新增边→网关注册、不新增云→云发现、不修改原生 launcher 或增加 DP 间元数据交换、不新增云侧连接池、不新增 ZMQ/UCX 消息类型、不新增 Host 传输实现、不修改外部网关主请求协议（`cloud_membership` 是启动 JSON 的可选扩展）。网关选路能力的两个阶段接口属于生产网关能力要求，若网关暂不支持，则按第 8.2/10 章的“有界等待后 retryable”最佳努力模式运行。

## 12. 验收与测试建议

### 12.1 单元测试（纯 Python，无需 NPU/UCX）

- 模式选择：边端 `dynamic_membership=true` + discovery + 显式 DP 走扫描，无 discovery + 无 DP + gateway 走按需；云端显式 DP 走扫描、省略 DP 走按需，扫描云开启 gateway 仍返回全云 DP 并等待全云 ready；非扫描边携带 DP 覆盖、无 discovery 且无 gateway 均启动拒绝；resolved DP 生成后按需模式保持不变；不新增 YAML 配置字段，仅非扫描云 coord 增加 CLI 覆盖项；无 `dp` 时角色只由 `LwdConfig.role` 决定。
- 自动名称：同一 IP/第一个物理 rank 跨重启生成同一名称；边/云前缀区分角色；同实例所有 DP 复用实例名并由 `dp_idx` 区分；显式 name 覆盖；IPv4/IPv6 规范化、名称长度、wildcard/zone 地址拒绝；同一 `(cloud_name, dp_idx)` 对应不同活动协调入口的冲突被隔离。
- IP 与 rank 来源：扫描模式保留显式 `dp.addr`；按需边云名称和 DP addr 统一使用 `VLLM_HOST_IP > get_ip()`，`source_ip` 不参与名称或 DP 地址生成且仍保留为 prefix HTTP 源地址；验证第一个物理 rank 来自原生 DP Worker 顺序而非 PID/dp_idx；本机 DP0 自动命名与显式 name 覆盖，远端 DP0 且省略 name 时因缺首个物理 rank fail-fast；测试 mock 断言不调用 launcher 新增接口或 DP0 名称服务。
- 双网段地址：probe/activate URL 固定为 `http://dp.addr:coord_port`，与成员 HTTP 入口相同；membership 只传 `dp_addr/coord_port`，构造的成员 descriptor 满足 `coord_addr == 对应 dp.addr`；动态成员遇到 wildcard `listen_host` fail-fast；`source_ip` 只作边侧本地源地址；`data_parallel_master_ip` 不被当成全量 DP addr。
- ready 语义：扫描模式仍在全部云 DP EngineCore 启动后由 DP0 self_ready；按需模式在本 DP 自己 EngineCore READY 后得到 local_ready，即可返回自身 membership 并接受 PREPARE，即使其他 DP 未 ready 且当前零边云链接；单个边 session READY 和边连接池 READY 分别由所选 DP 的成员协商与本地建链触发，不改变这两种启动状态。
- 自动 DP/端口：验证 `30000/30100/16666 + r_i` 公式、probe/activate 目标使用最终 `coord_port`、端口范围；覆盖 `ctrl(100)==coord(0)` 交叉冲突、同地址重复端口和 bind 失败；边无 DP 时只生成本地 DP0 且不监听三类端口；扫描云仍使用 YAML 显式端口。
- coord CLI：验证单条逗号分隔 `dp_idx:port` 列表解析、`CLI > 推导`、单机多 DP 和跨机非连续全局 dp_idx 映射；完全省略时全部按 rank 推导，一旦配置则在 supervisor 拆分前对缺本地 DP、含非本地/越界 DP、重复参数/dp_idx、空项、空白字符和非法端口 fail-fast；边/静态/扫描云误用 fail-fast；拆分后的每个子 DP 从同一映射只取自己的值并允许兄弟 DP 条目，无需 launcher 特判。
- 本地 DP 自描述：单机和跨机都只从原生本地元数据生成自身 endpoint；不同 DP 共享外层 cloud_name 以及 membership 的 cloud_dp_size/config/capability，但 `dp_addr/ports/boot_id` 和派生的 `coord_addr/descriptor_revision` 各自独立，且每个 DP 构造的 descriptor 内 `coord_addr == dp_addr`；没有 DP0 HTTP、bootstrap 或全量 DP 清单；local_ready 前 gateway health/业务请求均 503，ready 后才返回可用 membership；远端 DP0 且省略 name 时 fail-fast。
- resolved digest：自动 name/本地 dp/cloud_dp_size 进入规范化 resolved snapshot 和本地 digest；内部 `membership_mode` 在角色入口归一化、resolved 解析时保留且不进入 digest；共享 config/capability 从原始公共配置计算并跨 DP 一致，按需云只排除本机 `coordination.listen_host`，验证两个节点使用不同监听地址仍保持相同共享版本且各自只解析本地 endpoint；scoped descriptor revision 允许跨 DP 不同；扫描模式只补省略的名称，原有显式 DP 配置和端口校验保持兼容。
- 固定常量：边端连接上限为 32、请求等待为 15 秒、drain 为 5 秒，每个云 DP 活动 session 上限为 64；连接池构造函数可在测试中注入更小上限和短超时，生产路径始终使用代码常量。验证第 65 个新 session 返回 503 `CAPACITY_EXCEEDED`，幂等 PREPARE 不增加计数，DRAINING 占名额，DOWN 后可以复用槽位。
- 控制消息：8 个 `cloud_membership` 字段在 SSE content 中序列化/解析，headers 不包含 membership；外层 `cloud_id == instance_id`、`engine_index` 非负，缺失/非法字段拒绝，旧消息兼容；显式断言构造的 descriptor 使用外层 `cloud_name/dp_idx`、固定 `protocol_version=1` 且 `coord_addr == dp_addr`，`coord_port/dp_addr/ctrl_port/data_port` 同属选中 DP。
- 网关协调配置：每个可选 DP 的登记值与启动 CLI 来自同一部署产物；membership 地址端口一致时接受，不一致时隔离并告警；网关不按物理 rank 自行推导或改写端口。
- direct 地址回归：静态/动态 direct 的初始目标和运行期增量注册都按 `http://dp.addr:coord_port` 构造 probe/activate 地址，与成员 HTTP 入口相同；扫描/静态 descriptor 的每个 DP 携带自身 `coord_port`，扫描多 DP 时每个云 DP 都注册探测目标（旧 descriptor 或按需 scoped descriptor 回退顶层 `coord_port` 到 DP0/选中 DP）；成员 HTTP 使用顶层 `coord_addr == dp.addr`，扫描对应 DP0、按需对应选中 DP；ZMQ/UCX 目标始终保持 `dp.addr`，`source_ip` 只绑定本地源地址。
- scoped descriptor：`cloud_dp_size` 缺省时保留扫描全量连续 DP 校验；显式为 D 时允许只含 DP j 的稀疏列表；按 `endpoint.dp_idx` 取 DP1 不越界；Host/ZMQ 握手使用 D 而不是 1；`PREPARE(dp_indices=[j])` 由 DP j 本地接受，非法 idx/重复 DP/错误 revision 拒绝；release 只等该 DP released；DRAINING/fencing 和每 DP 独立 boot。
- 连接池：按 `(cloud, dp)` 需求合并；READY 命中；CONNECTING 占位；`OrderedDict` LRU；pin/reservation 不驱逐且可跨线程释放；固定上限严格生效；FIFO 容量等待；容量、drain/release、建链共享同一绝对期限，超时后后台操作继续。
- 云 incarnation/session 变化：同 key descriptor 改变时释放并重建旧连接；descriptor 不变但云拒绝旧 PREPARE session 时，只停止并释放对应 link slot 的旧链，下一次请求重新 PREPARE；CONNECTING 期间撤销会释放旧 view，迟到的旧 session 通知不影响 replacement；旧 session 已被云撤销时仍能完成本地恢复，其他 RELEASE 错误不被吞掉；建链失败仍回滚槽位。
- 多 DP 设备元数据：原生 EngineCore 已把设备切为当前 DP 的 TP 子集时，身份解析只选择当前全局 `data_parallel_index`；DP1 输入 `[4,5,6,7]` 不再按 `[4,8)` 二次切分。
- 多 DP 握手与 scoped 查找：模拟握手把原生 `data_parallel_size` 重置为 1 后，DP1 仍保留 resolved `cloud_dp_size=2` 且只声明自己的 dp_idx；真实 control-plane factory 断言 DP1 使用 `dp_size=2` 和自身 ctrl_port；`local_dp(0)` 对 DP1 Engine 明确拒绝；Host 初始化断言 DP1 绑定自己的 `dp.addr:data_port`，不发生单元素列表越界。
- GPU 边动态 Host：真实 Worker 方法委托公共 Host build/wait/remove，build 成功后 reset comm service，remove 后 abort connection；无数据面 IO 时 remove 安全返回。
- 驱逐生命周期：非 abort drain 先摘路由、等在途空闲；drain 超时强制 abort；本地释放成功后槽位释放；远端 DOWN 丢失时本地视图仍完成释放且请求可重试；池失败回滚和同 session 重试；同云其他 DP 链接不受影响。
- 请求路径：零链接入口 gate 放行到网关；缓存 silent 路由也不阻挡按需激活和 incarnation 重建，扫描/静态 gate 行为不变；启动消息校验云名/dp；ensure_link 等待成功后续准入；preferred 精确匹配不回退；激活超时清理 gateway drain；ensure_link 后 pin 防竞态；activate 失败只返回一次带原始原因的 retryable `cloud_unavailable`，不走空 abort，也不进入 admission。
- HTTP 路由与监听：按需 PREPARE/STATUS/RELEASE 全部只访问选中 DP，mock 断言不调用 `/discovery`、`/descriptor` 或 DP0；每个 DP 的本地路由只操作自身 session；扫描仍由 DP0 返回全云 descriptor 并处理全量 PREPARE。不同具体 IP 使用两个 app/socket 和相同数值端口，同一具体 IP 合并为一个 app/socket；动态成员 wildcard `listen_host` fail-fast。
- 回归：现有 `test_dynamic_membership*.py`、扫描预建模式、静态/动态拓扑测试全部保持通过。

### 12.2 真实/集成验证（目标环境）

1. 单云多 DP、只连一个 DP：边不配置 `discovery`，网关选中云 X DP1，首个请求直接访问 DP1 的 PREPARE 并建立 `(X, 1)` 链接；确认不调用 DP0、不获取其他 DP 信息，Host/ZMQ 上只有 1 条连接。
2. 同云双 DP：网关先后选 DP0、DP1，固定上限足够时两条本地 session 并存、互不影响；释放 DP0 不影响 DP1，STATUS/RELEASE 分别访问各自 DP。
3. 上限驱逐与云端容量：构造超过 32 条不同 DP 连接的网关选路，验证最久未使用连接摘路由、drain、release（远端 DOWN）后新连接才建链，任一时刻边端连接数不超固定上限；单元测试可用构造注入的小上限覆盖完整 LRU 场景。另在同一云 DP 构造 64 条活动 session，验证第 65 条返回 `CAPACITY_EXCEEDED`、DRAINING 仍占名额且 DOWN 后允许新 session；其他 DP 的独立容量不受影响。
4. 容量满且老连接有在途长请求：验证新请求等待、TTFT 上限、固定 drain 超时后强制 abort 老请求的后果；测量失败率与老请求取消语义；同时记录是否触发云 30s admission 超时。
5. 网关抖动/亲和：网关连续切换不同 DP/云时统计建链、驱逐、请求等待与失败；验证生产网关约束/两阶段选择接入前后的差异。
6. 建链失败（关闭 DP、能力不一致、membership 非法、coord 不可达）：首个请求 retryable 失败，无半链残留，冷却后恢复。
7. 云重启/边重启/网关重选：验证 boot/session fencing、旧 session DRAINING、重连与重建。云重启必须实际执行两次以上；旧 HELLO 被新云拒绝且旧路由已被 heartbeat 标记 silent 后，边仍须把下一次请求送到 gateway activation/`ensure_link`，作废同 key descriptor、释放旧 incarnation 并重新 PREPARE，该次或其后一次请求恢复服务且无需重启边。记录 gateway POST、`runtime link built` 计数和客户端结果，排除请求在激活前被 503 拦截的假恢复。
8. 长稳：连续 100+ 次切换云/DP、驱逐重建、同云多 DP 并发，检查 UCX token/IO、ZMQ identity、MQ、stager、Host `_ALLOCATED_MB` 和内存无泄漏；记录首请求等待延迟、建链耗时、驱逐耗时、pool full 次数和 P99。
9. 扫描模式自动名称：边云均省略 `name`、保留现有显式 `dp`，重启后名称不变，同实例多个 DP 的名称相同且 `dp_idx` 不同；同名冲突被网关/边隔离，原扫描全 DP 预建行为不变。
10. 单机按需无 `name/dp`：从原生 DP 元数据启动边云，逐 DP 检查实际 `ctrl/coord/data` 监听符合公式；配置完整的本地 CLI coord 映射后只改变 coord 监听；检查成员 HTTP 与 prefix/gateway HTTP 分别绑定 `dp.addr` 和 `listen_host` 的同一数值端口；网关选择其中一个 DP 后仍只建立该 DP 链接。另以显式 DP 的扫描云开启 gateway，确认 DP0 仍提供全云 discovery/descriptor、收齐全云 DP ready 后可扫描预建。
11. 跨机按需无 `dp`：至少两台机器、多个 DP，所有节点显式配置统一 `name`，各自配置本机 `VLLM_HOST_IP` 和 `coordination.listen_host`。验证各 DP 独立 ready 后返回不同 `dp_addr/coord_port/ctrl_port/data_port/boot_id`，但外层 `cloud_id` 与 membership 的 `cloud_dp_size/config_revision/capability_digest` 一致，特别确认不同 `listen_host` 不改变共享版本；边构造 descriptor 时派生各自 `coord_addr=dp_addr`；选择 DP j 时边只访问 DP j，不发生 DP0 HTTP 调用，也不需要等待其他 DP ready。另验证远端 DP0 且省略 name 时启动 fail-fast。
12. 自动配置故障：分别注入本地物理 rank 缺失、远端 DP0 首个物理 rank 缺失、CLI 本地 DP 缺项/重复/非本地映射、选中 DP 的 `dp.addr` 非法、成员端口无法 bind、direct 云 DP 缺少 `coord_port`、非法 dp_idx、端口交叉冲突、端口占用及网关登记端口不一致，均应启动失败或隔离该 DP，不产生错误监听或错误选路；Host/ZMQ 故障另按第 6 项检查资源回收。
13. 零链接 DP ready：某云 DP 自己 EngineCore 启动后，在没有任何边连接、其他 DP 未 ready 时即可验证其 membership 可返回；网关第一次选中该 DP 后才出现它的边云 session 和 Host/ZMQ 链接，其余 DP 仍不建链。扫描模式另行验证仍需全部云 DP ready 后才发布全云 descriptor。
14. HTTP 分监听与 direct 回归：云 `listen_host` 与 `dp.addr` 使用不同 IP 时，成员 HTTP 访问 `dp.addr:coord_port`、probe/activate 监听在 `listen_host:coord_port`；`listen_host` 与 `dp.addr` 同 IP 时合并监听，静态/动态 direct 的 probe/activate 与扫描/按需成员 HTTP 都访问对应 DP（扫描为 DP0，按需为选中 DP）的 `dp.addr:coord_port`，ZMQ/Host UCX 仍访问同一 DP 的 `dp.addr`；再覆盖动态成员 wildcard `listen_host` 启动失败、direct-only wildcard 监听，并验证 `source_ip` 只用于边侧本地源地址绑定。
15. 跨机 CLI coord 覆盖：两台机器分别管理全局 DP0/1 和 DP2/3，各自启动脚本只传本机全局 DP 的 `--lwd-coord-ports`；逐 DP 验证最终监听和 membership 使用显式值，另一台机器的同数值端口不冲突，网关按 `(cloud_name, dp_idx)` 核对并访问正确入口。再让其中一个网关登记值故意不一致，验证只隔离该 DP，不影响其他 DP。
16. 单机与跨机多 DP：单机 DP2/TP4 按 5.3 示例启动，确认 DP0/DP1 分别持有 `[0,4)`、`[4,8)` 设备且 Worker 全部 ready；两个 EngineCore 都完成 assemble，业务 API 达到 Application startup complete 并实际监听，不能再以控制面 `dp_size=2` 或没有 Traceback 代替服务就绪。网关分别路由 DP0/DP1，逐 DP 验证独立 gateway/member 入口、PREPARE、Host/ZMQ 建链和真实推理。跨机按 5.3 的原生 internal/headless 示例完成同样验收：DP0 检查业务 API startup，DP1 检查 headless EngineCore ready 和自身协调 HTTP 入口，并验证两个不同 `listen_host` 返回相同共享版本。不得用单机多 DP 或单 DP 成功替代跨机验收。
17. GPU 边与错误响应：在真实 CUDA/UCX 边执行首请求 build/wait、复用和 remove，确认不再出现未实现 RPC；分别关闭网关、注入网关上游 500、停止云进程，确认客户端收到明确错误响应及原始原因，而不是 HTTP 200 空内容和 `finish_reason=abort`。
18. 网关地址与 UCX 运维：网关业务上游分别使用 `listen_host:coord_port`、`dp.addr:coord_port` 和云原生业务端口，只接受第一种成功；边云 MTU 与 `UCX_MAX_RNDV_LANES` 对齐后复测长上下文和高吞吐。容器重启前后检查孤儿进程、HBM 回落和旧连接清理。

## 13. 备选方案与取舍

1. **整云原子建链（初稿方案）**：一个云链接包含全部 DP，协议改动最小，适合实验室/小 DP 数。但现网会连接每个云的每个 DP，与“单 DP 够用”的目标冲突；本设计改为按 DP 建链，扫描模式仍保留整云全 DP 行为。
2. **保留扫描，仅按网关选云后懒建链**：边仍配置 `cloud_cidrs`，收到云名后懒扫描定位地址。不改云启动消息，但保留扫描延迟和 CIDR 配置；作为不改云代码退路，不选。
3. **用配置文件维护云名→coord 清单**：无需云改动，但新增云需同步边配置，本质是新目录；不采用。
4. **驱逐时直接 abort 老链**：最简单；但切换上限时会打断健康请求。采用“先优雅 drain、超时再 abort”，改动仅在释放模式参数。
5. **按云而非按 DP 驱逐**：需要云级原子约束；本设计只按单 DP 驱逐，避免“一个 DP 忙拖垮整云其他连接”。
6. **引入独立 Coordinator/全局缓存**：不符合最小化改动要求，也会把选云事实从网关拿走；不采用。
7. **网关两阶段选择/约束选路**：比单流多一次轻量网关调用，但能从根本上避免“先让云保存请求、再发现边没容量”的浪费和 TTFT 不可控；作为生产网关的必要/推荐能力，单流作为兼容退路。
8. **把上限做成 YAML 配置**：部署人员目前没有可靠依据选择它，配置错误还可能造成内存超限或过度驱逐；首版固定为代码常量，待真机数据证明需要按部署区分时再评估是否开放。
9. **IP+PID 生成实例名**：实现最简单、当次启动唯一，但重启改名会破坏网关身份、prefix 亲和和观测；本地管理 DP0 时采用 IP+DP0 第一个物理 rank，远端 DP0 使用显式统一名称，并把设备复用/IP 漂移列为部署约束。
10. **每 DP 独立 name**：会让 descriptor、网关 `(cloud_id, engine_index)`、`LwdConnectionKey` 和路由身份全部改形；现有实例级 `name + dp_idx` 已足够，保持协议不变。
11. **由 DP0 聚合全量 DP 再返回给边**：与非扫描模式的职责不符。每个 DP 本来就能生成自己的地址和推导端口，聚合会额外引入 DP0 可用性依赖、全量 ready 屏障、bootstrap 接口和跨机快照一致性工作；网关已选中具体 DP 时，由该 DP 直接返回自身 scoped descriptor 更简单。
12. **由原生 launcher 下发全量 DP 清单或 DP0 物理 rank**：也能让所有跨机进程自动命名，但要求 launcher 额外汇集身份元数据，超出了单 DP 建链的需要；当前只读取本地 DP 元数据、总 DP 数和 DP0 地址，远端 DP0 通过显式统一 name 解决。
13. **按 dp_idx 顺序分配端口**：端口更紧凑，但不能直接对应物理设备，实例重排后监听容易变化；按用户指定的物理 rank 生成，可预测且便于防火墙规划，代价是需要处理区间交叉冲突。
14. **coord 复用 ctrl/data 端口**：需要让 HTTP 与 ZMQ/UCX 共用 listener 或做协议多路复用，改动大且双网段 bind 语义不同；保留独立 coord_port。复用另一个现有 HTTP 服务可作为未来端口整合方案，但不属于本次最小改动。
15. **无 dp 时用 data_parallel_master_ip 生成所有地址**：该地址只代表 DP0 原生 rendezvous，多机时会生成错误 descriptor，双网段时也不能代表 probe/activate 的监听地址；各 DP addr 使用本节点 VLLM_HOST_IP，成员 HTTP 与 probe/activate 按 5.5 分流。
16. **复用原生 CLI 端口作为 coord_port**：`--port` 已绑定业务 API，multi-port external-LB 下也只是子业务服务端口；`--data-parallel-rpc-port` 已绑定 DP Engine 握手且要求各节点一致；master/supervisor 端口也各有明确语义。复用会产生端口冲突和语义耦合，因此新增 LWD 专用 CLI 参数。
17. **每 DP 重复一次单值 CLI，或省略 dp_idx 仅用顺序端口列表**：前者让多 DP 启动命令重复冗长，后者在跨机和非连续全局 dp_idx 时容易错位。采用单条逗号分隔的 `dp_idx:port` 映射，启动命令管理哪些全局 DP 就在这一条中显式写哪些，兼顾书写简洁和失败定位。

## 14. 工作量与风险简述

- 主要新增代码是 `lwd_connection_pool.py`（按 DP 的需求/LRU/pin/固定槽位/统一 deadline）、`lwd_on_demand.py`（单 DP 生命周期）、`lwd_identity.py`（云名/本地 DP/端口派生）和启动消息 `cloud_membership`。模式选择不新增 YAML 配置块，只为非扫描云 coord 增加单条 CLI 覆盖项；配置解析分为原始拓扑/CLI 与运行期 resolved snapshot 两阶段。
- 单机和跨机无 DP 都不增加 bootstrap 接口或 DP0 HTTP 依赖。每个 DP 只解析和发布自身 scoped descriptor；原生元数据提供本地设备映射、总 DP 数和 DP0 地址，自动命名仅在本地管理 DP0 时可用，其他进程显式使用统一 name，不修改 launcher，也不要求汇集全量 DP 端点。
- 协议层改动集中在 `lwd_protocol.py` 的可选 `cloud_dp_size`/稀疏单 DP 描述、`lwd_http.py` 的每 DP 公开会话路由、`lwd_sessions.py` 的本地单 DP 校验，以及边侧 driver/runtime 的按链接缓存和按 `dp_idx` 查端点。PREPARE/STATUS/RELEASE 的 HTTP 路径和字段复用现有协议；扫描模式通过既有回归保持兼容。
- 主要风险点：网关容量满时选新云导致的 TTFT/驱逐抖动（需要第 8.2 节网关能力，边端只能有界等待/失败）；自动名称冲突与远端 DP0 物理 rank 不可得；自动端口交叉冲突；CLI 全局 dp_idx 映射错位及云/网关端口配置漂移；scoped descriptor 的全局 DP 数和 revision 语义；ensure_link 与准入之间的 pin 竞态；建链失败和驱逐时 Host/D2H 资源安全回收；每 DP 本地 session/fencing 的正确性；单 DP 重连与云侧 DRAINING 的竞态；首请求等待 + 建链 + 云 30 秒 admission 的预算。
- 后续验收顺序：先完成网关约束/两阶段选择接口对接，再在真实 NPU/UCX 环境执行第 12.2 节的单 DP、双网段、故障注入、驱逐重建和长稳验证；真实结果通过前不将轻量测试等同于生产验收。
