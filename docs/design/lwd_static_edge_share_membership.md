# 静态 edge_share 的计划成员化设计

> **评审请求**：批准在「静态 `edge_share` + Host `in_process`」部署上引入**静态计划 + 动态成员生命周期**混合模式：保留当前 main 的 YAML、`instance_id`、共享边 Engine、`client_index` 和外部数值身份，同时获得独立拉起、动态探测建链、失联删链、删除中间 pair 和 ID 复用。计划模式要求云侧 coordination 已启用，且每个云 DP 已有 `coord_port`，复用现有 coordination HTTP server。
> **改动面**：配置/拓扑更新、边云 Engine、动态成员适配、前端 attach、计划 watcher、测试与文档；预计 12–18 个文件、约 +900/−300 行，实施时再拆分。
> **主要风险**：静态 heartbeat 与动态成员两套生命周期重复拆链；成员别名与数值连接 ID 错配；云侧 coordination 必须启用且每个 DP 有 `coord_port` 才能提供成员入口，边云需要按顺序升级。
> **怎么验**：配置与更新规则单测、loopback 成员/故障注入、目标环境 2e2c 实机验证；详见第 4 节。
> **未决**：0 项。
>
> 已确认：YAML 以当前 main schema 为准、不恢复 `deployment.mode`；范围限定 Host `in_process`（HCCL/device、sidecar 走旧路径）；外部保持数值身份、仅成员协议使用内部别名；删除后的 edge/cloud ID 允许复用，且必须在删除 revision 被接受后，才能由后续 revision 复用同一 ID；云侧 coordination 必须启用并复用现有 HTTP server，任一 cloud DP 缺 `coord_port` 时直接报错。
>
> 状态：已实现（源码与轻量单测），待目标环境实机验证 | 基线：`vllm-data-comm/main@6fa7bf7948`

## 1 背景

### 1.1 当前静态 edge_share 的契约

本文的「静态模式」指未启用 `deployment.dynamic_membership` 且 YAML 含完整 `edges[]/clouds[]/instance_links` 清单的配置形态；不是设备（HCCL）或 `mode` 字段的别称。

静态 `edge_share` 已有以下约束：

- **一份共享 YAML、一个启动 `instance_id`**：静态入口要求 `instance_id`，每个进程从同一份清单选自己的实例（`vllm/config/lwd/entry.py:51-59`）。所有边、云实例共用这份清单，启动命令保留 `instance_id`。
- **共享边 Engine**：`engine_primary("edge", ...)` 在静态 `edge_share` 下始终返回 edge 0；edge 0 的 `LwdConfig.connections` 拥有全部逻辑边到云的连接（`vllm/config/lwd/entry.py:97-105`，`vllm/config/lwd/topology.py:678-695`）。
- **显式一对一 link**：edge 数等于 cloud 数，`instance_links` 必须一一对应（`vllm/config/lwd/topology.py:1135-1157`）；静态 ID 目前从 0 连续（`vllm/config/lwd/topology.py:714-726`），实例计数必须与清单长度相同（`vllm/config/lwd/topology.py:740-746`）。
- **前端按 `client_index` 路由**：共享边 Engine 的请求逻辑边身份就是前端 attach 的 `client_index`（`vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py:303-310`）。

### 1.2 当前运行期限制

1. **边 0 不能独立拉起。** 静态边 Engine 装配时等待全部云的握手和调度参数（`vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py:259-287`）。`wait_until_ready()` 对静态部署的「零 accept」按部署错误处理（`vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py:846-874`）；只有动态名称部署会在零握手时快速返回。
2. **运行期更新只加不减。** `diff_topology()` 明确以启动拓扑为基线、拒绝任何实例或 link 删除（`vllm/config/lwd/topology.py:1359-1477`，尤其是 `:1411-1447`）；它只应用新增连接（`:1451-1462`）。增加 pair 的原扩容能力可以工作，但失联后的配置无法从 YAML 清理。
3. **失联处理不能收口到计划。** 静态边 Engine 的 heartbeat 在判定云静默时可以拆数据面（`vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py:228-232`），但连接仍在计划内，YAML 又不能删除它；因此没有「链路已经死了，现在可以安全删除这一对」的状态边界。
4. **稀疏前端槽位没有闭合。** `resolve_attach_plan()` 用计划中的 edge 数量作为 frontend 计划，`expected_attaches` 也是数量（`vllm/entrypoints/openai/lwd/frontend_attach.py:172-214`，`:833-870`）。如果删除中间 edge，留下 `{0,2}`，数量语义与 `client_index` 槽位语义不再等价。
5. **输入兼容性事实。** 按已确认的决策，YAML 以当前 main schema 为准，不恢复已删除的 `deployment.mode`；示例中的 `mode: 0` 需由部署文件去掉。示例的 cloud 1 还省略了 `data_port`/`coord_port`；当前 Host 校验要求每个 cloud DP 有 `data_port`（`vllm/config/lwd/topology.py:866-878`），计划成员化还要求云侧 coordination 已启用且每个 cloud DP 有 `coord_port`（见 3.1.2）。不满足时 Host `in_process` 的静态 `edge_share` 会在启动校验时直接报错；本设计假设示例在实际文件中补齐这些字段。

### 1.3 当前 main 已具备的动态成员能力

动态成员设施已经能够表达「探测—准备—就绪—失联—释放」：

- 边侧发现服务按有界的云候选目标获取 CloudDescriptor，并驱动 PREPARE/READY/RELEASE（`vllm/v1/lwd_control/lwd_dynamic_membership/lwd_discovery.py:40-237`）。
- 每条边通过 `LwdEdgeConnectionDriver` 管理云侧预建和释放，通过云侧 `LwdCloudMembershipRuntime` 管理会话和 peer liveness（`.../lwd_edge_driver.py:114-227`，`.../lwd_cloud_runtime.py:60-93`）。
- 云侧 coordination server 可以为 DP0 生成描述、挂载 descriptor/PREPARE 路由并回报会话状态（`vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_control.py:730-765`，`:768-899`）。
- 但这条路径目前由 `deployment.dynamic_membership` 显式开启，并且使用名称身份；静态 `edge_share` 不使用它（`lwd_edge_engine.py:310-313`、`lwd_cloud_engine.py:247-262`、`lwd_cloud_control.py:730-765`）。

### 1.4 为什么现在做

目标行为已在动态 `edge_share` 2e2c 场景上做过实机验证；但静态部署的配置约定必须继续成立：多实例共用一份 YAML、启动命令保留 `instance_id`、共享边 Engine 与 `client_index` 不能改。因此需要把动态成员的**生命周期机制**接到静态计划和共享 Engine 上，而不是把静态部署改成动态 YAML/名称身份。本设计以当前 main 为基线独立实现，不 cherry-pick `edge_share_dynamic` 分支提交。

## 2 目标

### 2.1 一句话目标

静态 `edge_share` 从「启动时一次性把完整拓扑全部拉起，计划只增不减」变为「完整 YAML 仍是唯一计划源，但每条 pair 按动态成员机制异步拉起、失联后拆链，计划只允许在链路已死时删除该 pair；保留原有扩容，并允许删除后复用 edge/cloud ID」。

### 2.2 可验收判据

| 判据 | 验收方式 |
| --- | --- |
| **G1 配置与入口不变** | 沿用当前 main 的静态 `edge_share` schema（不恢复 `deployment.mode`）；不新增必填字段；多实例仍读同一份 YAML；启动命令仍带 `instance_id`；外部 API/gateway 的数值 cloud/edge 身份和 `client_index` 语义不变。 |
| **G2 实例独立拉起** | 边 0 在 0 朵云在线时完成 Engine 装配并进入服务状态，请求对未就绪 pair fail-closed 而不是启动失败；任一云在 0 条边在线时也能完成自身启动；后启动的云/边能自动加入。 |
| **G3 复用动态成员生命周期** | pair 通过显式静态目标获取 descriptor、PREPARE、建链、READY、RELEASE；不以 CIDR 扫描发现未知云；失联后由该生命周期删链；删除后重复探测不会重建。云侧 coordination 必须启用；每个云 DP 有 `coord_port`，成员入口复用现有 coordination HTTP server。 |
| **G4 计划更新** | 尾部整对新增的原扩容继续工作；任意非 edge 0 的 pair 在链路已死后可从 YAML 删除，包括 `{0,1,2}` 删除 1 后成为 `{0,2}`；新增 pair 可使用当前未占用的任意 edge/cloud ID，包括由先前已接受 revision 删除后释放的 ID；同一 revision 可同时删除和新增不同 pair，但复用的 ID 必须先由更早的 revision 释放；现存实例和 link 不可修改；全局配置冻结；计数随清单。 |
| **G5 稀疏前端槽位** | 计划为 `{0,2}` 时前端 barrier 等待计划索引集合而非数量；容量仍为 8；spare 槽位前端可 attach 但不满足计划槽位的 barrier；新 pair 的前端可在主边已启动后 attach。 |

### 2.3 非目标

- 不采用动态 `edge_share` 的独立云 YAML 布局，不删除 `instance_id`，不改成名称作为外部身份。理由：直接违反本需求的 YAML/启动命令约束，并会影响 gateway 和存量部署。
- 不恢复 `deployment.mode`；按当前 main 的 schema。理由：已确认以当前 main 为准。
- 不改静态 `lwd_cluster`、HCCL/device、Host `sidecar` 的行为。理由：动态成员目前只支持 Host `in_process`；HCCL 与 sidecar 需要独立设计。
- 不改 gateway 选云、prefix 选择、usage、云间发现或云注册流程。理由：这些是本方案外的独立运维面。
- 不允许删除 edge 0 pair，不允许修改既有 edge/cloud 实例，不允许运行期增删 DP。理由：共享 Engine 以 edge 0 为主；实例修改会破坏已建立的连接和身份。
- 不把 `edge_share_dynamic` 分支的实现提交合并进来。理由：该分支包含另一套未合并的动态 edge_share 方案，与当前需求提供的静态配置语义不同。
- 不在本需求中新增成员身份认证。理由：动态成员当前也没有完成认证主体绑定；这会扩大安全评审范围，需单独立项。

### 2.4 需求对照

| 用户要求 | 对应设计 |
| --- | --- |
| 1、共用同一 YAML，保留 `instance_id` | G1，D1/D2（不新增字段；计划源仍是完整清单） |
| 2、多实例独立拉起 | G2，D3（边 0 不等待云握手；云侧 descriptor 自检后开放） |
| 3、复用动态探测建链/失联删链 | G3，D2/D3（动态成员 HTTP 与驱动复用，数值身份适配） |
| 4、失联后删除 pair，包含中间 pair | G4，D4（计划更新契约和运行态删除条件） |
| 5、保留原扩容，并允许删后复用 ID | G4，D4（整对新增仍走计划更新；ID 复用见 D4） |

## 3 设计

### 3.1 总体方案

新增一个**静态计划成员化运行时**，只在静态 `edge_share` 且满足下述范围的部署上启用。它不增加新的 YAML 字段，而是把同一份静态清单解析成运行期计划：

- **静态计划**仍回答「谁和谁相连、端点在哪里」；
- **动态成员**回答「这对 pair 当前能否连、是否 READY、何时删除」；
- **静态 Engine/控制面/数据面**继续回答「真实请求如何用数值连接 ID 执行」。

```mermaid
sequenceDiagram
    participant Y as 共享静态 YAML
    participant P as edge 0 计划运行时
    participant E as 共享边 Engine（数值 ID）
    participant C as 静态云 Engine（数值 ID）
    participant M as 云成员入口（descriptor/PREPARE）
    Y->>P: 当前 pair 集合（edge_id, cloud_id）
    P->>M: 显式目标 GET descriptor
    P->>M: PREPARE（内部别名）
    M->>C: 别名映射为数值 pair，建立成员会话
    P->>E: 构建数值数据面连接 + 打开静态控制面 link
    E->>C: 静态数值握手 / 调度参数
    P->>M: 全 DP 就绪后上报 READY
    P->>E: 将数值连接加入可服务路由
```

云侧仍是静态 `edge_share` 的独立云 Engine：它只依赖自身实例和完整清单即可启动，不需要边在线；在计划模式下额外提供动态成员的 descriptor/PREPARE 入口和会话记录。边 0 是唯一拥有计划运行时的边进程；其他边继续只是 attach 前端。

#### 3.1.1 启用条件与生命周期归属

计划成员化自动适用于：

1. `deployment.dynamic_membership` 未启用，`scene=edge_share`；
2. `data_plane_comm=host` 且 `data_plane_host.deployment=in_process`；
3. 当前清单中**每个云实例**的 `coordination.enabled` 为 true；
4. 当前清单中**每个云实例的每个 DP** 都有已配置的 `coord_port`。

云侧 coordination 必须启用，成员入口复用现有 coordination HTTP server，不新增最小成员 HTTP 服务（见 3.1.2）。边侧 coordination 不因成员化强制启用；若部署同时启用 gateway，现有 gateway 校验仍要求边云 coordination 启用。任一云实例未启用 coordination 或任一云 DP 没有 `coord_port` 时，Host `in_process` 的静态 `edge_share` 启动校验直接报错，不推导隐藏端口，也不回退旧路径。边侧不新增监听。

#### 3.1.2 云侧 coordination 必须启用

当前 main 中 `start_lwd_cloud_control_server()` 在云侧 coordination 未启用时直接返回，不创建动态成员的 descriptor/PREPARE 入口（`vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_control.py:773-777`）；而动态成员入口和会话上报依赖这个 HTTP 服务。计划模式因此复用现有 coordination HTTP server，不引入最小成员 HTTP 服务：

- **云侧 coordination 启用**：计划成员入口挂载到现有 coordination server 的每个本地 DP listener，按已有 `coord_port` 提供服务；不新增端口字段，也不创建第二套 listener。
- **任一云实例未启用 coordination 或任一云 DP 没有 `coord_port`**：Host `in_process` 的静态 `edge_share` 在启动校验时直接报错；不自动挑选端口、不假设默认端口，也不向 YAML 引入新字段。运维需启用云 coordination 并补齐现有 `coord_port` 后重启。
- 部署影响：计划模式不再改变 coordination 的 listener 数量；云侧仍需按现有 coordination 配置开放 `coord_port`。
- 边侧 coordination 不需要启用；成员协议是边到云的出站 HTTP。若部署同时启用 gateway，现有 gateway 校验仍要求边云 coordination 启用，与成员化不冲突。

### 3.2 关键决策

#### D1 计划成员化条件按运行能力自动决定，不增加 YAML 开关

- 问题：需求要求静态 YAML 不变，但行为需要切换；若增加 `dynamic_membership` 或新字段会直接破坏要求。
- 方案：按 3.1.1 的场景/Host、云 coordination 已启用和每个云 DP 的 `coord_port` 自动选择模式；成员入口复用现有 HTTP server。静态 `edge_share` 的设备面、sidecar 保持旧路径；Host `in_process` 且未启用云 coordination 或缺少 `coord_port` 的部署启动直接报错。启动日志打印实际模式及判定依据。
- 为什么可行：动态成员 HTTP 必须有 cloud 监听；`coord_port` 是现有字段，已有端口校验保证不会与 ctrl/data 冲突。条件只取决于已有配置中可由所有进程一致推导的事实，不依赖运行时猜测；不会引入新的端口字段。
- 否决的备选：新增 `deployment.plan_membership` 开关（违反 YAML 不变）；对缺少 `coord_port` 的静态部署自动另开端口（新增未配置监听和防火墙策略，风险更大）；缺少 `coord_port` 时静默回退旧路径（会让同一配置在不同进程呈现不同模式，已确认要 raise）。

#### D2 外部保持静态数值身份，仅动态成员层使用稳定的内部别名

- 问题：动态成员协议用字符串 `edge_name/cloud_name` 作为会话身份；静态 Engine、请求、gateway 和 frontend `client_index` 使用数值 ID。把两者混在一个命名空间会改变静态对外的请求与控制协议。
- 方案：
    - 为静态 pair 派生仅内部使用的稳定别名，例如 `edge-<id>`、`cloud-<id>`（前缀和格式由统一 helper 生成，不写入 YAML）。
    - 动态成员 HTTP、descriptor、PREPARE/READY/RELEASE 和云会话使用别名；成员层的边/云适配器把别名映射回静态数值 `LwdConnectionId`。
    - 静态控制面注册、调度参数、数据面帧、`client_index`、`X-Edge-Cloud-Edge-Id` 和 gateway 的 cloud/edge 身份保持数值，不因本功能改变。
    - 云成员入口只接受当前静态清单中映射到本云 link 的 edge 别名；未知别名或指向别的云的别名直接拒绝。别名由 ID 确定性派生；ID 删除后被复用，因此复用 cloud ID 的新 pair 必须由新的云进程（新 boot_id）承载，旧 pair 的成员服务/本地会话必须在删除接受时停止。
- 为什么可行：成员生命周期与业务请求路径只在「就绪/失联/释放」事件处相交；这些交点都在 adapter 层集中处理，数值连接仍由原静态 Engine 拥有。别名不进入外部 API 或 gateway。
- 否决的备选：把静态模式整体改成动态名称身份（会改动 gateway、请求 header、前端路由和静态控制面注册，并会把未合并的 `edge_share_dynamic` 方案引入本提交）；给动态成员协议增加数值身份版本（需要 fork/扩展协议，不能复用现有成员实现）。

#### D3 显式目标 + 动态成员驱动建链；动态成员是链路生命周期唯一所有者

- 问题：静态 YAML 已知道 cloud 端点，但静态握手不会做动态意图的「探测/重试/会话/失联清理」；若只保留静态 heartbeat，失联拆链和计划删除无法形成统一状态。
- 方案：
    - 边 0 为计划中的每个 pair 创建成员服务。目标来源是静态清单中的云 DP0 advertised coordination endpoint（`addr:coord_port`），不是 CIDR 扫描；复用动态成员的 descriptor、PREPARE、READY、DRAINING/DOWN 状态机和云会话运行时。
    - 计划里只有显式 target；扫描器只返回这些 target 的 descriptor。descriptor 的 `cloud_name` 必须等于该 pair 预期的内部别名，防止配置错位或连到错误云。
    - 云侧在计划模式下挂载动态成员入口：要求云侧 coordination 已启用，复用现有 HTTP server（3.1.2）。云静态 Engine 仍按完整清单持有自己的数值连接资源，成员 adapter 只把成员会话收敛到这些数值 pair。云必须全部 DP 自检完成后才允许 descriptor 成功返回。
    - 数值静态控制面仍在连接建立时参与：边 adapter 在成员 PREPARE 之后构建数值 Host 连接、打开数值控制面 link；云注册和调度参数到达后，边才向云上报 READY，随后开放调度路由。真实请求不经过 HTTP 成员路径。
    - 边端失联超过 `peer_liveness_timeout_s` 后，云侧在 retire 旧请求、向成员会话报告 peer lost 的同时丢弃该数值控制面 session；边以同一 engine session 重连时会重新触发注册并重新下发调度参数，避免旧 session 让周期性 HELLO 退化成 no-op。重登记前同步重置 in-process Worker 的 early-recv 序号与会话状态。
    - 生命周期归属只保留一个：计划模式下动态成员负责建链/失联/释放；静态 heartbeat 仍可作为**快速路由门禁**的输入，但关闭其链路拆除（`teardown_on_silent=False` 这一现有开关的同等语义）。动态成员发出 removal 后，边 adapter 才移除数值连接、路由和账本。
- 为什么可行：动态成员状态机已有 `LwdEdgeDiscovery`、`LwdEdgeConnectionDriver`、`LwdCloudMembershipRuntime` 和请求级 drain/RELEASE 路径；静态 Engine 已有 runtime connection/route 以及数值控制面资源。两侧通过 adapter 在事件边界衔接，不必把业务路径改成名称。
- 否决的备选：继续用静态「握手 + heartbeat」作为唯一生命周期（无法满足复用和服务端会话隔离，且 YAML 删除没有安全判据）；让静态 heartbeat 与动态成员同时拆链（两个 write owner，存在竞态和重复释放）。
- 待实现时细化：静态模式没有 `discovery` 块，成员探测的节奏/删除阈值不能从 YAML 读取。初版可使用与动态 `LwdDiscovery` 默认值一致的代码常量（连接超时 0.5s、扫描间隔 5s、缺失去除阈值 60s），云侧会话的 peer liveness 继续使用现有 `control_plane.peer_liveness_timeout_s`；不新增 YAML 字段。若评审要求可配置，另开配置变更。

#### D4 静态计划更新：整对新增/扩容、失联 pair 删除与 ID 复用

- 问题：当前静态 diff 以启动拓扑为基线、只增不减、ID 连续；这与「失联后删除，包含中间 pair」冲突，也不能推进基线，更无法在删除后复用 ID。
- 方案：为计划模式增加独立的静态计划校验/差异路径（拟名 `diff_edge_share_plan`），保留现有 `diff_topology` 给其他场景。新路径使用运行中的计划作为基线：
    - 顶层除 `edges[]/clouds[]/instance_links` 和 `deployment.edges_num/clouds_num` 外的块冻结；`deployment` 其余字段、`feature_ctrl`、`gateway`、`qos`、`control_plane`、`observability` 不可改。
    - 存活的 edge/cloud 实例保持字节相同；存活 link 不变；一对一 link 完整性继续成立。`edges_num/clouds_num` 必须与新清单长度一致（允许随着 add/remove 更新）。
    - **新增**以整对 pair 为单位；新 edge/cloud ID 可以是当前清单中任何未占用的 ID，包括此前已接受 revision 删除后释放的 ID；edge ID 仍受 D5 的 8 槽前端容量约束。不再要求 ID 连续、大于当前最大值或只在尾部追加。原有尾部整对扩容仍可作为新增方式保留。新增 pair 的两个端点必须都是新增的，不得跨接既有实例（一对一）。**同一 revision 不能删除并复用同一 ID**：复用必须发生在更早 revision 已接受删除之后，否则在差异上就是既有实例被修改。
    - **删除**允许删除任何非 edge 0 pair，包括中间 pair。删除条件是该 pair 当前**没有运行态链路**：无 READY/DRAINING 成员会话、无数值连接/服务路由、无 preconnect/prepare 命令、无 pending/releasing/release retry。定期的缺失 target 探测不算运行态 link，计划更新会停止该 target；frontend/client 注册不算 pair 存活。
    - 被删除 pair 的 edge 与 cloud 条目及对应 link 一起删除；edge 0 pair 固定不可删。一个 revision 中只要有一个被删 pair 仍存活或仍有 pending 状态，整份 revision 拒绝，旧计划继续服务。
    - ID 复用的运行期约束：复用 cloud ID 的新 pair 必须由新的云进程（新 boot_id）承载，旧 pair 的成员服务/本地会话必须在删除接受时停止；复用 edge ID 且该 `client_index` 上仍有旧 frontend 时，旧 frontend 会继续服务新 pair（见 D5），如需新前端应先停止旧进程。
    - 接受删除时不额外发送 RELEASE：链路已经由成员生命周期释放；计划更新只清理计划和探测 target。被删 pair 上的旧前端请求直接 fail-closed。
    - **revision 的含义**：这里指计划 watcher 处理的一次 YAML 文件版本，不是 git commit，也不是进程重启。例如：R0 为 `edges {0,1}`、`clouds {0,1}`、links `0-0`/`1-1` 的已接受计划；R1 删除 pair(1,1)，得到 `edges {0}`、`clouds {0}`；R2 再加入新的 pair(1,1)，复用已释放的 ID。若从 R0 一次改到“同 ID 的新 pair 1”，在当前规则下会显示为 edge 1/cloud 1 被修改，因此被拒。R1 和 R2 可以连续做原子文件替换，不需要重启边 0。
    - 解析/规则/运行态校验失败的版本不自动重试；运维重新提交新版本（mtime 变化）才重试。计划基线只在接受后前进。
- 为什么可行：共享边 Engine 本来维护 runtime connection 和 route 集合；成员服务能给出每个 pair 的明确状态。一对一语义使「删除 pair」等价于删除一个 edge、一个 cloud 和一条 link，不会产生其他 link 的级联。计划差异以当前已接受计划为基线，删除接受后 ID 即进入可复用集合，新增只校验当前占用和配对关系，不需要额外的高水位。
- 否决的备选：继续以启动拓扑为基线、仅新增（无法删除）；允许删除存活 pair 并立即强制排水（需要在途请求排空、cloud 会话收回与前端通知，超出本次「已失联后清理」范围）；允许同一 revision 删除并重加同一 ID（会把既有实例修改与删除/新增混在同一个差异里，削弱实例不可变和会话 fencing）；继续禁止 ID 复用（不满足已确认的复用要求）。

#### D5 前端 barrier 从「数量」改为「计划索引集合」

- 问题：删除中间 edge 后，计划可以是非连续的 `{0,2}`；当前 `expected_attaches = plan.client_count - 1` 只等数量，且会受 spare 槽位注册影响。`client_count` 与计划数量混合，稀疏时无法判断该等哪个槽位。
- 方案：`FrontendAttachPlan` 增加计划远端索引集合（非 edge 0 的计划 edge ID），主边启动 barrier 等待这些索引；注册容量仍为 `LWD_API_MAX_FRONTENDS`（8），spare 槽位仍可 attach 但不满足计划槽位。实际释放/使用的 `client_index` 继续是静态 edge ID。frontend digest 已排除实例清单和计数，继续作为跨计划更新与跨 frontend 版本的 attach 对账。
- edge ID 被删除后再次使用时，仍附着在同一 `client_index` 的旧 frontend 会继续服务新 pair；本设计不为旧 frontend 增加单独的存活 fence。若要求换代，运维先停止旧 frontend 再启动新进程。
- 为什么可行：host 主边已经预留并 pre-seed 整个 8 槽容量（`frontend_attach.py:1017-1038`，`:1067-1095`），注册协议和确定性端口无需改写；只需要改变 startup barrier 的等待集合和计划视图。
- 计划 edge ID 仍必须落在该 8 槽前端带（`0..7`）；`edge-8` 及以上没有可绑定的确定性前端 IO 端口，因此配置校验会直接拒绝。
- 否决的备选：仍等待 `client_count - 1` 个 attach（稀疏计划会错判，spare 槽位可能填满等待条件）；等待全部 8 个槽位（会阻塞在没有 frontend 的槽位和尚未扩容的部署上）。

### 3.3 接口、配置与协议变化

| 位置 | 现状 | 计划模式变化 | 兼容性 |
| --- | --- | --- | --- |
| 静态 YAML | 完整 inventory、连续 ID、计数固定 | 当前 main schema 不变（不恢复 `mode`）；计划模式允许稀疏和复用 ID；计数随清单 | 只有 D1 条件成立的部署进入新模式；其余保持旧路径 |
| 静态入口 | `path/role/instance_id` | 不变 | 不变 |
| 边计划生成 | 启动时 `LwdConfig.connections` 预生成并等待握手 | 计划模式下 Engine 以空活跃连接集启动，计划运行时为每个 pair 生成内部别名与 target；运行期按 READY 打开数值连接 | 外部数值身份不变 |
| 云侧 coordination / 端口 | coordination 未启用时不启动 coordinator HTTP | 计划模式要求云侧 coordination 已启用，复用现有 server；每个 cloud DP 必须有 `coord_port` | 云实例未启用 coordination 或任一 cloud DP 无 `coord_port` 时 Host `in_process` 启动校验报错 |
| 云成员入口 | 只有 dynamic 模式挂载 | 计划模式下挂载 descriptor/PREPARE/READY/RELEASE 到现有 coordination server | 新云保留静态控制面，仍可接待旧静态边；新边连旧云会无成员入口，需按顺序升级 |
| 成员身份 | dynamic 名称；静态数值 | alias 只存在于成员 HTTP/会话；adapter 映射到数值连接 | 外部 API、gateway、`client_index`、控制面/数据面帧不变 |
| 计划更新 | `diff_topology` 启动基线、只增 | 计划模式使用独立 validator；基线前进；可删除失联 pair；后续 revision 可复用释放的 ID | 其他场景的 `diff_topology` 不变 |
| 前端 attach | 按数量等待 | 按计划索引集合等待；容量仍 8；复用 ID 上的旧 frontend 继续绑定同一槽位 | attach 协议和端口规则不变；稀疏计划使用新的验证路径 |
| 时间参数 | 无 discovery YAML | 计划模式使用与动态默认值一致的代码常量；不新增字段 | 后续如需调参另做配置设计 |

### 3.4 失败路径与降级

| 场景 | 系统行为 |
| --- | --- |
| 边 0 启动时没有云在线 | Engine 正常装配，plan runtime 建立 target 并持续探测；API/前端 serve 启动；未就绪 pair 的请求 fail-closed，不重试建链在请求热路径完成 |
| 云启动时没有边在线 | 云侧本服务 DP 自检完成后开放 descriptor/PREPARE；无需边先在线 |
| 云比边晚启动 | 边持续以显式 target 探测；descriptor 成功后 PREPARE/建链/READY；不影响其他已就绪 pair |
| 云的某个 DP 未就绪 | descriptor 不得宣告整云 ready；成员层不会开放该云的所有 DP 路由 |
| 云在 READY 后消失 | 动态成员标记/释放 pair，边移除数值连接、路由和账本；静态 heartbeat 只参与快速 fail-closed 门禁，不重复拆除；计划中该 pair 变为可删除 |
| 云在失联后恢复但 YAML 尚未删除 | 成员探测可重新建链；在重新 READY 前删除该 pair 会被拒绝（运行态又存在 link） |
| 删除请求遇到存活/待建/释放中的 pair | 整份计划更新拒绝，保留原计划，继续服务；不改变云/边正在进行的操作 |
| 计划新增一个尚未启动的云/前端 | 计划接受并加入 target；在云就绪前该 pair 无路由，其他 pair 不受影响；对应前端可在主边启动后 attach |
| 计划文件损坏、违反 shape、引用未知 pair、计数不符 | 拒绝并可诊断日志；保留旧计划；同一文件版本不自动重试 |
| 边 0 重启 | 从当前 YAML 重建计划；已删除 pair 的历史不在进程外持久化，其 ID 在重启后可重新使用；云/前端重新按现有协议接入 |
| descriptor 指向错误云/别名不符 | 成员层拒绝该 descriptor，不建链并告警；不使用错误云 |
| 云或边版本不支持成员入口 | 新边无法通过成员入口建链；需先升级云，再升级边。新云保留旧静态入口；升级顺序与回退条件见 3.5 |
| 删除 pair 的旧 frontend 仍在运行 | 不把 frontend 注册计作 pair 存活；删除后该前端请求 fail-closed，由运维停止进程 |
| 云侧 coordination 未启用 | 计划模式启动校验报错，要求云侧启用 coordination；不新增成员 HTTP 入口 |
| 任一云 DP 没有 `coord_port` | Host `in_process` 的静态 `edge_share` 在启动校验直接报错；不推导隐含端口 |
| 同一 revision 删除并复用同一 ID | 拒绝，按既有实例修改处理；先接受删除 revision，再在后续 revision 用同一 ID 新增 pair |
| 复用 cloud ID 时旧云进程仍在运行 | 不支持复用旧 cloud incarnation；新 pair 必须使用新云进程和新 boot_id，旧 pair 的成员服务/会话已停止 |
| 复用 edge ID 时旧 frontend 仍附着 | 旧 frontend 的 `client_index` 继续绑定并服务新 pair；需要换代时先停止旧 frontend，再启动新进程 |

### 3.5 影响面、兼容性、迁移与回滚

- **受影响模块**：静态 `edge_share` 的配置校验与计划更新、边 0 的 Engine 装配和计划运行时、云侧 coordination 成员入口、动态成员 adapter、前端 attach barrier；其他 scene 的动态成员路径、静态 HCCL/device 与 Host sidecar 不改。
- **行为变化边界**：只有 D1 条件成立的静态 `edge_share` 使用新行为。HCCL/device、Host sidecar 保持旧路径；Host `in_process` 静态 `edge_share` 若云侧 coordination 未启用或任一 cloud DP 缺少 `coord_port`，启动校验直接报错而不是回退。
- **coordination 必须启用**：计划模式要求每个云实例 `coordination.enabled=true`；成员入口复用现有 coordination HTTP server，不新增最小成员 listener。未启用 coordination 的计划部署在启动校验阶段失败。
- **ID 复用**：删除接受后 edge/cloud ID 进入可复用集合，后续 revision 的新 pair 可以使用这些 ID；复用 cloud ID 依赖新云进程的新 boot_id，复用 edge ID 会让同一 client_index 上的旧 frontend 继续服务新 pair。主边重启后历史不复现，当前清单中的 ID 只按当前占用判断。
- **对外兼容**：YAML 不新增字段；启动命令不变；gateway 与外部 API 的数值身份不变；静态控制面和数据面帧格式不变。本方案不复用 `edge_share_dynamic` 的代码提交。
- **混合版本**：云侧升级可以先于边，因为新云保留静态控制面入口；静态新边需要云侧成员入口，不能与旧云混用计划模式。云、边 0、前端应按「云 → 边 0 → 前端」升级；出现计划模式但云侧无成员入口时边会持续重试并报告，不会自动降级为已删链语义。
- **回滚**：回退代码并重启即可退出计划模式，不写持久化元数据。但若已有稀疏 ID/删除中间 pair 的计划，旧静态校验（连续 ID）无法读取该 YAML，需要恢复删除前拓扑并重启相关进程；没有发生稀疏删除时回退只需恢复版本。frontend/云进程在回退后按旧静态协议重连。
- **`mode` 输入兼容**：不恢复 `deployment.mode`；按当前 main 的 schema。生产 YAML 若仍带该字段，需要先去掉。

## 4 验证

### 4.1 验收对照

| 判据 | 证据（实现后） |
| --- | --- |
| G1 | 代表性静态 YAML（当前 main schema、含 `instance_id`、完整 edges/clouds/links，不含 `mode`）在计划模式启动；外部请求 header、`client_index`、gateway cloud/edge 身份回归；未满足 D1 的配置仍走旧路径。 |
| G2 | 进程级启动：边 0 在无云进程时完成装配并拒绝未就绪 pair；云在无边缘进程时开放 descriptor；后起的云/边在探测周期内完成建链。 |
| G3 | loopback/本地时钟测试抓住 descriptor→PREPARE→READY→缺失释放状态；在云侧 coordination 启用时验证成员入口；目标环境抓取真实 HTTP、静态控制面和数据面建链日志；无 CIDR 扫描。 |
| G4 | 纯配置单测覆盖：尾部加 pair、删除中间 pair、删除 edge 0 拒绝、修改既有实例拒绝、global 改动拒绝、计数联动、删后后续 revision 复用 ID、保留旧扩容；运行态测试覆盖存活/待建/释放中删除拒绝及失联后接受。 |
| G5 | `FrontendAttachPlan` 稀疏索引集合；spare 注册不满足计划 barrier；`{0,2}` 计划下 frontend 2 可注册、frontend 1 spare 不满足；主边启动后新 frontend attach。 |

### 4.2 必须覆盖的失败路径

1. **超时**：descriptor GET/PREPARE 超时、云启动超过一侧重试窗口、控制面握手超时；系统保持未就绪而不阻塞其他 pair，数值连接最终可重试。
2. **内容错误**：descriptor 的云别名与目标不符、PREPARE 返回冲突/旧 descriptor revision、云返回不一致的 DP 列表、成员释放收到过期 session；拒绝并保留旧状态，不静默连到错误云。
3. **对端缺失/部分失败**：启动时 0 云、已有 2 pair 中 1 云消失、单个云 DP 未就绪、边缘主进程重启、前端未启动；分别验证 fail-closed、单 pair 隔离和可删除状态。
4. **计划并发**：删除存活 pair 时 cloud 恰好正在 READY 或 RELEASE；添加新 pair 时新云未启动；同一 revision 复用刚删除 ID 被拒绝；文件原子替换窗口；同一 revision 重放必须幂等。
5. **云侧入口条件**：云侧 coordination 未启用或任一云 DP 没有 `coord_port` 时 Host `in_process` 启动校验报错；启用 coordination 且每个云 DP 都有 `coord_port` 时复用现有成员入口。

### 4.3 分层与未验证边界

- 纯配置单测覆盖计划校验和 frontend plan；loopback 测试覆盖成员驱动、alias 映射、计划运行时和失败注入；真实 UCX 与多进程部署放到目标环境。
- 已有动态成员（`lwd_cluster`/`edge_share` 动态布局）和静态 `lwd_cluster` 的回归必须保持；`dynamic_membership` 名称路径不受本方案修改。
- 尚未验证且必须在目标环境确认：真实 UCX 建链和拆链、边 0 独立启动、跨机云、边云计划更新时的并发、长稳。本提案本身不宣称这些已经通过。

## 5 风险与未决

### 5.1 风险

| 风险 | 最坏后果 | 缓解 | Owner |
| --- | --- | --- | --- |
| 静态 heartbeat 与动态成员同时拆链 | 重复释放、路由/账本错乱或死锁 | D3 明确单生命周期；heartbeat 关闭拆除，只保留门禁；失败注入覆盖 | 实现与评审 |
| 内部别名 ↔ 数值 ID 映射错误 | 请求路由到错误云或无法释放会话 | adapter 只接受当前计划中完整一对一映射；云侧拒绝未知别名；数值路径回归测试 | 实现与评审 |
| 云侧成员入口新增受攻击面 | 未授权 PREPARE 占用云连接资源 | 复用现有动态成员安全边界；只接受当前清单映射的 edge 别名；认证绑定另立项 | 安全评审 |
| 云/边版本升级不同步 | 新边无法连旧云，或旧边在稀疏计划上失败 | 云先升级并保留旧静态入口；边后升级；明确失败日志；回滚恢复旧 YAML | 运维 |
| ID 复用与旧前端/旧云进程纠缠 | 旧 frontend 命中新 pair；旧云成员会话阻塞新 pair | D4 要求 cloud ID 复用使用新云进程；edge ID 复用明确让同一槽位旧 frontend 继续服务，必要时运维停止；失败注入覆盖 | 运维/实现 |
| 云侧入口前提 | 云 coordination 未启用或无 `coord_port` 的 Host `in_process` 部署启动失败 | 启动错误明确要求启用云 coordination 并补现有字段 `coord_port`；成员入口复用现有 listener；文档升级/运维步骤 | 运维 |

### 5.2 未决项

无。删除并复用同一 ID 采用先接受删除 revision、再由后续 revision 复用同一 ID 的规则（原 U1 备选 A，已确认）。

## 附录 A 事实索引

- 静态入口与 `instance_id`：`vllm/config/lwd/entry.py:51-59`；共享 Engine connections：`:97-105`。
- 当前静态 Schema：`vllm/config/lwd/topology.py:196-233`；连续 ID：`:714-726`；计数/一对一：`:740-753`、`:1135-1157`。
- 静态 Engine 启动等待：`vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py:259-287`；零 accept 失败：`vllm/v1/lwd_control/lwd_comm/lwd_control_plane.py:846-874`。
- 静态 topology watcher / diff：`vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py:202-216`、`:256-309`；`vllm/config/lwd/topology.py:1359-1477`。
- 静态唯一 lifecycle 的现有开关：`lwd_edge_engine.py:228-232`。
- 动态成员能力入口：`vllm/v1/lwd_control/lwd_dynamic_membership/lwd_discovery.py:40-237`；edge runtime：`lwd_edge_runtime.py:267-316`；cloud session：`lwd_cloud_runtime.py:60-93`；cloud descriptor/HTTP：`vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_control.py:730-899`。
- 前端计划/容量/barrier：`vllm/entrypoints/openai/lwd/frontend_attach.py:172-214`、`:470-504`、`:833-870`、`:1017-1038`、`:1067-1095`。
