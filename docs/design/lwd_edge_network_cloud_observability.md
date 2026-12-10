# LWD 收发计数与最后状态设计

> 状态：轻量实现稿
> 适用范围：vllm、vllm-ascend 的 `main_base_1117_br`
> 数据面：`deployment.data_plane_comm: host | device`

## 1. 目标

初版保留两项能力：

1. **收发计数**：边、云分别统计与每个对端 DP 的 UP/DOWN 控制消息和数据 Transfer 次数。
2. **最后状态**：正常退出、可控异常和进程挂死时，提供计数及线程状态，辅助判断最后推进位置。

计数差值只能提供排查方向，不能直接确认物理丢包。

## 2. 开关和配置

```yaml
observability:
  enabled: false
  state_interval_s: 10
  hang_timeout_s: 600
  peer_state_port_stride: 1000
  peer_state_timeout_s: 2
  py_spy_enabled: false
  py_spy_timeout_s: 10
  snapshot_directory: /var/log/vllm/lwd-incidents
```

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `false` | 独立诊断开关，定位问题时临时开启 |
| `state_interval_s` | `10` | 无业务 seqno 推进时的保活刷新间隔，单位为秒 |
| `hang_timeout_s` | `600` | watchdog 判断状态文件或线程心跳过期的默认阈值，单位为秒（10 分钟） |
| `peer_state_port_stride` | `1000` | watchdog 只读接口相对 DP `ctrl_port` 的端口偏移步长 |
| `peer_state_timeout_s` | `2` | 每个对端状态采集的连接和读取超时，单位为秒 |
| `py_spy_enabled` | `false` | 挂死时是否调用 py-spy dump，默认关闭，仅在定位问题时开启 |
| `py_spy_timeout_s` | `10` | py-spy 子进程执行超时，单位为秒 |
| `snapshot_directory` | `/var/log/vllm/lwd-incidents` | 状态及 incident 目录 |

关闭时不创建目录、计数器或后台线程，调用点只检查 `enabled`。所有能力只用于记录和告警，不改变业务行为。

## 3. 收发计数

### 3.1 计数维度

每个进程按以下维度独立计数：

```text
connection = (edge_id, cloud_id, dp_idx)
channel = UP | DOWN
```

**DP 是必需的计数维度，不能只在云实例维度计数。** 当前边侧直接选择目标 `(cloud_id, dp_idx)`，云侧每个 DP 有独立的 engine、控制链路和数据链路。按 DP 计数才能定位具体哪一条边云连接没有推进。

`cloud_id` 与 `dp_idx` 必须组合使用：不同云实例可能存在相同的 `dp_idx`，只使用 `dp_idx` 会串计数；只使用 `cloud_id` 则会把同一云内多个 DP 的流量混合。

例如 cloud0 的 DP0 正常推进、DP1 挂死时，云级聚合计数仍可能持续增长，从而掩盖 DP1 的异常；DP 级计数可以直接看到 DP1 的收发不再推进。

云实例级汇总可以在展示时按 `cloud_id` 对各 DP 计数求和，用于观察整体流量，但不作为故障定界依据，也不需要额外保存一份汇总计数，以免重复统计。

进程状态另外携带 `role/instance_id/session_id/host/pid`。session 用于区分进程重启前后的计数。

“次数”指控制消息数或数据 Transfer/seqno 批次数，不是物理网络包数。

### 3.2 计数项

数据面：

```text
send_posted_total   已提交底层发送
send_done_total     本地发送完成
recv_posted_total   已预投接收
recv_done_total     本地接收完成
send_failed_total   本地发送明确失败
recv_failed_total   本地接收明确失败
send_aborted_total  本地发送被业务主动跳过
recv_aborted_total  本地接收被业务主动跳过
```

控制面：

```text
range_sent_total
range_received_total
c2e_sent_total
c2e_received_total
```

另记录 `last_progress_at_ns`，表示最近一次计数推进时间。

保留 Range/C2E 控制面计数是必要的：当 Range/C2E 已收发但数据面 seqno 不推进时，优先检查数据面；数据面持续推进但控制面计数不推进时，优先检查控制面和调度。它可以辅助分析控制面与数据面消息错位导致的卡死，但不证明具体丢失的是哪一条控制消息。

计数只增不减，生命周期与当前进程 session 一致。Future 的 posted/completed 标记保证同一操作只计数一次。`skip_seqno` 的 abort 与其他 Future error 分开计数，避免同一次业务跳过同时形成 aborted 和 failed；pending skip 后续应用到新 queue 时也不会重复计数。

### 3.3 计数点

UP：

- 边侧 Range 成功提交 sender：`range_sent_total++`；
- 云侧收到 Range：`range_received_total++`；
- 边侧数据 `SEND_POSTED/SEND_DONE`；
- 云侧数据 `RECV_POSTED/RECV_DONE`。

DOWN：

- 云侧 C2E 成功提交 sender：`c2e_sent_total++`；
- 边侧收到 C2E：`c2e_received_total++`；
- 云侧数据 `SEND_POSTED/SEND_DONE`；
- 边侧数据 `RECV_POSTED/RECV_DONE`。

控制 sender 成功只表示消息进入现有发送路径，不代表对端已经收到；`SEND_DONE` 也不是对端 ACK。`hidden_num_elements == 0` 的 C2E 仍是真实控制消息，应计入 C2E 收发计数，但它本身不会产生 DOWN 数据计数。

### 3.4 计数记录和落盘方式

诊断初始化时会为当前进程负责的所有 connection 预建 UP/DOWN 全零记录，因此没有流量的边云连接也会明确出现在 `last_state.json` 和 incident 中。`last_data_seqno` 初始为 `null`，`last_progress_at_ns` 初始为 `0`，直到对应方向首次发生计数事件才更新。

每次计数调用执行以下流程：

```text
业务计数点
  → enabled 快速检查
  → count(connection, channel, event)
  → 获取计数器短锁
  → 找到或创建该 connection 的 UP/DOWN 两组计数
  → 将 event 对应字段加 1
  → 更新 last_progress_at_ns
  → 释放锁并返回
```

计数只写入当前进程内存，**每个计数点不会直接写文件或打印一条日志**。边云两端各自计数，不通过网络同步，也不修改业务消息。

`snapshot()` 在计数器短锁内复制一份一致快照，因此单进程内看到的计数和线程状态可以一起写入 JSON；两端快照不是同一时刻的分布式快照，不能直接根据一次差值判定丢包。

计数在 incident 和 `last_state.json` 中使用相同结构：

```json
{
  "connection": {"edge_id": 0, "cloud_id": 1, "dp_idx": 0},
  "channel": "UP",
  "send_posted_total": 100,
  "send_done_total": 99,
  "recv_posted_total": 0,
  "recv_done_total": 0,
  "send_failed_total": 0,
  "recv_failed_total": 0,
  "send_aborted_total": 1,
  "recv_aborted_total": 0,
  "range_sent_total": 100,
  "range_received_total": 0,
  "c2e_sent_total": 0,
  "c2e_received_total": 98,
  "last_data_seqno": 99,
  "last_progress_at_ns": 123456789
}
```

内存计数通过以下三条路径落盘：

1. 数据面出现更大的 `last_data_seqno` 时，将状态标记为 dirty，由状态线程尽快写入 `last_state.json`；
2. 没有 seqno 推进时，按 `state_interval_s`（默认 10 秒）执行保活刷新，证明本进程监控线程仍存活；
3. fatal、异常或 shutdown 时写入 `incident-<wall_time_ns>.json`。

posted、done、failed、aborted 都携带 seqno 时参与高水位更新；重复 seqno、乱序旧 seqno 和控制消息不会推进 `last_data_seqno`。文件 I/O 始终由状态线程执行，不在 UCX/HCCL 回调中直接写文件。

`last_data_seqno` 用于边云横向对账。不同机器的 wall clock 和 monotonic clock 不要求一致，**时间戳只用于本机状态年龄和挂死判断，不用于跨机计算先后顺序或网络时延**。

进程正常 shutdown 时，先保存计数和 stopped 状态，再清理内存计数。进程重启会生成新的 session 和计数空间，不继承旧进程的累计值。

### 3.5 排查方向

示例：

```text
边侧 UP send_done_total 增长，云侧 UP recv_done_total 长期不增长
```

只能说明“边侧本地发送完成后，云侧接收完成没有同步推进”，还需要继续检查云侧是否预投、UCX/HCCL 回调和实际网络路径。

反向检查：

- `send_posted_total > send_done_total`：存在本地发送未完成、失败或 abort 的累计差值；
- `recv_posted_total > recv_done_total`：存在本地接收未完成、失败或 abort 的累计差值；
- failed/aborted 增长时，posted 与 done 的差值不能直接解释为卡住，需要结合对应错误和 abort 场景；
- Range/C2E 正常增长而数据不增长：优先检查数据面；
- 两端计数持续增长：不建议判成持续丢包。

## 4. 正常退出和异常遗言

### 4.1 正常退出

engine/worker shutdown 时写：

```text
incident-<wall_time_ns>.json，reason=PROCESS_SHUTDOWN
last_state.json，process_state=stopped
```

内容包含：

- role、instance、session、host、pid；
- 所有 per-connection 计数；
- 线程最后心跳、最后推进时间和状态；
- 退出原因和时间。

### 4.2 控制面 fatal

控制面 fatal 在引擎线程抛错前写：

```text
reason=CONTROL_PLANE_FAILURE
```

### 4.3 pre-recv 异常

pre-recv 回调只排队：

```text
reason=PRE_RECV_FAILURE connection=... seqno=...
```

由观测线程写 incident，不在 UCX 回调或持锁路径中直接写 JSON。

### 4.4 未捕获的 Python 异常

开启诊断时安装并链回原处理器：

- `sys.excepthook`：主线程或其他调用入口的未处理异常，写 `UNHANDLED_EXCEPTION` incident；
- `threading.excepthook`：Python 线程未处理异常，写 `UNHANDLED_THREAD_EXCEPTION` incident。

incident 包含异常类型、有限长度的异常文本、线程名、计数和最后线程状态。快照后立即调用原异常处理器，不改变原有异常输出和退出行为；shutdown 时恢复 hook。SystemExit 和原生 SIGTERM/SIGINT 仍走原有关闭流程。

### 4.5 sidecar daemon 异常传播

sidecar pump 异常退出会关闭 engine 端唤醒管道。`ucx_port` 在以下路径生成 `UCX_DAEMON_FAILURE`：

- 非预期 session EOF；
- dispatch OSError；
- 应用调用 `fail(reason)`。

daemon 自身 traceback 仍保留在 daemon 日志中，engine/worker incident 提供同一故障时刻的本端计数和线程状态。正常 close 已先标记 stopped，不会把主动关闭误报为 daemon failure。

SIGKILL、段错误和 native 硬挂死仍不能保证生成新 incident，只能依靠周期最后状态和 watchdog。

SIGTERM/SIGINT 继续走原生 shutdown，不重复覆盖信号处理器。

### 4.6 遗言的统一记录流程

遗言按异常位置采用两种写入方式：

| 触发来源 | 写入方式 |
| --- | --- |
| 控制面 fatal、主线程/Python 线程未捕获异常、正常 shutdown | 在受控路径立即调用 `snapshot(reason)` |
| pre-recv 异常、sidecar daemon EOF/OSError/fail | 先 `request_snapshot(reason)` 入队，再由状态线程写 incident |

`snapshot(reason)` 执行：

```text
复制当前计数和线程状态
  → 生成带 reason 的 JSON
  → 写 incident-<wall_time_ns>.tmp
  → 原子 replace 为 incident-<wall_time_ns>.json
  → 输出一条带文件路径和 reason 的 WARNING
```

incident 示例：

所有 incident、`last_state.json`、`aggregate_state.json` 和 session 历史文件统一使用 `indent=2` 的 pretty JSON，并保留文件末尾换行，便于人工阅读、比较版本差异和定位具体字段。

```json
{
  "schema_version": 1,
  "event": "DIAGNOSTIC_SNAPSHOT",
  "reason": "CONTROL_PLANE_FAILURE",
  "snapshot_status": "complete",
  "process_state": "running",
  "session_id": "example-session",
  "role": "cloud",
  "instance_id": 1,
  "host": "cloud-host",
  "pid": 23456,
  "wall_time_ns": 123456789,
  "monotonic_time_ns": 987654321,
  "threads": {
    "control_io": {
      "last_heartbeat_at_ns": 987650000,
      "last_progress_at_ns": 987640000,
      "state": "message_from=LwdPeer(...)"
    }
  },
  "counters": []
}
```

实际文件的 `counters` 包含第 3.4 节所示的各连接、各方向记录。`wall_time_ns` 用于跨组件检索，`monotonic_time_ns` 只用于同机时间比较。

正常 shutdown 的写入顺序为：

```text
设置 stopping 并停止状态线程；join 超时后的迟到写入也强制保持 stopped
  → PROCESS_SHUTDOWN incident
  → last_state.json 标记 process_state=stopped
  → 回收 watchdog
  → 恢复异常 hook 并清理内存计数
```

异常 incident 只用于定位，不改变原有异常抛出、进程退出或业务清理行为。

## 5. 周期最后状态

每个开启诊断的进程维护：

```text
<snapshot_directory>/<role>-<instance>-<pid>/last_state.json
```

worker 不再启动 watchdog。EngineCore watchdog 定期发现本机同 role、同 instance、同 DP 的 worker 文件，并生成 `aggregate_state.json`，其中包含 engine 和当前所有 worker 的状态。EngineCore 状态记录固定的 `session_started_wall_time_ns`，早于本轮 EngineCore session 的 worker 文件直接忽略，不参与聚合或 py-spy 目标选择。worker 重启后的新 PID 文件按 `worker_rank` 选择最新 wall_time，旧 PID 文件不会覆盖新状态。

对端只读接口提供的是 EngineCore 的 `aggregate_state.json`，因此不需要访问 worker 地址或 worker 自己的 HTTP 服务。

```text
<snapshot_directory>/<role>-<instance>-<pid>/last_state.json
```

状态线程按 seqno 推进或保活周期原子更新。该文件是挂死时的主要证据：即使进程无法继续执行 Python 代码，外部工具仍能读取最后一次成功落盘状态。

它表示“最后成功落盘状态”，不保证等于挂死瞬间状态。

### 5.1 状态刷新运行逻辑

runtime 在启动时先写一份 `last_state.json`，随后状态线程每秒检查一次：

```text
处理 request_snapshot 队列中的 fatal
  → 有 queued fatal 时分别写 incident
  → 数据面 seqno 高水位推进时立即刷新 last_state.json
  → 没有推进时，到达 state_interval_s 保活周期点也刷新一次
```

因此，业务活跃时以 seqno 推进为主，长时间没有请求时以 10 秒保活为主。计数和 heartbeat 不会每次变化都立即落盘，仍由状态线程统一写文件。`last_state.json` 采用临时文件加原子替换，保活刷新不打印文本日志。

文件示例：

```json
{
  "schema_version": 1,
  "event": "LAST_STATE",
  "reason": "periodic",
  "snapshot_status": "complete",
  "process_state": "running",
  "session_id": "example-session",
  "hang_timeout_s": 600.0,
  "role": "edge",
  "instance_id": 0,
  "worker_rank": null,
  "dp_indices": [0],
  "pid": 12345,
  "wall_time_ns": 123456789,
  "monotonic_time_ns": 987654321,
  "threads": {
    "engine": {
      "last_heartbeat_at_ns": 987654000,
      "last_progress_at_ns": 987650000,
      "state": "engines_running=true has_requests=false batch_queue=false has_work=false"
    }
  },
  "counters": []
}
```

正常 shutdown 会额外更新一次该文件，将 `reason` 设为 `PROCESS_SHUTDOWN`、`process_state` 设为 `stopped`，让 watchdog 区分正常停止和异常 stale。

文件还包含 `local_endpoints` 和 `peer_endpoints`，分别描述本进程 watchdog 只读服务地址以及全部相关对端地址，并携带 `peer_state_timeout_s`。watchdog 启动时据此开启服务，异常时据此展开全部对端。

## 6. 线程状态

保留直接用于挂死判断的少量心跳：

| Component | 来源 |
| --- | --- |
| `engine` | `has_work()`；状态变化同时记 progress |
| `control_io` | 控制 IO 周期 poll tick；消息回调记 progress |
| `pre_recv` | 云侧 pre-recv 循环，SUBMIT/REPORT 记 progress |
| `ucx_sender` | Host sender 周期循环和完成任务 |
| `ucx_io_activity` | Host send/recv 回调，仅展示活动，不做空闲超时告警 |

每项可包含：

```text
last_heartbeat_at_ns
last_progress_at_ns
state
```

业务空闲导致 progress 不增长不等于挂死；只有周期线程 heartbeat 过期才由 watchdog 报告。

`heartbeat(component, progress, state)` 只在独立线程状态锁内更新当前进程的内存，不直接写文件。状态线程生成 `last_state.json` 时复制这些字段，watchdog 再使用同机 monotonic clock 计算心跳年龄。`ucx_io_activity` 等 `_activity` 后缀组件只展示最近活动，不参与超时判断。

## 7. 常驻只读 watchdog

`observability.enabled=true` 时，**仅 EngineCore runtime 自动启动一个独立的 watchdog 子进程**；worker 不启动 watchdog，也不需要手动调用：

```text
engine/worker 周期写 last_state.json
  → 独立 watchdog 周期读取并提供只读服务
  → 异常时先写本端 watchdog 报告
  → 并发收集全部相关对端并写联合 incident
  → 保留只读服务一个挂死阈值周期后退出
```

watchdog 与目标进程分离，目标进程 native 挂死或被 SIGKILL 后仍可继续检查。正常 shutdown 会先写 stopped 状态，再回收 watchdog；目标进程异常消失时 watchdog 不会被一起杀掉。

输出状态：

| 状态 | 含义 |
| --- | --- |
| `HEALTHY` | 状态文件及周期线程心跳未超期，不产生报告文件 |
| `WATCHDOG_HEARTBEAT_TIMEOUT` | 状态文件本身超期未更新 |
| `WATCHDOG_THREAD_HEARTBEAT_TIMEOUT` | 文件仍更新，但至少一个周期线程或 worker 心跳超期 |
| `WATCHDOG_WORKER_STATE_MISSING` | 启动宽限期后仍缺少预期 worker 文件 |
| `WATCHDOG_STATE_MISSING` | 启动后超过阈值仍没有状态文件 |
| `WATCHDOG_STATE_ERROR` | 状态文件无法读取或格式非法 |
| `PROCESS_STOPPED` | 最后状态明确为正常停止 |

异常报告包含状态年龄、超期线程和最后计数，并明确标注 stale last state 的语义。线程时间戳使用宿主机 monotonic clock，因此 watchdog 读取同机状态文件。worker 异常时通过 `worker_heartbeat_timeouts` 记录 rank、PID、session、状态目录和错误原因；挂死告警触发时，py-spy 覆盖 EngineCore 和本轮发现的所有 worker，而不只 dump 首个异常 worker。

### 7.1 watchdog 运行和报告写入逻辑

watchdog 默认每秒执行一次：

```text
读取 last_state.json
  → 检查 process_state
  → 检查状态文件年龄
  → 检查周期线程 heartbeat 年龄
  → HEALTHY 时不写报告并继续等待
  → 首次异常时先写 watchdog-<wall_time_ns>.json
  → 并发收集对端并写 peer-incident-<wall_time_ns>.json
  → 继续提供只读服务，达到保留时间后退出
  → PROCESS_STOPPED 时写停止报告并退出
```

异常报告示例：

```json
{
  "status": "WATCHDOG_THREAD_HEARTBEAT_TIMEOUT",
  "snapshot_status": "fresh",
  "process_state": "running",
  "wall_time_ns": 123456789,
  "age_seconds": 2.1,
  "threads": {
    "engine": {
      "last_heartbeat_at_ns": 900000000,
      "last_progress_at_ns": 890000000,
      "state": "schedule"
    }
  },
  "stale_threads": [
    {
      "component": "engine",
      "state": "schedule",
      "heartbeat_age_seconds": 601.2,
      "progress_age_seconds": 605.0
    }
  ],
  "counters": [],
  "note": "This is the last successfully persisted state, not the instant crash state."
}
```

整个进程挂死时，目标进程不会再生成新 incident，watchdog 仍能根据 stale 文件写报告。正常 shutdown 可能先完成 watchdog 回收，因此不保证额外生成 `PROCESS_STOPPED` 文件；正常停止的确定证据是 shutdown incident 和 stopped 的 `last_state.json`。

watchdog 只读和告警，不发送信号给目标进程，不 kill 或重启目标。启动失败只降级观测并记录错误，不影响业务。仍保留 `--watch` 作为独立诊断入口，但生产使用不需要手动调用。

### 7.2 受控 py-spy 栈导出

`py_spy_enabled=true` 时，watchdog 在以下两类异常中调用一次 py-spy：

- `WATCHDOG_HEARTBEAT_TIMEOUT`；
- `WATCHDOG_THREAD_HEARTBEAT_TIMEOUT`。

EngineCore 和本轮发现的每个 worker 都是 dump 目标，最多 8 个目标并发执行。调用形式为参数数组 `["py-spy", "dump", "--pid", str(pid)]`，不经过 shell，每个目标分别受 `py_spy_timeout_s` 限制。stdout 和 stderr 原子写入：

```text
py-spy-<pid>-<wall_time_ns>.txt
```

联合 incident 的 `stack_dump.targets` 按目标记录 `pid/worker_rank/enabled/path/error`。单个目标非零退出、超时、权限不足或工具启动失败都不会阻断其他目标、本端报告、对端收集和 watchdog 退出。状态缺失、状态错误和正常 stopped 不调用 py-spy。

### 7.3 边云进程与 watchdog 的关系

采用**文件聚合**：worker 只维护自己的状态线程和 `last_state.json`，不启动 watchdog 子进程，也不提供 HTTP 监听。每个 EngineCore 只启动一个 watchdog，统一发现并聚合本机 worker 文件。边云业务链路与监控链路相互独立。

```mermaid
flowchart TB
    subgraph EDGE["边侧"]
        subgraph EW["Edge Worker 进程（每个 rank 一个进程）"]
            EWR["计数 + 心跳 + fatal"]
            EWM["状态线程"]
            EWR --> EWM
        end
        EWF["edge-0-&lt;worker-pid&gt;/last_state.json"]
        EWM -->|seqno推进/10秒保活| EWF

        subgraph EE["Edge EngineCore 进程"]
            EER["控制面计数 + engine 状态"]
            EEM["状态线程"]
            EER --> EEM
        end
        EEF["edge-0-&lt;engine-pid&gt;/last_state.json"]
        EEM --> EEF
        EEW["唯一 watchdog 子进程"]
        EEF --> EEW
        EWF -->|本机文件发现与聚合| EEW
        EEW --> EEA["aggregate_state.json<br/>engine + 全部 worker"]
        EEW -->|异常报告/联合采集后有限保留退出| EEO["watchdog-*.json<br/>peer-incident-*.json"]
    end

    subgraph CLOUD["云侧"]
        subgraph CW["Cloud DP0 Worker 进程（每个 rank 一个进程）"]
            CWR["数据面计数 + 心跳 + fatal"]
            CWM["状态线程"]
            CWR --> CWM
        end
        CWF["cloud-0-&lt;worker-pid&gt;/last_state.json"]
        CWM -->|seqno推进/10秒保活| CWF

        subgraph CE["Cloud DP0 EngineCore 进程"]
            CER["控制面计数 + engine 状态"]
            CEM["状态线程"]
            CER --> CEM
        end
        CEF["cloud-0-&lt;engine-pid&gt;/last_state.json"]
        CEM --> CEF
        CEW["唯一 watchdog 子进程"]
        CEF --> CEW
        CWF -->|本机文件发现与聚合| CEW
        CEW --> CEA["aggregate_state.json<br/>engine + 全部 worker"]
        CEW -->|异常报告/联合采集后有限保留退出| CEO["watchdog-*.json<br/>peer-incident-*.json"]
    end

    EE <-->|控制面<br/>Range / C2E| CE
    EW <-->|数据面<br/>UP / DOWN Transfer| CW
```

worker 的计数、心跳、seqno 和 fatal 仍逐进程保存，不会丢失；只是不再为每个 worker 创建 watchdog 和监听端口。EngineCore watchdog 将 engine 与 worker 状态汇总到 `aggregate_state.json`，对端只访问 EngineCore。云侧一个 DP 有多个 TP worker 时，也只保留一个 EngineCore watchdog，因此 16 个 worker 不会新增 16 个 watchdog。

Sidecar daemon 当前没有独立 watchdog runtime，其异常通过 engine 端 `UCX_DAEMON_FAILURE` incident 和 daemon 日志体现。

**上图表示文件聚合关系；第 8 章的只读接口和按需并发收集只在 EngineCore watchdog 之间进行。**

## 8. 对端状态按需收集

### 8.1 目标和触发时机

目标是在单个实例挂死、其他边云实例继续工作时，由挂死实例的独立 watchdog 收集所有相关对端状态，形成一份可用于后续对比的联合 incident。

典型场景：

```text
cloud1 挂死
  → cloud1 watchdog 发现本端心跳超时
  → 并发读取所有与 cloud1 相连边侧的 last_state
  → 保存 cloud1 最后状态 + 全部边侧状态 + 每份采集结果
```

按需收集只在以下 watchdog 事件触发：

- `WATCHDOG_HEARTBEAT_TIMEOUT`；
- `WATCHDOG_THREAD_HEARTBEAT_TIMEOUT`；
- `WATCHDOG_STATE_MISSING`；
- `WATCHDOG_STATE_ERROR`。

正常 `PROCESS_STOPPED` 不触发对端采集，避免把正常退出扩大成全网诊断动作。普通控制面 fatal 仍沿用当前单进程 incident，不额外触发收集。

首次读取状态文件遇到瞬时 OSError/JSON/schema 错误时，watchdog 会先按启动宽限期重试，而不是立即退出；只有超过宽限期仍无有效状态，或已有有效状态后再次出错，才生成 `WATCHDOG_STATE_ERROR` 并进入后续处理。启动宽限期使用控制面 `control_plane.handshake_timeout_s`（默认 1800 秒），覆盖模型权重、KV cache 和 graph capture 的启动耗时，避免固定短超时导致慢启动进程永久失去监控。

### 8.2 收集范围

收集范围由 topology 的 `instance_links` 和展开后的 DP connections 决定，不人工指定单个对端：

| 挂死对象 | 收集范围 |
| --- | --- |
| 一个 edge 实例 | 与该 edge 相连的所有 cloud DP 的 engine/worker 状态 |
| 一个 cloud 实例 | 与该 cloud 相连的所有 edge 实例及其相关 worker 状态 |
| 一个 cloud DP | 仅与该 DP 存在连接的 edge 实例及相关 worker 状态 |
| 一个 TP worker | EngineCore watchdog 发现该 rank 的状态文件异常并触发聚合，对端仍只访问 EngineCore |

例如 cloud1 连接 edge0、edge1、edge2，则三个边侧全部收集，不能只选择其中一个。每个对端无论成功或失败都必须留下结果，避免“缺失的那个边恰好是关键证据”。

DP 计数可判断异常来自哪条边云连接，但不能直接证明具体哪个请求导致挂死；请求级归因仍需要 request_id/seqno 级证据。

### 8.3 watchdog 只读接口

每个 EngineCore watchdog 提供只读接口，不经过 engine/worker 业务线程：

```text
GET /lwd/observability/v1/last_state
```

行为：

- 读取本进程最新的 `last_state.json` 并返回；
- 不读取 engine 内存、不获取业务锁、不写业务状态；
- 不执行 kill、重启、重试或恢复动作；
- 正常关闭和异常挂死时都可以提供最后一次成功落盘状态。

响应仍使用当前 `LAST_STATE` schema，调用方校验 `schema_version/role/instance_id/worker_rank/dp_indices/pid`。其中 `worker_rank=null` 表示 engine，整数表示对应 TP worker；`dp_indices` 用于拒绝同实例但错误 DP 的响应。响应设置最大长度和读取超时，防止异常服务阻塞采集。

接口只绑定 topology 指定的 DP 地址，并只允许拓扑内的对端地址访问。状态中不包含 prompt、token 内容、tensor、密钥或 tenant key。

### 8.4 对端地址发现

对端只暴露 EngineCore watchdog 地址，不再为每个 TP worker 派生端口。`dp.worker_count` 用于 EngineCore 在本机发现应存在的 worker 文件：

- Host 模式下该 DP 的 TP worker 数，默认 1，TP>1 时必须按实际配置；
- Device 模式优先使用 `dp.ranks` 的长度。

因此 edge TP=1、cloud TP=4 时，对端仍只需访问 cloud EngineCore，由它返回 engine 和 4 个 worker 的聚合状态，而不是访问 4 个独立端口。

端口规则：

- `dp.peer_state_port`：EngineCore watchdog 的显式基础端口。**边侧没有 `ctrl_port`，需要云挂收集边侧时必须配置该字段**；
- 云侧未配置 `peer_state_port` 时，可继续按 `ctrl_port + port_stride` 派生 EngineCore 地址；
- worker 不监听端口，不需要 rank 端口偏移。

```text
engine watchdog port       = ctrl_port + port_stride
TP rank N worker watchdog = ctrl_port + port_stride × (N + 2)
```

`port_stride` 默认 1000，仅用于未显式配置 `peer_state_port` 时的 EngineCore 端口派生。

Host 模式 TP>1 示例：

```yaml
edges:
  - id: 0
    dp:
      - {dp_idx: 0, addr: 10.0.0.1, peer_state_port: 5000, worker_count: 1}
clouds:
  - id: 0
    dp:
      - {dp_idx: 0, addr: 10.0.0.2, ctrl_port: 6000, data_port: 7000, worker_count: 4}
```

一个 EngineCore 持有多个 DP 连接时，watchdog 可在多个 DP 地址上提供同一个 `aggregate_state.json`；对端仍按自己连接的 DP 地址读取。

启动时校验：

- 派生端口必须在 1—65535；
- 同一地址上的 EngineCore 端口不得重复；
- `ctrl_port` 缺失或地址不可 bind 时只降级对端收集，不影响本端计数、遗言和 watchdog；
- 对端 session 不可用时返回采集失败，不回退到业务端口猜测服务。

### 8.5 并发采集流程

```mermaid
sequenceDiagram
    participant W as cloud1 watchdog
    participant L as cloud1 last_state
    participant E0 as edge0 watchdog
    participant E1 as edge1 watchdog
    participant E2 as edge2 watchdog

    W->>W: 发现 cloud1 heartbeat 超时
    W->>L: 保存 cloud1 最后状态
    par 并发读取所有相关对端
        W->>E0: GET /lwd/observability/v1/last_state
        E0-->>W: edge0 last_state
    and
        W->>E1: GET /lwd/observability/v1/last_state
        E1-->>W: edge1 last_state
    and
        W->>E2: GET /lwd/observability/v1/last_state
        E2-->>W: edge2 last_state
    end
    W->>W: 写联合 incident 后继续保持只读服务
```

执行步骤：

1. 发现本机同 role、同 instance、同 DP 的 worker 文件，按 rank 选择最新 PID，并原子生成 `aggregate_state.json`。
2. 先保存本端 incident，确保即使对端全部不可达也有本端证据。
3. 展开所有相关对端 EngineCore，建立 peer 列表。
4. 使用有界线程池并发请求，建议最多 8 个并发。
5. 每个对端使用独立连接和读取超时，初始建议 2 秒。
6. 校验对端角色、实例、DP、session 和 schema，并记录 `session_status=untracked|stable|changed`；有历史 session 时，变化的对端使用 `collection_status=session_changed`，不标成普通 ok。
7. 将全部结果写成一份联合 incident，并按 role/instance、DP、worker 持久化对端 session，供 watchdog 重启后的变化检测使用。

### 8.6 联合 incident 格式

```json
{
  "event": "PEER_STATE_COLLECTION",
  "trigger": "WATCHDOG_HEARTBEAT_TIMEOUT",
  "local_state": {
    "role": "cloud",
    "instance_id": 1,
    "process_state": "running",
    "counters": [],
    "workers": [
      {
        "worker_rank": 0,
        "pid": 23501,
        "session_id": "worker-session",
        "state": {"counters": []},
        "state_directory": "/var/log/vllm/lwd-incidents/cloud-1-23501"
      }
    ]
  },
  "stack_dump": {
    "enabled": true,
    "targets": [
      {
        "enabled": true,
        "pid": 23456,
        "worker_rank": null,
        "path": "/var/log/vllm/lwd-incidents/cloud-1-23456/py-spy-23456-123456789.txt"
      },
      {
        "enabled": true,
        "pid": 23501,
        "worker_rank": 0,
        "path": "/var/log/vllm/lwd-incidents/cloud-1-23456/py-spy-23501-123456790.txt"
      }
    ]
  },
  "peer_states": [
    {
      "endpoint": {
        "role": "edge",
        "instance_id": 0,
        "connection": {"edge_id": 0, "cloud_id": 1, "dp_idx": 0},
        "worker_rank": null,
        "host": "10.0.0.1",
        "port": 6000
      },
      "state": {"process_state": "running", "counters": []},
      "collection_status": "ok",
      "collected_at_ns": 123456790
    },
    {
      "endpoint": {"role": "edge", "instance_id": 2},
      "collection_status": "error",
      "error": "cannot fetch peer state: ...",
      "collected_at_ns": 123456791
    }
  ],
  "collected_at_ns": 123456789
}
```

`local_state` 和每份 peer state 保留原始时间。对端 fresh 状态通常晚于本端 stale 状态，因此差值用于判断挂死时的在途规模，不直接等价为丢包数。

对端 session 另存于 role/instance 目录下的 `peer-sessions-dp<dp>-worker<rank>.json`，watchdog 重启后可加载历史并识别 `stable/changed`，避免新旧 session 的累计计数被直接比较。历史采用合并更新，对端本轮采集失败不会删除其既有 session；历史文件写入失败只记录错误，不影响联合 incident。

### 8.7 watchdog 生命周期

实现采用以下生命周期：

```text
正常：监控 + 提供只读状态
异常：先写本端报告 + 并发收集对端 + 写联合 incident
之后：继续提供只读 last_state，供其他 watchdog 拉取
保留：从异常触发起保留 hang_timeout_s（最小 1 秒）后退出
正常 shutdown：写 stopped 后退出
```

异常后的保留时间从首次异常时开始计算，包含对端采集耗时。这样其他 watchdog 能在目标 engine 挂死或退出后继续读取其最后状态，同时避免 watchdog 永久残留。

父进程状态线程还会周期 `poll()` watchdog 子进程，及时回收已经退出的子进程，避免形成僵尸进程；正常 shutdown 会 terminate 并等待 watchdog，超时只终止 watchdog 自身。watchdog 的 `finally` 始终关闭只读服务。因此生命周期是：**正常时持续运行，异常报告后有限保留并退出，正常停止时由父进程回收，不自动重启。**

### 8.8 异常分支

| 场景 | 联合 incident 应记录 |
| --- | --- |
| 本端挂死、全部对端正常 | 本端 stale + 全部对端 fresh，证据最完整 |
| 部分对端挂死或不可达 | 成功的 peer 状态 + 每个失败原因，不中断其他采集 |
| 对端正常停止 | `PROCESS_STOPPED`，不按网络故障处理 |
| 对端 session 改变 | 标记对端重启（`session_status=changed`），不直接比较新旧累计计数；首次无历史 session 时标为 `untracked`，由后续分析决定是否可比 |
| 对端仍在推进 | 标记差值仍在变化，不直接判定丢包 |
| 全部对端不可达 | 仍保留本端 incident 和 `peer_collection_failed` |
| 本端状态文件缺失或损坏 | 若曾读取到有效状态，则使用最近一次有效地址继续收集；联合 incident 同时保存错误和最后有效状态。启动以来从未读取到有效状态时，只能记录本端错误，无法发现对端地址 |

### 8.9 实现拆分与验收

实现分为四部分：

1. `_discover_worker_states` / `_aggregate_state`：发现本机 worker、按 rank 去重并生成聚合状态。
2. `PeerStateServer`：只读接口、地址绑定、来源限制和服务清理。
3. `fetch_peer_state` / `collect_peer_states`：有界并发、超时和响应校验。
4. `run_watchdog`：本端报告、worker 异常升级、联合 incident、异常后服务保留和正常退出。

验收至少覆盖：

- cloud 挂死时收集所有相连 edge，而不是只收集一个；
- edge 挂死时收集所有相关 cloud DP；
- 多 DP 的 EngineCore 端口不冲突，worker 不监听端口；
- 多 worker 文件按 rank 选择最新 PID，worker 重启不会混入旧状态；
- 一个对端超时不会阻塞其他对端；
- 全部对端失败仍保留本端 incident；
- session 变化不会误比较；
- 正常 stopped 不触发采集；
- 异常报告后 watchdog 仍能向其他对端提供状态；
- 对端收集不改变任何业务行为。

## 9. 覆盖边界

| 场景 | 当前能力 |
| --- | --- |
| 正常 shutdown | 有完整 incident 和 stopped 状态 |
| 控制面 fatal | 有即时 incident |
| pre-recv 异常 | 有观测线程写出的 incident |
| 主线程/Python 线程未捕获异常 | 有即时 incident，并链回原异常处理器 |
| sidecar pump 异常退出 | daemon 日志有 traceback，engine 端有 failure incident |
| engine/IO 周期线程挂死 | watchdog 可发现心跳过期 |
| 整个进程卡在 native 调用 | 独立 watchdog 自动发现并保存最后成功落盘状态 |
| SIGKILL、段错误、掉电 | 不能生成目标进程的新遗言，watchdog 可保存最后状态 |
| 收发计数差值 | 提供排查方向，不自动确认丢包 |

## 10. 代码位置

### vllm

- `vllm/config/lwd/topology.py`：诊断配置。
- `vllm/v1/lwd_observability/counters.py`：纯 per-peer 计数。
- `vllm/v1/lwd_observability/runtime.py`：线程状态、周期状态、incident、未捕获异常 hook、对端地址派生和 watchdog 生命周期。
- `vllm/v1/lwd_comm/data_comm/ucx_port.py`：sidecar daemon failure 传播。
- `control_scheduler/lwd_base_engine.py`：engine/control_io 心跳和 fatal。
- `control_edge_scheduler/lwd_edge_engine.py`：Range/C2E 计数。
- `control_cloud_scheduler/lwd_cloud_engine.py`：Range/C2E 计数。
- `tools/lwd_observability/watchdog.py`：只读状态服务、并发对端采集、联合 incident 和异常后服务保留。

### vllm-ascend

- `distributed/lwd_data_plane/lwd_data_plane.py`：pending abort 计数。
- `distributed/lwd_data_plane/lwd_transfer_future.py`：posted/done/failed 计数。
- `distributed/lwd_data_plane/lwd_transfer_queue.py`：实际 post 和 queue abort 计数入口。
- `distributed/lwd_data_plane/host/ucx_io.py`：sender 和 IO 活动状态。
- `worker/lwd_cloud_model/lwd_cloud_worker.py`：pre-recv 心跳和异常遗言。
- `worker/lwd_base_model/lwd_worker_base.py`：worker 诊断生命周期。

## 11. 验收重点

1. 默认关闭无目录、计数器、后台线程和 watchdog 子进程，默认挂死阈值为 600 秒。
2. worker 只写状态文件，只有 EngineCore 启动 watchdog，16 个 worker 不产生 16 个 watchdog 或监听端口。
3. 每对端、每方向计数独立，Future 重复查询不重复计数。
4. 正常 shutdown、可控 fatal 和未捕获 Python 异常有遗言，异常 hook 在 shutdown 后恢复。
5. stopped 状态不被 watchdog 误报为挂死，正常 shutdown 回收 watchdog。
6. 开启后无需手动调用即可自动生成 watchdog 异常报告。
7. 文件仍更新但单线程挂死可以被识别。
8. 纯活动回调在业务空闲时不产生误报。
9. sidecar 非预期 EOF 有 failure incident，正常 close 不误报。
10. SIGKILL 后只能得到明确标记的最后状态。
11. 所有计数和告警不改变业务行为。
12. 真实 UCX/HCCL/NPU 和挂死故障注入仍需真机验证。

## 12. 后续规划

以下能力不属于当前实现，后续如有明确定位需求再单独评审和设计：

1. 每 seqno Transfer 账本和 milestone 对账，用于识别具体停滞批次。
2. Transfer 停滞检测及单次、连续快照的自动定界。
3. 请求 ID、token 数等请求级诊断属性。
4. 主动链路探针、NIC/RoCE 计数和物理丢包证据采集。
5. 自动重试、断链、kill、重启或其他恢复动作。

这些规划不影响当前“收发计数 + 最后状态”的轻量实现，也不在现阶段引入额外业务流程。
