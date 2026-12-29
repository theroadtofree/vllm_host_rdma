# LWD 断网故障修复系列设计文档

<!-- markdownlint-disable MD060 -->

> 本文档记录 zhu_main_1217 分支上一轮网络中断故障排查的全部修复（commits
> `09921a6f4f` … `ff78b10591`）。按"问题现象 → 根因分析 → 修复方案 → 代码位置"
> 组织，供后续维护与回归测试参考。
>
> 关联文档：[lwd_host_data_plane.md](lwd_host_data_plane.md)（transport 与失败模型）、
> [lwd_peer_restart_recovery.md](lwd_peer_restart_recovery.md)（peer 重启恢复与动态建链）、
> [lwd_data_plane.md](lwd_data_plane.md)（seqno FIFO 数据面）。

## 0. 总览

单请求推理过程中边云间断网，引出一串深层缺陷。按发现顺序修复，共 10 项：

| # | 问题 | 根因 | 修复文件 | Commit |
|---|---|---|---|---|
| 1 | 连接移除失败后通道泄漏、请求阻塞 | `close()` 报错早于清理；失败的 IO 不摘除注册表；`finish_release` 中途中止 | `ucx_channel_uct/ucp.py`, `lwd_host_channels.py`, `lwd_edge_runtime.py` | `09921a6f4f` |
| 2 | 静默断链（无 RST 无 ep error）永久挂起 | recv 无 deadline，无任何机制断开死链 | `ucx_channel_uct/ucp.py` | `6c3bf30be5` |
| 3 | 连接重建后 UP 数据静默丢失 | 队列绑死已停止的旧 IO；发送线程死亡后提交静默消失 | `ucx_io.py`, `lwd_host_transfer_queue.py` | `2b563135a0` |
| 4 | 云 serve 侧 60s 断链后永久半死 | serve 侧断链后无人重连，永远等不来对端 | `ucx_channel_uct/ucp.py` | `2b563135a0` |
| 5 | 已中止请求的 step 无限触发 60s 断链循环 | 死请求的 C2E notify 照常调批并提交永不返回的 recv | `lwd_edge_scheduler.py` | `1fb7b5ef99` |
| 6 | 重建后 skip 打进空 plane，第二个请求卡死 | `instance()` 类属性被子类赋值遮蔽，进程内出现两个单例 | `lwd_data_plane.py` | `2428688b9b` |
| 7 | 释放时 sender 卡死导致 listener 不注销，重建撞 duplicate token 死循环 | `io.shutdown` 在 sender join 处 raise，`ch.close()`（含注销）从未执行 | `ucx_io.py` | `3ab43e5941` |
| 8 | 已停止 IO 上 skip 抛 763 行 RuntimeError | `add_skipped` 是唯一无停止防护的提交入口 | `ucx_io.py` | `bfa4d4bcfa` |
| 9 | 客户端（curl）请求永久无响应 | abort 路径不发送任何客户端可见输出 | `lwd_edge_engine.py` | `863689a64e`, `e8740d5cd1` |
| 10 | 云 Worker 段错误（SEGFAULT）→ DRAINING 死锁 → 边 preconnect 409 死循环 | `UctLink.close()` 先清 `_pending_comps` 再 `uct_ep_destroy`，purge 调用已释放的 ctypes 闭包 | `uct_link.py`, `uct.py` | `ff78b10591` |

另有两个运维脚本变更（不属于断网修复链）：
- `scripts/lwd/pin_mem.sh`（commit `28e46b8693`, `977e38a62d`）：bpftrace 实时
  trace + 自动探测可用的 umem kprobe 符号。

---

## 1. 连接移除失败后的通道泄漏与请求阻塞（`09921a6f4f`）

### 问题现象

单请求断网（无恢复），边侧报 `ucx_channel_uct.py:767 TimeoutError`（"threads
still running during close"）→ `lwd_host_channels.py:858 RuntimeError`（"has
unclosed UCX IOs"）。请求卡死；网络恢复后新请求仍卡死。

### 根因

断链时边侧 supervisor 的重连尝试卡在 connect 上（`hs_timeout_s` 可达 600s，
`io.shutdown(2.0)` 的 join 预算必然超时）。原代码三层缺陷：

1. `LwdUcxChannel.close()` 在 join 处 raise，**清理（fail pending、关 link）从未执行**
   ——in-flight 请求的 future 永远不完成 → 请求卡死；
2. `lwd_remove_runtime_connection` 只在 shutdown **成功**时从 `_UCX_IOS` 摘除
   ——半死 IO 永久留在注册表，被 `lwd_add_runtime_connection` 的幂等 replay
   复用 → 新请求路由到死通道；
3. `finish_release` 在 remove 报错时**中途中止**——引擎侧状态
   （`_lwd_runtime_connections` 等 8 项）全部没清 → 连接残存但不可服务。

### 修复方案

1. `close()` 清理前置：先 fail 全部 pending（`_q` 任务 + `_expects` +
   `_early`），join 与 link 拆除放后，TimeoutError 只作诊断告警；
2. `lwd_remove_runtime_connection` 失败也摘除 `_UCX_IOS`（对齐
   `_build_connection_ios` 回滚的既有模式）；
3. `finish_release` 把 remove RPC 包进 try，失败打日志后**继续走完**引擎态清理。

### 代码位置

| 文件 | 改动 |
|---|---|
| `vllm/v1/lwd_comm/data_comm/ucx_channel_uct.py` `close()`（~694） | 清理块整体前移到 join 之前 |
| `vllm/v1/lwd_comm/data_comm/ucx_channel_ucp.py` `close()`（~895） | 同上 |
| `vllm/distributed/lwd/host/lwd_host_channels.py` `lwd_remove_runtime_connection`（~846） | pop 移出 `else` 分支 |
| `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_edge_runtime.py` `finish_release`（~247） | try/except 容错 |
| `tests/config/lwd/test_dynamic_host_runtime.py` | `test_failed_io_shutdown_keeps_its_registration_and_memory_for_retry` 反转为 `test_failed_io_shutdown_still_unregisters_but_keeps_memory_counted` |

---

## 2. 静默死链永久挂起（`6c3bf30be5`）

### 问题现象

无 RST、无 ep error 的断网：通道自认 ready，无任何机制发现死链，
pending recv 永远挂起，`recv expects stuck` 日志无限循环。

### 根因

RDMA 链路静默死亡时 UCT 不报错。心跳层只看控制面（云侧业务帧仍在发时
判定存活）。recv op 无 deadline。

### 修复方案

`_log_state` 的 stuck 分支升级为处置：`_EXPECTS_STUCK_S = 5.0s` 报警保持；
新增 `_EXPECTS_DEAD_S = 60.0s` 死线——超过后 `_fail_all_pending`
（挂着的请求快速报错）+ `_broken_event.set()`（supervisor 立即重连），
网络恢复后通道自愈。阈值刻意远高于报警值，避免误杀慢 peer。

### 代码位置

| 文件 | 改动 |
|---|---|
| `ucx_channel_uct.py` 常量区（~278） | `_EXPECTS_DEAD_S = 60.0` |
| `ucx_channel_uct.py` `_log_state`（~1157） | 死线分支 |
| `ucx_channel_ucp.py` 对应位置 | 同上镜像 |

---

## 3. 连接重建后 UP 数据静默丢失（`2b563135a0`）

### 问题现象

断网恢复后重建连接成功（`runtime link built`），但新请求的 UP 数据
静默丢失：云侧 pre-recv 卡 69s 后由其自身断链器失败该请求 → 500。

### 根因

数据面 plane 的 `LwdHostTransferQueue` 按连接键缓存在 `_ucx_io`。连接
释放后该缓存指向**已 shutdown 的旧 IO**（发送线程已退出），而 plane 队列
永不出注册表——重建的新 IO 永远没被绑上。`submit_send` 只 put 进死线程的
`_sq`，future 永不 resolve、零报错（静默黑洞）。

### 修复方案

- `LwdBaseUcxChannelIo.submit_send/submit_recv` 开头检查 `self._stopped`，
  立即 raise（把静默黑洞变成显式错误）；
- `LwdHostTransferQueue._io()` 检测缓存 IO 已停止 → 重新解析，自动绑上
  重建后的新 IO。

### 代码位置

| 文件 | 改动 |
|---|---|
| `vllm/distributed/lwd/host/ucx_io.py` `stopped` 属性 + `submit_send`（~302）+ `submit_recv`（~335） | 停止即 raise |
| `vllm/distributed/lwd/host/lwd_host_transfer_queue.py` `_io()`（~89） | stopped 时重解析 |

---

## 4. 云 serve 侧断链后永久半死（`2b563135a0`）

### 问题现象

云侧 UP serve 通道被 60s 断链器断开后 "waiting for peer"——serve 侧自己
永不重连，而边侧通道是新建的健康通道、无理由重连 → **永久半死**：
云侧每个后续 UP 提交即刻失败，边侧所有新请求秒级 500。

### 根因

断链器的"断开"对 connect 侧是正确反应（supervisor 重连）；对 serve 侧是
死路——它只能被动等对端重连，而健康对端不会。

### 修复方案

`_fail_all_pending` 增加 `keep_link` 参数；`_log_state` 死线分支按角色分裂：
- **connect 角色**（边）：fail + broken + 重连（原行为）；
- **serve 角色**（云）：fail pending（请求照样报错）但**保留链路**——真死线
  由对端下一次发送 ep-error 自然触发"重连→重接纳"闭环；仅丢失一步的代价。

### 代码位置

| 文件 | 改动 |
|---|---|
| `ucx_channel_uct.py` `_fail_all_pending`（~1645）+ `_log_state`（~1174） | keep_link 参数 + 角色分裂 |
| `ucx_channel_ucp.py` 对应位置 | 同上镜像 |

---

## 5. 已中止请求的 step 无限触发断链循环（`1fb7b5ef99`）

### 问题现象

断网早恢复场景：边侧重建后进入 60s 循环——`recv expects stuck` ×6 →
断链 → 重连（gen 递增）→ 积压里下一个死 step 上场 → 永不停止
（实测 gen 涨到 5+ 仍在循环）。

### 根因

断网前积压的 C2E notify（所属请求已被边侧 abort）照常被调批 →
worker 为永不到来的 seqno 提交 DOWN recv → 卡 60s → 断链 → 循环。
云侧早已完成所有请求、空闲，纯被空转拖累。

### 修复方案（含一次失败的教训）

第一版直接**丢弃**死 notify → 正常双请求场景回归（第二请求卡死）：
DOWN 接收队列是严格 seqno FIFO，丢 notify 留下永久洞，后续提交全被 held。
最终方案"**剥行**"：

1. **只对**"hidden>0 且 seqno≥0 且全部请求已终结"的 notify 剥行——批次照常
   构建（UP 水位、stale 结算等副作用全保留），仅清空 `req_ids`/`num_accept_tokens`
   → worker 走既有空批早退（不提交 recv、不跑 lm_head）；
2. `_lwd_skip_down_seqno` 调 plane 的 `skip_seqno` 补 FIFO 洞 + 武装 wire 级
   discard recv（云若补发仍被消费 ACK）；
3. `_lwd_notify_has_live_request` **双键存活判定**：`_lwd_route`（已接纳未
   结算，覆盖 prefix 等待者——修复第一版误杀活请求的回归）优先，
   `self.requests`（未 finish）兜底。

### 代码位置

| 文件 | 改动 |
|---|---|
| `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_scheduler.py` `_lwd_schedule_unembed`（~617） | 剥行分支 |
| 同文件 `_lwd_skip_down_seqno`（~666） | plane.skip_seqno 补洞 |
| 同文件 `_lwd_notify_has_live_request`（~683） | 双键判定 |

---

## 6. plane 单例分裂（`2428688b9b`）

### 问题现象

修复 5 上线后**无断网**的双请求场景第二请求卡死。py-spy：worker 卡在
`LwdTransferFuture.wait:199` 的"deferred future 未绑定"分支（提交被队列
held），帧全部进 early store（1→109→229）。

### 根因

部署的 worker 是 vllm-ascend 的 `LwdWorkerBase`，其
`lwd_get_data_plane()`（ascend 仓）返回**子类** `LwdDataPlane`；
`instance()` 的 `cls._instance = cls()` 把实例写到**子类自己的
`__dict__`**（遮蔽基类属性）。调度器经 vllm 仓基类入口解析到的是
**另一个空的幻影 plane**——`skip_seqno(284)` 落进幻影的 `_pending_skips`
（静默无日志）→ 真队列 `_next_seqno` 卡在 284 → `submit(285)` 被 held。

### 修复方案

`instance()` 显式把实例写到**基类**属性上——基类与子类两个入口解析到
同一对象，谁先构造保留谁的工厂。

### 代码位置

| 文件 | 改动 |
|---|---|
| `vllm/distributed/lwd/lwd_data_plane.py` `instance()`（~52） | `base = LwdDataPlane; ... base._instance = cls()` |

---

## 7. sender 卡死时 listener 不注销 → 重建死循环（`3ab43e5941`）

### 问题现象

断网恢复后边侧重建永远失败：一侧通道 `up gen=1` 后 hello 反复重发无人
应答；另一侧被 listener 以 "unknown token" 拒绝。云侧重建报
`ValueError: duplicate UHC3 token`，连接 `not READY`，边的准入门持续
拒绝新请求（"no adopted connection"）。

### 根因

云释放时 DOWN/send IO 的 `io.shutdown(2.0)` 在 sender join 处 raise →
`self._ch.close()` 从未执行 → serve 通道从未从共享 listener **注销**
（token 仍注册）。恢复后：旧半死通道继续 accept 新连接（"link up
(serve)"），新 `serve_via` 注册同 token 撞 duplicate → 构建失败 →
边重建永远等不到 serviceable → 无限循环。

### 修复方案

`io.shutdown` 重排：sender join 超时**不再提前 raise**——先执行
`self._ch.close()`（其第一行就是 listener 注销；Fix 1 已保证 close 自身
"清理在前、报错在后"），之后再报 TimeoutError（诊断可见性保留，
调用方 Fix 1/2 容错并摘除 IO）。

### 代码位置

| 文件 | 改动 |
|---|---|
| `vllm/distributed/lwd/host/ucx_io.py` `shutdown()`（~449） | close 前移到 sender 存活检查之前 |

---

## 8. 已停止 IO 上的 skip 抛 763（`bfa4d4bcfa`）

### 问题现象

断网后云侧报 `ucx_channel_uct.py:763 RuntimeError`（"ucx channel ... closed"）。

### 根因分析（两个来源，处置不同）

1. **sender 排空积压（预期、自终止、不修）**：Fix 7 后 `ch.close()` 必然
   执行 → `_stopped=True` → 断网时卡在内核调用的 sender 线程返回后处理
   残余队列 → `ch.send → _check_open → 763` → 被 `_sender_loop` 的
   except 捕获（SEND_FAILED 日志 + future 真实错误 + 循环继续）→ 排空后
   遇 sentinel 干净退出。对比修复前（任务永远悬死），严格更好。
2. **`add_skipped` 无防护（需修）**：它是唯一没有 `stopped` 检查的提交入口，
   在已释放 IO 上会裸抛 763 并沿 skip 链（queue → plane → 调用方）向上
   传播，可能打断云侧 pre-recv drain 的中途清理。

### 修复方案

`add_skipped` 开头增加 stopped 检查：已停止即静默返回（帧永不到达，
discard 无意义；队列侧 FIFO 推进已在 `skip_seqno` 基类部分完成）。

### 代码位置

| 文件 | 改动 |
|---|---|
| `vllm/distributed/lwd/host/ucx_io.py` `add_skipped`（~395） | stopped 静默 no-op |

---

## 9. 客户端请求永久无响应（`863689a64e` + `e8740d5cd1`）

### 问题现象

单请求断网，边云双方检测、请求被 abort，但 curl 客户端永久无响应。
且呈现概率性：有些测试 curl 拿到 500，有些永远挂。

### 根因

containment 只调 `abort_requests`（引擎内删请求）并返回空 outputs——
`finish_requests` 只删请求不发输出，**客户端两头等不到任何结果**。
概率性的解释：worker 恰好阻塞在 recv 等待上时 `LwdTransferFailedError`
触发 containment（此路径被 Fix 9 覆盖后能拿到错误）；worker 空闲时
（C2E 断流后无批次可调度）请求静默挂到成员释放路径 abort（同样不发输出）。

### 修复方案

`_lwd_contain_transfer_failure` 在 abort 前捕获各请求 `client_index`、
abort 后逐个发 `_send_finish_outputs_to_client`：
`FinishReason.ERROR + RequestError(code="transfer_failed", retryable=True)`
——复用准入拒绝的现成投递通道（该通道已被 503 拒绝响应证明可用）。
`e8740d5cd1` 补一行 error 级投递日志便于排查。

### 代码位置

| 文件 | 改动 |
|---|---|
| `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py` `_lwd_contain_transfer_failure`（~1267） | clients 捕获 + 逐个发送 + 投递日志 |

### 已知缺口（待后续修复）

成员释放路径的 abort（`begin_release → _lwd_abort_dynamic_requests →
abort_requests`）同样不发客户端输出——Fix 9 只挂在 containment 上。
方案已评审：把客户端错误发送移到 `abort_requests` 覆盖方法（所有 abort
路径统一覆盖的单一咽喉点；containment 的现有发送保留，双发的第二条被
前端幂等丢弃）。

---

## 10. 云 Worker 段错误 → DRAINING 死锁 → 409 死循环（`ff78b10591`）

### 问题现象

断网后云侧日志出现 UCX WARN（"destroying txqp ... with uncompleted
operation"）→ **Worker 进程 SEGFAULT**（栈：`uct_rc_txqp_purge_outstanding →
uct_invoke_completion → _CallPythonObject → P_get`）→ executor 关停 →
连接 `stays DRAINING` → 边侧 `preconnect failed 409 Conflict` 无限重试
（每 60s，13+ 次）→ 连接永不恢复。

### 根因

`UctLink.close()` 的原顺序：

```python
self._fail_pending_comps()   # ① 清空 _pending_comps → holders 被释放
...
u.uct_ep_destroy(ep)         # ② UCT purge outstanding → 调用已释放的回调
```

`uct_ep_destroy` 会以 `CANCELED` 状态**同步调用每个 outstanding op 的完成
回调**（原代码注释"nothing can fire after teardown"是错的）。①把
holders（`uct_completion_t` 结构体 + ctypes 闭包）从引用链上摘除后，
②的 purge 通过悬空指针调用已 GC 的 Python 闭包 → use-after-free → 段错误。

这是 Fix 7 的次生暴露：修复前 `close()` 在更早的地方 raise，链路拆除
根本没执行过；修复后 close 必然执行，purge 才第一次真正走到。

### 修复方案

1. `_make_comp` 的 `_cb` 增加 **CANCELED 分支**：purge 触发的回调只从
   `_pending_comps` 移除 holder、跳过 `on_done()`（相关 op 已被 channel
   失败路径结算过，副作用不能跑两次）；
2. `close()` **删除 `_fail_pending_comps()` 调用**——holders 必须在
   `uct_ep_destroy` 的 purge 全程存活；close 返回后随 link 对象一起消亡；
3. `_fail_pending_comps` 方法删除（唯一调用者就是 close）；
4. `uct.py` 新增导出 `UCS_ERR_CANCELED = -16`。

### 代码位置

| 文件 | 改动 |
|---|---|
| `vllm/v1/lwd_comm/data_comm/uct_link.py` `_make_comp._cb`（~906） | CANCELED 跳过分支 |
| 同文件 `close()`（~944） | 删除 `_fail_pending_comps()` 调用 + 保留 holders 的注释 |
| 同文件（原 ~936） | `_fail_pending_comps` 方法删除 |
| `vllm/v1/lwd_comm/data_comm/uct.py`（~98） | `UCS_ERR_CANCELED = -16` |

---

## 11. 遗留事项

1. **abort 咽喉点统一**（第 9 节已知缺口）：成员释放等路径的 abort 仍无
   客户端输出，方案已评审待实施；
2. **e8740d5cd1 前的部署**：修复 5 上线时曾以 v1（丢 notify）形态引入
   正常双请求回归，已回滚并以剥行方案（v4）重新落地——部署时须确认
   包含 `1fb7b5ef99`（而非其间的回滚态）；
3. `hs_timeout_s=600` 下 connect 可阻塞 600s，断链释放的 join 预算（2s）
   必然超时——孤儿线程窗口（supervisor ≤600s、publish_target 受 TCP
   重传 ~15min 约束）内数据路径安全由修复 3 保证，窗口本身可考虑调优。

## 12. 回归测试矩阵

1. 正常双请求（含相同前缀 prefix 命中）——回归底线；
2. 断网不恢复（单请求）；
3. 断网晚恢复 + 两个新请求；
4. 断网早恢复 + 两个新请求（验证 60s 循环消失、积压快速剥行清空）；
5. 断网恢复后再断一次（验证 serve 侧不再楔死、云不再段错误）；
6. 每项验证：客户端最终收到响应或错误（不再永久挂起）、
   `duplicate UHC3 token` / `unknown token` / `stays DRAINING` /
   segfault 不再出现。
