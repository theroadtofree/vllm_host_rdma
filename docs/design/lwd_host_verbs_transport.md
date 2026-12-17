# LWD host 数据面 verbs 传输设计（UHC3）

> **评审请求**：批准在 `data_plane_comm: host` 下将传输内核从 UCX 替换为直接
> ibverbs RC 实现（UHC3 wire），以适配"边纯客户端"的网络拓扑。
> **改动面**：vllm 侧 `vllm/v1/lwd_comm/data_comm/` 新增 `verbs.py`、
> `vrb_link.py`，重写 `ucx_channel.py` 的传输内核；删除 `ucx_ucp.py`、
> `ucx_link.py`；`ucx_pool.py` 小改（MR 注册钩子）。**vllm-ascend 侧零改动**。
> **主要风险**：ctypes 直调 ibverbs 的结构体布局需与目标机 libibverbs 核对；
> hns 无 UD/rdma_cm，无先例的开源库可整体借用（参照 CANN hcomm 自建实现）。
> **怎么验**：假 ibverbs 单测（沿用假 libucp 方法）→ 1E1C 真机单通道
> eager/put 回环 → edge_share 2×2 → 与 ib_write_bw 对比吞吐。
> 状态：设计中｜基线：UHC1（`9deaaae775` / `d38608acb`）｜参照：
> `C:\cann\hcomm`（host_rdma_connection.cc、transport_heterog_raw_roce.cc）、
> `C:\libfabric`（分层哲学）、UHC2 实验分支 `uhc2-cm-experiment`（教训）。

## 1. 背景与约束

网络拓扑（防火墙政策，决定一切）：

| 流量 | 状态 |
| --- | --- |
| 边 → 云 TCP（目标 = yaml `data_port`） | 允许 |
| 任何额外新增 TCP 端口/范围（两侧） | 不允许 |
| 云 → 边新建 TCP（任何端口） | 不允许 |
| RoCE（UDP 4791，双向，含回向 ACK） | 允许（实测过） |

结论链（已在 UHC2 实验中完整验证）：UCX 的 wireup 需要 per-worker 内部
TCP 监听 + 双向新建连接，被该政策否决；rdma_cm/UD 在 hns 上缺失，
libfabric 的 verbs 路径同样不可用；CANN hcomm 的 device/host 两个平面
均采用"应用自持 TCP + 既有连接上交换 QP 属性 + 直接 modify"模式，
是本平台上被产品验证过的唯一形态。本设计把该模式移植到 LWD。

## 2. 总体形态

```text
每条 channel（UP 或 DOWN，独立 token/池/线程，UHC1 骨架不变）：

  边 ──常驻 TCP──▶ 云:data_port            ← 唯一 TCP，边发起，握手后不关闭
        │  UHC3 握手（1 个 RTT）：token/session/max_msg
        │  + 两对 QP 的 {qpn, psn, gid, gid_idx} + 块池 {addr, rkey}×n
        ▼
  [tag QP]  RC SEND 双向：eager 帧（8B tag 头 + payload）、doorbell、ACK
  [data QP] RC WRITE：大帧写入对端预发布槽位（rkey 定位）
        │
        ▼  数据全部走 RoCE；TCP 上只剩建链期交换 + 内核 keepalive 探测
```

与 UHC1 的差别只有两点：握手交换的载荷（worker 地址 → QP/rkey）、
握手 TCP 用完即关 → 常驻（作为存活检测通道）。UHC1 的
put/doorbell/ACK 协议本来就是 verbs 语义（`_put_send` 注释明确依赖
"RC CQE = 数据已落地"），本次它从可选路径变成大帧的唯一路径。

## 3. 分层与文件布局

| 文件 | 职责 | 对照旧文件 |
| --- | --- | --- |
| `verbs.py`（新） | libibverbs ctypes 绑定：PD/CQ/QP/MR/WR/WC 结构与函数、GID 查询、错误码表 | 取代 `ucx_ucp.py` |
| `vrb_link.py`（新） | 一条链路的 verbs 资源：PD、tag/data 两对 QP、CQ、块池 MR 注册、握手属性打包/解析、`ibv_modify_qp` 三段序列（INIT→RTR→RTS） | 取代 `ucx_link.py` |
| `ucx_channel.py`（重写内核） | `LwdUcxChannel`/`LwdUcxListener` 公共接口不变；握手改 UHC3；收发内核换 ibv post/poll；`_ChanLink` 持有 `_VrbLink` | 保留文件名 |
| `ucx_pool.py`（小改） | 块对象增加 `mr`（本地 lkey + 远端 rkey） | — |
| `ucx_port.py` / `ucx_daemon.py` | 不动（只依赖 `LwdUcxChannel`/`LwdUcxConfig` 公共面） | — |
| vllm-ascend 侧 | **零改动**（qos 走 `LwdUcxConfig.traffic_class/sl`，已是通道私有信息，作用于 QP modify） | — |

## 4. UHC3 握手协议（wire 格式）

沿用 UHC1 的"固定头 + body"单往返结构，字段替换：

<<<<<<< HEAD
```
=======
```text
body:  tag_qp  { gid(16B), qpn(u32), psn(u32), gid_idx(u32) }
       caps    { slot_addr(u64) + rkey(u32) + rsvd(u32) } × n_slots
```

- `session`：进程级随机（UHC1 `_HS_SESSION` 原样），驱动 peer-restart 检测；
- `token`：blake2b(edge:cloud:dp:channel)，listener 据此路由到 channel（UHC1 机制原样）；
- `max_msg` = 本端块大小，校验两侧一致（UHC1 语义原样）；
- `put_thresh`：v3 中默认取 64KB（大帧一律走 put； eager 上限见 §7）；
- caps 与 UHC1 的 put-caps 结构同构（每槽 addr + rkey），verbs rkey 为
  定长 u32，两侧天然同版本；不需要 worker 地址——**这正是 wire 换版的原因**，
  两侧必须同批升级（magic 校验 fail-fast）。

## 5. 连接与监听模型

- **云**：`LwdUcxListener` = data_port 上的裸 TCP listener（UHC1 原样）。
  accept 后读定长头，按 token 路由到目标 channel 的 `_accept_fd`；
  **连接交给 channel 后保持打开**（UHC1 是握手完 `c_close(fd)`，v3 删除该关闭）。
- **边**：supervisor 线程 connect → 发 UHC3 hello → 等回包（`hs_timeout_s`
  语义不变）→ 失败重试退避（UHC1 语义不变）。
- **存活检测**：常驻 TCP 设 `SO_KEEPALIVE`（idle 5s / intvl 1s / cnt 3，
  对齐原 `UCX_KEEPALIVE_INTERVAL=5` 的设计意图）。TCP 断 = 对端死 =
  `on_broken` → 边侧重连、云侧等待新连接（UHC1 语义）。QP 错误
  （poll 到错误 WC）走同一 `_fail_all_pending` 路径。
- **QoS**：不再有 ctx 级注入；`traffic_class/sl` 在 QP modify 的
  `ah_attr.grh.traffic_class` / `ah_attr.sl` 上设置（两对 QP 同值，
  值来自通道 cfg，即拓扑 qos）。

## 6. verbs 资源模型（每条链路）

<<<<<<< HEAD
```
=======
```text
>>>>>>> wtt/main
PD (per link) ─┬─ CQ_send ── tag QP ── WR 池（预构建）
               ├─ CQ_send ── data QP ─ WR 池（预构建）
               └─ MR × n_blocks（每块一个 MR：LOCAL_WRITE | REMOTE_WRITE）
recv 侧：每块预先 post 一个 recv WR（tag QP），完成回调后重贴
```

- **WR 预构建**（关键性能设计）：每块/每槽的 `ibv_send_wr` + `ibv_sge`
  结构在链路建立时一次性分配并绑定块地址/lkey；每次发送只改
  `sge.length`（eager）或 `sge.addr/length + wr.wr.rdma.remote_addr`
  （put），然后一次 `ibv_post_send` ctypes 调用——与 UHC1 的
  `ucp_put_nbx` 调用粒度一致（每帧 1-2 次 ctypes 调用，帧率 ~100/s/channel）。
- **GID 选择**：握手前用 TCP 连接的本端 IP 匹配设备 GID 表
  （`ibv_query_gid` 循环取 RoCEv2 GID），得 `gid_idx`；gid 全量进握手。
- **CQ 轮询**：IO 线程 1ms 节拍（UHC1 `_run` 节拍不变）`ibv_poll_cq`
  批量取 32 个 WC，派发到既有 `_on_send_done/_on_recv_done` 式回调。
- **QP modify 参数**（附录 A 完整表）：`path_mtu` 取端口 active_mtu；
  retry_cnt=7 / retry_time=20 / rnr_retry=7（hcomm 同值）。

## 7. 数据路径（映射到既有机制）

| UHC1 机制 | UHC3 实现 |
| --- | --- |
| eager 帧无帧头（UCX tag 匹配） | RC 无 tag 匹配 → **8B 应用头（tag）** + payload；recv 完成从 WC 取 `byte_len`、从块首 8B 取 tag → `_deliver`（`_USER_TAG_MASK` 剥离语义保留） |
| `ucp_tag_send_nbx`（小帧） | 拷入已注册暂存块（复用 `acquire_staging` 池）→ tag QP `ibv_post_send` |
| UCX rndv（大帧，`UCX_RNDV_THRESH=512/put_zcopy`） | **`_put_send` 路径成为大帧唯一路径**：data QP `ibv_post_send(WR_RDMA_WRITE)` 写入对端槽位（握手 caps 的 addr+rkey）→ WRITE CQE 后发 doorbell（tag QP，`_DB` 16B 原样）→ 对端 `_on_doorbell` 消费 → ACK（`_AKP` 原样）→ ACK 门控槽位复用 |
| 保序 | 单 QP 内 RC 天然有序；跨 QP（write→doorbell→ack）由既有协议次序保证（doorbell 只在 WRITE CQE 回调里发——UHC1 注释已论证此语义对 RC 成立） |
| `recv/recv_into/recv_discard` | post/重贴 recv WR + 既有 `_expects`/early-store 配对（RC 有序是其超集，配对逻辑不变） |
| `acquire_staging/release_staging` | 不变（块即 MR，lkey 直接可用） |

## 8. 线程模型

完全沿用 UHC1：每 channel 一个 supervisor（边）/accept（云）线程 +
一个 IO 线程（独占 QP/CQ 轮询与完成派发）+ 任务队列。云侧**回到每
channel 独立资源**（无 UCP conn_request 约束，UHC2 的共享
worker/tag 前缀/串行握手/posts 撤回等机制全部不需要）。

## 9. 错误、重连、对端重启

- 断链：TCP RST/keepalive 超时 或 QP 错误 WC → `_fail_all_pending`
  （UHC1 语义）→ 边 supervisor 重建（新 TCP + 新 QP 对 + 新 hello），
  云 accept 新连接替换旧链。
- 对端重启：session 指纹变化 → `on_peer_restart`（UHC1 语义原样）。
- 云侧收到无法路由的 token：读头、回错误、关连接（UHC1 行为）。
- 可观测性（UHC2 的正面遗产）：`_build_link` 分步 error 日志
  （ctx→TCP→握手→QP modify→首个 WR）平移到 verbs 路径。

## 10. 不改动面

- `LwdUcxChannel` 公共 API、`LwdUcxConfig`（put_thresh 默认值调整除外）、
  块池/seqno/反压/doorbell/ACK 协议、断链/重启语义；
- `ucx_io.py`、`lwd_host_channels.py`、`lwd_host_transfer_queue.py`
  全部不动（vllm-ascend 零改动）；
- `ucx_port.py`/`ucx_daemon.py` sidecar 模式自动继承（依赖公共面）。

## 11. 分阶段交付

| 阶段 | 内容 | 出口判据 |
| --- | --- | --- |
| P1 | `verbs.py` 绑定 + `vrb_link.py`（PD/QP/CQ/MR/modify）+ UHC3 握手 + eager SEND 收发 | 1E1C 真机：hello→QP up→小帧回环，`ss` 只见 data_port 一条 TCP |
| P2 | put 路径（WRITE+doorbell+ACK，复用既有机制）+ 大帧压测 | 单通道 ≥ ib_write_bw 的 80%（≥2GB/s） |
| P3 | 重连/重启/keepalive + 分步日志 + 假 ibverbs 单测（dispatch/握手/WR 字段/重连状态机） | edge_share 2×2 拉起 + 断链注入恢复 |
| P4 | 性能调优（WR 合批、CQ 事件通道可选项）与回归全量 | 与 UCX 基线（1127-2 记录的 2.5GB/s）持平或更好 |

## 12. 风险与对策

| 风险 | 对策 |
| --- | --- |
| ctypes 结构与目标机 libibverbs 布局不符 | 附录 B 清单逐字段对照 `infiniband/verbs.h`（目标机 `dpkg -L libibverbs-dev`）；假 ibverbs 单测锁定 argtypes 语义（UHC2 的 str/bytes、cast、CLIENT_SERVER 三个坑的方法论） |
| hns GID 表/RoCEv2 匹配 | P1 首项即真机打印 gid 表；hcomm `PrepareModifyInfo` 的字段集为核对基准 |
| per-frame ctypes 开销 | WR 预构建后每帧 1-2 次调用（与 UHC1 同粒度）；若 profiling 超标，加 C shim 于同接口后（vllm csrc 基建现成） |
| verbs rkey 语义（内核态驱动差异） | P1 用 `ibv_write_bw` 同场对拍（同一 MR 注册路径） |
| UHC2 回滚后环境残留（部署机文件） | 部署清单同步替换 `data_comm` 全部文件 |

## 附录 A：QP modify 参数表

<<<<<<< HEAD
```
=======
```text
>>>>>>> wtt/main
INIT : pkey_index=0, port_num=<TCP 本端口所在 port>, qp_access_flags=0
RTR  : dest_qp_num=<对端 qpn>, rq_psn=<对端 psn>, max_dest_rd_atomic=1,
       min_rnr_timer=12, path_mtu=<port active_mtu>,
       ah_attr: is_global=1, grh.dgid=<对端 gid>, grh.sgid_index=<本端 gid_idx>,
                grh.hop_limit=1, traffic_class=<qos.tc>, dlid=0, sl=<qos.sl>
RTS  : timeout=20, retry_cnt=7, rnr_retry=7, sq_psn=<本端 psn>,
       max_rd_atomic=1
（数值取自 hcomm transport_heterog_raw_roce / host_rdma_connection 的
 生产参数；path_mtu/psn 以查询为准）
```

## 附录 B：ctypes 结构核对清单（verbs.py 必须逐字段对照）

`ibv_context, ibv_pd, ibv_cq, ibv_qp, ibv_mr, ibv_gid, ibv_port_attr,
ibv_qp_init_attr, ibv_qp_attr, ibv_ah_attr, ibv_send_wr, ibv_sge,
ibv_wc, ibv_recv_wr`；函数：`ibv_open_device/get_device_list/
query_port/query_gid/reg_mr/dereg_mr/create_cq/create_qp/modify_qp/
post_send/post_recv/poll_cq/destroy_*`。

## 附录 C：P1 实施进展与续接要点（2026-12-02）

**已完成：** `uct.py`（libuct 绑定，全 API argtypes 绑定+组件发现）+
`uct_link.py`（UctLink：worker/iface/ep/memh + 地址交换 + AM/put/progress），
编译 lint 全绿。原 verbs.py/vrb_link.py 已删（ABI 方案否决）。

**P1-C（ucx_channel.py 内核重写）开工要点：**

1. **握手 UHC3**：magic `b"UHC3\0\0\0\0"`，头 `"!8sQQQIII"`
   （magic/max_msg/session/token/n_slots/caps_len/put_thresh），body =
   `link.pack_addresses()` + `caps`（每块 addr u64 + rkey_len u32 + rkey blob）。
   边侧发→云侧回（单往返）。`_hs_pack/_hs_parse` 参照 UHC2 的
   `_hs2_*` 重写（无 worker 地址字段）。
2. **TCP 常驻**：`_build_link`/`_build_from_fd` 中删除 `c_close(fd)`；
   两侧加 `SO_KEEPALIVE`（idle 5s / intvl 1s / cnt 3）。
3. **`_ChanLink`** → `UctLink`（ucx_link.py 的 `_UcxLink` 换成
   `UctLink(dev,tl)`）。`create_ep` → `link.connect(peer_addrs)`。
   设备名选择：从云侧 IP 的路由 netdev 推导（`ip route get` 对应的
   RoCE 设备，如 `rocep131s0f1`），或拓扑配置新字段 `device_name`。
4. **收发内核**：
   - 小帧（≤64KB 或非 staging 块）：`link.am_bcopy(tag, payload_bytes)`
   - 大帧：`link.put_zcopy(addr, size, blk_index, peer_addr, peer_rkey, comp)`
<<<<<<< HEAD
     + doorbell `link.am_bcopy(tag|DOORBELL, _DB pack)`
=======
     - doorbell `link.am_bcopy(tag|DOORBELL, _DB pack)`
>>>>>>> wtt/main
   - 接收：`uct_iface_set_am_handler(_AM_ID, cb)` 的 cb 里解析 8B tag
     header → 走 `_deliver`/`_on_doorbell`/`_send_ack`（UHC1 机制不变）
5. **完成派发**：删除全部 UCP ctypes 回调（`_send_cb/_recv_cb` 等），
   zcopy 的 `_Completion` 回调在 `uct_iface_progress` 内触发（走 Python
   CFUNCTYPE），AM 接收同。IO 线程的 `_progress_link` 换成
   `link.progress()`。
6. **QoS**：`UCX_TLS` env 仍有效（`uct_iface_config_read` 读环境），
   `IB_TRAFFIC_CLASS/IB_SL` 已通过 `LwdUcxConfig` → env 注入（原有路径）。
7. **块池**：每块的 memh 挂在 link 上（`link.block_memh[blk.index]`），
   块池代码（ucx_pool.py）零改动。

**P1-D（收尾）**：删 `ucx_ucp.py`/`ucx_link.py`；假 libuct 回归
（同假 libucp 方法：CFUNCTYPE + argtypes 锁调用语义）；编译 lint。
