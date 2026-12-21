# LWD 单主机日志文件设计说明

## 1. 背景与目标

本分支在控制台日志之上增加一套"落盘"机制：

- **一台主机一个文件**：同一次服务启动中，该主机上所有 engine core / worker 进程都往同一个文件追加。
- **不阻塞业务线程**：业务线程只做格式化并入队，磁盘 IO 全部在后台线程。
- **单点负责维护**：轮转、压缩、过期清理只由一个 owner 进程执行，其余进程只跟随。
- **与原生日志配置解耦**：vLLM 的 `dictConfig`、`VLLM_LOGGING_LEVEL`、`logging.disable` 以及 vLLM-Ascend 的日志设置都不能改变 LWD 日志的级别、handler 和落盘行为。

核心实现：`vllm/lwd_log_file.py`（落盘）与 `vllm/lwd_logger.py`（lwd独立 logger）。

## 2. 整体数据流

```mermaid
flowchart LR
    subgraph BP["业务进程（engine core / worker）"]
        A["lwd_file_logger<br/>(lwd.file)<br/>DEBUG 及以上"]
        B["lwd_logger<br/>(lwd)<br/>WARNING 及以上"]
        C["vllm logger<br/>WARNING 及以上"]
        D["vllm_ascend / root<br/>WARNING 及以上"]
        H["LwdLogFileHandler<br/>业务线程内格式化"]
        Q["LwdLogFileQueue<br/>有界队列 8192 条<br/>满则丢弃并计数"]
        W["LwdLogFileWriter 线程<br/>append + 每条 flush"]
        A --> H
        B --> H
        C --> H
        D --> H
        H -->|"put_nowait"| Q --> W
    end
    W --> F[("lwd-&lt;role&gt;-i&lt;id&gt;-&lt;host&gt;.log")]
    M["LwdLogFileMaintenance 线程<br/>（仅 owner，每 1s 检查）"] -->|"size >= 20MB"| R["rename 为<br/>.NNNN.log.pending<br/>并重建活动文件"]
    F --> M
    R --> Cmp["LwdLogFileCompressor 线程<br/>（仅 owner）"]
    Cmp -->|"gzip -> .NNNN.log.gz<br/>并删除超出 max_files 的旧段"| F
```

要点：

- 队列里放的是**已格式化的文本行**，不保留 `LogRecord`，调用方的对象不会被后台线程长期引用。
- 队列满时直接丢弃并计数，下一条成功写出前插入一行 `WARNING ... file log queue full, dropped N records (pid=...)`。
- 每条记录写完立即 `flush`：若留在缓冲区，owner 轮转后这条记录会被追加到已压缩的段里而丢失。空闲 1s 也会 flush 一次。
- 任何写失败（磁盘满、权限等）都会**关闭文件日志**并在 stderr 打印 `[LWD] ...`，业务进程继续运行。

## 3. 目录与文件命名

```text
/root/lwd/logs/                                   LOG_DIR
└── 20261217T093012/                              run_stamp = LWD_LOG_RUN_STAMP（YYYYmmddTHHMMSS）
    ├── lwd-edge-i0-<hostname>.log                活动文件（所有进程追加）
    ├── lwd-edge-i0-<hostname>.0001.log.gz        已压缩的轮转段
    ├── lwd-edge-i0-<hostname>.0002.log.pending   已轮转、等待压缩
    ├── lwd-edge-i0-<hostname>.0003.log.gz.tmp    压缩中的半成品（启动时清理）
    └── .lwd-edge-i0-<hostname>.rotate.lock       owner 锁
```

- 文件名只含 `role` / `instance_id` / `hostname`，**不含 pid**，这是"一主机一文件"的关键。
- 非 `YYYYmmddTHHMMSS` 形状的目录不会被识别为 run 目录，也不会被清理。

### 3.1 每类记录的格式

**普通记录行**：格式与控制台一致，由 `lwd_logger._FORMAT`（`lwd` / `lwd.file`）或 `vllm.logger._FORMAT`（`vllm` / `vllm_ascend` / `root`）格式化，两条格式串当前字段相同：

```text
<VLLM_LOGGING_PREFIX>(<process_name> pid=<pid>) <LEVEL> <MM-DD HH:MM:SS> [<file>:<lineno>] <message>
```

示例（`VLLM_LOGGING_PREFIX` 默认为空）：

```text
(EngineCore pid=12345) INFO 12-17 09:30:12 [vllm.py:1514] [LWD][qos] comm=host ...
```

- 时间戳格式为 `%m-%d %H:%M:%S`，不带年份。
- `file` 是调用点源文件的基本名，`lineno` 是打日志的那一行；文件 handler 不启用相对路径缩短。
- 文件里没有 ANSI 颜色码，换行符是 `\n`（控制台用 `\r\n`）。
- 多行消息的续行重复表头：消息里每个 `\n` 之后都加上 `<VLLM_LOGGING_PREFIX>(<process_name> pid=<pid>) <LEVEL> <asctime> [<file>:<lineno>]`，与控制台行为一致。

**文件头行**：每个进程每次打开活动文件时写一行，字段 `opened` 为 `YYYY-mm-dd HH:MM:SS`，`max_file_size` 单位为字节：

```text
# lwd file log process=worker role=edge-i0 pid=1234 host=edge-01 opened=2026-12-17 09:30:12 max_file_size=20971520 max_files=10 compress=True
```

```text
WARNING 12-17 09:30:12 [Lwd] file log queue full, dropped 3 records (pid=1234)
```

## 4. 哪些记录会进文件

`configure_lwd_log_file` 共挂 5 个 `LwdLogFileHandler`，它们共享同一个 sink：

| logger | 文件 handler 级别 | 格式 | 说明 |
| --- | --- | --- | --- |
| `lwd.file`（`lwd_file_logger`） | DEBUG | LWD 格式 | 调用点显式标记"值得保留"的记录，**无论控制台级别如何都进文件**。该 logger `propagate=False`，不会在控制台或文件中重复出现 |
| `lwd`（`lwd_logger`） | WARNING | LWD 格式 | 未显式标记的 LWD 记录，只保留 WARNING 及以上 |
| `vllm` | WARNING | vLLM 格式 | 只能看到 `VLLM_LOGGING_LEVEL` 放行的记录；默认 INFO 级别下 INFO 不进文件 |
| `vllm_ascend` | WARNING | vLLM 格式 | 同上，不改其级别 |
| `root` | WARNING | vLLM 格式 | 其他原生 logger（含第三方库）的 WARNING 及以上；同样不改其级别 |

## 5. 关键参数

### 5.1 模块常量（`vllm/lwd_log_file.py`）

| 常量 | 默认值 | 含义 |
| --- | --- | --- |
| `LOG_FILE_ENABLED` | `True` | 总开关；关闭后任何进程都不写文件 |
| `LOG_DIR` | `/root/lwd/logs` | 根目录，每次服务启动一个 `<run_stamp>` 子目录 |
| `MAX_FILE_SIZE_MB` | `20` | 活动文件达到该大小即轮转 |
| `MAX_FILES` | `10` | 每个主机文件保留的轮转段数量，超出删最旧 |
| `MAX_RUN_DIRS` | `5` | `LOG_DIR` 下保留的 run 目录数 |
| `COMPRESS` | `True` | 轮转段是否 gzip；关闭后仍是 `.log` 且同样受 `MAX_FILES` 限制 |
| `GZIP_LEVEL` | `3` | 压缩级别，偏向速度 |
| `LWD_FILE_LEVEL` | `WARNING` | `lwd_logger` 记录进文件的最低级别 |
| `LWD_FILE_LOGGER_LEVEL` | `DEBUG` | `lwd_file_logger` 记录进文件的最低级别 |
| `VLLM_FILE_LEVEL` | `WARNING` | `vllm` / `vllm_ascend` / `root` 记录进文件的最低级别 |
| `QUEUE_SIZE` | `8192` | 业务线程与写线程之间的有界队列容量 |
| `FLUSH_INTERVAL_S` | `1.0` | 队列空闲多久 flush 一次 |
| `MAINTENANCE_INTERVAL_S` | `1.0` | owner 检查活动文件大小的周期 |
| `COMPRESS_QUIET_S` | `0.2` | 轮转段大小多久不变才视为"安静" |
| `COMPRESS_MAX_WAIT_S` | `5.0` | 等待安静的上限 |
| `JOIN_TIMEOUT_S` | `5.0` | 关闭时等待后台线程的时长 |
| `RUN_DIR_MIN_AGE_S` | `300` | 小于该年龄的 run 目录绝不删除（其他进程可能仍在写） |
| `PROCESS_KINDS` | `("engine_core", "worker")` | 允许写文件的进程类型；其他值抛 `ValueError` |

磁盘占用估算（单个 `role/instance` 文件）：活动文件 20MB + 10 个轮转段。`COMPRESS=True` 时轮转段通常压缩到原来的几分之一；`COMPRESS=False` 时单次启动最多约 220MB，保留 5 次启动约 1.1GB。

**注意：以上均为模块级常量，目前没有对应的 CLI 参数或环境变量，调整需要改代码。**

## 6. 代码接入点

| 位置 | 作用 |
| --- | --- |
| `vllm/lwd_log_file.py` | sink、队列、writer、轮转、压缩、run 目录管理 |
| `vllm/lwd_logger.py` | `lwd_logger` / `lwd_file_logger`、`ensure_lwd_logging`、文件 handler 挂载 |
| `vllm/logger.py:291` | dictConfig 之后恢复 LWD 日志状态 |
| `vllm/v1/engine/utils.py:262`、`vllm/entrypoints/launchers/dp_supervisor.py:403` | 生成 run stamp |
| `vllm/v1/engine/core.py:1460`、`vllm/v1/executor/multiproc_executor.py:969` | 进程入口启动文件日志 |
| `vllm/config/vllm.py:1514` | 启动配置记录改走 `lwd_file_logger` |
| `tests/test_lwd_log_file.py` | 共享文件名、轮转压缩、保留上限、follower 跟随、owner 互斥、run 目录清理、级别过滤 |

## 7. 调用点约定

- **关键记录**（启动配置、链路建立、握手结果、资源发现、版本信息）用 `lwd_file_logger`，保证进文件。
- **一般 LWD 记录**用 `lwd_logger`，WARNING 及以上自动进文件。
- 不要再用 `vllm.logger.logger` 打 LWD 记录：它受 `VLLM_LOGGING_LEVEL` 影响，且只有 WARNING+ 进文件。
- 无法 import `vllm` 的独立脚本可回退到普通 logger（参见 `vllm/v1/lwd_comm/data_comm/uct.py` 的 try/except 写法）。
- 后续 DFX 能力（线程栈、状态快照）可用 `lwd_log_file_path()` 拿到活动文件路径，把输出放在同一目录。

`lwd_file_logger` 是 `vllm/lwd_logger.py` 里定义好的模块级 `logging.Logger` 实例（名字 `lwd.file`）。调用点直接导入这个实例，不需要每个模块再调用 `init_logger`：

```python
from vllm.lwd_logger import lwd_file_logger

lwd_file_logger.info("[uct] libuct bindings loaded: %s", _REV)
lwd_file_logger.debug("...")
```

- 方法与普通 `logging.Logger` 相同：`debug` / `info` / `warning` / `error` / `exception` / `critical`，消息参数用 `%s` 占位，格式化推迟到真正输出时。
- 接受 `logging.Logger` 参数的辅助函数可以直接传入，例如 `log_lwd_config(lwd_file_logger, self.lwd_config)`（`vllm/config/vllm.py:1514`）。
- 控制台输出由 `VLLM_LWD_LOG_LEVEL` 控制（默认 `DISABLE`，不打印）；文件 handler 级别是 DEBUG，所以无论控制台是否显示，调用点发出的记录都会写进文件。该 logger 设置了 `propagate=False`，记录不会经 `lwd` 或 `root` 再写一次。
- 独立脚本的回退写法：

```python
try:
    from vllm.lwd_logger import lwd_file_logger
except ImportError:
    import logging

    lwd_file_logger = logging.getLogger(__name__)
```

## 8. 已知限制

- 依赖 `fcntl`，仅支持 Linux；`LOG_DIR` 硬编码为 `/root/lwd/logs`。
- 多进程以行为单位交错追加，文件内不保证跨进程的时间顺序。
- 参数全部为常量，运行期不可配置。
- 仅在解析出 `lwd_config` 的 LWD 部署中生效。
