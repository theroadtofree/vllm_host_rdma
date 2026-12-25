#!/usr/bin/env bash
# [LWD] host pin 内存占用查看：系统总量 + 按进程明细 + reg 事件实时追踪
#
# 用法：
#   bash pin_mem.sh                     一次性报告
#   bash pin_mem.sh -t 5                每 5 秒刷新一次（Ctrl-C 退出）
#   bash pin_mem.sh -T                  报告一次 + bpftrace 实时追踪 reg 事件（Ctrl-C 退出）
#   bash pin_mem.sh -T -p <pid>         只追踪指定进程的 reg 事件
#   bash pin_mem.sh -T -p <pid> -d 60   追踪 60 秒后自动停止
#   LWD_PIN_MIN_MB=10 bash pin_mem.sh   只显示 pin>=10MiB 的进程（默认 0：全部非零）
#
# pin 内存的两个来源与各自的记账：
#   - mlock 类：torch/acl pinned host buffer、用户显式 mlock
#     -> /proc/meminfo 的 Mlocked、/proc/<pid>/status 的 VmLck
#   - RDMA pin 类：UCX MR 注册（uct_md_mem_reg / ibv_reg_mr，内核 FOLL_PIN）
#     -> 主线内核无 per-process 计数；openEuler / RHEL8 系内核在
#        /proc/<pid>/status 提供 VmPin，本脚本检测到就一并显示
#
# -T 实时追踪（检测到系统装有 bpftrace 才执行，需 root）：
#   VmPin/VmLck 只是总量，/proc 层面看不出"谁申请的"；-T 用 bpftrace 抓注册事件：
#   - kprobe  umem 注册入口            所有 verbs MR 注册（含 inline ibv_reg_mr_iova2、
#     peer_mem 路径），打印 addr/len/进程 —— 何时/哪段
#   - uprobe  libibverbs:ibv_reg_mr    注册参数 + 用户态调用栈 —— 谁申请的
#   - kprobe 符号自动探测（bpftrace -l，kallsyms 兜底）：优先 __ib_umem_get
#     （ib_umem_get/_peer 的共同内层入口，单点全覆盖且不重复计数），不可挂时
#     改用导出 wrapper。运行内核与预期不符时 bpftrace 会报
#     "xxx is not traceable" 并跳过——脚本会自动改挂实际可用的符号
#   - [UR] 只覆盖走经典 ibv_reg_mr 符号的调用，inline 路径以 [KR] 事件兜底；
#     UCX rcache 命中不触发 reg_mr，只有 miss 才有事件
#   - uprobe 用户栈依赖帧指针，缺帧指针的库栈可能不完整，以 [KR] 为准
#
# 注意：
#   - 若本机无 VmPin 字段，RDMA（UCX MR）pin 不会体现在下列数字里，
#     应用侧用 [ucx-mr] 日志核对：每进程 UCX 池 pin =
#     通道数 x blocks-per-channel x block_bytes（默认边/云每连接对
#     UP N x 128MiB + DOWN N x 32MiB，N=blocks-per-channel）
#   - 容器内运行时 /proc 视角受限（系统总量取决于挂载方式，
#     按进程只可见本容器进程）；系统总量建议在宿主机上跑

set -euo pipefail

usage() {
    awk 'NR > 1 && /^#/  { sub(/^# ?/, ""); print }
         NR > 1 && !/^#/ { exit }' "$0" >&2
    exit 2
}

interval=""
trace=0
tpid=""
tsecs=""
while getopts "t:Tp:d:" opt; do
    case "$opt" in
        t) interval="$OPTARG" ;;
        T) trace=1 ;;
        p) tpid="$OPTARG" ;;
        d) tsecs="$OPTARG" ;;
        *) usage ;;
    esac
done

min_mb=${LWD_PIN_MIN_MB:-0}
case $min_mb in
    '' | *[!0-9]*) min_mb=0 ;;
esac
min_kib=$((min_mb * 1024))

case $tpid in
    *[!0-9]*) usage ;;
esac
case $tsecs in
    *[!0-9]*) usage ;;
esac
if [ "$tsecs" = "0" ]; then
    tsecs=""
fi
if [ "$trace" -eq 1 ] && [ -n "$interval" ]; then
    usage
fi
if [ "$trace" -eq 0 ] && [ -n "$tpid$tsecs" ]; then
    usage
fi

kib2mib() {
    awk -v k="$1" 'BEGIN { printf "%.1f", k / 1024 }'
}

has_vmpin() {
    grep -q '^VmPin:' /proc/self/status
}

report_once() {
    echo "===== $(date '+%F %T')  LWD pin 内存报告 ====="

    echo
    echo "-- 系统总量 (/proc/meminfo) --"
    awk '/^(MemTotal|Mlocked|Unevictable):/ {
            printf "  %-14s %10.1f MiB\n", $1, $2 / 1024
        }' /proc/meminfo

    echo
    echo "-- 按进程 pin 占用（VmLck=mlock 类，VmPin=RDMA pin 类）--"
    if ! has_vmpin; then
        echo "  [提示] 本机 /proc/<pid>/status 无 VmPin 字段：RDMA (UCX MR) pin 不计入下列数字"
    fi
    printf "  %-9s %-16s %11s %11s %11s  %s\n" \
        PID NAME VmLck_MiB VmPin_MiB RSS_MiB CMDLINE

    local rows="" pid status name vlck vpin vrss cmd
    local total_lck=0 total_pin=0
    for status in /proc/[0-9]*/status; do
        [ -r "$status" ] || continue
        pid=${status#/proc/}
        pid=${pid%/status}
        read -r name vlck vpin vrss < <(
            awk '/^Name:/  { n = $2 }
                /^VmLck:/ { l = $2 }
                /^VmPin:/ { p = $2 }
                /^VmRSS:/ { r = $2 }
                END { printf "%s %d %d %d\n", n, l + 0, p + 0, r + 0 }' \
                "$status" 2>/dev/null) || continue
        local pin=$((vlck + vpin))
        [ "${pin:-0}" -gt 0 ] || continue
        [ "$pin" -ge "$min_kib" ] || continue
        total_lck=$((total_lck + vlck))
        total_pin=$((total_pin + vpin))
        cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | cut -c1-60)
        rows+="$pin $pid $name $vlck $vpin $vrss $cmd"$'\n'
    done

    if [ -n "$rows" ]; then
        while read -r pin pid name vlck vpin vrss cmd; do
            [ -n "${pid:-}" ] || continue
            printf "  %-9s %-16s %11s %11s %11s  %s\n" \
                "$pid" "$name" "$(kib2mib "$vlck")" "$(kib2mib "$vpin")" \
                "$(kib2mib "$vrss")" "$cmd"
        done < <(printf '%s' "$rows" | sort -rn)
        echo "  -------------------------------------------------------------"
        printf "  %-9s %-16s %11s %11s\n" \
            合计 "-" "$(kib2mib "$total_lck")" "$(kib2mib "$total_pin")"
    else
        echo "  (无 pin>0 的进程；或当前 /proc 视角不可见——容器内请到宿主机跑)"
    fi

    echo
    echo "应用侧核对：RDMA pin (UCX MR) 看进程日志的 [ucx-mr] 行；"
    echo "每进程 UCX 池 pin = 通道数 x blocks-per-channel x block_bytes"
}

# ---------- -T 追踪部分：定位 libibverbs ----------
find_libibverbs() {
    local p
    p=$( { ldconfig -p 2>/dev/null || true; } |
        awk '/libibverbs\.so/{for (i = 1; i < NF; i++) if ($i == "=>") {print $(i + 1); exit}}')
    if [ -n "$p" ] && [ -e "$p" ]; then
        echo "$p"
        return 0
    fi
    for p in /usr/lib64/libibverbs.so.1 /usr/local/lib/libibverbs.so.1 \
             /usr/lib/aarch64-linux-gnu/libibverbs.so.1 /usr/lib/libibverbs.so.1; do
        if [ -e "$p" ]; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

# ---------- -T 追踪部分：解析可挂的 umem kprobe 符号 ----------
# 优先 bpftrace -l（权威：它列出的才真正可挂），不可用时退回 kallsyms。
# __ib_umem_get 是 ib_umem_get/_peer 的共同内层入口，单点全覆盖且不重复计数。
resolve_umem_kprobes() {
    local raw sym probes kallsyms
    kallsyms=${KALLSYMS:-/proc/kallsyms}
    raw=$( { bpftrace -l 'kprobe:*umem*' 2>/dev/null || echo __BT_LIST_UNAVAILABLE__; } )

    if [ "$raw" != "__BT_LIST_UNAVAILABLE__" ]; then
        if grep -qx 'kprobe:__ib_umem_get' <<<"$raw"; then
            echo 'kprobe:__ib_umem_get'
            return 0
        fi
        for sym in ib_umem_get ib_umem_get_peer; do
            if grep -qx "kprobe:$sym" <<<"$raw"; then
                probes+="${probes:+, }kprobe:$sym"
            fi
        done
    elif grep -qE '[[:space:]]__ib_umem_get$' "$kallsyms" 2>/dev/null; then
        echo 'kprobe:__ib_umem_get'
        return 0
    else
        for sym in ib_umem_get ib_umem_get_peer; do
            if grep -qE "[[:space:]]${sym}\$" "$kallsyms" 2>/dev/null; then
                probes+="${probes:+, }kprobe:$sym"
            fi
        done
    fi

    if [ -n "$probes" ]; then
        echo "$probes"
        return 0
    fi
    return 1
}

# ---------- -T 追踪部分：bpftrace uprobe + kprobe ----------
run_trace() {
    local tpid=$1 tsecs=$2
    local pred="" hint kprobes="" kprobe_block="" uprobe_block="" ibv prog

    if ! command -v bpftrace >/dev/null 2>&1; then
        echo
        echo "未检测到 bpftrace，跳过实时追踪（报告功能不受影响）"
        return 0
    fi
    if [ "$(id -u)" -ne 0 ]; then
        echo
        echo "bpftrace 需要 root：请 sudo 重跑，或去掉 -T 只要报告"
        return 0
    fi

    if [ -n "$tpid" ]; then
        pred="/pid == $tpid/"
        hint="目标进程 $tpid"
    else
        hint="全部进程"
    fi
    if [ -n "$tsecs" ]; then
        hint="$hint，${tsecs}s 后自动停止"
    else
        hint="$hint，Ctrl-C 结束"
    fi

    if kprobes=$(resolve_umem_kprobes); then
        :
    else
        kprobes=""
    fi

    if ibv=$(find_libibverbs); then
        if nm -D "$ibv" 2>/dev/null | grep -qw ibv_reg_mr; then
uprobe_block="
uprobe:${ibv}:ibv_reg_mr ${pred}
{
	printf(\"[UR] %s pid=%d reg_mr addr=%lx len_kb=%lu\n\", comm, pid, arg1, arg2/1024);
	print(ustack);
}"
        else
            echo "提示：$ibv 未检出 ibv_reg_mr 导出符号（或 nm 不可用），仅运行 kprobe"
        fi
    else
        echo "提示：未找到 libibverbs，仅运行 kprobe（注册事件仍全覆盖，仅缺用户态栈）"
    fi

    if [ -z "$kprobes" ] && [ -z "$uprobe_block" ]; then
        echo
        echo "找不到任何可挂的探针（umem kprobe 符号缺失或不可探测，且无 uprobe），无法实时追踪。排查："
        echo "  uname -r                                     # 运行内核版本（需与带 VmPin 的 openEuler 内核一致）"
        echo "  bpftrace -l 'kprobe:*umem*'                 # bpftrace 实际能挂的 umem 符号"
        echo '  grep -E " (ib_umem_get|ib_umem_get_peer|__ib_umem_get)$" /proc/kallsyms'
        echo "  若 kallsyms 有符号但 bpftrace 报 not traceable：多为 bpftrace 与内核不匹配，或容器内 kallsyms/kprobe 受限"
        return 0
    fi
    if [ -z "$kprobes" ]; then
        echo "提示：未找到可挂的 umem kprobe 符号，仅运行 uprobe（inline 注册路径的兜底事件缺失）"
    fi

    if [ -n "$kprobes" ]; then
kprobe_block="
${kprobes} ${pred}
{
	printf(\"[KR] %s pid=%d addr=%lx len_kb=%lu\n\", comm, pid, arg1, arg2/1024);
}"
    fi

    prog=$(cat <<EOF
BEGIN
{
	printf("== pin_mem 实时追踪（${hint}）==\n");
}

${kprobe_block}
${uprobe_block}
EOF
)

    echo
    echo "   [KR] ${kprobes:-（无）} —— 所有 verbs MR 注册（addr/len/进程）"
    if [ -n "$uprobe_block" ]; then
        echo "   [UR] uprobe:${ibv}:ibv_reg_mr —— 注册参数 + 用户态调用栈（谁申请的）"
    else
        echo "   [UR] （未启用：无 libibverbs 或无导出符号）"
    fi
    echo
    if [ -n "$tsecs" ]; then
        timeout -s INT --preserve-status "$tsecs" bpftrace -e "$prog"
    else
        bpftrace -e "$prog"
    fi
}

if [ "$trace" -eq 1 ]; then
    report_once
    run_trace "$tpid" "$tsecs"
elif [ -n "$interval" ]; then
    case $interval in
        '' | *[!0-9]*) usage ;;
    esac
    while true; do
        report_once
        sleep "$interval"
    done
else
    report_once
fi
