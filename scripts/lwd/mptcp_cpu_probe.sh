#!/bin/bash
# mptcp_cpu_probe.sh — MPTCP CPU 影响采集器(零外部依赖,容器内直接跑)
#
# 用法: ./mptcp_cpu_probe.sh <标签> [引擎PID]
#   标签:     用于对比的报告名,如 "tcp-baseline" / "mptcp-1sf" / "mptcp-3sf"
#   引擎PID:  可选,采集该进程的线程级 CPU(UCX 进度线程 / sock parity 线程)
#
# 模式: 启动后打印 "Collecting... Ctrl+C to stop",等你在性能测试完成后按 Ctrl+C。
#       两帧快照(启动时/停止时)的差分即为该时段的平均值。
#       持续时间自动从两帧时间戳计算,不需要预先估算。
#
# 原理: /proc 直读 + 差分;不依赖 sysstat/mpstat/perf。
# 输出: 一份结构化报告到 stdout 和文件,供 compare 脚本对比。

set -eu
LABEL=${1:-run}
PID=${2:-}
TICKS=$(getconf CLK_TCK)
OUTFILE="/tmp/cpu_probe_${LABEL}_$(date +%s).txt"
START_TS=$(date +%s)

# --------------------------------------------------------------- snapshot
snap_stat() {
    awk '/^cpu[0-9]/ {printf "%s %s %s %s %s %s %s %s\n",$1,$2,$4,$5,$6,$7,$8,$9}' /proc/stat
}
snap_total() {
    awk '/^cpu /{print $2,$4,$5,$6,$7,$8,$9}' /proc/stat
}
snap_ctxt() {
    awk '/^ctxt/{print $2}' /proc/stat
}
snap_softirq_total() {
    awk '/^NET_RX:/{rx=0;for(i=2;i<=NF;i++)rx+=$i}
         /^NET_TX:/{tx=0;for(i=2;i<=NF;i++)tx+=$i}
         END{print rx,tx}' /proc/softirqs
}
snap_proc() {
    if [ -n "$PID" ] && [ -d "/proc/$PID/task" ]; then
        for t in /proc/$PID/task/*/stat; do
            awk '{printf "%s %s %s\n",$1,$14+$15,$2}' "$t" 2>/dev/null || true
        done
    fi
}
snap_netdev() {
    awk '/:/&&!/lo:/{gsub(/:/,"");rx+=$2;tx+=$10}END{print rx,tx}' /proc/net/dev
}
snap_mptcp() {
    if [ -r /proc/net/mptcp ]; then
        cat /proc/net/mptcp
    else
        echo "mptcp-proc-unavailable"
    fi
}

# --------------------------------------------------------------- frame A
STAT_A=$(snap_stat)
TOTAL_A=$(snap_total)
CTXT_A=$(snap_ctxt)
SOFT_A=$(snap_softirq_total)
PROC_A=$(snap_proc)
NET_A=$(snap_netdev)
MPTCP_A=$(snap_mptcp)
START_MONO=$(awk '/^btime/{print $2}' /proc/stat >/dev/null 2>&1 && echo ok || echo ok)
# 更精确的起始时刻:用 /proc/uptime 的第一个字段
START_UPTIME=$(awk '{printf "%.1f", $1}' /proc/uptime)

# --------------------------------------------------------------- wait
echo ""
echo "  ╔════════════════════════════════════════════════════════╗"
echo "  ║  CPU PROBE: ${LABEL}"
if [ -n "$PID" ]; then
echo "  ║  Engine PID: ${PID} (thread-level collection enabled)"
else
echo "  ║  Engine PID: (not given — system-level only)"
fi
echo "  ║                                                          ║"
echo "  ║  Snapshot taken. Now run your benchmark.                 ║"
echo "  ║  Press Ctrl+C here when the test is COMPLETE.           ║"
echo "  ╚════════════════════════════════════════════════════════╝"
echo ""

# Ctrl+C 触发 trap,sleep 被打断,脚本继续执行后续代码
trap 'echo "\n  [Probe] Stopping — capturing final snapshot...\n"' INT TERM
sleep 99999999 || true

# --------------------------------------------------------------- frame B
STAT_B=$(snap_stat)
TOTAL_B=$(snap_total)
CTXT_B=$(snap_ctxt)
SOFT_B=$(snap_softirq_total)
PROC_B=$(snap_proc)
NET_B=$(snap_netdev)
MPTCP_B=$(snap_mptcp)
END_UPTIME=$(awk '{printf "%.1f", $1}' /proc/uptime)

# 实际持续时间(秒,由两帧 uptime 差计算)
DURATION=$(awk "BEGIN{printf \"%d\", $END_UPTIME - $START_UPTIME}")
[ "$DURATION" -le 0 ] && DURATION=1

# --------------------------------------------------------------- report
{
echo "=== CPU PROBE: ${LABEL} ==="
echo "duration=${DURATION}s ticks=${TICKS} cores=$(nproc) pid=${PID:-none}"

# ---- 聚合
read u1 s1 i1 w1 irq1 sirq1 <<< "$TOTAL_A"
read u2 s2 i2 w2 irq2 sirq2 <<< "$TOTAL_B"
du=$((u2-u1)); ds=$((s2-s1)); di=$((i2-i1)); dw=$((w2-w1))
dirq=$((irq2-irq1)); dsirq=$((sirq2-sirq1))
total_j=$((du+ds+di+dw+dirq+dsirq))
[ $total_j -le 0 ] && total_j=1
echo "AGG user%=$((du*10000/total_j)).$((du*100000/total_j%10)) sys%=$((ds*10000/total_j)).$((ds*100000/total_j%10)) soft%=$((dsirq*10000/total_j)).$((dsirq*100000/total_j%10)) idle%=$((di*10000/total_j)).$((di*100000/total_j%10))"

# ---- 每核(前 8 核)
echo "PER-CORE (cpu_id user% sys% soft%):"
paste <(echo "$STAT_A") <(echo "$STAT_B") | head -8 | while read name u1 s1 i1 w1 irq1 sirq1 u2 s2 i2 w2 irq2 sirq2; do
    du=$((u2-u1)); ds=$((s2-s1)); di=$((i2-i1)); dsirq=$((sirq2-sirq1))
    tot=$((du+ds+di+dsirq)); [ $tot -le 0 ] && tot=1
    printf "  %-6s %3d.%03d %3d.%03d %3d.%03d\n" "$name" \
        $((du*100/tot)) $((du*100000/tot%1000)) \
        $((ds*100/tot)) $((ds*100000/tot%1000)) \
        $((dsirq*100/tot)) $((dsirq*100000/tot%1000))
done
echo "  ... (all $(nproc) cores; full data in raw section)"

# 每核 softirq 最高 5 核
echo "TOP-5 CORES BY SOFTIRQ DELTA (jiffies over ${DURATION}s):"
paste <(echo "$STAT_A") <(echo "$STAT_B") | while read name u1 s1 i1 w1 irq1 sirq1 u2 s2 i2 w2 irq2 sirq2; do
    echo "$name $((sirq2-sirq1)) $((s2-s1)) $((u2-u1))"
done | sort -k2 -rn | head -5 | while read name sirq sys usr; do
    echo "  $name softirq=${sirq} sys=${sys} user=${usr}"
done

# ---- softirq 计数器
read rxa txa <<< "$SOFT_A"; read rxb txb <<< "$SOFT_B"
echo "SOFTIRQ NET_RX=$((rxb-rxa)) NET_TX=$((txb-txa))"

# ---- 上下文切换
echo "CTX_SWITCH rate=$(( (CTXT_B-CTXT_A)/DURATION ))/s"

# ---- 网络(字节)
read nra nta <<< "$NET_A"; read nrb ntb <<< "$NET_B"
rx_bytes=$((nrb-nra)); tx_bytes=$((ntb-nta))
rx_gb=$(awk "BEGIN{printf \"%.3f\", $rx_bytes/1073741824}")
tx_gb=$(awk "BEGIN{printf \"%.3f\", $tx_bytes/1073741824}")
echo "NET rx=${rx_gb}GB tx=${tx_gb}GB"

# ---- CPU 效率(核·秒/GB,双向合计)
total_core_sec=$(awk "BEGIN{printf \"%.1f\", ($du+$ds+$dirq+$dsirq)*$DURATION/$TICKS/$(nproc)}")
total_gb=$(awk "BEGIN{printf \"%.3f\", ($rx_bytes+$tx_bytes)/1073741824}")
[ "$(awk "BEGIN{print ($total_gb<0.001)?1:0")" = "1" ] && total_gb=0.001
cpu_per_gb=$(awk "BEGIN{printf \"%.2f\", $total_core_sec/$total_gb}")
echo "CPU_EFF core_sec_per_gb=${cpu_per_gb} (aggregate_core_sec=${total_core_sec} total_gb=${total_gb})"

# ---- 引擎进程线程级(如果给了 PID)
if [ -n "$PID" ]; then
    echo "ENGINE THREADS (jiffies delta over ${DURATION}s):"
    comm -12 <(echo "$PROC_A" | awk '{print $1}' | sort) \
             <(echo "$PROC_B" | awk '{print $1}' | sort) | while read tid; do
        a=$(echo "$PROC_A" | awk -v t="$tid" '$1==t{print $2}')
        b=$(echo "$PROC_B" | awk -v t="$tid" '$1==t{print $2}')
        name=$(echo "$PROC_B" | awk -v t="$tid" '$1==t{print $3}')
        [ -n "$a" ] && [ -n "$b" ] && echo "  tid=$tid name=$name jiffies=$((b-a)) pct=$(( (b-a)*100/DURATION/TICKS ))%"
    done | sort -t= -k4 -rn | head -12
fi

# ---- MPTCP 计数器差分
echo "MPTCP_PROC before: $(echo "$MPTCP_A" | head -1)"
echo "MPTCP_PROC after:  $(echo "$MPTCP_B" | head -1)"

# ---- 原始数据(供深入分析)
echo ""
echo "=== RAW /proc/stat per-core delta ==="
paste <(echo "$STAT_A") <(echo "$STAT_B") | while read name u1 s1 i1 w1 irq1 sirq1 u2 s2 i2 w2 irq2 sirq2; do
    echo "$name $((u2-u1)) $((s2-s1)) $((i2-i1)) $((irq2-irq1)) $((sirq2-sirq1))"
done
echo "=== END ${LABEL} ==="
} | tee "$OUTFILE"

echo ""
echo "  Report saved to: $OUTFILE"
echo "  Duration: ${DURATION}s (auto-calculated from uptime delta)"
