#!/bin/bash
# mptcp_cpu_probe.sh — MPTCP CPU 影响采集器(零外部依赖,容器内直接跑)
#
# 用法: ./mptcp_cpu_probe.sh <标签> [引擎PID]
#   标签:     报告名,如 "tcp-baseline" / "mptcp-1sf" / "mptcp-3sf"
#   引擎PID:  可选,采集该进程的线程级 CPU
#
# 模式: 启动后打印提示,等你在测试完成后按 Ctrl+C 停止。
#       持续时间自动从两帧 /proc/uptime 差值计算。
#
# 注意: 所有 awk 数值输出均用 printf "%.0f"(非裸 print),
#       防止 busybox/mawk 对 >2^31 的大数输出科学计数法(8.12e+11)
#       导致 bash 算术 $((...)) 报 "invalid arithmetic operator"。

set -eu
LABEL=${1:-run}
PID=${2:-}
TICKS=$(getconf CLK_TCK)
OUTFILE="/tmp/cpu_probe_${LABEL}_$(date +%s).txt"

# --------------------------------------------------------------- snapshot

snap_total() {   # 聚合:6 字段(user system idle iowait irq softirq),纯整数
    awk '/^cpu /{printf "%.0f %.0f %.0f %.0f %.0f %.0f\n",$2,$4,$5,$6,$7,$8}' /proc/stat
}
snap_stat() {   # 每核:7 字段(cpuN user system idle iowait irq softirq),%s 保留原始文本
    awk '/^cpu[0-9]/ {printf "%s %s %s %s %s %s %s\n",$1,$2,$4,$5,$6,$7,$8}' /proc/stat
}
snap_ctxt() {
    awk '/^ctxt/{printf "%.0f\n",$2}' /proc/stat
}
snap_softirq_total() {
    awk '/^NET_RX:/{rx=0;for(i=2;i<=NF;i++)rx+=$i}
         /^NET_TX:/{tx=0;for(i=2;i<=NF;i++)tx+=$i}
         END{printf "%.0f %.0f\n",rx,tx}' /proc/softirqs
}
snap_proc() {
    if [ -n "$PID" ] && [ -d "/proc/$PID/task" ]; then
        for t in /proc/$PID/task/*/stat; do
            awk '{printf "%s %s %s\n",$1,$14+$15,$2}' "$t" 2>/dev/null || true
        done
    fi
}
snap_netdev() {
    awk '/:/&&!/lo:/{gsub(/:/,"");rx+=$2;tx+=$10}END{printf "%.0f %.0f\n",rx,tx}' /proc/net/dev
}
snap_mptcp() {
    if [ -r /proc/net/mptcp ]; then cat /proc/net/mptcp
    else echo "mptcp-proc-unavailable"; fi
}

# --------------------------------------------------------------- frame A
STAT_A=$(snap_stat)
TOTAL_A=$(snap_total)
CTXT_A=$(snap_ctxt)
SOFT_A=$(snap_softirq_total)
PROC_A=$(snap_proc)
NET_A=$(snap_netdev)
MPTCP_A=$(snap_mptcp)
START_UPTIME=$(awk '{printf "%.1f\n",$1}' /proc/uptime)

# --------------------------------------------------------------- wait
echo ""
echo "  ╔════════════════════════════════════════════════════════╗"
echo "  ║  CPU PROBE: ${LABEL}"
if [ -n "$PID" ]; then
echo "  ║  Engine PID: ${PID}"
else
echo "  ║  Engine PID: (not given — system-level only)"
fi
echo "  ║  Snapshot taken. Run your benchmark now.               ║"
echo "  ║  Press Ctrl+C here when the test is COMPLETE.          ║"
echo "  ╚════════════════════════════════════════════════════════╝"
echo ""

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
END_UPTIME=$(awk '{printf "%.1f\n",$1}' /proc/uptime)

DURATION=$(awk "BEGIN{printf \"%d\n\", $END_UPTIME - $START_UPTIME}")
[ "$DURATION" -le 0 ] && DURATION=1

# --------------------------------------------------------------- helpers
core_delta() {
    awk -v dur="$DURATION" '
        NR==FNR { a[$1]=$2" "$3" "$4" "$5" "$6" "$7; next }
        {
            if ($1 in a) {
                split(a[$1], prev, " ")
                printf "%s %.0f %.0f %.0f %.0f %.0f\n", $1, $2-prev[1], $3-prev[2], $4-prev[3], $6-prev[5], $7-prev[6]
            }
        }
    ' <(echo "$STAT_A") <(echo "$STAT_B")
}

# --------------------------------------------------------------- report
{
echo "=== CPU PROBE: ${LABEL} ==="
echo "duration=${DURATION}s ticks=${TICKS} cores=$(nproc) pid=${PID:-none}"

# ---- 聚合(6 字段 = 6 变量,printf %.0f 保证整数)
read u1 s1 i1 w1 irq1 sirq1 <<< "$TOTAL_A"
read u2 s2 i2 w2 irq2 sirq2 <<< "$TOTAL_B"
du=$((u2-u1)); ds=$((s2-s1)); di=$((i2-i1)); dw=$((w2-w1))
dirq=$((irq2-irq1)); dsirq=$((sirq2-sirq1))
total_j=$((du+ds+di+dw+dirq+dsirq))
[ $total_j -le 0 ] && total_j=1
echo "AGG user%=$((du*10000/total_j)).$((du*100000/total_j%10)) sys%=$((ds*10000/total_j)).$((ds*100000/total_j%10)) soft%=$((dsirq*10000/total_j)).$((dsirq*100000/total_j%10)) idle%=$((di*10000/total_j)).$((di*100000/total_j%10))"

# ---- 每核摘要
echo "PER-CORE (cpu_id user% sys% soft%):"
core_delta | head -8 | awk '{
    tot=$2+$3+$4+$5+$6; if(tot<=0)tot=1
    printf "  %-6s %3d.%03d %3d.%03d %3d.%03d\n",$1,$2*100/tot,$2*100000/tot%1000,$3*100/tot,$3*100000/tot%1000,$6*100/tot,$6*100000/tot%1000
}'
echo "  ... ($(nproc) cores total; full data in raw section)"

echo "TOP-5 CORES BY SOFTIRQ DELTA (jiffies over ${DURATION}s):"
core_delta | sort -k6 -rn | head -5 | awk '{
    printf "  %s softirq=%d sys=%d user=%d\n",$1,$6,$3,$2
}'

# ---- softirq 计数器(printf %.0f 保证整数)
read rxa txa <<< "$SOFT_A"
read rxb txb <<< "$SOFT_B"
echo "SOFTIRQ NET_RX=$((rxb-rxa)) NET_TX=$((txb-txa))"

# ---- 上下文切换(printf %.0f 保证整数)
echo "CTX_SWITCH rate=$(( (CTXT_B-CTXT_A)/DURATION ))/s"

# ---- 网络(printf %.0f 保证整数)
read nra nta <<< "$NET_A"
read nrb ntb <<< "$NET_B"
rx_bytes=$((nrb-nra))
tx_bytes=$((ntb-nta))
rx_gb=$(awk "BEGIN{printf \"%.3f\", $rx_bytes/1073741824}")
tx_gb=$(awk "BEGIN{printf \"%.3f\", $tx_bytes/1073741824}")
echo "NET rx=${rx_gb}GB tx=${tx_gb}GB"

# ---- CPU 效率
total_core_sec=$(awk "BEGIN{printf \"%.1f\", ($du+$ds+$dirq+$dsirq)*$DURATION/$TICKS/$(nproc)}")
total_gb=$(awk "BEGIN{printf \"%.3f\", ($rx_bytes+$tx_bytes)/1073741824}")
[ "$(awk "BEGIN{print ($total_gb<0.001)?1:0")" = "1" ] && total_gb=0.001
cpu_per_gb=$(awk "BEGIN{printf \"%.2f\", $total_core_sec/$total_gb}")
echo "CPU_EFF core_sec_per_gb=${cpu_per_gb} (aggregate_core_sec=${total_core_sec} total_gb=${total_gb})"

# ---- 引擎进程线程级(awk 关联数组对齐,printf %.0f 保证整数)
if [ -n "$PID" ] && [ -n "$PROC_A" ] && [ -n "$PROC_B" ]; then
    echo "ENGINE THREADS (jiffies delta over ${DURATION}s):"
    awk -v dur="$DURATION" -v ticks="$TICKS" '
        NR==FNR { a[$1]=$2; next }
        { if ($1 in a) {
            d=$2-a[$1]
            if (d > 0) printf "  tid=%s name=%s jiffies=%.0f pct=%.1f%%\n",$1,$3,d,d*100.0/dur/ticks
        } }
    ' <(echo "$PROC_A") <(echo "$PROC_B") | sort -t= -k4 -rn | head -12
fi

# ---- MPTCP
echo "MPTCP_PROC before: $(echo "$MPTCP_A" | head -1)"
echo "MPTCP_PROC after:  $(echo "$MPTCP_B" | head -1)"

# ---- 原始每核差分
echo ""
echo "=== RAW per-core delta (user sys idle irq softirq) ==="
core_delta
echo "=== END ${LABEL} ==="
} | tee "$OUTFILE"

echo ""
echo "  Report saved to: $OUTFILE"
echo "  Duration: ${DURATION}s (auto from uptime delta)"
