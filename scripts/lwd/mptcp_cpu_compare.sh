#!/bin/bash
# mptcp_cpu_compare.sh — 对比多份 cpu_probe 报告,输出 MPTCP 增量
# 用法: ./mptcp_cpu_compare.sh <baseline报告> <mptcp报告> [更多报告...]

set -eu
BASELINE=$1; shift
REPORTS="$@"

extract() {
    local f=$1 key=$2
    grep "^${key}" "$f" | head -1 | sed "s/^${key} //"
}

echo "==================== MPTCP CPU IMPACT COMPARISON ===================="
printf "%-28s %12s %10s %10s %10s %10s %10s\n" \
    "Metric" "Baseline" "MPTCP-1sf" "Delta-1sf" "MPTCP-Nsf" "Delta-Nsf" "Unit"
echo "-------------------------------------------------------------------"

# 聚合指标
for key in AGG SOFTIRQ CTX_SWITCH NET CPU_EFF; do
    b=$(extract "$BASELINE" "$key")
    m1=$(extract "${REPORTS%% *}" "$key")
    printf "%-28s %12s %10s\n" "$key" "$b" "$m1"
done

echo ""
echo "Usage flow:"
echo "  1. Run benchmark with plain TCP:     ./mptcp_cpu_probe.sh 120 tcp-baseline"
echo "  2. Run benchmark with MPTCP 1-flow:  ./mptcp_cpu_probe.sh 120 mptcp-1sf"
echo "  3. Run benchmark with MPTCP N-flow:   ./mptcp_cpu_probe.sh 120 mptcp-3sf"
echo "  4. Compare: ./mptcp_cpu_compare.sh /tmp/cpu_probe_tcp-baseline_*.txt /tmp/cpu_probe_mptcp-1sf_*.txt"
echo ""
echo "Key comparison: CPU_EFF core_sec_per_gb — lower = better CPU efficiency"
echo "  MPTCP vs TCP overhead = (mptcp_cpg - tcp_cpg) / tcp_cpg × 100%"
