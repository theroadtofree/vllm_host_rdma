#!/usr/bin/env bash
# gloo_fixport 一键编译安装（容器内执行）
#
# 用法：
#   bash build_and_install.sh                     安装到默认 /vllm-workspace/lwd_gloo
#   bash build_and_install.sh /some/dir           自定义安装目录（命令行参数）
#   LWD_GLOO_INSTALL_DIR=/some/dir bash build_and_install.sh
# 优先级：命令行参数 > 环境变量 > 默认值。目标目录不存在会自动创建（含多级）。
#
# 产物：$INSTALL_DIR/lib/libgloofixport.so
# 构建中间产物在脚本同目录 build/ 下，可随时 rm -rf 重编。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/gloo_fixport.c"
BUILD_DIR="${SCRIPT_DIR}/build"
INSTALL_DIR="${1:-${LWD_GLOO_INSTALL_DIR:-/vllm-workspace/lwd_gloo}}"

[ -f "$SRC" ] || { echo "[gloofix] 错误：找不到源文件 $SRC" >&2; exit 1; }
command -v cmake >/dev/null 2>&1 || { echo "[gloofix] 错误：未安装 cmake" >&2; exit 1; }
command -v gcc >/dev/null 2>&1 || { echo "[gloofix] 错误：未安装 gcc" >&2; exit 1; }

# 安装目录不存在则创建
mkdir -p "$INSTALL_DIR"

echo "[gloofix] 源码   : $SRC"
echo "[gloofix] 构建   : $BUILD_DIR"
echo "[gloofix] 安装到 : $INSTALL_DIR/lib"

cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR"
cmake --build "$BUILD_DIR" -j"$(nproc 2>/dev/null || echo 4)"
cmake --install "$BUILD_DIR"

SO="${INSTALL_DIR}/lib/libgloofixport.so"
[ -f "$SO" ] || { echo "[gloofix] 错误：安装后未找到 $SO" >&2; exit 1; }

echo "[gloofix] 安装完成: $SO"
cat <<EOF

[gloofix] 两侧启动脚本只需追加（在启动 vllm 之前）：
  export LD_PRELOAD=${SO}:\$LD_PRELOAD

[gloofix] 端口段不再手工 export：vllm-ascend worker 建组前从边云 yaml 的
           dp 级 gloo_fixport_base/span 解析并设置（span 缺省=该 DP ranks 数；
           base 缺省=40000，同地址 DP 按 id 排序依次 +span 错开；
           仅 data_plane_comm=device 生效，host 模式整段旁路）。

[gloofix] 防火墙：边<->云 双向放行各 DP 的 [base, base+span) 段
[gloofix] 上线核对：每个 worker 日志恰 1 行 "tag=world ... bind OK"，且
           [lwd-gloofix] rank=N world gloo band [B, B+S) 与 yaml 一致，
           无 [WORLD NOT PINNED] / band exhausted。
           必须与 vllm-ascend 的 patch_distributed.py(GLOO_FIXPORT_TAG 打标)
           同步生效：缺一侧 world 会退回临时端口、被防火墙静默丢包。
EOF
