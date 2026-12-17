# gloo_fixport —— LD_PRELOAD 拦截 bind(0)，仅把 world 组的 gloo 监听端口
# 圈进固定段（边云防火墙最小化）。机制与使用约束见 gloo_fixport.c 文件头。
#
# 本目标必须保持独立 .so，绝不能编入/链入 vllm 本体：它需要在进程加载
# libc 之前被 LD_PRELOAD 抢占符号，链进 vllm 二进制在语义上不成立。
#
# 默认安装位置：/vllm-workspace/lwd_gloo/lib/libgloofixport.so
#（推荐直接用同目录的 build_and_install.sh 一键完成；手工等价于：
#   cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/vllm-workspace/lwd_gloo
#   cmake --build build
#   cmake --install build
# ）

cmake_minimum_required(VERSION 3.16)
project(gloofixport LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON) # _GNU_SOURCE / RTLD_NEXT 需要 gnu 扩展

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(gloofixport SHARED gloo_fixport.c)
set_target_properties(gloofixport PROPERTIES
    OUTPUT_NAME gloofixport
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(gloofixport PRIVATE -O2 -Wall -Wextra)

# dlsym：glibc < 2.34 需要 -ldl；>= 2.34 并入 libc，找不到时跳过即可
find_library(DL_LIB dl)
if(DL_LIB)
    target_link_libraries(gloofixport PRIVATE ${DL_LIB})
endif()

# 未显式指定 -DCMAKE_INSTALL_PREFIX 时的默认安装前缀
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "/vllm-workspace/lwd_gloo" CACHE PATH
        "gloofixport install prefix" FORCE)
endif()

install(TARGETS gloofixport LIBRARY DESTINATION lib)
