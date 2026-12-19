#!/bin/bash
# 编译主机端 tirx 基准程序 bench2（对单个模型 .so 反复推理、报平均耗时）。
#
# 用法（WSL2，TVM main/tirx 构建）：
#   TVM_ROOT=~/work/tvm ./tools/host/build_bench2.sh
#   # 之后： ./tools/host/bench2 models/tvm/hand_detector.so [输出个数]
#
# 为什么自己列源文件：tvm-ffi + tvm-tirx runtime 的源码就在检出里，
# 直接编进可执行文件最省事，也避免和已安装的库版本不一致。
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
T="${TVM_ROOT:-$HOME/work/tvm}"
OUT="${OUT:-$HERE/bench2}"

FFI="$T/3rdparty/tvm-tirx/3rdparty/tvm-ffi/src/ffi"
RT="$T/3rdparty/tvm-tirx/src/runtime"
VM="$T/src/runtime/vm"
INC="-I $T/include -I $T/src -I $T/3rdparty/tvm-tirx/include -I $T/3rdparty/tvm-tirx/src \
-I $T/3rdparty/tvm-tirx/3rdparty/tvm-ffi/include \
-I $T/3rdparty/tvm-tirx/3rdparty/tvm-ffi/src \
-I $T/3rdparty/tvm-tirx/3rdparty/tvm-ffi/3rdparty/dlpack/include"
SRCS="$FFI/backtrace.cc $FFI/container.cc $FFI/custom_allocator.cc $FFI/dtype.cc \
$FFI/error.cc $FFI/function.cc $FFI/init_once.cc $FFI/object.cc $FFI/tensor.cc \
$FFI/extra/env_c_api.cc $FFI/extra/env_context.cc $FFI/extra/json_parser.cc \
$FFI/extra/json_writer.cc $FFI/extra/library_module.cc \
$FFI/extra/library_module_dynamic_lib.cc $FFI/extra/library_module_system_lib.cc \
$FFI/extra/module.cc $FFI/extra/reflection_extra.cc $FFI/extra/structural_equal.cc \
$FFI/extra/structural_hash.cc $FFI/extra/structural_mutate.cc \
$FFI/extra/structural_visit.cc $FFI/extra/visit_error_context.cc \
$RT/cpu_device_api.cc $RT/device_api.cc $RT/logging.cc $RT/memory_scope.cc \
$RT/metadata.cc $RT/tensor.cc $RT/thread_pool.cc $RT/threading_backend.cc \
$RT/module.cc $T/src/runtime/timer.cc \
$VM/params.cc $VM/builtin.cc $VM/bytecode.cc $VM/executable.cc $VM/vm.cc"

g++ -std=c++2a -O1 -g -fPIC -DTVM_FFI_USE_LIBBACKTRACE=0 $INC \
    "$HERE/bench2.cpp" $SRCS -rdynamic -o "$OUT" -lpthread -ldl -lm
echo "BUILD_OK: $OUT"
