# TVM v0.19 后端（Relay + GraphRuntime）实测

本分支是 TVM main（tirx/Relax）之外的**备选后端**：用经典 TVM v0.19 的
Relay + GraphRuntime 路径重新部署同一组模型，验证「换一条成熟路径能否更快」。

## 结论先行（设备实测，单手）

| 后端 | palm | landmark | emb+cls | 整帧 | 备注 |
|---|---:|---:|---:|---:|---|
| MNN | ~9.2 ms（PC） | ~8.6 ms | <0.1 ms | **~44 ms** | 基准 |
| **TVM v0.19（NHWC + depthwise HWOI + 精简 layout）** | **~22–29 ms** | **~17–20 ms** | <1 ms | **~40–48 ms** | 当前默认；已接近 MNN |
| TVM v0.19（NHWC + depthwise HWOI，未精简 layout） | ~25–47 ms | ~19–36 ms | <1 ms | ~43–80 ms | 上一版 |
| TVM v0.19（NHWC，depthwise 未优化） | ~67 ms | ~49 ms | <1 ms | ~116 ms | 旧默认（depthwise 走通用调度） |
| TVM v0.19（NCHW） | ~99–133 ms | ~104–108 ms | <1 ms | ~207 ms | 更旧布局 |
| TVM main（tirx，并行化） | ~146–197 ms | ~130–158 ms | <1 ms | ~305 ms | 热跑升至 400–800 ms |
| TVM main（串行） | ~293 ms | ~292 ms | <1 ms | ~587 ms | |

- v0.19(NHWC + depthwise HWOI + 精简 layout) 是当前最快形态：**整帧 ~40–48 ms**，
  比未优化的 NHWC 版快 **2.5x**，比 NCHW 版快 **4.5x**，比 main 分支快 **6.5x**，
  已与 MNN 同一量级。
- 主机对照（x86 跑 arm_cpu 调度）：v0.19 NCHW palm 18–19 ms，NHWC
  28–34 ms——**主机与真机结论相反**，布局类优化必须以真机为准（见下）。

## 为什么 v0.19 更快

- target 带 `-device=arm_cpu` 时，TVM 会选用 `python/tvm/topi/arm_cpu/`
  里的 **ARM 专用调度**（NEON 向量化 + 并行 + 分块 + weight prepack 思路）；
  main 分支把这套调度重构掉了，默认只生成通用串行内核。
- GraphRuntime 的算子执行路径更成熟，没有 VM 字节码与并行 kernel 的额外开销。

代价：v0.19 是旧架构（Relay/GraphRuntime），新特性（Relax、tvm-ffi、TIRx）
不在其中；本项目保留 main 后端（`HG_BACKEND=tvm`）与 v0.19 后端
（`HG_BACKEND=tvm019`）两条路径供对比。

## 布局优化：NHWC（已设为默认）

`tools/compile_tvm_models_v019.py` 默认用 `ConvertLayout` 把卷积/池化/上采样
转为 **NHWC + HWIO** 内核布局（`--layout nchw` 可切回）。

**真机实测（稳态带手帧）**：

| 布局 | palm | landmark | 整帧 |
|---|---:|---:|---:|
| NCHW | 99.1 ms | 107.8 ms | 207.2 ms |
| **NHWC** | **66.9 ms** | **48.5 ms** | **115.7 ms** |
| 提升 | 32% | 55% | **44%** |

**重要教训：主机实验会骗人。** 同一改动在主机（x86 跑 `-device=arm_cpu`
调度）上反而更慢（19.0 → 28.1/34.2 ms），因为 ARM 的 NHWC spatial-pack 模板
在 x86 上不占优；真机 ARM 上则明显更快。**布局/调度这类硬件相关优化，必须
以真机为准**，主机数字只能作为下界参考。

NHWC 的代价：`ConvertLayout` 会插入若干 `layout_transform` kernel（NCHW↔NHWC
转置），kernel 总数从 108 增到 164；本模型上转置开销远小于卷积收益。

## depthwise 布局：HWOI（已设为默认，最大的一次收益）

`ConvertLayout` 把所有 conv2d 统一设成 `HWIO`，但 **depthwise conv2d 需要
`HWOI`** 才会走 ARM 的 NEON 优化调度：

- `python/tvm/relay/op/strategy/arm_cpu.py` 里，NHWC depthwise 只有在
  `kernel_layout == "HWOI"` 时才注册 `topi.arm_cpu.schedule_depthwise_conv2d_nhwc`；
  否则退化成 `conv2d_generic.schedule_depthwise_conv2d_nhwc`（通用循环）。
- 本项目的 palm 有 28 个、landmark 有 16 个 depthwise conv2d，**44 个全部**
  落在通用路径上——这是之前 ~116 ms 的主要来源。

**做法**：编译时把 depthwise 的权重转置（`HWIO → HWOI`）并改标注
（`compile_tvm_models_v019.py::fix_depthwise_hwoi`，默认开启，
`--no-depthwise-hwoi` 可关闭）。编译期那条
`depthwise_conv2d with layout NHWC is not optimized` 告警会消失。

**真机实测（稳态带手帧，2 线程）**：

| 变体 | palm | landmark | 整帧 |
|---|---:|---:|---:|
| NHWC + depthwise HWIO（旧默认） | 65–68 ms | ~49 ms | ~115 ms |
| **NHWC + depthwise HWOI（新默认）** | **22–30 ms** | **~20 ms** | **~42–53 ms** |
| 提升 | ~2.4x | ~2.4x | **~2.3x** |

**正确性**：主机对拍（同一随机输入、baseline vs HWOI）所有输出
**maxdiff = 0**，语义完全一致；真机标签 `Open_Palm` 正常。

**注意**：HWOI 版的 `graph.json` 会变大（palm 91 KB → 131 KB），因为多了
布局变换节点；但运行时收益远大于这点图解析开销。

## 精简 layout_transform（2026-12-19，第二次明显收益）

`ConvertLayout` 会在「支持 NHWC 的算子」与「不支持 NHWC 的算子」之间插入
`layout_transform`。逐算子 profiling 显示它占 palm 主机耗时的 **12.6%**
（1.37 / 10.84 ms），palm 图里有 **97 个** layout_transform kernel。

**根因**：`nn.bias_add` 在 TVM v0.19 里**没有注册 `FInferCorrectLayout`**，
ConvertLayout 无法把它转成 NHWC，于是每个 `conv + bias_add` 对都会产生
两次转置（NHWC→NCHW→NHWC），共 126 个。

**做法**：给 v0.19 的 `nn.bias_add` 补一个布局推断（
`tools/patches/tvm-v019-bias-add-layout.patch`，44 行），按数据布局调整
`axis`（NCHW→1，NHWC→3），然后重编 TVM：

```bash
cd ~/work/tvm-v019
git apply <proj>/tools/patches/tvm-v019-bias-add-layout.patch
cmake --build build --parallel 4
```

编译脚本的 `ConvertLayout` 配置也随之扩展为：

```python
{
    "nn.conv2d": ["NHWC", "HWIO"],
    "nn.max_pool2d": ["NHWC"],
    "nn.upsampling": ["NHWC"],
    "nn.reshape": ["NHWC"],
    "nn.prelu": ["NHWC"],
    "nn.bias_add": ["NHWC"],
    "image.resize2d": ["NHWC"],
}
```

**效果**：

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| palm layout_transform 调用数 | 199 | **131** |
| palm layout_transform kernel | 97 | **64** |
| landmark layout_transform kernel | 很多 | **1** |
| palm graph.json | 131 KB | 111 KB |
| 真机整帧（单手） | ~43–80 ms | **~40–48 ms** |

**正确性**：主机对拍（NCHW vs 新 NHWC 配置）所有输出 **maxdiff = 0**；
真机标签 `Open_Palm` 正常。

**注意**：这个补丁改的是 TVM 源码，换 TVM 检出或升级版本后需要重新应用；
`tools/patches/` 里保留了 patch 文件。

## 搭建步骤（已在 WSL2 完成）

### 1. 源码与子模块

```bash
# 从现有 TVM 仓库克隆并检出 tag
git clone /mnt/h/work/deploy_model/tvm ~/work/tvm-v019
cd ~/work/tvm-v019 && git checkout v0.19.0
# 网络不佳时用镜像初始化三个必需子模块（dmlc-core/dlpack/rang）
git submodule update --init 3rdparty/dmlc-core 3rdparty/dlpack 3rdparty/rang
```

### 2. 构建（LLVM 18，CPU-only）

```bash
cd ~/work/tvm-v019 && mkdir -p build && cd build
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DUSE_LLVM=/usr/lib/llvm-18/bin/llvm-config \
  -DUSE_CUDA=OFF -DUSE_OPENCL=OFF -DUSE_LIBBACKTRACE=OFF -DUSE_RPC=ON
cmake --build . --parallel 4      # 内存有限建议 -j4，过高会被 OOM 杀
```
产物：`build/libtvm.so`、`build/libtvm_runtime.so`。

### 3. Python 环境（conda `tvm` 环境）

```bash
pip install onnx decorator attrs psutil
# v0.19 的 Relay 前端 import 旧模块 onnx.mapping（onnx>=1.16 已移除），
# 在 site-packages/onnx/ 下补一个 mapping.py 兼容层（dtype 字符串映射）。
# 离线时 TVM 还会尝试下载 tophub 调优包：把 autotvm.tophub 的两个函数置空，
# 并在 ~/.tvm/tophub/ 放空的 *.log，避免长时间重试。
```

### 4. 模型编译

```bash
export TVM_NDK_CC=/home/jiafc/android-ndk-r30/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++
python3 tools/compile_tvm_models_v019.py
```
产物：`models/tvm-v019/<name>/{graph.json, params.bin, <name>.so}`，
其中 `.so` 用 `-static-libstdc++` 链接（避免依赖 APK 未打包的 libc++_shared.so）。

## App 侧改动

- `core/include/tvm019_backend.{h,cpp}`：用 `tvm::runtime::make_object<GraphExecutor>()`
  直接构造执行器（`tvm.graph_executor.create` 这条 packed func 路径返回值
  转换在本变体上不可靠，直接构造最稳）；`setIntraOpThreads` 映射到
  `threading::SetMaxConcurrency`；输入/输出用 `NDArray::Empty` + `CopyFromBytes`
  / `CopyToBytes`。
- `core/include/inference_backend.h`：新增 `HG_USE_TVM019` 分支。
- `hand_gesture_pipeline.cpp`：TVM019 的模型路径是**目录**（`dir + base`）。
- `android/CMakeLists.txt`：`tvm019` 后端块，显式编译 v0.19 运行时源文件
  （c_runtime_api、graph_executor、ndarray、thread_pool 等），
  定义 `DMLC_USE_LOGGING_LIBRARY=<tvm/runtime/logging.h>`，`-rdynamic` 导出
  后端符号。
- `build_android.sh`：把 `models/tvm-v019/*` 递归拷入 `assets/tvm019/`。
- `MainActivity.kt`：`resolveHandModelDir` 递归拷贝 assets 目录到缓存。

## 常见问题

- **dlopen 失败：library "libc++_shared.so" not found** → 模型 .so 要用
  `-static-libstdc++` 链接（见编译脚本）。
- **`tvm.graph_executor.create` 返回 null** → 改直接构造 GraphExecutor
  （`make_object` + `Init`）。
- **Relay 导入报 onnx.mapping / null pointer** → 装 mapping 兼容层；不要像
  tirx 版脚本那样清空 Resize 的 scales 输入（v0.19 把空 scales 当空张量处理）。
- **tophub 长时间重试** → 离线环境置空 `autotvm.tophub` 并放置空 log。
- **初始化崩溃**：确认 APK 里是最新编译的 libhand_gesture.so（改完后端后
  必须重编 Native 再打包）。

## 复现命令

```bash
# 设备端
./build_android.sh tvm019
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb logcat -s HG_TVM019 HandGesture
```
