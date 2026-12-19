# Hand Gesture Android / On-Device Inference Benchmark

一个面向学习和端侧性能对比的手势识别项目：单摄像头输入，运行
`手掌检测 -> 21 点手部关键点 -> 手势嵌入 -> 手势分类` 四模型管线，
支持 **ONNX Runtime / NCNN / MNN / TVM** 四种推理后端（编译期切换），
并实时显示整条管线耗时。


## 模型示例

下图是 3 个测试手势分别用 ONNX Runtime / NCNN / MNN 三种后端跑出的预测叠加图：

![三后端预测对比](docs/images/pred_grid.png)

- 行：Victory、Pointing_Up、Thumb_Up
- 列：ONNX Runtime、NCNN、MNN
- 画面内容：手掌框、21 点手部关键点、骨架、手势标签和耗时

单张预测图见 `docs/images/pred_<backend>_<gesture>.png`。

## 功能

- MediaPipe BlazePalm 风格手掌检测：轴对齐 SSD 框 + 7 个手掌关键点 + 派生旋转角
- 旋转感知 ROI 裁剪，输入 224×224 手部关键点模型
- 21 点手部关键点、骨架绘制、手势分类（8 类）
- ONNX Runtime / NCNN / MNN 编译期后端切换
- NCNN 可选 Vulkan + OpenMP 构建
- 模型以 C++ 数组嵌入 `libhand_gesture.so`，App 无需额外模型文件
- 屏幕实时显示总耗时和 4 个模型的分段耗时

## 目录结构

```
HandGestureOpenSource/
├── core/                  # 手势识别核心库
│   ├── include/
│   └── src/
├── models/                # 三套模型：onnx / ncnn / mnn
├── android/
│   ├── app/               # Android App（仅手势识别）
│   ├── CMakeLists.txt     # 核心库 + JNI 构建
│   ├── hand_gesture_jni.cpp
│   └── build_android.sh   # 一键构建指定后端 APK
├── tools/
│   ├── prepare_android_sdks.sh
│   └── android_benchmark.sh
├── docs/
│   ├── backend_benchmark.md
│   └── model_conversion.md
├── LICENSE
└── README.md
```

## 环境准备

需要：

- Android NDK r30（或兼容版本）
- Android SDK / Gradle
- Python 3（用于把模型生成为 C++ 头文件）
- 三种推理 SDK 中的至少一种：
  - MNN：`include/ + android/armv8/lib/libMNN.a`
  - NCNN：Android arm64 静态库 SDK（可含 Vulkan + OpenMP）
  - ONNX Runtime：Android AAR 或 `include/ + lib/libonnxruntime.so`
- TVM 后端额外需要：一份用 LLVM 构建的 tvm-tirx TVM 检出（提供运行时
  源码），以及 NDK 交叉编译工具链；模型需先由其编译脚本产出。

可用环境变量覆盖路径：

```bash
export ANDROID_NDK=/path/to/android-ndk-r30
export MNN_ANDROID_ROOT=/path/to/mnn
export NCNN_ANDROID_ROOT=/path/to/ncnn-sdk
export ORT_ANDROID_ROOT=/path/to/onnxruntime-sdk
# TVM 后端用（CMake cache 变量）：
# TVM_ROOT=/path/to/tvm-checkout
```

Android Studio 会自动生成 `android/local.properties`（`local.properties` 已加入
`.gitignore`）；命令行构建时如果 Gradle 找不到 SDK，请手动创建该文件。

NCNN Vulkan + OpenMP 可参考 `tools/prepare_android_sdks.sh` 构建。

**TVM 后端**的完整准备、模型编译、真机部署与排错流程，见
[`docs/tvm_android_deployment/`](docs/tvm_android_deployment/) 系列文档：

| 文档 | 内容 |
|---|---|
| [00_overview.md](docs/tvm_android_deployment/00_overview.md) | 全局导览：部署原理、与现有后端对比、设计取舍 |
| [01_environment.md](docs/tvm_android_deployment/01_environment.md) | 环境准备（子模块、LLVM 构建、NDK 工具链、踩坑记录） |
| [02_model_compilation.md](docs/tvm_android_deployment/02_model_compilation.md) | main/tirx 模型编译脚本与预处理 |
| [03_backend_implementation.md](docs/tvm_android_deployment/03_backend_implementation.md) | main/tirx C++ 后端实现与接入 |
| [04_verification.md](docs/tvm_android_deployment/04_verification.md) | 构建、真机验证、性能优化（含 TIR 并行） |
| [05_v019_backend.md](docs/tvm_android_deployment/05_v019_backend.md) | v0.19（Relay + GraphRuntime + NHWC）后端实测 |
| [06_scripts_and_commands.md](docs/tvm_android_deployment/06_scripts_and_commands.md) | 脚本与命令手册（含「为什么这么做」） |
| [07_tflite_direct_source.md](docs/tvm_android_deployment/07_tflite_direct_source.md) | 附：TFLite 直读实验（`--source tflite`），结论：可行但不更快 |
| [08_pitfalls.md](docs/tvm_android_deployment/08_pitfalls.md) | **踩坑清单**：全程问题现象 / 根因 / 解法，排障先查这份 |

建议按 01→06 顺序阅读；只想快速复现可看 06 的一页速查。

## 构建与运行

在 `android/` 目录下：

```bash
# MNN
./build_android.sh mnn

# NCNN
./build_android.sh ncnn

# ONNX Runtime
./build_android.sh onnx

# TVM main（tvm-tirx / Relax + TIR 并行；需先按 docs/tvm_android_deployment/01~04 准备环境并编译模型）
./build_android.sh tvm

# TVM v0.19（Relay + GraphRuntime + NHWC + depthwise HWOI + 精简 layout，当前最快；需先按 docs/tvm_android_deployment/05 准备）
./build_android.sh tvm019
```

产物：

```
android/app/build/outputs/apk/debug/app-debug.apk
```

安装：

```bash
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```

打开 App：

1. 授予摄像头权限；
2. 点击 **“手势: 关”** 切换为 **“手势: 开”**；
3. 手掌放入前置摄像头画面；
4. 左上角显示 `手势 xx.x ms | palm ... lm ... emb ... cls ...`，画面显示手掌框、21 点关键点和骨架。

## 推理耗时对比

### Android 真机：整条手势管线总耗时

同一台 Android 设备、手势开启、无其他算法负载、单手在画面中测得：

| 后端 | 中位数 | 均值 | 范围/样本 | 说明 |
|---|---:|---:|---|---|
| **TVM v0.19（Relay + GraphRuntime，NHWC + depthwise HWOI + 精简 layout）** | **~43 ms** | **~43 ms** | 38.2–48.5 ms，约 6 个单手采样点 | 当前最快（与 MNN 同量级）：palm≈22–29 / lm≈17–20 / emb+cls<1 ms；持续 ~90 s 后才开始热降频。经典 Relay + ARM 专用调度（NEON/并行/分块）+ NHWC 布局 + depthwise 走 NEON 路径（HWOI）+ 精简 layout_transform（补 bias_add 布局推断）；详见 [05_v019_backend.md](docs/tvm_android_deployment/05_v019_backend.md) |
| MNN | ~44 ms | ~42 ms | 25.7–51.5 ms，约 8 个采样点 | 库体积小；与 TVM v0.19 同量级 |
| ONNX Runtime | ~63 ms | ~62 ms | 55.2–66.6 ms，约 6 个采样点 | 约为 MNN 的 1.5 倍 |
| NCNN Vulkan + OpenMP | ~139 ms | ~132 ms | 101.0–204.6 ms，约 6 个单手采样点 | 小模型下仍慢于 MNN/ONNX；多手时还会明显变慢 |
| TVM main（tirx，已并行化） | ~200–305 ms | ~200–305 ms | 冷启动单手：palm≈100–200 / lm≈100–160 / emb+cls<1 ms；长时间运行会因降频升至 400–900 ms | TIR 层并行调度（kParallel + 线程池），较串行版快约 2x；8 线程比 2 线程快；详见 [TVM 部署文档](docs/tvm_android_deployment/04_verification.md) |

NCNN 不同构建方式对比（同一设备）：

| NCNN 构建 | 单手总耗时 | 说明 |
|---|---:|---|
| 关闭 Vulkan / OpenMP | ~180–187 ms | 基线 |
| 仅 OpenMP | ~155 ms | OpenMP 已带来明显收益 |
| Vulkan + OpenMP | ~139 ms 中位数 | 再降约 15%–20%，但小于预期 |

动态库 + 无 Vulkan 复测（`libncnn.so`）：

| 模型集 | 三个测试手势 | 平均总耗时 |
|---|---|---:|
| float 动态库 | Victory 失败，其余正确 | ~181 ms |
| int8 mixed v2 | **Victory / Pointing_Up / Thumb_Up 全部正确** | **~115 ms** |
| int8 full | Victory 失败，其余正确 | ~42 ms |

INT8 量化细节、校准集和已知问题见
[docs/ncnn_int8_quantization.md](docs/ncnn_int8_quantization.md)。当前 INT8 误差
的一个主要原因是校准集不够丰富；补充更多样化校准图后需要重新生成 `.table`
并复测。

> 说明：Android 端每 30 帧采样一次，样本量有限；数值会随设备、温度、
> 手型和多手数量波动。多手时 NCNN Vulkan 曾出现单帧 343 ms 的样本。

### PC 参考：4 个模型的分段耗时

以下为 Windows PC 上的单模型参考耗时（非 Android 真机），用于理解
各后端在四个模型上的相对开销：

| 后端 | palm | landmark | embedder | classifier | 合计 |
|---|---:|---:|---:|---:|---:|
| MNN | 9.21 ms | 8.56 ms | 0.09 ms | 0.00 ms | ~17.9 ms |
| ONNX Runtime | 14.24 ms | 10.16 ms | 0.24 ms | 0.02 ms | ~24.7 ms |
| NCNN | 12.69 ms | 12.60 ms | 0.15 ms | 0.01 ms | ~25.5 ms |

### 一致性与体积

- 三个后端在 Victory / Pointing_Up / Thumb_Up 上的分类分数基本一致
  （Victory 约 0.9305–0.9311），差异量级约 1e-3。
- 旋转感知 ROI、水平手修正、8 类手势标签均与后端无关。
- 库体积参考（含嵌入模型）：
  - MNN：`libhand_gesture.so` 约 2.3 MB
  - NCNN Vulkan + OpenMP：约 27 MB（静态包含 Vulkan/glslang/OpenMP）
  - ONNX：`libhand_gesture.so` 约 0.35 MB + `libonnxruntime.so` 约 35 MB

复现方法见 [docs/backend_benchmark.md](docs/backend_benchmark.md)。

## 模型

本项目使用的四个模型来自 **Google MediaPipe 官方模型**：

- 手掌检测：MediaPipe BlazePalm / palm detection
- 手部关键点：MediaPipe hand landmark
- 手势嵌入与分类：MediaPipe Gesture Recognizer 的 embedder / classifier

模型原始版权归 Google / MediaPipe 所有，使用与再分发需遵守其原始许可。

`models/` 下已包含由这些官方模型转换/打包出的三套格式：

- `onnx/`：4 个 `.onnx`
- `ncnn/`：4 组 `.param + .bin`
- `mnn/`：4 个 `.mnn`

模型会在 CMake 配置阶段由 `generate_embedded_models.py` 打包进
`libhand_gesture.so`。模型转换思路见
[docs/model_conversion.md](docs/model_conversion.md)。

仓库默认提供 float 模型；NCNN INT8 量化流程、校准集要求与当前误差说明见
[docs/ncnn_int8_quantization.md](docs/ncnn_int8_quantization.md)。

## License

MIT，见 [LICENSE](LICENSE)。
