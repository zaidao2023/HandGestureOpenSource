# TVM 部署手势识别模型到 Android —— 全局导览

本文档是「用 TVM 把 HandGestureOpenSource 的 4 个模型部署到 Android」系列文档的
总览，配合 `01_environment.md` ~ `04_verification.md` 阅读。

## 1. 我们要做什么

HandGestureOpenSource 的手势识别管线由 4 个模型串联：

```
摄像头帧 → 手掌检测(hand_detector) → 旋转ROI裁剪
        → 手部关键点(hand_landmarks_detector, 21点)
        → 手势嵌入(gesture_embedder_torch) → 手势分类(canned_gesture_classifier, 8类)
```

项目此前已支持 MNN / NCNN / ONNX Runtime 三种推理后端，通过编译期切换。
本次工作新增第 4 个后端 **TVM**：把 4 个 ONNX 模型用 TVM 编译成 Android
arm64 可直接加载的共享库，接入现有管线，并与现有后端对比正确性与性能。

## 2. TVM 部署的整体原理（图编译 → 目标代码 → 运行时加载 → 推理调用）

TVM 是编译器，它的核心工作分两段，理解这两段是理解整个部署流程的关键：

**第一段：图编译（在 PC 上执行，产出模型 .so）**

1. **导入**：TVM 的 ONNX 前端读取 `.onnx` 模型文件，把计算图转成 TVM 自己的
   中间表示 IR（本项目是 tvm-tirx 变体，IR 叫 Relax）。
2. **编译**：TVM 对 IR 做一系列优化（算子融合、循环重排等），再针对目标平台
   生成机器码。目标平台用 `{"kind":"llvm","mtriple":"arm64-linux-android"}`
   描述，即「用 LLVM 后端，目标三元组是 arm64 的 Android」。
3. **链接**：把生成的机器码链接成 Android 共享库 `.so`。这个 .so 就是模型
   在设备上的「可执行形态」，里面包含了该模型的全部算子实现和权重参数。

**第二段：运行时加载（在 Android 设备上执行，完成推理）**

1. **运行时入库**：TVM 的运行时（runtime）负责提供模块加载、张量管理、
   设备内存等基础设施。本项目把 TVM 运行时源码直接编译进 App 的
   `libhand_gesture.so`（不单独打包 libtvm.so）。
2. **加载模型**：App 启动时用运行时 API 把模型 .so 从文件加载进来，拿到
   模型的入口函数句柄（本项目统一命名为 `forward`）。
3. **推理调用**：每次推理，把输入数据包装成张量，调用入口函数，拿回输出
   张量，读出结果。整个过程与后端框架（MNN/NCNN/ORT）的用法在概念上一致，
   只是换成了 TVM 运行时的 API。

两段分离的好处：图编译是一次性工作（产物可复用、可版本化），运行时很小
且随 App 分发，模型更新只需换 .so，不需要重编 App 的逻辑代码。

## 3. 为什么本项目的 TVM 路径与「经典 TVM 部署教程」不同

网上常见的 TVM Android 部署教程多基于官方 Apache TVM，使用
`deploy_model.py` + `libtvm.so` + `graph.json` 的经典流程。本项目使用的
是 **tvm-tirx 变体**（TVM 的一个重构分支），二者关键差异：

| 对比项         | 经典 TVM（官方）                                  | 本项目 tvm-tirx 变体                                   |
| ----------- | ------------------------------------------- | ------------------------------------------------- |
| 部署脚本        | `python/tvm/contrib/deploy/deploy_model.py` | 不存在，需自己用 Python API 编译                            |
| 中间表示        | Relay                                       | Relax（`python/tvm/relax/`）                        |
| 运行时 C++ API | `tvm::runtime::Module` / GraphRuntime       | tvm-ffi 的 `tvm::ffi::Module` / `Function`         |
| 模型产物        | graph.json + 参数 + libtvm.so                 | 每个模型一个独立 .so，直接 dlopen                            |
| Android 目标  | `tvm.target.android`                        | `{"kind":"llvm","mtriple":"arm64-linux-android"}` |

**为什么仍选择 TVM 而不是继续用 MNN/NCNN？** 本项目定位是「端侧推理后端
对比学习」，TVM 作为编译器可以针对具体模型做深度优化，且与现有后端架构
同构（都是编译期切换），接入成本低，便于横向对比四种后端在同一设备、
同一模型上的耗时与精度。

## 4. 与现有 MNN/NCNN/ONNX 后端的接入方式对比

现有三个后端的接入模式完全一致：**编译期后端切换**。

- 定义：`core/include/inference_backend.h` 里用预处理器把
  `InferenceBackend` 别名到具体实现类（`MnnBackend` / `NcnnBackend` /
  `OrtBackend`），并由 `HG_USE_MNN` 等宏控制。
- 构建：`android/CMakeLists.txt` 里按 `HG_BACKEND` 参数选择不同源文件、
  库和宏定义。
- 运行：App 只面对 `InferenceBackend` 这一个别名，对底层后端无感知。

**为什么用 typedef 别名而不是虚基类/工厂注册？** 编译期切换意味着最终 APK
里只包含一个后端的代码，不引入运行时分支开销，也不需要在设备上携带多套
推理引擎库；对学习型项目来说，代码路径简单、可读性高。代价是换后端要重新
编译，但本场景下这正好符合「同设备同模型对比不同后端」的实验需求。

TVM 后端沿用同一模式：新增 `TvmBackend` 类实现同样的接口约定，在
`inference_backend.h` 增加 `HG_USE_TVM` 分支，在 CMake 增加 `tvm` 选项。

## 5. 与三个后端在「模型分发」上的差异

- MNN/NCNN/ONNX：模型以原始格式（.mnn / .param+.bin / .onnx）嵌入 C 数组，
  编进 `libhand_gesture.so`，App 无需模型文件。
- TVM：模型先被**编译成 .so**，体积约 16MB（float），且运行时需要从文件
  加载（dlopen 机制要求真实文件路径）。因此本项目采用 **APK assets** 方案：
  .so 放 assets 目录，App 首次运行时拷贝到缓存目录再加载。

**为什么 TVM 不沿用嵌入数组？** 理论上也可以嵌入后落盘，但 TVM 产物是
编译后的可执行代码，体积大、且加载链路必须经过文件，直接放 assets 结构
更清晰，也避免把 16MB 二进制塞进 .so 导致体积膨胀和构建缓慢。

## 6. 系列文档导航

| 文档 | 内容 |
|---|---|
| `01_environment.md` | 阶段 1：TVM 子模块初始化、WSL2 开 LLVM 重建、NDK 交叉编译工具链 |
| `02_model_compilation.md` | 阶段 2：编写 `tools/compile_tvm_models.py`，产出 4 个模型 .so |
| `03_backend_implementation.md` | 阶段 3：TvmBackend C++ 实现与工程接入 |
| `04_verification.md` | 阶段 4：构建 APK、真机验证、性能对比与文档收尾 |

每篇文档的每个步骤都按「怎么做 / 为什么 / 好处」三部分组织，便于照着复现
并理解原理。
