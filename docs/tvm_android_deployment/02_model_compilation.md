# 阶段 2：模型编译（ONNX → Android .so）

本阶段用 TVM 把 4 个 ONNX 模型编译成 Android arm64 可直接加载的共享库，
产物放在 `models/tvm/`，随 APK assets 分发。

## 前置条件

- 阶段 1 的环境已就绪（WSL2 中 TVM 以 LLVM 构建、NDK 交叉编译器可用）
- WSL2 的 conda 环境 `tvm` 已安装 `onnx`（`pip install onnx`）
- HandGestureOpenSource 工程可通过 `/mnt/h/...` 访问

## 验证方法

- `python3 tools/compile_tvm_models.py --check`：4 个模型全部导入通过
- 去掉 `--check` 后，`models/tvm/*.so` 生成，`file` 显示
  `ELF 64-bit ... ARM aarch64 ... shared object`

## 2.1 编译脚本总览

脚本：`tools/compile_tvm_models.py`。对每个模型执行五步：

1. `onnx.load` 读入模型；
2. `preprocess_onnx` 做两处预处理（见 2.2）；
3. `from_onnx(model, shape_dict=..., dtype_dict="float32")` 得到 Relax IRModule；
4. `tvm.compile(mod, target)` 编译为可执行体，target 为
   `{"kind": "llvm", "mtriple": "arm64-linux-android"}`；
5. `executable.export_library(path, fcompile=ndk.create_shared)` 用 NDK
   交叉链接器产出 `.so`。

### 怎么做

```bash
cd ~/work/tvm   # WSL2
export PYTHONPATH="$PWD/python:$PWD/3rdparty/tvm-tirx/python:$PWD/3rdparty/tvm-tirx/3rdparty/tvm-ffi/python"
export LD_LIBRARY_PATH="$PWD/build-llvm/lib:$LD_LIBRARY_PATH"
export TVM_LIBRARY_PATH="$PWD/build-llvm/lib"
export TVM_TIRX_NDK_CC=/home/jiafc/android-ndk-r30/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++
~/miniconda3/envs/tvm/bin/python /mnt/h/work/deploy_model/HandGestureOpenSource/tools/compile_tvm_models.py
```

### 为什么

- **为什么用 `TVM_LIBRARY_PATH`**：`tvm` 包默认到 `<worktree>/build/lib` 找库，
  而我们的 LLVM 构建在 `build-llvm/`；同时设置该变量才能让 Python 端与
  `LD_LIBRARY_PATH` 指向同一套库，避免混入旧构建的库（会触发类型注册表
  重复注册而崩溃）。详见阶段 1 常见问题。
- **为什么 `TVM_TIRX_NDK_CC` 指向 NDK clang++**：`export_library` 的最后一步
  是链接，必须用能产出 aarch64 Android .so 的交叉链接器（见 1.3）。
- **为什么 target 用字典构造 `Target` 对象**：`tvm.compile` 需要 Target
  对象；传裸 dict 会在 `target.keys` 处报错。
- **为什么先跑 `--check`**：把「算子能否导入」这一最快失败的门槛单独拆出
  来，避免每次改代码都走完整编译。

### 好处

- 编译脚本一次性、可复现：换模型只需在 `MODEL_SPECS` 增加条目；
- 产物与 App 解耦：`.so` 可独立版本化，App 逻辑不变；
- `--check` 门槛把导入问题与编译问题分离，排查成本低。

## 2.2 两处 ONNX 预处理（重要）

这两个模型是 tflite2onnx / PyTorch 导出产物，直接喂给 TVM 前端会失败，
脚本里做了对应处理。理解它们有助于排查后续类似模型。

### 预处理 1：Resize 的空 scales

- **现象**：`hand_detector` 导入时报
  `AssertionError: Only one of scales and sizes can be provided in Resize`。
- **原因**：tflite2onnx 把 Resize 的 `scales` 输入导出成一个**空张量**
  （`TFLITE2ONNX_EmptyTensor`），而不是缺省；TVM 前端要求 scales/sizes
  二选一。
- **做法**：把 Resize 节点 input[2]（scales）置空字符串（缺省）。
- **为什么安全**：该节点同时提供了 `sizes`，语义上就是用 sizes 做静态
  缩放，空的 scales 不携带信息。

### 预处理 2：Slice 的动态边界

- **现象**：`gesture_embedder_torch` 编译到 VM codegen 时报
  `CodeGenVM cannot emit this Relax operator directly`，
  `Offending call: R.maximum(alloc43, alloc44, ty=R.Tensor(dtype="float32", ndim=2))`。
- **原因**：该模型的 Slice 边界是来自 Constant 节点的常量链，但中间经过
  `take / where / scatter_elements`，TVM 前端不会把它们折叠成常量，于是
  切片变成 `R.dynamic_strided_slice`，输出形状未知（只有 ndim）。而
  `R.maximum` 等二元算子的法律化器需要已知形状（`call_te` 要求
  ShapeExpr），未法律化的算子进入 VM codegen 就会报错。
- **做法**：用 `onnx.utils.extract_model` 切出切片边界的子图，用
  `onnx.reference.ReferenceEvaluator` 求值，把结果作为**新命名**的
  初始化器（`hg_folded_*`）写回模型，并把 Slice 节点的输入改接到它。
  这样前端看到的是静态初始化器，切片成为静态，形状全程可知。
- **为什么用新名字**：直接沿用原名字会与产生它的节点输出重名，破坏 SSA，
  前端仍会当成计算值；新名字避免冲突。
- **为什么形状已知如此重要**：这套 TVM 变体的 Relax 管线（LegalizeOps →
  FuseOps/FuseTIR → VM codegen）面向静态形状；动态形状算子需要额外的
  运行时形状支持，普通 CNN 部署用静态形状最稳。

### 好处

- 预处理收敛在脚本内，不改动 TVM 源码，也不改动原始 ONNX；
- 预处理后的模型语义等价（空 scales 无信息、切片边界求值为原值），
  不影响精度。

## 2.3 产物与体积

| 模型 | 产物 | 大小 |
|---|---|---:|
| hand_detector | `models/tvm/hand_detector.so` | ~5.1 MB |
| hand_landmarks_detector | `models/tvm/hand_landmarks_detector.so` | ~11.3 MB |
| gesture_embedder_torch | `models/tvm/gesture_embedder_torch.so` | ~0.9 MB |
| canned_gesture_classifier | `models/tvm/canned_gesture_classifier.so` | ~0.08 MB |

这些 `.so` 是 **Relax VM 可执行体**：包含 VM 字节码、目标平台机器码和
常量（权重已折叠进去）。App 端由 Relax 虚拟机加载执行，入口函数为
`main`。

## 常见问题

- **`import tvm` 崩溃：TypeAttr `__tvm_doc_translate__` already registered**
  说明加载了来自两个构建目录的库。确认 `TVM_LIBRARY_PATH`、
  `LD_LIBRARY_PATH` 都指向同一个新构建目录（见 1.2/01 文档）。
- **`No module named 'tvm_ffi'`**：PYTHONPATH 少了嵌套的
  `3rdparty/tvm-tirx/3rdparty/tvm-ffi/python`。
- **`Cannot find library libtvm_ffi.so`**：见上，补 LD_LIBRARY_PATH。
- **`emit_te now only supports Tensor that has ShapeExpr shape`**：
  某个算子形状未知，检查是否还有未折叠的动态算子。

## 下一步

阶段 3：实现 `TvmBackend` C++ 后端并把它接入 Android 工程，
见 `03_backend_implementation.md`。
