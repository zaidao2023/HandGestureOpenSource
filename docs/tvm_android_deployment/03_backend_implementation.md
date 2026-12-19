# 阶段 3：TvmBackend 实现与工程接入

本阶段把阶段 2 产出的模型 .so 接入现有手势识别管线：实现 `TvmBackend`，
挂进编译期后端切换机制，并把 TVM 运行时编译进 App。

## 前置条件

- 阶段 2 已完成，`models/tvm/*.so` 存在
- Windows 侧 TVM 检出的 `3rdparty/tvm-tirx`（含嵌套 tvm-ffi）源码就位
- Android NDK r30、SDK 可用

## 验证方法

- `SKIP_GRADLE=1 ./build_android.sh tvm`：Native 库编译通过
- `./build_android.sh tvm`：生成 APK，安装后手势功能正常

## 3.1 后端接口约定（为什么与其它后端同构）

现有三个后端没有虚基类，而是「约定接口 + 编译期别名」：
`core/include/inference_backend.h` 根据 `HG_USE_*` 宏把
`InferenceBackend` 别名到具体类。TVM 后端沿用同一模式，做到：

- 最终 APK 只包含一个后端的代码（无运行时分支、无多引擎库）；
- 检测器/识别器代码零改动（它们只依赖别名类型）。

需要实现的方法集：`init / initEmbedded / inputCount / outputCount /
inputShape / outputShape / inputShape0 / forward / forwardMulti /
setIntraOpThreads / lastRunMs`，且不可拷贝。

## 3.2 新增文件

### `core/include/tvm_backend.h` / `core/src/tvm_backend.cpp`

**怎么做**：实现上述接口。关键成员：

- `Impl` 持有 `Optional<Module>`（加载的模型库与 VM）和 4 个 VM 入口
  （`vm_initialization / set_input / invoke_stateful / get_output`）。
  注意 `tvm::ffi::Module` 是**非空**类型（NOTNULLABLE），不能默认构造，
  所以用 `Optional<Module>` 存。
- `init(path)`：`Module::LoadFromFile` → 取 `vm_load_executable` 并调用
  得到 VM Module → 取上述 4 个入口 → 调 `vm_initialization(1, 0)`
  初始化 CPU 设备（1 = kDLCPU）。
- `forward/forwardMulti`：把输入 `vector<f32>` 包装成**零拷贝**张量
  （`Tensor::FromNDAlloc` + 自定义 `RawViewAlloc`，仅设置 data 指针），
  依次调用 `set_input("main", tensors...)` → `invoke_stateful("main")`
  → 对每个输出下标调 `get_output("main", i)`，把结果拷回
  `vector<f32>`。`lastRunMs` 用 `std::chrono` 计时。
- 形状信息（inputCount/outputCount/shape）：按模型文件名查表
  （`LookupModelSpec`），与编译脚本的 shape_dict 一致。

**为什么用 Relax VM 而不是直接调 "forward"**：这套 TVM 变体的 Relax
编译产物是 **VM 可执行体**（字节码 + 目标机器码 + 常量），官方部署路径
就是交给 Relax 虚拟机执行（见 TVM 文档 `export_and_load_executable.py`）。
它不像经典 TVM 那样暴露单个 packed function 入口。

**为什么用 set_input/invoke_stateful/get_output 这套入口**：它们是
`src/runtime/vm/vm.cc` 中 VirtualMachine 模块导出的稳定 packed function，
也是 Python 端 `vm["main"](*inputs)` 背后使用的同一套机制，语义等价且
不依赖 VM 内部结构。

**好处**：后端实现只做「张量进出 + VM 调用」，不涉及字节码细节；
接口与其它后端完全一致，管线零改动。

### `android/tvm_runtime_wrap.cpp`

只负责安装 Android logcat 日志覆盖（`TVM_LOG_CUSTOMIZE`），把 TVM 日志
打到 logcat。运行时源文件本身在 CMake 中逐个编译（见 3.3）。

### 修改 `core/include/inference_backend.h`

增加 `#elif defined(HG_USE_TVM)` 分支：`typedef TvmBackend
InferenceBackend; HG_BACKEND_NAME "tvm"; HG_MODEL_EXT ".so"`。

### 修改 `core/src/hand_gesture_pipeline.cpp`

`ModelPath` 增加 TVM 分支（`.so`）。嵌入式文件名表不用改（TVM 走
assets，不会走到 `initEmbedded`）。

## 3.3 修改 `android/CMakeLists.txt`（核心）

**怎么做**：在 `HG_BACKEND=tvm` 分支里：

1. 源文件：`tvm_backend.cpp` + `tvm_runtime_wrap.cpp` + 一组 TVM 运行时
   源文件（tvm-ffi 核心与 extra、tvm-tirx runtime、TVM timer、Relax VM）。
2. 包含目录：TVM 检出的 include/src、tvm-tirx、tvm-ffi、dlpack、
   libbacktrace。
3. 链接：`log atomic m`；编译定义 `HG_USE_TVM TVM_LOG_CUSTOMIZE=1
   TVM_FFI_USE_LIBBACKTRACE=0`。
4. `target_link_options ... -rdynamic`。
5. 跳过模型嵌入数组生成（TVM 走 assets）。

**为什么不用现成的 `apps/android_rpc/.../tvm_runtime.h` 聚合头**：该头
引用的 `../src/runtime/registry.cc` 在本检出中**不存在**（分支演进后
遗留），直接 #include 会编译失败。因此改为显式列出需要的源文件。

**为什么列这么多源文件**：App 需要一个自包含的运行时（tvm-ffi 对象系统、
函数注册表、模块加载、Relax VM 字节码执行）。少一个源文件会在链接期
报 undefined symbol（如 env/json/structural 系列）。

**为什么 `-rdynamic`**：模型 .so 由 `Module::LoadFromFile`（dlopen）
加载，它们引用的 tvm-ffi 运行时符号位于 `libhand_gesture.so` 中；
`-rdynamic` 把这些符号导出，dlopen 时才能解析。否则设备上报
undefined symbol。

**为什么 `TVM_FFI_USE_LIBBACKTRACE=0`**：backtrace.cc 默认会链接
libbacktrace；置 0 使用内置 stub，避免给 App 引入额外依赖。

**好处**：运行时随 App 分发，设备上不需要额外的 libtvm.so；构建可复现
（源文件清单明确）。

## 3.4 修改 `android/build_android.sh`

**怎么做**：`HG_BACKEND=tvm` 时把 `models/tvm/*.so` 拷贝到
`app/src/main/assets/tvm/`。

**为什么**：模型 .so 约 17MB，且 dlopen 需要真实文件路径；放 assets 由
Gradle 打进 APK，运行时再拷贝到缓存目录（见 3.5）。

## 3.5 App 侧加载逻辑（MainActivity.kt）

**怎么做**：`resolveHandModelDir()` 检查 `assets/tvm/` 是否有 .so：
有则拷贝到 `cacheDir/tvm_models` 并返回该路径；否则返回 `"embedded"`
（其它后端行为不变）。`nativeInit(modelDir, 2)` 用这个路径。

**为什么运行时才拷贝**：Android 的 dlopen 无法直接加载 APK 内的 assets，
必须落到文件系统；应用私有缓存目录无需任何权限。

**好处**：一套 APK 代码兼容「嵌入模型」和「assets 模型」两种后端；
换后端不需要改 Kotlin。

## 常见问题

- **`import`/加载即崩 TypeAttr already registered**：见阶段 1/2，库混用。
- **设备加载模型 .so 报 undefined symbol**：检查是否加了 `-rdynamic`，
  以及 `libhand_gesture.so` 是否导出了 `TVMFFI*` 符号。
- **`entry 'forward' not found`**：TVM 后端入口是 VM 的 `main`，不是
  `forward`；确认 `init` 走的是 VM 路径。
- **链接缺 `TVMFFIEnvSetStream`/`json::Parse`**：ffi 源文件清单漏了
  `extra/env_c_api.cc` / `extra/json_*.cc`。

## 3.6 真机调试中定位到的三个坑（重要）

这几个问题只有在真机（或等价的完整运行时对比）中才会暴露，记录于此，
便于后来者少走弯路。

### 坑 1：模型 .so 依赖 `libc++_shared.so`

- **现象**：`dlopen failed: library "libc++_shared.so" not found`。
- **原因**：NDK clang++ 默认用动态 libc++，而本 App 的 Native 库用
  `ANDROID_STL=c++_static`，APK 里没有 `libc++_shared.so`。
- **修复**：编译模型时给 `create_shared` 追加 `-static-libstdc++`
  （见 `tools/compile_tvm_models.py`），让模型也用静态 libc++。
- **额外注意**：App 首次运行会把 assets 里的模型拷贝到缓存目录，**更新
  APK 后必须清掉旧缓存**，否则仍在用旧模型。`MainActivity.resolveHandModelDir`
  里每次启动都会先清空 `cache/tvm_models` 再拷贝。

### 坑 2：运行时少了 `module.cc` 导致内核空指针崩溃

- **现象**：推理时 SIGSEGV，调用栈落在模型内核（如
  `conv2d_compute_`）调用空指针；gdb/日志显示它通过 GOT 调用
  `__TVMBackendAllocWorkspace`，而该指针为空。
- **原因**：模型内核在需要临时工作区时会调用 TVM 后端的
  `TVMBackendAllocWorkspace/FreeWorkspace`。这两个函数由
  `3rdparty/tvm-tirx/src/runtime/module.cc` 注册（我们最初的手写运行时
  源文件清单漏掉了它）。主机上因为用的是完整的 `libtvm_runtime.so` 才
  没暴露这个问题。
- **修复**：把 `${TIRX_RT_SRC}/module.cc` 加入 CMake 的运行时源文件清单。
- **教训**：与其手工挑源文件，不如对照 `build.ninja` 里 `tvm_runtime`
  目标的完整源文件清单（`grep -o 'src/runtime/[^ ]*\.cc' build.ninja`）。

### 坑 3：输入张量需要 64 字节对齐

- **现象**：`Misaligned Tensor data on argument #0 ... expected data
  alignment=64 bytes`。
- **原因**：TVM FFI 的张量视图要求数据指针 64 字节对齐，而
  `std::vector<float>` 只保证 16 字节（malloc 级别）。
- **修复**：`TvmBackend` 在喂给 VM 之前，先把输入拷贝到
  `posix_memalign(64, ...)` 分配的缓冲区（见 `RunVm` 中的
  `AlignedBuffer`）。相比每帧几次 memcpy，这个开销远小于推理本身。

### 坑 4：单输出模型不能用带下标的 get_output

- **现象**：分类器（单输出）报 `Attempted to index into an object that
  is not an Array`。
- **原因**：多输出模型的输出是数组，可以 `get_output("main", i)` 按下标
  取；单输出模型返回的是单个 Tensor，传下标会抛错。
- **修复**：先用 `get_output_arity("main")` 判断（返回 -1 表示单输出），
  再决定取用方式。

## 下一步

阶段 4：构建 APK、真机验证，见 `04_verification.md`。
