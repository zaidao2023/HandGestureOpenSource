# 踩坑清单（TVM 端侧部署全程）

这份清单汇总本项目从零把 4 个手势模型用 TVM 部署到 Android 过程中**实际踩过的
每一个坑**，每条给出「现象 / 根因 / 解法」，方便复现时逐条对照排查。
详细原理见 `01~07`；脚本命令见 `06`。

所有产物都可再生：**不要提交 `models/tvm*/` 与 `android/app/src/main/assets/`**
（已在 `.gitignore` 中），需要时按第 G 节重新生成。

---

## A. 环境、源码与构建

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| A1 | github clone/子模块超时失败 | 直连不稳 | 子模块走镜像 `https://ghproxy.net/https://github.com/...`；或从 WSL2 `tar --exclude='.git'` 拷到 Windows 检出 |
| A2 | Windows 检出 `3rdparty/tvm-tirx` 为空，App 编译找不到运行时头文件 | 子模块未初始化 | 同 A1 补齐（运行时源码随 App 分发，缺源码直接编译失败） |
| A3 | `import tvm` 崩溃：`TypeAttr __tvm_doc_translate__ is already registered` | 混用了两棵源码树/两个构建目录的库（或重复应用了注册补丁） | `PYTHONPATH` / `LD_LIBRARY_PATH` / `TVM_LIBRARY_PATH` 三者**指向同一个构建目录**（本项目为 `build-llvm`） |
| A4 | 配置时报 `TVM requires LLVM 17.0 or higher` | 该分支硬性要求 LLVM ≥ 17，系统自带 16 | 装 `llvm-18-dev`，`-DTVM_TIRX_USE_LLVM=/usr/lib/llvm-18/bin/llvm-config` |
| A5 | 编译时 `cc1plus` 被 Killed | 并行过高 OOM（15GB 内存） | `--parallel 4` |
| A6 | Gradle 报 “requires JVM 17 or later” | WSL 里只有 JDK 8/11 | 在 Windows 侧打包：`JAVA_HOME=H:\libfile\openjdk-25\jdk-25.0.2\ gradlew.bat ...`（或 Adoptium 17） |

## B. 模型导入与编译

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| B1 | tirx 前端报形状未知，无法法律化（Resize） | ONNX 由 tflite2onnx/PyTorch 导出时 `scales` 是**空张量**而非缺省；tirx 前端要求 scales/sizes 二选一 | `compile_tvm_models.py::preprocess_onnx` 把空 scales 输入置为 `""` |
| B2 | 同一个预处理在 v0.19 反而产生 null 节点 | v0.19 Relay 前端把空 scales 当**空张量**处理（`infer_shape` 返回 `[0]`） | v0.19 脚本**不做**该处理（两前端行为相反，别照搬） |
| B3 | embedder 报下游形状未知 | `Slice` 的边界是常量链（Constant→take/where/scatter_elements），前端不折叠 | `_fold_slice_bounds`：用 onnx `ReferenceEvaluator` 求值成 initializer 并重新接线 |
| B4 | 编译卡很久才继续 | TVM 会联网下载 tophub 调优包，离线时反复重试 | `_disable_tophub()` monkeypatch `load_reference_log` / `download_package` |
| B5 | 导入时 `ModuleNotFoundError: decorator / attrs / onnx.mapping` | conda 环境依赖不全；新版 onnx 移除了 `mapping` | 补装依赖，并在 `site-packages/onnx/mapping.py` 建兼容层 |
| B6 | v0.19 编译 TFLite 来源直接崩：`type checker has not populated the checked_type field for Var(...)` | TFLite 前端的权重是**自由 Var**（ONNX 前端是 Constant）；`LayoutRewriter::Rewrite_` 对 Var 取 `checked_type` | `ConvertLayout` **之前**先 `relay.transform.InferType()`（见 `compile_tvm_models_v019.py`） |

## C. 产物链接与设备加载

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| C1 | 设备 dlopen 失败 `libc++_shared.so not found` | 模型 .so 动态依赖 libc++，APK 没打包 | 链接加 `-static-libstdc++`（两个脚本都已加） |
| C2 | 设备 dlopen 失败 `cannot locate symbol TVMFFIErrorSetRaisedFromCStrParts` | Android linker namespace 下解析不到 App 内的 tvm-ffi 符号 | 把 tvm-ffi 的 `error.cc`/`backtrace.cc` 编成 `.o`，作为 `export_library(addons=...)` 链进每个模型 |
| C3 | 推理报 `Misaligned Tensor data ... expected alignment=64 bytes` | 输入 buffer 未 64 字节对齐；Android 没有 `aligned_alloc` | `posix_memalign(64, ...)` 分配后拷贝 |
| C4 | 一跑内核就空指针崩溃 | 运行时源清单漏了 `src/runtime/module.cc`（提供 `TVMBackendAllocWorkspace/FreeWorkspace`） | CMake 里显式加上 |
| C5 | 单输出模型取结果抛 `Attempted to index into an object that is not an Array` | 对单输出用了带下标的 `get_output` | 先 `get_output_arity`，返回 -1 时直接 `get_output("main")` |

## D. 性能优化与并行化（tirx）

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| D1 | 加了并行标注但没有任何提速 | `Schedule(Function)` 产出的模块里函数名变成 `Module.main`，标注放回了错误的 gvar，静默失效 | 把新函数按**原 gvar** 放回 `mod[name]`；检查产物里有 `__TVMBackendParallelLaunch` |
| D2 | meta-schedule / auto-scheduler 调优无效 | 该变体的 meta-schedule 没有并行规则 | 用 TIR 层的 `kParallel` 手工标注（见 `04_verification.md`） |
| D3 | 长跑越来越慢（palm 106ms → 480ms） | SoC 热降频 | 重启 App 取冷启动样本；对比 frame0 与 frame300；报告注明采样时刻 |

## E. v0.19 后端特有

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| E1 | `tvm.graph_executor.create` 拿到的对象为 null，随后崩溃 | 该 packed func 返回值转换在此构建上不可靠 | 直接 `make_object<GraphExecutor>()` + `Init(graph_json, lib, {Device{kDLCPU,0}})` |
| E2 | 换 TFLite 来源后真机满屏假手掌、标签长期 `None` | **输入布局不匹配**：App 送平面 CHW，两个后端规格表写死 NCHW，而 TFLite 模型输入是 NHWC；`GraphExecutor::SetInput` 拷贝路径**不校验形状**，静默灌入错位数据 | 编译前 `to_nchw_input()` 把输入改写为 NCHW 并在图首插 `transpose`（仅 v0.19 脚本已修，见 `07`） |
| E3 | 布局/调度类改动，主机结论与真机相反（NHWC 主机慢 48%，真机快 44%） | 主机是 x86 跑 arm_cpu 调度，不代表 ARM 真机 | 这类改动一律真机 A/B |
| E4 | 换了 assets 但装的还是旧模型 | Gradle 不感知 `assets/` 变化 | `gradlew assembleDebug --rerun-tasks` |
| E5 | 整帧 ~115 ms，怎么调都下不去 | `ConvertLayout` 把所有 conv2d 设成 `HWIO`，而 arm_cpu 的 NEON depthwise 调度只在 `HWOI` 时启用；44 个 depthwise conv 全走通用循环 | 编译时把 depthwise 权重转置成 `HWOI`（`fix_depthwise_hwoi`，默认开启）→ 整帧 ~50 ms（再叠加 E7 后 ~40–48 ms） |
| E6 | 想靠加线程提速，结果越加越慢 | 真机是大小核 + 小张量，`parallel_for` 开销超过收益；主机「8 线程最优」的结论不适用 | 固定 **2 线程**（`--ei threads 2`）；1 线程 ~260 ms、4 线程 ~130–156 ms |
| E7 | 整帧 ~50 ms，`layout_transform` 占 12.6% | `nn.bias_add` 在 TVM v0.19 里没有 `FInferCorrectLayout`，ConvertLayout 转不了它，每个 `conv+bias_add` 对产生两次转置（共 126 个） | 应用 `tools/patches/tvm-v019-bias-add-layout.patch` 并重编 TVM；编译配置里补 `nn.bias_add`/`nn.prelu`/`image.resize2d` → palm 转置 97→64、landmark→1，整帧 ~40–48 ms |

## F. 安装与真机测量

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| F1 | `INSTALL_FAILED_ABORTED: User rejected permissions` / 安装一直转圈 | EMUI/HarmonyOS 接管 ADB 安装：InstallStaging → 应用市场风险页，偶尔还有统一认证 | `tools/install_apk_auto.sh`（轮询 mCurrentFocus + uiautomator dump 动态取按钮中心点击）。**统一认证只能机主本人**完成 |
| F1b | 风险页「继续安装」点了没反应 | 该按钮在勾选「已了解此应用未经检测…」之前是 `enabled="false"` | 先点复选框再点继续安装（脚本已按此实现） |
| F1c | 测量中途 App 被系统杀掉（`am_kill ... iAwareF[SystemManager]`） | 设备自动锁屏后 Activity 被 pause，系统回收进程 | 测量期间循环 `input keyevent KEYCODE_WAKEUP` + `wm dismiss-keyguard` 保活 |
| F1d | 装完后焦点停在应用市场，挡住下一次安装 | AppGallery 风险页残留 | 安装前 `am force-stop com.huawei.appmarket` |
| F1e | 切到 tirx 后端后 `nativeInit` 没日志、卡住 | `build_android.sh tvm` 只清 `assets/tvm/`，上次构建的 `assets/tvm019/` 残留；`resolveHandModelDir()` 优先找 tvm019，tirx 后端拿到 v0.19 模型目录 | 切后端时同时删掉另一套 assets（脚本已修） |
| F1f | tirx 后端线程数改了没反应 | `TvmBackend::setIntraOpThreads` 只存值不生效，线程池一直用 `MaxConcurrency()`=8 | 已改为真正调用 `SetMaxConcurrency`；两个后端甜点不同（v0.19=2，tirx=8），App 按 `nativeBackendName()` 自动选 |
| F1g | 4 个 max_pool 内核没被并行化，且无任何日志 | 池化块名是 `pool_max`，而 `parallelize_module` 只匹配 `max_pool` | 匹配条件补上 `pool_max`（27/27 全部并行化） |
| F2 | 写死坐标点确认框点不动 | 按钮位置随系统语言/版本变化 | 每次 dump 界面、按文字/资源 id 现取 bounds 中心（脚本已按此实现） |
| F3 | App 点了没反应 | 手势开关默认关闭；或摄像头权限没给 | `input tap 180 447` 开开关；`pm grant ... CAMERA`；看 logcat 有没有 `gesture label` |

---

## G. 复现路径（从零跑一遍）

```bash
# 0) 环境：WSL2 两棵 TVM 树（tirx + v0.19，均 LLVM=ON）、NDK r30、Windows 工程检出
#    详见 01_environment.md

# 1) 编译模型（v0.19，默认 ONNX 来源 + NHWC）
cd ~/work/tvm-v019
PYTHONPATH=$PWD/python TVM_LIBRARY_PATH=$PWD/build \
TVM_NDK_CC=<ndk>/aarch64-linux-android24-clang++ \
python3 <proj>/tools/compile_tvm_models_v019.py            # → models/tvm-v019/

# 2) 数值自检（主机对拍 ONNX vs TFLite 来源；maxdiff=0 才继续）
PYTHONPATH=$PWD/python TVM_LIBRARY_PATH=$PWD/build TFLITE_DIR=<tflite> \
python3 <proj>/tools/verify_v019_host.py

# 3) 出 APK
cd <proj>/android && ./build_android.sh tvm019            # 或 tvm
#    A/B 换来源：TVM019_MODEL_DIR=models/tvm-v019-tflite SKIP_GRADLE=1 ./build_android.sh tvm019

# 4) 安装（自动过 EMUI 确认）+ 启动 + 开手势 + 抓日志
<proj>/tools/install_apk_auto.sh
adb shell pm grant com.example.handgesture android.permission.CAMERA
adb shell am start -n com.example.handgesture/.MainActivity && sleep 5 && adb shell input tap 180 447
adb logcat -d | grep -E 'HG_TVM019|frame [0-9]+ palms|gesture label'
# 验收参考（2 线程，单手）：palm 22–30 ms / landmark ~20 ms / 整帧 42–53 ms
```

**验收标准**：logcat 四行 `model ready` 齐全；`frame … palms=1 marks=1`；
标签符合手型；总耗时与 `README.md` 表格同量级。任一项不满足，回到上面按现象查。
