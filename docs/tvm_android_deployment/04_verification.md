# 阶段 4：构建 APK 与真机验证

本阶段把 TVM 后端构建成 APK、安装到真机，验证功能正确性与性能，并把
结果记录回项目文档。

## 前置条件

- 阶段 3 的 Native 库已编译（`android/build-android-tvm/`）
- Android SDK / NDK 就绪；`android/local.properties` 已配置
- 一台 arm64 Android 设备通过 adb 连接

## 验证方法

- `./build_android.sh tvm` 生成 APK
- `adb install -r` 安装后，日志出现 4 条 `HG_TVM ... TVM model ready`
- App 打开摄像头后，日志周期性输出 `frame N palms=... ... total=... ms`

## 4.1 构建 APK

```bash
cd android
./build_android.sh tvm          # 先 Native 后 Gradle
# 或分步：
SKIP_GRADLE=1 ./build_android.sh tvm   # 只出 Native 库（调试用）
JAVA_HOME=<jdk17+> ./gradlew assembleDebug --no-daemon
```

产物：`app/build/outputs/apk/debug/app-debug.apk`。

**怎么做**：`build_android.sh` 会用 CMake+NDK 编译核心库与 TVM 运行时，
随后把 `models/tvm/*.so` 拷入 `app/src/main/assets/tvm/`，再交给 Gradle
打包。

**为什么 JDK 17+**：Gradle 9.x 要求 JVM 17 以上；本项目使用
`H:\libfile\openjdk-25`（Windows 侧）。

## 4.2 安装到设备

```bash
adb install -r -t app/build/outputs/apk/debug/app-debug.apk
```

**常见问题（华为/EMUI 设备）**：ADB 安装会依次弹出
「InstallStaging → 继续安装」「华为应用市场风险检查 → 勾选已了解风险 →
继续安装」，随后可能要求**输入锁屏密码**。这一步必须由机主本人在手机上
完成；自动化无法绕过。

## 4.3 功能验证

### 启动与初始化

```bash
adb logcat -c
adb shell am start -n com.example.handgesture/.MainActivity
adb logcat -d | grep HG_TVM
```

期望看到 4 条：

```
[palm] TVM model ready: .../cache/tvm_models/hand_detector.so
[landmark] TVM model ready: .../hand_landmarks_detector.so
[gesture_emb] TVM model ready: .../gesture_embedder_torch.so
[gesture_cls] TVM model ready: .../canned_gesture_classifier.so
```

且 `hand nativeInit handle=` 非 0。

### 推理与耗时

App 每帧运行手掌检测（无论画面是否有手），并周期打印：

```
frame N palms=? marks=? results=? | palm=?.? lm=?.? emb=?.? cls=?.? total=?.? ms
```

检测到手势时额外打印 `gesture label=... score=...`。

**对照方法**：与 MNN 后端对比同一手势的标签与分数（项目 README 记载
MNN 在 Victory 上约 0.9305，三后端差异约 1e-3）。切换后端需重新构建
APK（编译期切换），分别安装后做相同手势。

## 4.4 一致性核对清单

- [ ] 手掌框 / 21 关键点 / 骨架与 MNN 一致
- [ ] 8 类手势标签正确（Victory / Pointing_Up / Thumb_Up）
- [ ] 分类分数与 MNN 差异 ~1e-3 量级
- [ ] 左上角分段耗时四项均有数值

## 4.5 性能与体积记录（实测）

测试设备：arm64 Android 12（华为，adb 单机），手势开启、单手在画面中，
连续运行采样（日志每 300 帧输出一次分段耗时）。

**TVM（float，默认 Relax 管线，未做调度调优）**

| 指标 | 实测 |
|---|---|
| palm 检测 | ~290 ms |
| landmark 关键点 | ~290 ms |
| embedder | ~0.8 ms |
| classifier | ~0.05 ms |
| **整条管线合计** | **~587 ms/帧** |

**对照（本项目既有数据，同一设备）**

| 后端 | 整条管线中位耗时 |
|---|---:|
| MNN | ~44 ms |
| ONNX Runtime | ~63 ms |
| NCNN Vulkan + OpenMP | ~139 ms |
| **TVM（本次）** | **~587 ms** |

### 为什么 TVM 目前明显更慢

- 默认 Relax 编译管线生成的内核是**完全串行**的（对生成的 `.so` 检查
  未发现任何 OpenMP/线程池符号），而 MNN/NCNN 默认多线程；
- 没有做 meta-schedule / DLight 等调度调优，卷积是朴素实现；
- 主机对照：同一 palm 模型在 WSL2 x86 主机上单线程约 95 ms/帧，
  说明设备端 ~290 ms 主要就是「未并行 + 未调优」的内核开销，而非移植
  错误。

### 可行的优化方向（后续）

1. ~~手动 TIR 调度 + 线程绑定~~（**已完成，见下节**）；
2. INT8 量化（需补校准集，参考 ncnn_int8_quantization.md 的经验）；
3. palm/landmark 两个大模型是主要瓶颈，优先优化它们。

### 性能优化：TIR 并行调度（已实施）

**结论先行**：给卷积/池化融合块的输出维循环加 `ForKind::kParallel`
标注后，由运行时线程池执行，主机端 palm 单帧 **~97 ms → ~29 ms
（约 3.3x）**，输出与串行版逐位一致（maxdiff = 0）。

**怎么做**（已实现于 `tools/compile_tvm_models.py` 的 `parallelize_module`）：

1. 先跑 `relax.pipeline.default_build_pipeline(target)` 完成算子融合；
2. 对每个名字含 `conv2d`/`max_pool` 的 TIR 函数：
   - `sch = tvm.s_tir.Schedule(func)`；
   - 用脚本文本正则找出 `with Ts.sblock("...")` 中含 conv2d/max_pool 的块；
   - `loops = sch.get_loops(sch.get_sblock(block))`，取 `loops[1]`
     （该变体卷积循环序为 batch→ff(输出通道)→yy→xx→rc→ry→rx）；
   - `sch.parallel(loops[1])`；
   - **关键坑**：`Schedule(Function)` 返回模块里函数名会变成 `Module.main`，
     必须 `mod[原gvar] = next(iter(sch.mod.functions.values()))` 放回原位，
     否则标注会被静默丢弃；
3. `tvm.compile(mod, target, relax_pipeline=None, tir_pipeline="default")`
   ——跳过 Relax 管线（已手动跑过），保留 TIR 管线（向量化等照常生效）。

**为什么有效**：代码生成器（`codegen_cpu.cc`）对 `ForKind::kParallel`
循环生成 `TVMBackendParallelLaunch`，由 App 内编译的运行时线程池
（`thread_pool.cc`）多核执行；不标注则完全串行。

**验证方法**：
- `nm <model>.so | grep __TVMBackendParallelLaunch` 应有命中；
- 用相同输入对比并行版与串行版输出，`maxdiff` 应为 0；
- 主机基准可用 `bench2`（WSL2）复测。

**设备实测**（arm64 8 核 Android 12，单手）：

| 版本 | palm | landmark | emb+cls | 整帧 |
|---|---:|---:|---:|---:|
| 串行（优化前） | ~293 ms | ~292 ms | <1 ms | ~587 ms |
| 并行（本次） | ~146–197 ms | ~130–158 ms | <1 ms | **~305–313 ms** |

约 **1.9–2.0x** 提升。主机（16 核 x86）同模型并行后 ~29 ms，说明设备端还
有空间（内存带宽、每核算力、小 kernel 的同步开销）。

**关于「越跑越慢」**：长时间连续推理时 SoC 降频明显，帧耗时会从冷启动的
~300 ms 涨到 400–800 ms（实测出现过 frame300 的 palm 414 ms / total 830 ms）。
重启 App 后恢复到 ~300 ms，属热节流而非代码问题；对其它后端同样存在。

**线程数**：主机实测 1/2/4/8/16 线程分别为 99/55/37/29/99 ms——8 线程最优，
16 线程因核数上限反而变慢。设备默认用 `MaxConcurrency()`（=核心数，8）是合适的。

### 调优实验：meta-schedule 无效（已验证）

本项目尝试了官方 `relax.pipeline.static_shape_tuning_pipeline` /
`tune_relax(cost_model=...)` 对 palm 检测器做 meta-schedule 调优
（主机 llvm、num-cores=16、random 代价模型、200 trials）：

| 版本 | 主机端 palm 单帧耗时 |
|---|---:|
| 未调优 | ~103 ms |
| meta-schedule 调优后 | ~112 ms（无提升） |

原因分析：该变体的调优规则以 tiling/向量化/展开为主，**不产生多线程
并行**（生成的 `.so` 中没有任何 OpenMP/线程池符号）；而 LLVM 代码生成
默认已是 `Aggressive` 优化级别，向量化红利已经拿到。因此在这个变体上，
meta-schedule 对「串行内核」这类瓶颈收益有限。

> 结论：作为「第四后端」功能已完整可用；要追平 MNN 需要走「TIR 层并行
> 调度」或「INT8 量化」，属于独立的优化课题。

### Relax 路径的天花板（2026-12-19 复查）

把 tirx 产物与 v0.19 产物反汇编对比，差距的根源很清楚：

| 指标 | tirx（Relax） | v0.19（Relay） |
|---|---:|---:|
| NEON 指令 / 标量指令 | 398 / 47,514（**0.8%**） | 4,443 / 19,632（**22.6%**） |
| 卷积实现 | 朴素直接卷积 `ff,yy,xx,rc,ry,rx` | spatial-pack / NHWC NEON |
| `topi/arm_cpu` 调度 | **不存在**（该变体已移除） | 有 |

- 管线里确实有 `VectorizeLoop`/`UnrollLoop`（`python/tvm/s_tir/pipeline.py`），
  但 NCHW 直接卷积的最内层是 reduction `rx`，没有可向量化的空间。
- `relax.transform.ConvertLayout` 在该变体里**是空操作**：调用后 conv 仍是
  `conv2d_nchw`、输入仍是 NCHW `(1,3,192,192)`。
- 因此 tirx 路径要追 v0.19，本质上等于重写一套 ARM 卷积调度，短期不建议投入。

**线程数甜点与 v0.19 相反**（真机实测）：

| 后端 | 1 线程 | 2 线程 | 4 线程 | 8 线程 |
|---|---:|---:|---:|---:|
| v0.19（arm_cpu 调度） | ~260 ms | **~40–48 ms** | ~130–156 ms | 更差 |
| tirx（TIR 并行） | — | ~247 ms | — | **~200–250 ms** |

tirx 的并行粒度粗（按输出通道 ff 切 32 份），8 线程更有效；v0.19 的
arm_cpu 调度在 2 线程最优。App 现在按后端自动选默认值
（`MainActivity` 里 `nativeBackendName() == "tvm" ? 8 : 2`），
仍可用 `--ei threads N` 覆盖做 A/B。

**已修的两个实现问题**：
- `TvmBackend::setIntraOpThreads` 原本是空实现（只存值），线程池一直用
  `MaxConcurrency()`=8；现在会真正调用 `SetMaxConcurrency`。
- `parallelize_module` 只匹配含 `max_pool` 的块名，而池化块实际叫
  `pool_max`，导致 4 个 max_pool 内核被静默跳过；已修正（27/27 全部并行化）。

## 常见问题

- **安装后首次打开闪退**：先看 `adb logcat | grep HG_TVM`，多数为模型
  加载失败；确认 assets 里 4 个 .so 齐全、缓存目录已刷新。
- **`frame` 日志不出现**：App 在后台/锁屏时相机停流，保持前台亮屏。
- **崩溃在 `conv2d_compute_`**：见 03 文档的「坑 2」（缺 module.cc）。

## 下一步

验证通过后，把 TVM 接入说明链接进 `README.md`，并在
`docs/backend_benchmark.md` 增加 TVM 一列。
