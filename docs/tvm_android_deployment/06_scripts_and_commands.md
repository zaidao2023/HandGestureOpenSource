# 脚本与命令手册（含「为什么」与「意义」）

本手册汇总本项目落地 TVM 后端过程中用过的**全部脚本与命令**，每条都给出
**怎么做 / 为什么 / 意义**，供学习参考。命令按执行顺序分组。

配套文档：`01_environment.md`（环境）、`02_model_compilation.md`（tirx 编译）、
`03_backend_implementation.md`（tirx 后端）、`04_verification.md`（验证与优化）、
`05_v019_backend.md`（v0.19 后端）、`07_tflite_direct_source.md`（TFLite 直读实验）、
`08_pitfalls.md`（**踩坑清单：全程问题现象/根因/解法，排障先查这份**）。

---

## 0. 全局地图

```
┌─ 环境 ────────────────────────────────────────────────────────────┐
│ TVM main/tirx:  ~/work/tvm        (WSL2, LLVM=ON, 模型编译用)      │
│ TVM v0.19:      ~/work/tvm-v019   (WSL2, Relay+GraphRuntime)      │
│ Android 工程:    H:\work\deploy_model\HandGestureOpenSource        │
│ Windows 检出:    H:\work\deploy_model\tvm (含 3rdparty/tvm-tirx)    │
│ NDK(WSL2):       /home/jiafc/android-ndk-r30                       │
│ NDK(Windows):    H:\libfile\android-ndk-r30-windows                │
└───────────────────────────────────────────────────────────────────┘
```

两条 TVM 路线（本项目都实现了）：
- **main / tvm-tirx**：Relax + tvm-ffi，运行时从源码编进 App（`HG_BACKEND=tvm`）
- **v0.19**：Relay + GraphRuntime，模型产物为 graph.json + params.bin + .so（`HG_BACKEND=tvm019`）

---

## 1. 环境准备

### 1.1 Windows 检出补全子模块

**怎么做**
```bash
cd H:\work\deploy_model\tvm
git submodule update --init --recursive      # 官方做法
# 网络不佳时改为从 WSL2 拷贝：
#   tar --exclude='.git' -cf - tvm-tirx  →  H:\...\3rdparty\tvm-tirx
```

**为什么**：App 要把 TVM 运行时源码编进 `libhand_gesture.so`，而运行时源码位于
`3rdparty/tvm-tirx`（tvm-ffi 又嵌套在 `tvm-tirx/3rdparty/tvm-ffi`）。Windows
检出默认不含子模块。

**意义**：这是「运行时随 App 分发」路线的前提；缺源码则 App 侧编译直接失败。

### 1.2 WSL2 构建 TVM（main/tirx，启用 LLVM）

**怎么做**
```bash
# 依赖：LLVM >= 17（该分支硬性要求）；内存有限用 -j4，过高会被 OOM 杀
sudo apt-get install -y llvm-18-dev        # 提供 llvm-config + 头文件
cd ~/work/tvm
cmake -S . -B build-llvm -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DTVM_TIRX_USE_LLVM=/usr/lib/llvm-18/bin/llvm-config \
  -DTVM_TIRX_USE_CUDA=OFF
cmake --build build-llvm --parallel 4
```

**为什么**
- `TVM_TIRX_USE_LLVM=OFF` 的构建无法生成 CPU 目标代码（模型编译需要 LLVM 后端）。
- 该分支要求 LLVM ≥ 17；系统自带 LLVM 16 会报 `TVM requires LLVM 17.0 or higher`。
- 直接用 llvm-config 路径而非 `ON`：精确锁定版本，避免误用旧版。
- `-j4`：15GB 内存下 16 路并行会 OOM（cc1plus 被 Killed）。

**意义**：得到 `build-llvm/lib/libtvm*.so`，用于阶段 2 的模型编译；**不要用旧
`build/` 目录的库**（见 1.4 的坑）。

### 1.3 WSL2 构建 TVM v0.19（Relay + GraphRuntime）

**怎么做**
```bash
git clone /mnt/h/work/deploy_model/tvm ~/work/tvm-v019
cd ~/work/tvm-v019 && git checkout v0.19.0
# 子模块走镜像（github 直连不稳）
git submodule update --init 3rdparty/dmlc-core 3rdparty/dlpack 3rdparty/rang
# 若失败，用 ghproxy 手动 clone 后 checkout pin 的 commit
cd ~/work/tvm-v019 && mkdir -p build && cd build
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DUSE_LLVM=/usr/lib/llvm-18/bin/llvm-config \
  -DUSE_CUDA=OFF -DUSE_OPENCL=OFF -DUSE_LIBBACKTRACE=OFF \
  -DUSE_MICRO=OFF -DUSE_RPC=ON
cmake --build . --parallel 4
```

**为什么**：v0.19 是经典 Relay 架构，带 `topi/arm_cpu` 的 ARM 专用调度
（NEON/并行/分块），这是它比 main 分支快的根本原因；独立目录避免与 main
的构建/库混用。

**意义**：得到 `build/libtvm.so`、`libtvm_runtime.so`，是 v0.19 路线的编译引擎。

### 1.4 Python 环境（conda `tvm` 环境）

**怎么做**
```bash
# main/tirx 模型编译需要：
pip install onnx numpy
# v0.19 额外需要：
pip install decorator attrs psutil
# v0.19 的 Relay 前端 import 旧模块 onnx.mapping（onnx>=1.16 已移除）：
#   在 site-packages/onnx/ 下补 mapping.py（dtype 字符串映射）
```

**为什么**
- tirx 版 `TVM_TIRX_USE_LLVM` 的 python 包在 `3rdparty/tvm-tirx/python`，需要
  与 `python/`、`tvm-ffi/python` 一起加入 `PYTHONPATH`。
- v0.19 的 ONNX 前端写于 onnx.mapping 还在的年代，新版 onnx 会
  `ModuleNotFoundError: No module named 'onnx.mapping'`。
- 两个版本的 python 包都靠 PYTHONPATH 而非 pip install（仓库 AGENTS.md 约定，
  避免 editable install 让多工作副本互相污染）。

**意义**：环境正确是「模型能导入、能编译」的门槛；版本不匹配会在导入期就报错。

### 1.5 NDK 交叉编译工具链

**怎么做**
```bash
export TVM_TIRX_NDK_CC=/home/jiafc/android-ndk-r30/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++
export TVM_NDK_CC=$TVM_TIRX_NDK_CC        # v0.19 用这个变量名
```

**为什么**：模型编译的最后一步是把目标文件链接成 Android 可加载的 .so，必须用
能产出 aarch64 Android ELF 的交叉链接器；WSL2 内用 Linux 版 NDK（Windows 侧
的 NDK 给 App 构建用）。

**意义**：产物架构由它决定；用错（x86 链接器）会在设备 dlopen 时报
`wrong ELF class` / `undefined symbol`。

---

## 2. 模型编译

### 2.1 main/tirx：`tools/compile_tvm_models.py`

**怎么做**
```bash
cd ~/work/tvm
export PYTHONPATH="$PWD/python:$PWD/3rdparty/tvm-tirx/python:$PWD/3rdparty/tvm-tirx/3rdparty/tvm-ffi/python"
export LD_LIBRARY_PATH="$PWD/build-llvm/lib:$LD_LIBRARY_PATH"
export TVM_LIBRARY_PATH="$PWD/build-llvm/lib"
export TVM_TIRX_NDK_CC=<ndk>/aarch64-linux-android24-clang++
python3 tools/compile_tvm_models.py            # 产出 models/tvm/*.so（默认 onnx 来源）
python3 tools/compile_tvm_models.py --source tflite   # 从原始 .tflite 直读（可选，实测不更快，见 07 文档）
python3 tools/compile_tvm_models.py --check    # 只做导入快速门槛
```

**为什么**
- `--source` 切换模型来源；默认 `onnx`（models/onnx），`tflite` 读
  `TFLITE_DIR`（默认 `../HandGestureProject/models/tflite`）。
- `LD_LIBRARY_PATH` 与 `TVM_LIBRARY_PATH` **必须同时指向同一个新构建目录**：
  只给一个会让 tvm 包去旧 `build/lib` 找库，与已加载的新库混用，触发
  `TypeAttr __tvm_doc_translate__ is already registered` 而崩溃。
- 脚本内部：`from_onnx` → 两处 ONNX 预处理 → `default_build_pipeline` →
  `parallelize_module`（给卷积块加 `kParallel`）→ `export_library`。
- `--check`：把「算子能否导入」这一最快失败的门槛单独拆出，改代码时不重跑编译。

**意义**：这是 tirx 路线的模型产物来源；`models/tvm/*.so` 直接进 App assets。

**关键坑（都已写入脚本注释）**
- `Schedule(Function)` 返回的模块里函数名会变成 `Module.main`，放回原 gvar
  时若用错名字，并行标注会被静默丢弃 → 表现为「优化了但没变快」。
- 模型 .so 用 `-static-libstdc++` 链接，否则设备 dlopen 报
  `library "libc++_shared.so" not found`。
- 给每个模型附加 tvm-ffi 的 `error.cc`/`backtrace.cc`（addon），否则设备端
  dlopen 报 `cannot locate symbol TVMFFIErrorSetRaisedFromCStrParts`。

### 2.2 v0.19：`tools/compile_tvm_models_v019.py`

**怎么做**
```bash
cd ~/work/tvm-v019
export PYTHONPATH="$PWD/python"
export TVM_LIBRARY_PATH="$PWD/build"
export TVM_NDK_CC=<ndk>/aarch64-linux-android24-clang++
python3 tools/compile_tvm_models_v019.py                 # 默认 NHWC + depthwise HWOI
python3 tools/compile_tvm_models_v019.py --layout nchw   # 切回 NCHW
python3 tools/compile_tvm_models_v019.py --no-depthwise-hwoi   # 关掉 depthwise 优化（对照用）
python3 tools/compile_tvm_models_v019.py --out /tmp/m    # 产物输出到别处（A/B 用）
python3 tools/compile_tvm_models_v019.py --check
```

**为什么**
- v0.19 的部署形态不同：每个模型一个目录，含 `graph.json`（图）、
  `params.bin`（权重）、`<name>.so`（内核）。运行时用 GraphExecutor 加载。
- target 必须带 `-device=arm_cpu`，才会启用 `topi/arm_cpu` 的 ARM 专用调度。
- 默认 `--layout nhwc`：真机上 palm -32%、landmark -55%（见 `05_v019_backend.md`）。
- 默认 `--depthwise-hwoi`：把 depthwise 的 kernel layout 从 `HWIO` 改成 `HWOI`，
  启用 NEON 深度卷积调度。**这是最大的一次收益：整帧 ~115 ms → ~50 ms**，
  且主机对拍 maxdiff = 0（语义不变）。
- `ConvertLayout` 配置还包含 `nn.prelu` / `nn.bias_add` / `image.resize2d`：
  `nn.bias_add` 需要 TVM 侧补丁（`tools/patches/tvm-v019-bias-add-layout.patch`）
  才有布局推断，否则每个 `conv+bias_add` 对会产生两次转置。补上后 palm 的
  layout_transform 从 97 降到 64、landmark 降到 1，整帧进一步到 **~40–48 ms**。

**意义**：v0.19 路线产物来源；`models/tvm-v019/<name>/` 进 App assets。

**关键坑**
- **不要**像 tirx 脚本那样清空 Resize 的空 scales 输入：v0.19 前端把空 scales
  当空张量处理（`infer_shape` 得 [0]），置空字符串会产生 null 节点而崩溃。
- 离线环境 TVM 会尝试联网下载 tophub 调优包：脚本里把
  `autotvm.tophub.load_reference_log/download_package` 置空，并在
  `~/.tvm/tophub/` 放空 `*.log`，否则每次编译长时间重试。
- **depthwise 的 kernel layout 必须是 HWOI**，否则 arm_cpu 不会选 NEON 调度
  （见 `05_v019_backend.md` 的「depthwise 布局」一节）。

### 2.2b 线程数：真机甜点是 2，不是越多越好

**怎么做**
```bash
# 线程数可由 intent 覆盖（MainActivity 默认 2）：
adb shell am start -n com.example.handgesture/.MainActivity --ei threads 2
```

**为什么**：`SetMaxConcurrency(n)` 控制 arm_cpu 调度的并行度。真机实测
（同一 APK、冷启动、单手）：

| 线程数 | 整帧（稳态） |
|---:|---:|
| 1 | ~260 ms |
| **2** | **~40–48 ms**（depthwise HWOI + 精简 layout 后） |
| 4 | ~130–156 ms |
| 8 | 更差（冷启动 palm 129–194 ms） |

**意义**：2 线程是甜点；主机 x86 上「8 线程最优」的结论**不能**搬到真机
（大小核 + 小张量并行开销）。做 A/B 时务必固定这个变量。

### 2.3 主机基准（开发期快速对照）

**怎么做**
```bash
# 1) 编译主机版 v0.19 模型（target 用 arm_cpu 调度，在 x86 上跑）
cd ~/work/tvm-v019
PYTHONPATH=$PWD/python TVM_LIBRARY_PATH=$PWD/build \
  python3 <proj>/tools/host/compile_v019_host.py          # → tools/host/v019_host_models/

# 2) 编译并运行 v0.19 后端计时程序
g++ -std=c++17 -O2 -I <tvm>/include -I <tvm>/src -I <proj>/core/include \
    <proj>/tools/host/test019.cpp <proj>/core/src/tvm019_backend.cpp \
    -L <tvm>/build -ltvm_runtime -Wl,-rpath,<tvm>/build -lpthread -ldl -lm \
    -o /tmp/test019
/tmp/test019 <proj>/tools/host/v019_host_models/hand_detector

# 3) tirx 模型的耗时：用现成脚本编译 bench2 再逐个跑
TVM_ROOT=~/work/tvm <proj>/tools/host/build_bench2.sh
<proj>/tools/host/bench2 <proj>/models/tvm/hand_detector.so 2
```

**为什么**：主机上跑同一套后端代码，能快速判断「改动是否有效」，无需装手机。
但**布局/调度类优化必须以真机为准**（见 3.4 的教训）。

**意义**：形成「主机快筛 → 真机确认」的两级验证节奏。

### 2.4 双来源数值对拍：`tools/verify_v019_host.py`

**怎么做**
```bash
cd ~/work/tvm-v019
PYTHONPATH=$PWD/python TVM_LIBRARY_PATH=$PWD/build TFLITE_DIR=<tflite 目录> \
  python3 <proj>/tools/verify_v019_host.py            # 默认对拍 4 个模型
```

**为什么**：`--source tflite` 到底有没有改变模型语义，不能靠真机"看起来对"。
该脚本把同一个模型分别从 ONNX 与 TFLite 导入、编译到**主机**目标，喂同一段
固定种子的随机输入，逐输出比 maxdiff。本项目实测 palm/landmark 均
**maxdiff = 0**（含 `to_nchw_input` 的输入重排）。

**意义**：真机 A/B（07 文档）只回答"快不快"，这里回答"对不对"，两者互补。

**相关**：`tools/host/cmp_par.py` 用于验证「并行化/改版前后」输出逐位一致
（比对多个 .so 的输出 maxdiff）。

---

## 3. App 构建与真机验证

### 3.1 构建 APK

**怎么做**
```bash
cd H:\work\deploy_model\HandGestureOpenSource\android
./build_android.sh tvm        # main/tirx 后端
./build_android.sh tvm019     # v0.19 后端
# 或分步：
SKIP_GRADLE=1 ./build_android.sh tvm019      # 只出 Native 库
JAVA_HOME=H:\libfile\openjdk-25\jdk-25.0.2 ./gradlew assembleDebug --no-daemon

# 换模型产物来源做 A/B（默认 models/tvm-v019，即 ONNX 来源）：
TVM019_MODEL_DIR=models/tvm-v019-tflite SKIP_GRADLE=1 ./build_android.sh tvm019
```

**为什么**
- `build_android.sh` 会用 CMake+NDK 编译核心库与运行时，并把 `models/tvm*`
  拷入 `app/src/main/assets/`，再交给 Gradle 打包。
- `TVM019_MODEL_DIR` 是**仓库根相对**路径，用来切换 v0.19 的模型产物目录
  （例如 ONNX 来源 vs TFLite 直读来源），避免手工替换 assets 时漏文件。
- Gradle 9.x 需要 JVM 17+；本机用 `H:\libfile\openjdk-25`（或
  `D:\Program Files\Eclipse Adoptium\jdk-17.0.21.10002-hotspot`）。
- `ANDROID_STL=c++_static`：App 自带 libc++，模型 .so 也必须静态链接 libc++
  （两边一致）。

**意义**：一条命令产出可安装的 `app/build/outputs/apk/debug/app-debug.apk`。

### 3.2 安装与启动

**怎么做**
```bash
# 推荐：自动过 EMUI/HarmonyOS 的多级安装确认（见 tools/install_apk_auto.sh）
<proj>/tools/install_apk_auto.sh                       # 或指定 apk 路径
# 手动安装也可以，但要自己点掉「继续安装 / 风险检查 / 统一认证」
adb install -r -t app/build/outputs/apk/debug/app-debug.apk
adb shell pm grant com.example.handgesture android.permission.CAMERA
adb shell am start -n com.example.handgesture/.MainActivity
# 打开「手势」开关（App 重启后默认关；按钮位置约 (180,447)）
adb shell input tap 180 447
```

**为什么**：华为/EMUI 对 ADB 安装会接管并弹「InstallStaging → 应用市场风险检查」，
偶尔还会要统一认证。`install_apk_auto.sh` 用「轮询 `dumpsys window` 的
`mCurrentFocus` + `uiautomator dump` 现取按钮中心」自动点前两关——**不要写死坐标**
（按钮位置随系统语言/版本变）；统一认证只能机主本人人脸/指纹/密码。
App 重启后手势开关默认关闭，不点不会跑推理。

**意义**：每次验证的标准起手式；权限与开关是两个常见「以为没跑起来」的原因。

### 3.3 抓日志与计时

**怎么做**
```bash
adb logcat -c    # 清缓冲
adb logcat -d | grep -E 'HG_TVM019|HandGesture'
# 关键日志：
#   HG_TVM019: [palm] TVM(v0.19) model ready: ...   ← 模型加载成功
#   HandGesture: frame N palms=1 ... | palm=xx.x lm=xx.x emb=.. cls=.. total=.. ms
#   HandGesture: gesture label=Open_Palm score=0.76 ← 分类输出
```

**为什么**：后端把分段耗时（palm/lm/emb/cls）打进日志，帧号每 300 帧输出一次
（`hand_gesture_jni.cpp` 的调试日志）；`gesture label` 用于确认功能正确。

**意义**：性能与正确性的唯一事实来源；改版后必查 `model ready` 四行是否齐全。

### 3.4 真机对照实验（布局/调度类改动）

**怎么做**
```bash
# 1) 主机编译两个变体（baseline / NHWC），用主机基准程序各测一遍
# 2) 把待测模型替换进 assets，重建 APK、安装、测设备帧耗时
cp -r models/tvm-v019-nhwc/<name> android/app/src/main/assets/tvm019/
./gradlew assembleDebug --no-daemon && adb install -r -t <apk>
# 3) 对比 frame300 的 palm/lm/total
```

**为什么**：布局、调度这类**与硬件强相关**的优化，主机（x86 跑 arm_cpu 调度）
结论会与真机相反——NHWC 在主机慢 48%，在真机快 44%。只有真机数字能定论。

**意义**：避免被主机实验误导；把「真机 A/B」固化为布局类改动的验收步骤。

---

## 4. 排错速查

| 现象 | 命令/检查 | 根因 |
|---|---|---|
| `import tvm` 崩溃 TypeAttr already registered | 检查 `LD_LIBRARY_PATH`/`TVM_LIBRARY_PATH` 是否同指一个构建目录 | 混用两个构建目录的库 |
| 设备 dlopen 失败 `libc++_shared.so not found` | `readelf -d <model>.so \| grep NEEDED` | 模型 .so 未用 `-static-libstdc++` |
| 设备 dlopen 失败 `cannot locate symbol TVMFFIErrorSetRaisedFromCStrParts` | `nm <model>.so \| grep TVMFFI` | 未把 tvm-ffi 的 error.cc/backtrace.cc 作为 addon 链入 |
| 初始化崩溃在 `ModuleNode::GetFunction` | 确认 APK 内是最新编译的 libhand_gesture.so | 改了后端只重建了主机测试，没重编 APK |
| 「优化了但没变快」 | 确认 `Schedule` 标注放回原 gvar；`nm <model>.so \| grep __TVMBackendParallelLaunch` | gvar 名错导致标注丢失，或未生成并行代码 |
| 长时间跑变慢 | 对比 frame0 与 frame300 耗时 | SoC 降频（热节流），重启 App 恢复 |
| App 点了没反应 | `adb logcat` 看是否 `gesture label` 缺失；确认手势开关已开 | 开关默认关 / 权限未给 |
| v0.19 编译 TFLite 来源崩 `checked_type field ... for Var` | 见 `compile_tvm_models_v019.py` 的 `InferType()` | TFLite 前端权重是自由 Var，`ConvertLayout` 前先推断类型 |
| 换 TFLite 产物后真机满屏假手掌、标签 `None` | 见 `07` 的「输入布局」 | App 送 CHW、模型要 NHWC；需 `to_nchw_input()` 对齐（仅 v0.19 已修） |
| `INSTALL_FAILED_ABORTED: User rejected permissions` | `<proj>/tools/install_apk_auto.sh` | EMUI/HarmonyOS 接管安装要人工确认，脚本自动点前两关 |
| 换了 assets 装的还是旧模型 | `gradlew assembleDebug --rerun-tasks` | Gradle 不感知 `assets/` 变化 |

> 更全的清单（含根因与解法）见 `08_pitfalls.md`。

---

## 5. 一页速查（Copy-Paste）

```bash
# ---- 环境（WSL2）----
export TVM_NDK_CC=/home/jiafc/android-ndk-r30/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++

# ---- v0.19 模型编译 ----
cd ~/work/tvm-v019
PYTHONPATH=$PWD/python TVM_LIBRARY_PATH=$PWD/build TVM_NDK_CC=$TVM_NDK_CC \
  python3 <proj>/tools/compile_tvm_models_v019.py

# ---- main/tirx 模型编译 ----
cd ~/work/tvm
PYTHONPATH=$PWD/python:$PWD/3rdparty/tvm-tirx/python:$PWD/3rdparty/tvm-tirx/3rdparty/tvm-ffi/python \
LD_LIBRARY_PATH=$PWD/build-llvm/lib TVM_LIBRARY_PATH=$PWD/build-llvm/lib \
TVM_TIRX_NDK_CC=$TVM_NDK_CC \
  python3 <proj>/tools/compile_tvm_models.py

# ---- 构建/安装/验证 ----
cd <proj>/android
./build_android.sh tvm019          # 或 tvm
<proj>/tools/install_apk_auto.sh   # 自动过 EMUI 安装确认
adb shell pm grant com.example.handgesture android.permission.CAMERA
adb shell am start -n com.example.handgesture/.MainActivity
adb shell input tap 180 447         # 打开手势开关
adb logcat -d | grep -E 'HG_TVM019|frame [0-9]+ palms|gesture label'
```

主机侧的编译/计时/对拍脚本都在 `tools/host/`（`compile_v019_host.py`、
`test019.cpp`、`bench2.cpp` + `build_bench2.sh`、`cmp_par.py`），用法见 2.3/2.4。
