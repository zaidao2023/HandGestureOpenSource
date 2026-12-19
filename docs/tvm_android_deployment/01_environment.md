# 阶段 1：TVM 构建环境准备

本阶段完成三件事，为「模型编译」和「App 运行时编译」准备好 TVM 侧的环境：

1. 让 Windows 上的 TVM 检出包含 tvm-tirx / tvm-ffi 源码（App 运行时编译依赖）
2. 在 WSL2 中以「启用 LLVM」的方式重建 TVM（模型编译依赖）
3. 准备 Android NDK 交叉编译工具链（链接模型 .so 依赖）

## 前置条件

- WSL2 已存在 TVM 工作副本（本项目为 `~/work/tvm`），且 3rdparty/tvm-tirx、
  3rdparty/tvm-tirx/3rdparty/tvm-ffi 源码物理存在
- Windows 侧已有 Android NDK r30（本项目为 `H:\libfile\android-ndk-r30-windows`）
  与 Android SDK（`C:\Users\jiafc\AppData\Local\Android\Sdk`）
- WSL2 已安装 LLVM 18（含头文件与 llvm-config）

## 验证方法

- Windows：`3rdparty/tvm-tirx/3rdparty/tvm-ffi/include/tvm/ffi/c_api.h` 存在
- WSL2：`import tvm, tvm_tirx` 成功，且 `TVM_TIRX_USE_LLVM` 为 LLVM 18
- NDK：交叉编译器能产出 aarch64 的 .so（见 1.3 的最小验证）

## 1.1 准备 Windows 检出的 TVM 子模块源码

### 怎么做

标准做法是初始化子模块：

```bash
cd H:\work\deploy_model\tvm
git submodule update --init --recursive
```

本项目实际执行时 github.com 连接被重置（`Recv failure: Connection was reset` /
`Could not connect to server`），子模块克隆失败。由于 WSL2 的 TVM 副本中
tvm-tirx 与嵌套的 tvm-ffi 源码已经存在，改为直接从 WSL2 拷贝（跳过与构建
无关的 .git 目录）：

```bash
# 在 WSL2 中打包（排除 .git）
cd /home/jiafc/work/tvm/3rdparty
tar --exclude='.git' -cf - tvm-tirx > /tmp/tvm-tirx.tar

# 在 Windows 检出中解包
mkdir -p H:\work\deploy_model\tvm\3rdparty\tvm-tirx
tar -xf /tmp/tvm-tirx.tar -C H:\work\deploy_model\tvm\3rdparty\
```

验证：

```bash
ls H:\work\deploy_model\tvm\3rdparty\tvm-tirx\3rdparty\tvm-ffi\include\tvm\ffi\c_api.h
```

### 为什么

- **为什么必须做**：App 端要把 TVM 运行时（tvm-ffi 全部源码 + tvm-tirx 的
  设备 API 源码）用 NDK clang 编译进 `libhand_gesture.so`。这些源码不在
  TVM 主仓库里，而是位于 `3rdparty/tvm-tirx`（tvm-ffi 又嵌套在 tvm-tirx 的
  `3rdparty/tvm-ffi` 下）。没有它们，App 侧编译会直接找不到头文件和源文件。
- **为什么可以从 WSL2 拷贝**：tvm-tirx 是 TVM 主仓库的子模块，WSL2 副本中
  的源码与主仓库 pin 的 commit 一致，内容等价；模型编译（阶段 2）在 WSL2
  进行、App 构建（阶段 3/4）在 Windows 进行，两边只需要同一份源码树，拷贝
  即可，无需 git 元数据。
- **为什么排除 .git**：只关心工作区文件，拷贝 .git 既增大体积也无必要。

### 好处

- 规避了不稳定的外网下载，环境准备确定、可复现；
- 相比反复重试下载，拷贝 54MB 的源码树秒级完成；
- 不引入任何第三方镜像或代理，源码来源可信。

> 说明：`cutlass` / `libflash_attn` 等其余子模块仅 CUDA/FlashAttention 相关，
> 本项目 CPU-only（`TVM_TIRX_USE_CUDA=OFF`），不需要初始化。

## 1.2 WSL2 重建 TVM（启用 LLVM）

### 怎么做

```bash
cd ~/work/tvm

# 关键：TVM_TIRX_USE_LLVM 直接指向 llvm-config 的完整路径
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DTVM_TIRX_USE_LLVM=/usr/lib/llvm-18/bin/llvm-config \
  -DTVM_TIRX_USE_CUDA=OFF

cmake --build build --parallel
```

构建完成后验证：

```bash
export PYTHONPATH="$PWD/python:$PWD/3rdparty/tvm-tirx/python"
export TVM_TIRX_LIBRARY_PATH="$PWD/build/lib"
python3 -c "import tvm, tvm_tirx; print(tvm.__version__)"
```

### 为什么

- **为什么必须开 LLVM**：TVM 把计算图编译成目标平台机器码，靠的是 LLVM
  后端。`TVM_TIRX_USE_LLVM=OFF` 时 TVM 只能编译、无法生成 CPU 目标代码，
  部署 Android 无从谈起。本项目原构建正是 OFF 状态，必须重建。
- **为什么用 LLVM 18**：该 TVM 版本（tvm-tirx v0.9.0+）要求 LLVM ≥ 17
  （`FindLLVM.cmake` 中 `TVM_LLVM_VERSION LESS 170` 直接报错）。WSL2 原有
  的 LLVM 16 不满足，系统装有 LLVM 18，选 18。
- **为什么 `TVM_TIRX_USE_LLVM` 传 llvm-config 路径而不是 ON**：该变体的
  CMake 支持把 `TVM_TIRX_USE_LLVM` 直接设为 llvm-config 完整路径，这样能
  精确锁定 LLVM 版本，避免 CMake 找到不满足要求的其他版本。
- **为什么要 `TVM_TIRX_USE_CUDA=OFF`**：本项目部署目标是 Android CPU，
  不需要 CUDA 后端，关闭可显著缩短构建时间、减小产物体积。
- **为什么用 PYTHONPATH 而不是 pip install**：按仓库 AGENTS.md 的约定，
  直接用 PYTHONPATH 指向源码目录，避免 editable install 让多个工作副本
  互相污染。

### 好处

- 版本精确可控：llvm-config 路径锁定后，不会因系统里存在多个 LLVM 而误配；
- CPU-only 配置构建快、产物小，符合部署目标；
- PYTHONPATH 方式与 TVM 官方开发约定一致，环境干净。

### 常见问题

- **报错 `TVM requires LLVM 17.0 or higher`**：说明找到的 LLVM 太旧，检查
  `-DTVM_TIRX_USE_LLVM` 是否指向了正确的 llvm-config。
- **报错 `Fatal error executing: llvm-config --libfiles`**：该 llvm-config
  缺失或损坏，通常是只装了 LLVM 运行库而没装开发包，需要安装
  `llvm-18-dev`（提供 llvm-config 与头文件）。
- **构建很慢**：全量开 LLVM 重建约需数十分钟（本项目 16 核约 20~40 分钟），
  属正常；内存有限的机器建议 `--parallel 4`，并行过高会被 OOM 杀掉
  （cc1plus 被 Killed）。

### 本次实战踩坑（重要）

1. **构建目录要干净**：原 `~/work/tvm/build` 是 `TVM_TIRX_USE_LLVM=OFF`
   的旧构建，直接改配置重编不可靠。本次在全新目录 `build-llvm` 中重建，
   并把 `LD_LIBRARY_PATH` / `TVM_LIBRARY_PATH` 都指向它——**混用两个构建
   目录的库会导致「TypeAttr `__tvm_doc_translate__` already registered」
   而崩溃**（表现见下）。
2. **上游分支的重复注册 Bug**：该 TVM 检出中
   `src/relax/script/printer/expr.cc` 与
   `3rdparty/tvm-tirx/src/script/printer/ir/misc.cc` 同时注册了
   `GenericConstObj` 的 `__tvm_doc_translate__`，加载 libtvm_compiler.so
   时会 abort。本次在**两份源码树**（Windows 检出与 WSL2 副本）中都注释
   掉了 relax 侧那段注册（保留 tirx 侧），使其可加载。
3. **Python 环境变量**：除 `PYTHONPATH` 外还需要
   `TVM_LIBRARY_PATH=<新构建>/lib`，否则 tvm 包会去旧的 `build/lib` 找
   库，与 `LD_LIBRARY_PATH` 指定的新库混用而崩溃。
4. **libstdc++ 与 libc**：交叉编译模型时用 `-static-libstdc++`（见阶段 2），
   运行时编译无需特殊处理。

## 1.3 准备 Android NDK 交叉编译工具链

### 怎么做

模型 .so 的最后一步是「链接成 Android 共享库」，TVM 通过
`tvm_tirx.support.ndk.create_shared` 完成，它要求环境变量
`TVM_TIRX_NDK_CD`/`TVM_TIRX_NDK_CC` 指向一个能产出 aarch64 Android .so 的
交叉编译器。NDK r30 自带完整 LLVM 工具链，直接使用其 clang++：

```bash
export TVM_TIRX_NDK_CC=/home/jiafc/android-ndk-r30/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++
```

最小验证（应输出 `ELF 64-bit ... ARM aarch64 ... shared object`）：

```bash
echo 'int f(void){return 42;}' > /tmp/t.c
$TVM_TIRX_NDK_CC -shared -fPIC -o /tmp/t.so /tmp/t.c
file /tmp/t.so
```

（NDK r30 也提供 `make_standalone_toolchain.py` 可生成独立的
`aarch64-linux-android-g++`，但其脚本依赖较新的 Python 版本，系统 Python
较旧时会报 `exit_on_error` 参数错误；直接使用 NDK 自带 clang++ 等效且
更简单。）

### 为什么

- **为什么需要它**：TVM 在 WSL2（x86 Linux）上完成代码生成后，产出的是
  目标为 `arm64-linux-android` 的目标文件，最终链接成 .so 必须用支持该
  目标三元组的交叉链接器，普通 x86 gcc/ld 无法产出 Android 可用的 .so。
- **为什么用 NDK 自带的 clang++**：NDK 的 clang++ 就是官方为 Android 交叉
  编译准备的工具，目标三元组、sysroot、ABI 全部就绪，无需额外配置；它和
  TVM 要求的目标 `{"kind":"llvm","mtriple":"arm64-linux-android"}` 天然
  匹配。
- **为什么不用 Windows 侧的 NDK**：模型编译在 WSL2 进行，WSL2 无法直接
  使用 Windows 路径下的 NDK；WSL2 内已有 Linux 版 NDK r30，直接用最方便。
  （App 侧构建在 Windows 进行，那是阶段 3/4 的事，用的是 Windows 版 NDK。）

### 好处

- 免安装、免配置：NDK 自带工具链开箱即用；
- 与 TVM 的 Android 目标一一对应，减少链接期 ABI/三元组不匹配的风险；
- 比生成 standalone 工具链少一步、少一个失败点。

### 常见问题

- **`create_shared` 报 `Require environment variable TVM_TIRX_NDK_CC`**：
  忘记设置环境变量，按上面 export 即可。
- **链接出的 .so 在设备上无法加载**：确认用的是 `aarch64-linux-android*`
  的 clang++（而不是 x86 的），并用 `file` 确认产物是 ARM aarch64。

## 小结

环境就绪后，进入阶段 2：用 TVM 把 4 个 ONNX 模型编译成 Android .so，
见 `02_model_compilation.md`。
