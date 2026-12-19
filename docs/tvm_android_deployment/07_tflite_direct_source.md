# 附：TFLite 直读实验（`--source tflite`）

TVM main 分支自带 **Relax TFLite 前端**，理论上可以跳过 `tflite2onnx`，直接从原始
MediaPipe `.tflite` 编译。本实验验证这条路是否更快。

## 结论：可行但**没有性能优势**

| 版本 | palm | landmark | 整帧 |
|---|---:|---:|---:|
| v0.19 NHWC + depthwise HWOI + 精简 layout（当前最快） | ~22–29 ms | ~17–20 ms | **~40–48 ms** |
| tirx + ONNX 导入（并行化） | ~150 ms | ~130–158 ms | ~305 ms |
| **tirx + TFLite 直读** | **~120–151 ms** | **~106–132 ms** | **~231–285 ms** |

> ⚠️ **重要修正**：上表 tirx+TFLite 的真机数据是在**输入未对齐**的情况下测得的
> （见下文「输入布局」一节）。计时仍然可信（计算量相同），但当时"标签正确"的
> 观察**不成立**——模型收到的是错位数据，分类结果属巧合。

- 数值等价（主机侧同输入对比）：palm 两路输出 maxdiff = 8.9e-5 / 1.6e-5。
- 冷启动（重启后前几帧）：palm 151/149/120 ms、lm 132/106/111 ms、total 284/255/231 ms。
- 热机（持续推理数分钟后）：palm 升到 ~480–490 ms、lm ~460 ms——**热降频明显**
  （所有后端都受此影响，v0.19 也不例外，需冷却后复测才可比）。

**判断**：TFLite 直读省掉了转换步骤、数值也无差别，但在真机上并不更快，
整帧约 231–285 ms，仍慢于 v0.19 的 ~40–48 ms。因此**保留为可选路径，不作默认**。

## 输入布局：TFLite 直读最容易踩的坑

**现象**：换用 `--source tflite` 的产物后，真机出现满屏假手掌、标签长期 `None`。

**根因**：App 的预处理 `hgResizeNorm` 写出的是**平面 CHW** 数据
（`core/src/image_process.cpp`：`dst[di]` / `dst[W*H+di]` / `dst[2*W*H+di]`），
两个 TVM 后端的模型规格表也把输入写死为 NCHW
（`core/src/tvm_backend.cpp`、`core/src/tvm019_backend.cpp` 里的
`LookupModelSpec`：`hand_detector -> {{1,3,192,192}}`）。
ONNX 模型输入本来就是 NCHW，恰好吻合；而 **TFLite 模型输入是 NHWC**，
于是平面数据被原样灌进 NHWC 的输入节点——`GraphExecutor::SetInput`
的拷贝路径**不校验形状**（只校验 numel 相同的 buffer），
模型收到的是错位数据，输出自然全错。

**解法（v0.19，已在脚本里实现）**：编译前把 4D NHWC 输入的图改写成 NCHW 输入，
在图首插一个 `transpose`（`tools/compile_tvm_models_v019.py::to_nchw_input`）：

```python
body = relay.expr.bind(func.body, {inp: relay.transpose(new_inp, axes=[0, 2, 3, 1])})
mod = tvm.IRModule.from_expr(relay.Function([new_inp] + list(func.params[1:]), body))
```

编译后 graph.json 的 `input_1` 后面紧跟 `fused_transpose`，即对齐完成。
`compile_tvm_models.py`（tirx/Relax）目前**没有**这层包装，因此它的
`--source tflite` 产物直接装到 App 上会复现上述错乱——需要同样处理后才能用。


## 用法

```bash
cd ~/work/tvm
export PYTHONPATH="$PWD/python:$PWD/3rdparty/tvm-tirx/python:$PWD/3rdparty/tvm-tirx/3rdparty/tvm-ffi/python"
export LD_LIBRARY_PATH="$PWD/build-llvm/lib:$LD_LIBRARY_PATH"
export TVM_LIBRARY_PATH="$PWD/build-llvm/lib"
export TVM_TIRX_NDK_CC=<ndk>/aarch64-linux-android24-clang++
export TFLITE_DIR=/mnt/h/work/deploy_model/HandGestureProject/models/tflite

python3 tools/compile_tvm_models.py --check --source tflite   # 只验证导入
python3 tools/compile_tvm_models.py --source tflite            # 产出 models/tvm-tflite/*.so
```

## 实现要点与坑

1. **API**：`from tvm.relax.frontend.tflite import from_tflite`，签名
   `from_tflite(model, shape_dict=None, dtype_dict=None, op_converter=...)`；
   `model` 是 `tflite.Model.GetRootAsModel(bytes, 0)`。需要 `pip install tflite`
   （schema 包）；`dtype_dict` 必须传 dict（传字符串会报
   `dictionary update sequence element ...`）。
2. **输入布局差异**：TFLite 模型是 **NHWC**（`input_1 [1,192,192,3]`），
   ONNX 版是 NCHW，而 App 喂的是平面 CHW。**这是踩坑点**，详见下文
   「输入布局：TFLite 直读最容易踩的坑」。
3. **embedder 输入数不同**：TFLite 原版 `gesture_embedder` 有 **3 个输入**
   （`hand`、`handedness`、`world_hand`），而项目现在用的 ONNX 版只有 2 个。
   若切到 TFLite 直读，`GestureRecognizer::embed` 需要补第三个输入
   （数据就是已经算好的 `lm.world`，见 `hand_gesture_recognizer.cpp` 注释）。
   本次 A/B 为隔离变量，未替换 embedder/classifier。
4. **Resize 预处理**：TFLite 前端的 Resize 不需要像 ONNX 脚本那样清空空 scales
   （它把空 scales 当空张量处理）；ONNX 路径仍需该预处理。脚本已按来源分别处理。
5. **构建产物缓存**：gradle 不会感知 `assets/` 变化。换了 assets 后重建 APK 时，
   用 `./gradlew assembleDebug --rerun-tasks` 或手动把 .so 拷进
   `app/src/main/assets/tvm/` 再打包，否则设备上跑的还是旧模型。
6. **验证方法**：真机帧耗时看 logcat `frame N palms=..`，或用
   `adb logcat -s HG_TVM`；对比同一手势的标签与分数。

## 备注：热降频

真机长时间推理会触发 SoC 降频，耗时随时间上升（本实验观察到 palm 从 ~106 ms
涨到 ~480 ms）。做后端对比时应：重启 App 取冷启动样本，或每轮之间让设备降温，
并在报告中标注采样时刻与温度状态。

## 补充：v0.19（Relay + GraphRuntime）直读 TFLite

上面是 main/tirx 路径的实验。v0.19 脚本 `compile_tvm_models_v019.py` 同样支持
`--source tflite`，但**直接跑会崩**：

```
InternalError: Check failed: (checked_type_.defined()) is false:
internal error: the type checker has not populated the checked_type field
for Var(_param_2, ty=TensorType([32, 5, 5, 3], float16))
```

**根因**：两个前端的权重表示不同。ONNX 前端把 initializer 变成 **Constant**，
而 TFLite 前端的权重是**自由 Var**（只在 `params` 字典里给出）。
`ConvertLayout` 的 `LayoutRewriter::Rewrite_` 会对 `ref_call->args` 逐个调用
`checked_type()`（`src/relay/transforms/transform_layout.h`），而 Var 的
`checked_type_` 只有跑过类型推断才会填上，于是直接 fatal。

**解法**：在 `ConvertLayout` 之前先跑一次
`mod = relay.transform.InferType()(mod)`（脚本已按 `layout == "nhwc"` 分支加入）。
这与布局无关，纯粹是补类型标注；对 ONNX 来源无副作用。

**做法**
```bash
cd ~/work/tvm-v019
export PYTHONPATH="$PWD/python" TVM_LIBRARY_PATH="$PWD/build"
export TVM_NDK_CC=<ndk>/bin/aarch64-linux-android24-clang++
export TFLITE_DIR=/mnt/h/work/deploy_model/HandGestureProject/models/tflite
python3 tools/compile_tvm_models_v019.py --source tflite   # → models/tvm-v019-tflite/
# 打包时切换来源：
TVM019_MODEL_DIR=models/tvm-v019-tflite SKIP_GRADLE=1 ./build_android.sh tvm019
./gradlew assembleDebug --rerun-tasks && adb install -r <apk>
```

注意：本组 TFLite 模型的权重是 **float16**（schema 里 tensor type = 1），
前端会转成 float32 参与计算，因此 `params.bin` 尺寸与 ONNX 版基本一致
（palm 17 MB / landmark 11 MB），A/B 的变量仍只有「导入来源」这一项。

**真机结果（v0.19 + TFLite 直读，输入已对齐 NCHW）**

同一台设备、同一天、两次安装仅隔数分钟，App 均重启取冷启动样本：

| 采样点 | TFLite 直读 (total) | ONNX 来源 (total) |
|---|---:|---:|
| frame 2（最早带手帧） | palm 64.1 / lm 49.0 / **113.4 ms** | —（该帧无手） |
| frame 300 | palm 83.3 / lm 61.7 / **145.4 ms** | palm 86.3 / lm 60.4 / **147.2 ms** |
| frame 600 | palm 83.5 / lm 62.5 / **146.3 ms** | palm 90.0 / lm 63.2 / **153.5 ms** |

- 功能正确：`palms=1 marks=1`，标签 `Open_Palm`（0.5–0.7）。
- 两列差异在噪声/热漂移范围内 → **TFLite 直读没有性能优势**。
- frame 2 的 113 ms 只是时钟尚未爬升的最早样本；稳定段两版都落在
  ~145–154 ms，且随时间缓慢上升（热降频），这与来源无关。


