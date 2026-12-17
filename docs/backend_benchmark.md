# Android 端侧推理后端性能对比

## 测试方法

- 同一台 Android 设备，arm64-v8a
- App 中开启手势识别，无其他算法负载
- 手掌检测 -> 21 点关键点 -> embedder -> classifier 整条管线
- 每帧记录总耗时，采样约 20 秒
- 屏幕和 logcat 同步输出 `HandGesture: overlay ... total=xx.x ms`

## 结果

| 后端 | 中位数 | 均值 | 样本情况 |
|---|---:|---:|---|
| MNN | ~44 ms | ~42 ms | 单手，约 8 个采样点 |
| ONNX Runtime | ~63 ms | ~62 ms | 单手，约 6 个采样点 |
| NCNN Vulkan + OpenMP | ~139 ms | ~132 ms | 单手，约 6 个采样点；多手会明显变慢 |
| TVM v0.19（Relay + GraphRuntime，NHWC） | ~116 ms | ~116 ms | 冷启动单手：palm≈67 / landmark≈49 / embedder+classifier<1 ms；frame300 仍 116 ms |
| TVM main（tirx，已并行化） | ~310 ms | ~310 ms | 冷启动单手：palm≈150–200 / landmark≈130–160 / embedder+classifier<1 ms；长时间运行会因降频升到 400–800 ms |

TVM 两行说明：
- **v0.19**（`HG_BACKEND=tvm019`）：经典 Relay + GraphRuntime 路径，target 带
  `-device=arm_cpu` 时启用 `topi/arm_cpu` 的 ARM 专用调度（NEON 向量化 +
  并行 + 分块），并默认使用 NHWC 布局（真机 palm -32% / landmark -55%），
  是当前最快的 TVM 形态，且未观察到明显降频。注意：布局类优化在主机
  （x86 跑 arm_cpu 调度）上会得出相反结论，必须以真机为准。
- **main/tirx**：默认 Relax 管线生成串行内核，需手工在 TIR 层加 `kParallel`
  标注（由运行时线程池执行），较串行版快约 2x，但长跑会降频。

详见 [TVM v0.19 后端说明](tvm_android_deployment/05_v019_backend.md) 与
[main/tirx 部署文档](tvm_android_deployment/04_verification.md)。

补充：NCNN 关闭 Vulkan/OpenMP 时约 180–187 ms；仅开 OpenMP 约 155 ms；
Vulkan + OpenMP 约 139 ms 中位数。说明在这组小模型上，OpenMP 的收益比
Vulkan 更稳定，Vulkan 的同步/传输开销会抵消一部分 GPU 收益。

## PC 参考：单模型分段耗时

Windows PC 参考值（非 Android 真机）：

| 后端 | palm | landmark | embedder | classifier | 合计 |
|---|---:|---:|---:|---:|---:|
| MNN | 9.21 ms | 8.56 ms | 0.09 ms | 0.00 ms | ~17.9 ms |
| ONNX Runtime | 14.24 ms | 10.16 ms | 0.24 ms | 0.02 ms | ~24.7 ms |
| NCNN | 12.69 ms | 12.60 ms | 0.15 ms | 0.01 ms | ~25.5 ms |

## 其他观察

- Victory / Pointing_Up / Thumb_Up 上三种后端分类分数基本一致，
  Victory 约 0.9305–0.9311，差异约 1e-3。
- 库体积（含嵌入模型）：MNN 约 2.3 MB；NCNN Vulkan+OpenMP 约 27 MB；
  ONNX 约 0.35 MB + `libonnxruntime.so` 约 35 MB。
- Android 端采样间隔为 30 帧，样本量有限；多手、温度、手型都会影响结果。

## 复现

```bash
cd android
./build_android.sh mnn
adb install -r app/build/outputs/apk/debug/app-debug.apk
# 打开 App，点击“手势: 开”，保持单手在画面中
# logcat:
adb logcat -s HandGesture
```

重复上述过程，把 `mnn` 换成 `ncnn` 或 `onnx`。
