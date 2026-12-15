# 模型说明与转换

本项目使用的四个模型来自 **Google MediaPipe 官方模型**
（palm detection、hand landmark、Gesture Recognizer 的 embedder/classifier）。

## 四个模型

1. `hand_detector`：BlazePalm 风格手掌检测
   - 输入：`192x192` RGB
   - 输出：2016 个 anchor 的框回归 + 7 个手掌关键点
2. `hand_landmarks_detector`：21 点手部关键点
   - 输入：`224x224` RGB
   - 输出：21 个关键点、presence、handedness、world landmarks
3. `gesture_embedder_torch`：关键点 -> 128 维手势嵌入
4. `canned_gesture_classifier`：128 维嵌入 -> 8 类手势概率

## 三套模型

- `models/onnx/`：ONNX Runtime 使用
- `models/ncnn/`：NCNN 使用，`onnx2ncnn hand_detector.onnx hand_detector.param hand_detector.bin`
- `models/mnn/`：MNN 使用，可用 MNNConverter 转换

## 嵌入到 so

CMake 配置阶段调用 `android/generate_embedded_models.py`，把当前后端的
4 个模型生成 `embedded_models_generated.h`，编译进 `libhand_gesture.so`。
App 只需要调用：

```kotlin
HandGestureNative.nativeInit("embedded", 2)
```

不需要把模型放到 assets。

## 后端差异注意

- ONNX：注意输出顺序和 embedder 预处理；本项目已对齐参考实现。
- NCNN：需要 `NCNN_STRING=1`，以便使用输入/输出名；Vulkan 版本还需要
  运行时支持 Vulkan。
- MNN：使用 `.mnn` 单文件，CPU forward。
