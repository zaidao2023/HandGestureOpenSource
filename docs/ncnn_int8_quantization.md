# NCNN INT8 量化说明与校准集限制

## 结论

INT8 量化误差的一个重要可能原因是**校准集不够丰富**。当前校准集主要来自两段视频：

- 竖屏手势视频：2 fps 131 张，10 fps 657 张
- 横屏视频 `WIN_20261215_19_10_46_Pro.mp4`：10 fps 1121 张，掌检测过滤后 1118 张

这些帧虽然覆盖了 Open_Palm / Closed_Fist / Thumb_Up / Thumb_Down / Victory / Pointing_Up 等手势，但仍然可能存在尺度、角度、光照、背景、运动模糊覆盖不足的问题。因此后续如果 INT8 精度异常，优先补充更多样化的校准图片后重新生成 `.table`。

## 当前结果

PC 全量带标签帧（890 张）：

| 模型集 | 正确率 |
|---|---:|
| float NCNN | 890/890 = 100.0% |
| int8 mixed v2 | 847/890 = 95.17% |
| int8 recommended（原 2 fps） | 840/890 = 94.38% |
| int8 full | 824/890 = 92.58% |

Android 动态库无 Vulkan：

| 模型集 | Victory | Pointing_Up | Thumb_Up | 平均总耗时 |
|---|---|---|---|---:|
| float 动态库 | None（失败） | 正确 | 正确 | ~181 ms |
| **int8 mixed v2** | **正确** | **正确** | **正确** | **~115 ms** |
| int8 full | None（失败） | 正确 | 正确 | ~42 ms |

结论：Android 上推荐使用 int8 mixed v2 以保证三个手势全部正确；int8 full 最快但 Victory 会失败。

## 校准要求

生成 `.table` 时建议使用：

- 多种手势：Open_Palm、Closed_Fist、Thumb_Up、Thumb_Down、Victory、Pointing_Up、ILoveYou、None
- 多种尺度：手掌占画面比例从很小到很大
- 多种角度：竖屏、横屏、旋转、倾斜
- 多种光照与背景
- 足够数量：建议至少几百到上千张，并覆盖实际部署场景

同时需要保证校准图与运行时预处理一致：

- 手掌检测：letterbox 192×192，`mean=0`，`norm=1/255`，RGB
- 关键点模型：旋转 ROI 224×224，`mean=127.5`，`norm=1/127.5`，RGB

## 复现命令

```bash
# 手掌检测校准表
ncnn2table models/hand_detector.param models/hand_detector.bin \
  <palm_list.txt> hand_detector.table \
  mean=[0.0,0.0,0.0] \
  norm=[0.00392156862745098,0.00392156862745098,0.00392156862745098] \
  shape=[192,192,3] pixel=RGB method=kl thread=8

# 关键点模型校准表
ncnn2table models/hand_landmarks_detector.param models/hand_landmarks_detector.bin \
  <landmark_list.txt> hand_landmarks.table \
  mean=[127.5,127.5,127.5] \
  norm=[0.00784313725490196,0.00784313725490196,0.00784313725490196] \
  shape=[224,224,3] pixel=RGB method=percentile thread=8

# 量化
ncnn2int8 models/hand_detector.param models/hand_detector.bin \
  hand_detector_int8.param hand_detector_int8.bin hand_detector.table
ncnn2int8 models/hand_landmarks_detector.param models/hand_landmarks_detector.bin \
  hand_landmarks_int8.param hand_landmarks_int8.bin hand_landmarks.table
```

后续建议：补充更多校准图片后重新执行上述流程，并同时复测 float / int8 mixed / int8 full 的精度与耗时。
