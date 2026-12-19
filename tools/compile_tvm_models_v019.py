#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 TVM v0.19（Relay + GraphRuntime）把 4 个 ONNX 模型编译为 Android 产物。

产物（每个模型一个目录）：
    models/tvm-v019/<name>/graph.json      # 计算图
    models/tvm-v019/<name>/params.bin      # 权重
    models/tvm-v019/<name>/<name>.so       # arm64 内核库

用法（WSL2，需要已构建的 TVM v0.19 与 NDK 交叉编译器）：
    export PYTHONPATH="<tvm-v019>/python"
    export TVM_LIBRARY_PATH="<tvm-v019>/build"
    export TVM_NDK_CC=<ndk>/bin/aarch64-linux-android-g++   # 或 clang++
    python3 tools/compile_tvm_models_v019.py [--check]

说明：v0.19 使用经典 Relay + GraphRuntime 路径；target 带 `-device=arm_cpu`
时会启用 topi/arm_cpu 里带 NEON 向量化与并行的卷积调度，这是 TVM 在 ARM
CPU 上性能的来源。详见 docs/tvm_android_deployment/05_v019_backend.md。
"""

import argparse
import os
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ONNX_DIR = MODELS_DIR / "onnx"
TFLITE_DIR = Path(
    os.environ.get(
        "TFLITE_DIR",
        Path(__file__).resolve().parent.parent.parent
        / "HandGestureProject" / "models" / "tflite"))
OUT_DIRS = {
    "onnx": MODELS_DIR / "tvm-v019",
    # TFLite 直读产物单独放，避免覆盖 ONNX 版（实测真机更慢，见 07 文档）
    "tflite": MODELS_DIR / "tvm-v019-tflite",
}

# 目标：arm64 Android + arm_cpu 调度（NEON/并行/分块）
# 不指定 -mcpu（用 generic）以保持跨设备兼容；实测给 Kirin 990 加
# -mcpu=cortex-a76 没有稳定收益（真机 A/B 被热噪声淹没）。
TARGET = "llvm -mtriple=aarch64-linux-android -device=arm_cpu"

# 每个来源的模型规格：模型名 -> (文件名, 输入 shape_dict)
# 注意 TFLite 原版 embedder 是 3 输入（多一个 world_hand），且为 NHWC。
MODEL_SPECS = {
    "onnx": {
        "hand_detector": ("hand_detector.onnx", {"input_1": [1, 3, 192, 192]}),
        "hand_landmarks_detector": (
            "hand_landmarks_detector.onnx", {"input_1": [1, 3, 224, 224]}),
        "gesture_embedder_torch": (
            "gesture_embedder_torch.onnx",
            {"hand": [1, 21, 3], "handedness": [1, 1]}),
        "canned_gesture_classifier": (
            "canned_gesture_classifier.onnx", {"hand_embedding": [1, 128]}),
    },
    "tflite": {
        "hand_detector": ("hand_detector.tflite", {"input_1": [1, 192, 192, 3]}),
        "hand_landmarks_detector": (
            "hand_landmarks_detector.tflite", {"input_1": [1, 224, 224, 3]}),
        "gesture_embedder_torch": (
            "gesture_embedder.tflite",
            {"hand": [1, 21, 3], "handedness": [1, 1], "world_hand": [1, 21, 3]}),
        "canned_gesture_classifier": (
            "canned_gesture_classifier.tflite", {"hand_embedding": [1, 128]}),
    },
}


def preprocess_onnx(model):
    """v0.19 的 Relay 前端把空 scales 当作空张量处理（infer_shape 返回 [0]），
    因此**不要**像 tirx 版脚本那样把它置为空字符串——那会产生 null 节点。"""
    return model


def fix_depthwise_hwoi(mod):
    """把 depthwise conv2d 的 kernel layout 从 HWIO 改成 HWOI（转置权重）。

    arm_cpu 的 NEON 优化调度 `topi.arm_cpu.schedule_depthwise_conv2d_nhwc`
    只在 kernel_layout == "HWOI" 时被选中；而 `ConvertLayout` 把所有 conv2d
    统一设成 HWIO，depthwise 因此退化成 `conv2d_generic` 的通用循环。
    改标注 + 转置权重后语义不变，但能启用 NEON 路径（编译期那条
    "depthwise_conv2d with layout NHWC is not optimized" 告警会消失）。
    """
    import tvm
    from tvm import relay

    class _Fix(relay.ExprMutator):
        def visit_call(self, call):
            c = super().visit_call(call)
            if (c.op.name == "nn.conv2d" and int(c.attrs.groups) > 1
                    and str(c.attrs.kernel_layout) == "HWIO"):
                weight = relay.transpose(c.args[1], axes=[0, 1, 3, 2])
                return relay.nn.conv2d(
                    c.args[0], weight,
                    strides=c.attrs.strides, padding=c.attrs.padding,
                    dilation=c.attrs.dilation, groups=c.attrs.groups,
                    channels=c.attrs.channels, kernel_size=c.attrs.kernel_size,
                    data_layout=str(c.attrs.data_layout),
                    kernel_layout="HWOI",
                    out_layout=str(c.attrs.out_layout),
                    out_dtype=str(c.attrs.out_dtype))
            return c

    return tvm.IRModule.from_expr(_Fix().visit(mod["main"]))


def to_nchw_input(mod):
    """把 4D NHWC 输入的图改成 NCHW 输入，并在图首插入 transpose。

    App 侧的 hgResizeNorm 送出的是**平面 CHW** 数据（core/src/image_process.cpp），
    ONNX 模型输入本来就是 NCHW；而 TFLite 模型输入是 NHWC，若直接编译，
    后端会按 NCHW 规格把平面数据灌进 NHWC 的输入节点（GraphExecutor 的
    set_input 拷贝路径不校验形状），模型收到的是错位数据、输出全错。
    这里在图前补一个 transpose，使产物与 App 的喂数约定一致。
    """
    func = mod["main"]
    import tvm
    from tvm import relay

    inp = func.params[0]
    ann = inp.type_annotation
    shape = [int(d) for d in ann.shape]
    if len(shape) != 4 or shape[3] != 3 or shape[1] == 3:
        return mod  # 非 4D 图像输入（embedder/classifier）或本来就是 NCHW
    new_shape = [shape[0], shape[3], shape[1], shape[2]]
    new_inp = relay.var(inp.name_hint, shape=new_shape, dtype=ann.dtype)
    body = relay.expr.bind(func.body,
                          {inp: relay.transpose(new_inp, axes=[0, 2, 3, 1])})
    return tvm.IRModule.from_expr(
        relay.Function([new_inp] + list(func.params[1:]), body))


def _disable_tophub():
    """TVM 会在调度模板里尝试联网下载 tophub 调优包；离线环境会长时间重试。
    这里直接置空，使用 TVM 内置的默认调度。"""
    try:
        from tvm.autotvm import tophub

        # 返回空记录列表（而不是 None），让 fallback_with_reference_log 正常
        # 走默认模板分支。
        tophub.load_reference_log = lambda *a, **k: []
        tophub.download_package = lambda *a, **k: ""
    except Exception:
        pass


def load_tvm():
    try:
        import tvm
        from tvm import relay
        from tvm.contrib import ndk
    except ImportError as exc:
        sys.exit(
            "无法导入 tvm。请确认 PYTHONPATH 指向 v0.19 的 python/，"
            "且 TVM_LIBRARY_PATH 指向其 build 目录：\n"
            f"  {exc}"
        )
    if "TVM_NDK_CC" not in os.environ and "TVM_TIRX_NDK_CC" not in os.environ:
        sys.exit("请先设置 TVM_NDK_CC 为 NDK 交叉编译器（如 aarch64-linux-android-g++）")
    return tvm, relay, ndk


def compile_one(name, source, tvm, relay, ndk, check_only=False, layout="nhwc",
                depthwise_hwoi=False, out_root=None):
    filename, shape_dict = MODEL_SPECS[source][name]
    base_dir = ONNX_DIR if source == "onnx" else TFLITE_DIR
    path = base_dir / filename
    if not path.exists():
        sys.exit(f"[{name}] 找不到模型文件: {path}")

    if source == "onnx":
        import onnx

        model = preprocess_onnx(onnx.load(str(path)))
        mod, params = relay.frontend.from_onnx(model, shape_dict)
        print(f"[{name}] relay.frontend.from_onnx 成功")
    else:
        import tflite

        model = tflite.Model.GetRootAsModel(open(str(path), "rb").read(), 0)
        mod, params = relay.frontend.from_tflite(model, shape_dict=shape_dict)
        mod = to_nchw_input(mod)
        print(f"[{name}] relay.frontend.from_tflite 成功（输入已对齐 NCHW）")

    if check_only:
        return

    # NHWC/OHWI 布局：ARM 真机上 palm -32%、landmark -55%（实测）。
    # 主机（x86 跑 arm_cpu 调度）上反而更慢，说明布局优化必须以真机为准。
    # 只对含卷积/池化/上采样的模型生效（embedder/classifier 无卷积，不受影响）。
    #
    # 先做 InferType：TFLite 前端的权重是自由 Var（ONNX 前端是 Constant），
    # 未推断类型时 ConvertLayout 的 LayoutRewriter 对 Var 取 checked_type
    # 会直接抛 "type checker has not populated the checked_type field"。
    if layout == "nhwc":
        mod = relay.transform.InferType()(mod)
        # 尽量把所有 4D 算子都转成 NHWC，减少 layout_transform 边界。
        # nn.bias_add 需要 TVM 侧补丁（tools/patches/tvm-v019-bias-add-layout.patch）
        # 才有 FInferCorrectLayout；没有它时每个 conv+bias_add 对会产生两次转置。
        mod = relay.transform.ConvertLayout(
            {
                "nn.conv2d": ["NHWC", "HWIO"],
                "nn.max_pool2d": ["NHWC"],
                "nn.upsampling": ["NHWC"],
                "nn.reshape": ["NHWC"],
                "nn.prelu": ["NHWC"],
                "nn.bias_add": ["NHWC"],
                "image.resize2d": ["NHWC"],
            }
        )(mod)

    if depthwise_hwoi:
        mod = fix_depthwise_hwoi(mod)

    with tvm.transform.PassContext(opt_level=3):
        graph_json, lib, params = relay.build(mod, target=TARGET, params=params)

    # -static-libstdc++：模型 .so 静态链接 libc++，避免依赖 APK 未打包的
    # libc++_shared.so（与 tirx 版脚本同一考虑）。
    def create_shared(output, objects, options=None):
        return ndk.create_shared(output, objects,
                                 options=["-shared", "-fPIC", "-lm",
                                          "-static-libstdc++"])

    out_dir = (Path(out_root) if out_root else OUT_DIRS[source]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graph.json").write_text(graph_json, encoding="utf-8")
    tvm.runtime.save_param_dict_to_file(params, str(out_dir / "params.bin"))
    lib.export_library(str(out_dir / f"{name}.so"), fcompile=create_shared)

    so_mb = (out_dir / f"{name}.so").stat().st_size / 1024 / 1024
    json_kb = (out_dir / "graph.json").stat().st_size / 1024
    bin_mb = (out_dir / "params.bin").stat().st_size / 1024 / 1024
    print(f"[{name}] 导出: {out_dir}  (so {so_mb:.2f} MB, params {bin_mb:.2f} MB, "
          f"graph {json_kb:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="TVM v0.19 编译 4 个手势模型")
    parser.add_argument("--check", action="store_true", help="只验证模型导入")
    parser.add_argument("--source", choices=["onnx", "tflite"], default="onnx",
                        help="模型来源：onnx（默认）或 tflite")
    parser.add_argument("--layout", choices=["nhwc", "nchw"], default="nhwc",
                        help="数据布局：nhwc（默认，ARM 实测更快）或 nchw")
    parser.add_argument("--depthwise-hwoi", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="把 depthwise conv2d 的 kernel layout 改为 HWOI，"
                             "以启用 arm_cpu 的 NEON 深度卷积调度（默认开启；"
                             "真机实测整帧 ~115ms → ~50ms）。用 --no-depthwise-hwoi 关闭")
    parser.add_argument("--out", default=None,
                        help="产物根目录（默认 models/tvm-v019 或 models/tvm-v019-tflite）")
    args = parser.parse_args()

    tvm, relay, ndk = load_tvm()
    _disable_tophub()
    print(f"TVM 版本: {tvm.__version__}  来源: {args.source}  布局: {args.layout}"
          f"  depthwise-HWOI: {args.depthwise_hwoi}")
    if args.source == "tflite":
        print(f"TFLite 目录: {TFLITE_DIR}")

    out_dir = Path(args.out) if args.out else OUT_DIRS[args.source]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in MODEL_SPECS[args.source]:
        print(f"\n=== {name} ===")
        compile_one(name, args.source, tvm, relay, ndk,
                    check_only=args.check, layout=args.layout,
                    depthwise_hwoi=args.depthwise_hwoi, out_root=out_dir)
    print("\n全部完成。")


if __name__ == "__main__":
    main()