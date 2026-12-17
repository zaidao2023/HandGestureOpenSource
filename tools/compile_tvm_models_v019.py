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
OUT_DIR = MODELS_DIR / "tvm-v019"

# 目标：arm64 Android + arm_cpu 调度（NEON/并行/分块）
TARGET = "llvm -mtriple=aarch64-linux-android -device=arm_cpu"

MODEL_SPECS = {
    "hand_detector": (
        "hand_detector.onnx",
        {"input_1": [1, 3, 192, 192]},
    ),
    "hand_landmarks_detector": (
        "hand_landmarks_detector.onnx",
        {"input_1": [1, 3, 224, 224]},
    ),
    "gesture_embedder_torch": (
        "gesture_embedder_torch.onnx",
        {"hand": [1, 21, 3], "handedness": [1, 1]},
    ),
    "canned_gesture_classifier": (
        "canned_gesture_classifier.onnx",
        {"hand_embedding": [1, 128]},
    ),
}


def preprocess_onnx(model):
    """v0.19 的 Relay 前端把空 scales 当作空张量处理（infer_shape 返回 [0]），
    因此**不要**像 tirx 版脚本那样把它置为空字符串——那会产生 null 节点。"""
    return model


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


def compile_one(name, onnx_file, shape_dict, tvm, relay, ndk,
                check_only=False, layout="nhwc"):
    import onnx

    onnx_path = ONNX_DIR / onnx_file
    if not onnx_path.exists():
        sys.exit(f"[{name}] 找不到 ONNX 文件: {onnx_path}")

    model = preprocess_onnx(onnx.load(str(onnx_path)))
    mod, params = relay.frontend.from_onnx(model, shape_dict)
    print(f"[{name}] relay.frontend.from_onnx 成功")

    if check_only:
        return

    # NHWC/OHWI 布局：ARM 真机上 palm -32%、landmark -55%（实测）。
    # 主机（x86 跑 arm_cpu 调度）上反而更慢，说明布局优化必须以真机为准。
    # 只对含卷积/池化/上采样的模型生效（embedder/classifier 无卷积，不受影响）。
    if layout == "nhwc":
        mod = relay.transform.ConvertLayout(
            {
                "nn.conv2d": ["NHWC", "HWIO"],
                "nn.max_pool2d": ["NHWC"],
                "nn.upsampling": ["NHWC"],
                "nn.reshape": ["NHWC"],
            }
        )(mod)

    with tvm.transform.PassContext(opt_level=3):
        graph_json, lib, params = relay.build(mod, target=TARGET, params=params)

    # -static-libstdc++：模型 .so 静态链接 libc++，避免依赖 APK 未打包的
    # libc++_shared.so（与 tirx 版脚本同一考虑）。
    def create_shared(output, objects, options=None):
        return ndk.create_shared(output, objects,
                                 options=["-shared", "-fPIC", "-lm",
                                          "-static-libstdc++"])

    out_dir = OUT_DIR / name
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
    parser.add_argument("--check", action="store_true", help="只验证 ONNX 导入")
    parser.add_argument("--layout", choices=["nhwc", "nchw"], default="nhwc",
                        help="数据布局：nhwc（默认，ARM 实测更快）或 nchw")
    args = parser.parse_args()

    tvm, relay, ndk = load_tvm()
    _disable_tophub()
    print(f"TVM 版本: {tvm.__version__}  布局: {args.layout}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (onnx_file, shape_dict) in MODEL_SPECS.items():
        print(f"\n=== {name} ({onnx_file}) ===")
        compile_one(name, onnx_file, shape_dict, tvm, relay, ndk,
                    check_only=args.check, layout=args.layout)
    print("\n全部完成。")


if __name__ == "__main__":
    main()