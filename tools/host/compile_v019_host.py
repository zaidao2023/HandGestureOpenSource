#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""编译**主机版** v0.19 模型，用于在本机跑后端基准（不必上手机）。

与 `tools/compile_tvm_models_v019.py` 的区别：target 用
`llvm -device=arm_cpu`（在 x86 主机上执行 arm_cpu 调度），产物可直接被
`test019` 等主机程序 dlopen 运行。

用法（WSL2，v0.19 构建）：
    export PYTHONPATH=<tvm-v019>/python TVM_LIBRARY_PATH=<tvm-v019>/build
    python3 tools/host/compile_v019_host.py                    # 默认输出到本目录 v019_host_models/
    python3 tools/host/compile_v019_host.py --out /tmp/m --target "llvm"

注意：这只是**主机快筛**。布局/调度类的结论必须以真机为准（见
docs/tvm_android_deployment/04_verification.md 的 NHWC 案例）。
"""

import argparse
from pathlib import Path

import onnx

import tvm
from tvm import relay
from tvm.autotvm import tophub

REPO = Path(__file__).resolve().parents[2]
ONNX_DIR = REPO / "models" / "onnx"
DEFAULT_OUT = Path(__file__).resolve().parent / "v019_host_models"

# 与 tools/compile_tvm_models_v019.py 保持同一套输入规格
SPECS = {
    "hand_detector": ("hand_detector.onnx", {"input_1": [1, 3, 192, 192]}),
    "hand_landmarks_detector": (
        "hand_landmarks_detector.onnx", {"input_1": [1, 3, 224, 224]}),
    "gesture_embedder_torch": (
        "gesture_embedder_torch.onnx", {"hand": [1, 21, 3], "handedness": [1, 1]}),
    "canned_gesture_classifier": (
        "canned_gesture_classifier.onnx", {"hand_embedding": [1, 128]}),
}


def main():
    parser = argparse.ArgumentParser(description="编译主机版 v0.19 模型")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--target", default="llvm -device=arm_cpu")
    args = parser.parse_args()

    # 离线环境下 TVM 会反复尝试联网下载 tophub 调优包，直接禁掉。
    tophub.load_reference_log = lambda *a, **k: []
    tophub.download_package = lambda *a, **k: ""

    target = tvm.target.Target(args.target)
    for name, (filename, shapes) in SPECS.items():
        path = ONNX_DIR / filename
        if not path.exists():
            raise SystemExit(f"[{name}] 找不到模型文件: {path}")
        mod, params = relay.frontend.from_onnx(onnx.load(str(path)), shapes)
        with tvm.transform.PassContext(opt_level=3):
            graph_json, lib, params = relay.build(mod, target=target, params=params)
        out_dir = Path(args.out) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "graph.json").write_text(graph_json, encoding="utf-8")
        tvm.runtime.save_param_dict_to_file(params, str(out_dir / "params.bin"))
        lib.export_library(str(out_dir / f"{name}.so"))
        print(f"[{name}] ok -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
