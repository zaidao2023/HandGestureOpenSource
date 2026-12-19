#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v0.19 模型「来源对拍」：同一模型分别从 ONNX 与 TFLite 导入，编译到**主机**
（x86_64 LLVM）后跑同一段随机输入，比较各输出差异。

目的：在不依赖真机的情况下，验证 `--source tflite` 这条路径的**数值正确性**，
以及 `to_nchw_input()` 的输入重排没有改变模型语义。真机耗时对比见
docs/tvm_android_deployment/07_tflite_direct_source.md。

用法（WSL2，conda `tvm` 环境）：
    export PYTHONPATH="$PWD/python" TVM_LIBRARY_PATH="$PWD/build"
    python3 <proj>/tools/verify_v019_host.py                       # 默认对拍 4 个模型
    python3 <proj>/tools/verify_v019_host.py --models hand_detector
    python3 <proj>/tools/verify_v019_host.py --models hand_detector,hand_landmarks_detector

判据：maxdiff 在 1e-3 量级以内即认为两来源等价（float16 权重被前端 cast 成
float32 后有微小舍入差）。
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile_tvm_models_v019 as C  # 复用其规格表与预处理

HOST_TARGET = "llvm"


def load_tvm():
    try:
        import tvm
        from tvm import relay
    except ImportError as exc:
        sys.exit("无法导入 tvm，请确认 PYTHONPATH/TVM_LIBRARY_PATH 指向 v0.19：\n"
                 f"  {exc}")
    return tvm, relay


def build_source(tvm, relay, name, source):
    filename, shape_dict = C.MODEL_SPECS[source][name]
    base_dir = C.ONNX_DIR if source == "onnx" else C.TFLITE_DIR
    path = base_dir / filename
    if not path.exists():
        sys.exit(f"[{name}] 找不到模型文件: {path}")

    if source == "onnx":
        import onnx

        model = C.preprocess_onnx(onnx.load(str(path)))
        mod, params = relay.frontend.from_onnx(model, shape_dict)
    else:
        import tflite

        raw = open(str(path), "rb").read()
        model = tflite.Model.GetRootAsModel(raw, 0)
        mod, params = relay.frontend.from_tflite(model, shape_dict=shape_dict)
        mod = C.to_nchw_input(mod)

    # 与编译脚本一致的布局/类型处理（真机是 arm_cpu，这里只关心数值，用主机
    # 目标即可；ConvertLayout 仍然照做，保证两来源走同一套图改写）。
    mod = relay.transform.InferType()(mod)
    mod = relay.transform.ConvertLayout(
        {
            "nn.conv2d": ["NHWC", "HWIO"],
            "nn.max_pool2d": ["NHWC"],
            "nn.upsampling": ["NHWC"],
            "nn.reshape": ["NHWC"],
        }
    )(mod)
    with tvm.transform.PassContext(opt_level=3):
        graph_json, lib, params = relay.build(mod, target=HOST_TARGET,
                                              params=params)
    return graph_json, lib, params


def run_graph(tvm, graph_json, lib, params, input_name, np_data):
    import numpy as np
    from tvm.contrib import graph_executor

    mod = graph_executor.create(graph_json, lib, tvm.cpu())
    mod.load_params(tvm.runtime.save_param_dict(params))
    mod.set_input(input_name, np_data)
    mod.run()
    return [mod.get_output(i).numpy() for i in range(mod.get_num_outputs())]


def main():
    parser = argparse.ArgumentParser(description="v0.19 双来源主机对拍")
    parser.add_argument("--models", default=",".join(C.MODEL_SPECS["onnx"].keys()),
                        help="逗号分隔的模型名（默认全部）")
    args = parser.parse_args()

    tvm, relay = load_tvm()
    import numpy as np

    C._disable_tophub()
    print(f"主机目标: {HOST_TARGET}")
    bad = 0
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        _, shape_dict = C.MODEL_SPECS["onnx"][name]
        in_name = next(iter(shape_dict))
        rng = np.random.default_rng(0)          # 固定种子，两来源同一段输入
        x = rng.standard_normal(shape_dict[in_name]).astype(np.float32)

        print(f"\n=== {name} ===")
        outs = {}
        for source in ("onnx", "tflite"):
            graph_json, lib, params = build_source(tvm, relay, name, source)
            outs[source] = run_graph(tvm, graph_json, lib, params, in_name, x)
            print(f"  {source:7s} 输出数 {len(outs[source])}，"
                  f"形状 {[list(o.shape) for o in outs[source]]}")

        if len(outs["onnx"]) != len(outs["tflite"]):
            print("  !! 输出数量不一致")
            bad += 1
            continue
        for i, (a, b) in enumerate(zip(outs["onnx"], outs["tflite"])):
            d = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
            flag = "ok" if d < 1e-3 else "!!"
            print(f"  out[{i}] maxdiff = {d:.3e}  {flag}")
            if d >= 1e-3:
                bad += 1

    print("\n全部等价。" if bad == 0 else f"\n有 {bad} 项不一致，请检查。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
