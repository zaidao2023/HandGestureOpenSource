#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 TVM（main/tvm-tirx，Relax VM）把 4 个手势模型编译为 Android arm64 可部署的 .so。

支持两种模型来源：

    --source onnx     （默认）读取 models/onnx/*.onnx，走 relax.frontend.onnx
    --source tflite           读取原始 *.tflite，走 relax.frontend.tflite
                               （免去 tflite2onnx 转换；目录可用环境变量
                                TFLITE_DIR 覆盖，默认 ../HandGestureProject/models/tflite）

用法（在 WSL2 中，需要已构建的 TVM 与 NDK 交叉编译工具链）：

    export PYTHONPATH="<tvm>/python:<tvm>/3rdparty/tvm-tirx/python:<tvm>/3rdparty/tvm-tirx/3rdparty/tvm-ffi/python"
    export LD_LIBRARY_PATH="<tvm>/build-llvm/lib:$LD_LIBRARY_PATH"
    export TVM_LIBRARY_PATH="<tvm>/build-llvm/lib"
    export TVM_TIRX_NDK_CC=<ndk>/bin/aarch64-linux-android24-clang++
    python3 tools/compile_tvm_models.py [--check] [--source onnx|tflite]

    --check  只做导入验证（快速门槛），不编译、不导出。

产物：models/tvm/<name>.so（onnx）或 models/tvm-tflite/<name>.so（tflite）；
App 端由 Relax 虚拟机加载并调用入口 "main"。
原理与命令说明见 docs/tvm_android_deployment/02_model_compilation.md。
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ONNX_DIR = MODELS_DIR / "onnx"
TFLITE_DIR = Path(
    os.environ.get(
        "TFLITE_DIR",
        Path(__file__).resolve().parent.parent.parent
        / "HandGestureProject"
        / "models"
        / "tflite",
    )
)

TARGET_CFG = {"kind": "llvm", "mtriple": "arm64-linux-android"}

# 每个来源的模型规格：名字 -> (文件名, 输入 shape_dict)
SOURCE_SPECS = {
    "onnx": {
        "hand_detector": ("hand_detector.onnx", {"input_1": [1, 3, 192, 192]}),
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
    },
    # 注意：TFLite 原版的 embedder 是 3 输入（比 ONNX 版多一个 world_hand）
    "tflite": {
        "hand_detector": ("hand_detector.tflite", {"input_1": [1, 192, 192, 3]}),
        "hand_landmarks_detector": (
            "hand_landmarks_detector.tflite",
            {"input_1": [1, 224, 224, 3]},
        ),
        "gesture_embedder_torch": (
            "gesture_embedder.tflite",
            {"hand": [1, 21, 3], "handedness": [1, 1], "world_hand": [1, 21, 3]},
        ),
        "canned_gesture_classifier": (
            "canned_gesture_classifier.tflite",
            {"hand_embedding": [1, 128]},
        ),
    },
}

OUT_DIRS = {
    "onnx": MODELS_DIR / "tvm",
    "tflite": MODELS_DIR / "tvm-tflite",
}


def load_tvm():
    try:
        import tvm
        import tvm_tirx
    except ImportError as exc:
        sys.exit(
            "无法导入 tvm。请确认已设置 PYTHONPATH 与 LD_LIBRARY_PATH，"
            "且 TVM 已用 LLVM 构建：\n"
            f"  {exc}"
        )
    target = tvm_tirx.target.Target(TARGET_CFG)
    return tvm, target


def import_onnx(path, shape_dict):
    import onnx
    from tvm.relax.frontend.onnx import from_onnx

    model = onnx.load(str(path))
    model = preprocess_onnx(model)
    return from_onnx(model, shape_dict=shape_dict, dtype_dict="float32")


def import_tflite(path, shape_dict):
    import tflite
    from tvm.relax.frontend.tflite import from_tflite

    buf = open(str(path), "rb").read()
    model = tflite.Model.GetRootAsModel(buf, 0)
    dtype_dict = {k: "float32" for k in shape_dict}
    return from_tflite(model, shape_dict=shape_dict, dtype_dict=dtype_dict)


def preprocess_onnx(model):
    """两处针对 tflite2onnx / PyTorch 导出模型的预处理：

    1. Resize 的 scales 被导出成空张量（而非缺省），TVM 前端要求
       scales/sizes 二选一，这里把空的 scales 输入置为缺省。
    2. gesture_embedder 的 Slice 边界是常量链（Constant 节点经
       take/where/scatter_elements 计算），TVM 前端不会折叠它们，导致
       下游 R.maximum 形状未知、无法法律化。这里用 onnx ReferenceEvaluator
       把这些边界求值成初始化器并重新接线，使切片变成静态。
    """
    for node in model.graph.node:
        if node.op_type == "Resize" and len(node.input) >= 4 and node.input[2]:
            node.input[2] = ""
    _fold_slice_bounds(model)
    return model


def _fold_slice_bounds(model):
    import onnx
    import numpy as np
    from onnx.reference import ReferenceEvaluator
    from onnx.utils import extract_model

    graph = model.graph
    inits = {i.name for i in graph.initializer}
    targets = []
    for node in graph.node:
        if node.op_type == "Slice":
            for name in node.input[1:]:
                if name and name not in inits and name not in targets:
                    targets.append(name)
    if not targets:
        return

    tmp_dir = tempfile.mkdtemp()
    src_path = os.path.join(tmp_dir, "in.onnx")
    dst_path = os.path.join(tmp_dir, "out.onnx")
    onnx.save(model, src_path)
    extract_model(src_path, dst_path,
                  input_names=[i.name for i in graph.input],
                  output_names=targets)
    sub = onnx.load(dst_path)
    feed = {}
    for inp in graph.input:
        shape = [d.dim_value or 1 for d in inp.type.tensor_type.shape.dim]
        feed[inp.name] = np.zeros(shape, np.float32)
    vals = ReferenceEvaluator(sub).run(None, feed)

    rename = {}
    for idx, (name, value) in enumerate(zip(targets, vals)):
        new_name = f"hg_folded_{idx}"
        graph.initializer.append(onnx.numpy_helper.from_array(np.asarray(value), new_name))
        rename[name] = new_name
    for node in graph.node:
        if node.op_type == "Slice":
            for k in range(1, len(node.input)):
                if node.input[k] in rename:
                    node.input[k] = rename[node.input[k]]


def compile_one(name, source, tvm, target, check_only=False):
    import onnx  # noqa: F401  (确保 onnx 可用)

    filename, shape_dict = SOURCE_SPECS[source][name]
    base_dir = ONNX_DIR if source == "onnx" else TFLITE_DIR
    path = base_dir / filename
    if not path.exists():
        sys.exit(f"[{name}] 找不到模型文件: {path}")

    if source == "onnx":
        mod = import_onnx(path, shape_dict)
    else:
        mod = import_tflite(path, shape_dict)
    print(f"[{name}] 导入成功（{source}）")

    if check_only:
        return

    # 先跑默认 Relax 管线，再插入并行标注，最后让 TIR 管线照常降级。
    mod = tvm.relax.pipeline.default_build_pipeline(target=target)(mod)
    n_par = parallelize_module(mod)
    if n_par:
        print(f"[{name}] 并行化内核数: {n_par}")

    ex = tvm.compile(mod, target, relax_pipeline=None, tir_pipeline="default")
    out_dir = OUT_DIRS[source]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.so"
    ex.export_library(str(out_path), fcompile=_ndk_create_shared(),
                      addons=_tvm_runtime_addons())
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"[{name}] 导出成功: {out_path} ({size_mb:.2f} MB)")


def _tvm_runtime_addons():
    """把 tvm-ffi 的 error.cc / backtrace.cc 编译成目标文件，作为 addon
    链进模型 .so。这样模型 .so 不再依赖 App 内的 tvm-ffi 符号，避免
    Android linker 命名空间导致的 dlopen 符号解析失败。"""
    import subprocess

    cc = os.environ.get("TVM_TIRX_NDK_CC")
    if not cc:
        sys.exit("请先设置 TVM_TIRX_NDK_CC 为 NDK 交叉编译器")
    tvm_root = Path(
        os.environ.get("TVM_ROOT",
                       Path(__file__).resolve().parent.parent.parent / "tvm"))
    ffi = tvm_root / "3rdparty/tvm-tirx/3rdparty/tvm-ffi"
    includes = ["-I", str(ffi / "include"),
                "-I", str(ffi / "3rdparty/dlpack/include")]
    out_dir = Path(tempfile.mkdtemp())
    objs = []
    for name in ("error", "backtrace"):
        obj = out_dir / f"{name}.o"
        subprocess.run(
            [cc, "-std=c++20", "-fPIC", "-DTVM_FFI_USE_LIBBACKTRACE=0",
             "-c", str(ffi / "src/ffi" / f"{name}.cc"), "-o", str(obj),
             *includes],
            check=True)
        objs.append(str(obj))
    return objs


def parallelize_module(mod, log=print):
    """对融合算子块的输出维循环加并行标注（ForKind::kParallel）。

    该 TVM 变体的默认 Relax 管线只生成串行内核；把卷积/池化块第 2 层循环
    （输出通道 ff）标记为并行后，运行时会用线程池执行，主机端实测约 3.3x
    提速，输出与串行版逐位一致。注意：Schedule(Function) 返回的模块里函数
    名会变成 "Module.main"，必须把新函数按原 gvar 放回，否则标注不生效。
    """
    import re

    import tvm

    changed = 0
    for name, f in list(mod.functions.items()):
        sname = str(name)
        if ("conv2d" not in sname) and ("max_pool" not in sname):
            continue
        try:
            sch = tvm.s_tir.Schedule(f)
            text = f.script(show_meta=False)
            blocks = re.findall(r'with Ts\.sblock\("([^"]+)"\)', text)
            # 注意：池化的块名是 "pool_max"（不是 "max_pool"），只匹配前者会
            # 让 4 个 max_pool 内核被静默跳过。
            target_block = next(
                (b for b in blocks
                 if "conv2d" in b or "max_pool" in b or "pool_max" in b), None)
            if target_block is None:
                continue
            loops = sch.get_loops(sch.get_sblock(target_block))
            if len(loops) < 2:
                continue
            sch.parallel(loops[1])
            mod[name] = next(iter(sch.mod.functions.values()))
            changed += 1
        except Exception as exc:  # 单个函数失败不影响整体
            log(f"[parallelize] skip {sname}: {exc}")
    return changed


def _ndk_create_shared():
    """链接模型 .so。追加 -static-libstdc++，使模型与 App 一样使用静态
    libc++，避免依赖 APK 未打包的 libc++_shared.so（否则设备上 dlopen 失败）。"""
    from tvm_tirx.support import ndk

    if "TVM_TIRX_NDK_CC" not in os.environ:
        sys.exit("请先设置 TVM_TIRX_NDK_CC 为 NDK 交叉编译器（如 aarch64-linux-android-g++）")

    base = ndk.create_shared

    def create_shared_static(output, objects, options=None):
        return base(output, objects,
                    options=["-shared", "-fPIC", "-lm", "-static-libstdc++"])

    create_shared_static.output_format = "so"
    create_shared_static.get_target_triple = getattr(base, "get_target_triple", None)
    return create_shared_static


def main():
    parser = argparse.ArgumentParser(description="编译 4 个手势模型为 Android TVM .so")
    parser.add_argument("--check", action="store_true", help="只验证模型导入")
    parser.add_argument("--source", choices=["onnx", "tflite"], default="onnx",
                        help="模型来源：onnx（默认）或 tflite")
    args = parser.parse_args()

    tvm, target = load_tvm()
    print(f"TVM 版本: {tvm.__version__}  来源: {args.source}")
    print(f"TFLite 目录: {TFLITE_DIR}" if args.source == "tflite" else
          f"ONNX 目录: {ONNX_DIR}")

    OUT_DIRS[args.source].mkdir(parents=True, exist_ok=True)
    for name in SOURCE_SPECS[args.source]:
        print(f"\n=== {name} ===")
        compile_one(name, args.source, tvm, target, check_only=args.check)

    print("\n全部完成。")


if __name__ == "__main__":
    main()
