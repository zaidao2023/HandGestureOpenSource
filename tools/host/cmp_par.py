#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比两个 tirx 主机模型 .so 的输出，验证「并行化 / 改版」没有改变数值。

用法（WSL2，tirx 构建）：
    export PYTHONPATH=<tvm>/python:<tvm>/3rdparty/tvm-tirx/python:<tvm>/3rdparty/tvm-tirx/3rdparty/tvm-ffi/python
    export LD_LIBRARY_PATH=<tvm>/build-llvm/lib TVM_LIBRARY_PATH=<tvm>/build-llvm/lib
    python3 tools/host/cmp_par.py <baseline.so> <variant.so> [<variant.so> ...]

判据：maxdiff = 0（逐位一致）最理想；< 1e-6 也说明只是浮点重排。
"""

import sys

import numpy as np


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    paths = sys.argv[1:]
    shapes = {
        "hand_detector": (1, 3, 192, 192),
        "landmarks": (1, 3, 224, 224),
        "embedder": None,
        "classifier": (1, 128),
    }

    def shape_for(path):
        for key, shape in shapes.items():
            if key in path and shape:
                return shape
        return (1, 128)

    import tvm
    import tvm_ffi
    import tvm_tirx
    from tvm import relax

    dev = tvm_tirx.cpu(0)
    rng = np.random.default_rng(0)          # 固定种子
    base_shape = shape_for(paths[0])
    x_np = rng.random(base_shape).astype("float32")   # 所有变体共用同一段输入

    outs = []
    for path in paths:
        rt = tvm_tirx.runtime.load_module(path)
        vm = relax.VirtualMachine(rt, dev)
        y = vm["main"](tvm_tirx.runtime.tensor(x_np, dev))
        arr = [t.numpy() if hasattr(t, "numpy") else np.asarray(t)
               for t in (y if isinstance(y, tvm_ffi.Array) else [y])]
        outs.append((path, arr))
        print(f"{path}: {[a.shape for a in arr]}")

    base_path, base = outs[0]
    bad = 0
    for path, arr in outs[1:]:
        for i, (a, b) in enumerate(zip(base, arr)):
            d = float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")
            flag = "ok" if d < 1e-6 else "!!"
            print(f"{path} out[{i}] maxdiff={d:.3e} {flag}")
            if d >= 1e-6:
                bad += 1
    print("全部一致。" if bad == 0 else f"有 {bad} 项不一致。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
