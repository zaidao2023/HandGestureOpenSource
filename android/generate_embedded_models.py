#!/usr/bin/env python3
"""Embed binary model files as C++ uint64_t array headers.

The words are packed little-endian, so on little-endian targets the in-memory
layout of the array is byte-for-byte identical to the original file. A trailing
zero word is always appended so the data can also be used as a NUL-terminated
string (ncnn load_param_mem).
"""
import argparse
import pathlib
import re


def emit(src, ident, out_dir):
    data = src.read_bytes()
    words = []
    for offset in range(0, len(data), 8):
        chunk = data[offset:offset + 8]
        if len(chunk) < 8:
            chunk = chunk + b"\0" * (8 - len(chunk))
        words.append(int.from_bytes(chunk, "little"))
    words.append(0)
    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        f"static constexpr size_t k{ident}Size = {len(data)};",
        "",
        f"alignas(64) static constexpr uint64_t k{ident}[] = {{",
    ]
    for i in range(0, len(words), 4):
        lines.append("    " + ", ".join(f"0x{w:016X}ULL" for w in words[i:i + 4]) + ",")
    lines.append("};")
    lines.append("")
    out_name = f"{ident[0].lower() + ident[1:]}_embedded.h"
    (out_dir / out_name).write_text("\n".join(lines), encoding="ascii")
    return out_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("out_dir")
    parser.add_argument("patterns", nargs="+")
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = []
    for pattern in args.patterns:
        for src in sorted(pathlib.Path(args.model_dir).glob(pattern)):
            sanitized = re.sub(r"[^A-Za-z0-9_]", "_", src.name)
            ident = sanitized[0].upper() + sanitized[1:]
            headers.append(emit(src, ident, out_dir))
    umbrella = ['#pragma once', '']
    umbrella.extend(f'#include "{name}"' for name in headers)
    umbrella.append('')
    (out_dir / "embedded_models_generated.h").write_text(
        "\n".join(umbrella), encoding="ascii")


if __name__ == "__main__":
    main()
