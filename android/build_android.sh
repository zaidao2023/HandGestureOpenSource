#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND="${1:-mnn}"
NDK="${ANDROID_NDK:-/home/jiafc/android-ndk-r30}"
BUILD="$ROOT/build-android-$BACKEND"
OUT="$ROOT/output-$BACKEND"
JNI_DIR="$ROOT/app/src/main/jniLibs/arm64-v8a"

mkdir -p "$JNI_DIR"
rm -f "$JNI_DIR/libhand_gesture.so" "$JNI_DIR/libhand_gesture_jni.so" "$JNI_DIR/libonnxruntime.so"

cmake -S "$ROOT" -B "$BUILD" -G "Unix Makefiles" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DHG_BACKEND="$BACKEND" \
  -DMNN_ANDROID_ROOT="${MNN_ANDROID_ROOT:-$ROOT/../../FaceProject_shared/3rdparty/mnn}" \
  -DNCNN_ANDROID_ROOT="${NCNN_ANDROID_ROOT:-$ROOT/ncnn-static-sdk}" \
  -DORT_ANDROID_ROOT="${ORT_ANDROID_ROOT:-$ROOT/onnxruntime-sdk}" \
  -DCMAKE_INSTALL_PREFIX="$OUT"

cmake --build "$BUILD" -j "${JOBS:-8}"
cmake --install "$BUILD"
cp "$OUT/lib/"*.so "$JNI_DIR/"

# TVM backend: pre-compiled model .so files ship as APK assets and are copied
# to the app cache directory at runtime (see MainActivity.kt).
if [[ "$BACKEND" == "tvm" ]]; then
  ASSETS_DIR="$ROOT/app/src/main/assets/tvm"
  # 清掉另一套后端留下的 assets：MainActivity 优先找 tvm019，残留会让
  # tirx 后端拿到 v0.19 的模型目录，初始化直接失败/卡住。
  rm -rf "$ROOT/app/src/main/assets/tvm019"
  mkdir -p "$ASSETS_DIR"
  rm -f "$ASSETS_DIR/"*.so
  cp "$ROOT/../models/tvm/"*.so "$ASSETS_DIR/"
  echo "TVM model assets: $ASSETS_DIR"
elif [[ "$BACKEND" == "tvm019" ]]; then
  # TVM v0.19：每个模型一个目录（graph.json / params.bin / <name>.so）
  # 可用 TVM019_MODEL_DIR 切换产物来源（默认 models/tvm-v019，即 ONNX 来源；
  # 设成 models/tvm-v019-tflite 可对照 TFLite 直读来源）。
  ASSETS_DIR="$ROOT/app/src/main/assets/tvm019"
  rm -rf "$ROOT/app/src/main/assets/tvm"
  MODEL_DIR="${TVM019_MODEL_DIR:-models/tvm-v019}"
  case "$MODEL_DIR" in
    /*) ;;
    *) MODEL_DIR="$ROOT/../$MODEL_DIR" ;;
  esac
  mkdir -p "$ASSETS_DIR"
  rm -rf "$ASSETS_DIR"/*
  cp -r "$MODEL_DIR/"* "$ASSETS_DIR/"
  echo "TVM v0.19 model assets: $ASSETS_DIR (from $MODEL_DIR)"
fi

if [[ "${SKIP_GRADLE:-0}" == "1" ]]; then
  echo "Native library ready: $JNI_DIR"
  exit 0
fi

cd "$ROOT"
./gradlew assembleDebug --no-daemon
echo "APK: $ROOT/app/build/outputs/apk/debug/app-debug.apk"
