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

if [[ "${SKIP_GRADLE:-0}" == "1" ]]; then
  echo "Native library ready: $JNI_DIR"
  exit 0
fi

cd "$ROOT"
./gradlew assembleDebug --no-daemon
echo "APK: $ROOT/app/build/outputs/apk/debug/app-debug.apk"
