#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ANDROID_DIR="$ROOT/android"
NDK="${ANDROID_NDK:-/home/jiafc/android-ndk-r30}"
NCNN_SRC="${NCNN_SRC:-/home/jiafc/ncnn-src}"
AAR_ROOT="${AAR_ROOT:-$ROOT/../FaceProject_shared/3rdparty/onnx/android}"
ORT_VERSION="${ORT_VERSION:-1.32.0}"
AAR="$AAR_ROOT/onnxruntime-android-${ORT_VERSION}.aar"

if [[ ! -f "$NDK/build/cmake/android.toolchain.cmake" ]]; then
  echo "Android NDK not found: $NDK" >&2
  exit 1
fi
if [[ ! -f "$NCNN_SRC/CMakeLists.txt" ]]; then
  echo "ncnn source not found: $NCNN_SRC" >&2
  exit 1
fi
if [[ ! -d "$NCNN_SRC/glslang/SPIRV" ]]; then
  echo "ncnn glslang submodule is missing. Run: git -C \"$NCNN_SRC\" submodule update --init --recursive" >&2
  exit 1
fi

# NCNN Android arm64 static SDK with Vulkan + OpenMP.
rm -rf "$ANDROID_DIR/ncnn-static-sdk" "$ANDROID_DIR/ncnn-static-sdk-build"
cmake -S "$NCNN_SRC" -B "$ANDROID_DIR/ncnn-static-sdk-build" -G "Unix Makefiles" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$ANDROID_DIR/ncnn-static-sdk" \
  -DNCNN_SHARED_LIB=OFF \
  -DNCNN_OPENMP=ON \
  -DNCNN_THREADS=ON \
  -DNCNN_VULKAN=ON \
  -DNCNN_BUILD_TOOLS=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF \
  -DNCNN_BUILD_BENCHMARK=OFF \
  -DNCNN_DISABLE_RTTI=OFF \
  -DNCNN_DISABLE_EXCEPTION=OFF \
  -DNCNN_INSTALL_SDK=ON
cmake --build "$ANDROID_DIR/ncnn-static-sdk-build" -j "${JOBS:-8}"
cmake --install "$ANDROID_DIR/ncnn-static-sdk-build"

# ONNX Runtime Android SDK (headers + arm64 .so).
rm -rf "$ANDROID_DIR/onnxruntime-sdk" "$ANDROID_DIR/onnxruntime-aar"
mkdir -p "$ANDROID_DIR/onnxruntime-sdk/include" "$ANDROID_DIR/onnxruntime-sdk/lib" "$ANDROID_DIR/onnxruntime-aar"
unzip -q "$AAR" -d "$ANDROID_DIR/onnxruntime-aar"
cp -a "$ANDROID_DIR/onnxruntime-aar/headers/." "$ANDROID_DIR/onnxruntime-sdk/include/"
cp "$ANDROID_DIR/onnxruntime-aar/jni/arm64-v8a/libonnxruntime.so" "$ANDROID_DIR/onnxruntime-sdk/lib/"

echo "Prepared NCNN Vulkan+OpenMP SDK: $ANDROID_DIR/ncnn-static-sdk"
echo "Prepared ONNX Runtime SDK: $ANDROID_DIR/onnxruntime-sdk"
