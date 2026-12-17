cmake_minimum_required(VERSION 3.16)
project(HandGestureAndroid LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(HG_BACKEND "mnn" CACHE STRING "Inference backend: mnn, ncnn, onnx, tvm, tvm019")
set_property(CACHE HG_BACKEND PROPERTY STRINGS mnn ncnn onnx tvm tvm019)

set(MNN_ANDROID_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../FaceProject_shared/3rdparty/mnn"
    CACHE PATH "MNN SDK root (include/ + android/armv8/lib/libMNN.a)")
set(NCNN_ANDROID_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/ncnn-static-sdk"
    CACHE PATH "ncnn Android SDK root (prepare with tools/prepare_android_sdks.sh)")
set(ORT_ANDROID_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/onnxruntime-sdk"
    CACHE PATH "onnxruntime Android SDK root (include/ + lib/libonnxruntime.so)")
set(TVM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../tvm"
    CACHE PATH "TVM source checkout (runtime sources + tvm-ffi headers)")
set(TVM019_ROOT "/home/jiafc/work/tvm-v019"
    CACHE PATH "TVM v0.19 source checkout (Relay + GraphRuntime backend)")

set(HG_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../core")

set(HG_PIPELINE_SOURCES
  ${HG_CORE_DIR}/src/image_process.cpp
  ${HG_CORE_DIR}/src/hand_palm_detector.cpp
  ${HG_CORE_DIR}/src/hand_landmark_detector.cpp
  ${HG_CORE_DIR}/src/hand_gesture_recognizer.cpp
  ${HG_CORE_DIR}/src/hand_gesture_pipeline.cpp
  ${HG_CORE_DIR}/src/hand_gesture_api.cpp
)

set(HG_BACKEND_INCLUDES)
set(HG_BACKEND_LIBS)
set(HG_BACKEND_DEFS)
set(HG_EMBED_DEFS)
set(HG_MODEL_FILES)

if(HG_BACKEND STREQUAL "mnn")
  list(APPEND HG_PIPELINE_SOURCES ${HG_CORE_DIR}/src/mnn_backend.cpp)
  list(APPEND HG_BACKEND_INCLUDES "${MNN_ANDROID_ROOT}/include")
  list(APPEND HG_BACKEND_LIBS "${MNN_ANDROID_ROOT}/android/armv8/lib/libMNN.a")
  list(APPEND HG_BACKEND_DEFS HG_USE_MNN)
  set(HG_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../models/mnn")
  set(HG_EMBED_DEFS HG_EMBED_MNN_CANNED HG_EMBED_MNN_GEM HG_EMBED_MNN_HD HG_EMBED_MNN_HLD)
  set(HG_MODEL_FILES
    canned_gesture_classifier.mnn
    gesture_embedder_torch.mnn
    hand_detector.mnn
    hand_landmarks_detector.mnn)
elseif(HG_BACKEND STREQUAL "ncnn")
  list(APPEND HG_PIPELINE_SOURCES ${HG_CORE_DIR}/src/ncnn_backend.cpp)
  list(APPEND HG_BACKEND_INCLUDES "${NCNN_ANDROID_ROOT}/include")
  list(APPEND HG_BACKEND_LIBS
    "${NCNN_ANDROID_ROOT}/lib/libncnn.a"
    "${NCNN_ANDROID_ROOT}/lib/libglslang.a"
    "${NCNN_ANDROID_ROOT}/lib/libSPIRV.a"
    "${NCNN_ANDROID_ROOT}/lib/libMachineIndependent.a"
    "${NCNN_ANDROID_ROOT}/lib/libGenericCodeGen.a"
    "${NCNN_ANDROID_ROOT}/lib/libOSDependent.a"
    "${NCNN_ANDROID_ROOT}/lib/libglslang-default-resource-limits.a"
    dl android jnigraphics)
  list(APPEND HG_BACKEND_DEFS HG_USE_NCNN)
  set(HG_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../models/ncnn")
  set(HG_EMBED_DEFS HG_EMBED_NCNN_CANNED HG_EMBED_NCNN_GEM HG_EMBED_NCNN_HD HG_EMBED_NCNN_HLD)
  set(HG_MODEL_FILES
    canned_gesture_classifier.param canned_gesture_classifier.bin
    gesture_embedder_torch.param gesture_embedder_torch.bin
    hand_detector.param hand_detector.bin
    hand_landmarks_detector.param hand_landmarks_detector.bin)
elseif(HG_BACKEND STREQUAL "onnx")
  list(APPEND HG_PIPELINE_SOURCES ${HG_CORE_DIR}/src/onnx_backend.cpp)
  list(APPEND HG_BACKEND_INCLUDES "${ORT_ANDROID_ROOT}/include")
  list(APPEND HG_BACKEND_LIBS "${ORT_ANDROID_ROOT}/lib/libonnxruntime.so")
  list(APPEND HG_BACKEND_DEFS HG_USE_ONNX)
  set(HG_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../models/onnx")
  set(HG_EMBED_DEFS HG_EMBED_ONNX_CANNED HG_EMBED_ONNX_GEM HG_EMBED_ONNX_HD HG_EMBED_ONNX_HLD)
  set(HG_MODEL_FILES
    canned_gesture_classifier.onnx
    gesture_embedder_torch.onnx
    hand_detector.onnx
    hand_landmarks_detector.onnx)
elseif(HG_BACKEND STREQUAL "tvm")
  # TVM backend: models are pre-compiled Relax VM executables (.so) shipped in
  # APK assets; the TVM runtime + Relax VM are compiled into libhand_gesture.so.
  # The upstream apps/android_rpc amalgamation header references a source file
  # that does not exist in this checkout, so the needed runtime sources are
  # listed explicitly here instead.
  set(FFI_SRC "${TVM_ROOT}/3rdparty/tvm-tirx/3rdparty/tvm-ffi/src/ffi")
  set(TIRX_RT_SRC "${TVM_ROOT}/3rdparty/tvm-tirx/src/runtime")
  set(HG_VM_SRC "${TVM_ROOT}/src/runtime/vm")
  list(APPEND HG_PIPELINE_SOURCES
    ${HG_CORE_DIR}/src/tvm_backend.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/tvm_runtime_wrap.cpp
    # tvm-ffi core
    ${FFI_SRC}/backtrace.cc
    ${FFI_SRC}/container.cc
    ${FFI_SRC}/custom_allocator.cc
    ${FFI_SRC}/dtype.cc
    ${FFI_SRC}/error.cc
    ${FFI_SRC}/function.cc
    ${FFI_SRC}/init_once.cc
    ${FFI_SRC}/object.cc
    ${FFI_SRC}/tensor.cc
    ${FFI_SRC}/extra/env_c_api.cc
    ${FFI_SRC}/extra/env_context.cc
    ${FFI_SRC}/extra/json_parser.cc
    ${FFI_SRC}/extra/json_writer.cc
    ${FFI_SRC}/extra/library_module.cc
    ${FFI_SRC}/extra/library_module_dynamic_lib.cc
    ${FFI_SRC}/extra/library_module_system_lib.cc
    ${FFI_SRC}/extra/module.cc
    ${FFI_SRC}/extra/reflection_extra.cc
    ${FFI_SRC}/extra/structural_equal.cc
    ${FFI_SRC}/extra/structural_hash.cc
    ${FFI_SRC}/extra/structural_mutate.cc
    ${FFI_SRC}/extra/structural_visit.cc
    ${FFI_SRC}/extra/visit_error_context.cc
    # tvm-tirx runtime
    ${TIRX_RT_SRC}/cpu_device_api.cc
    ${TIRX_RT_SRC}/device_api.cc
    ${TIRX_RT_SRC}/logging.cc
    ${TIRX_RT_SRC}/memory_scope.cc
    ${TIRX_RT_SRC}/metadata.cc
    ${TIRX_RT_SRC}/module.cc
    ${TIRX_RT_SRC}/tensor.cc
    ${TIRX_RT_SRC}/thread_pool.cc
    ${TIRX_RT_SRC}/threading_backend.cc
    # TVM runtime + Relax VM
    ${TVM_ROOT}/src/runtime/timer.cc
    ${HG_VM_SRC}/params.cc
    ${HG_VM_SRC}/builtin.cc
    ${HG_VM_SRC}/bytecode.cc
    ${HG_VM_SRC}/executable.cc
    ${HG_VM_SRC}/vm.cc)
  list(APPEND HG_BACKEND_INCLUDES
    "${TVM_ROOT}/include"
    "${TVM_ROOT}/src"
    "${TVM_ROOT}/3rdparty/tvm-tirx/include"
    "${TVM_ROOT}/3rdparty/tvm-tirx/src"
    "${TVM_ROOT}/3rdparty/tvm-tirx/3rdparty/tvm-ffi/include"
    "${TVM_ROOT}/3rdparty/tvm-tirx/3rdparty/tvm-ffi/src"
    "${TVM_ROOT}/3rdparty/tvm-tirx/3rdparty/tvm-ffi/3rdparty/dlpack/include"
    "${TVM_ROOT}/3rdparty/tvm-tirx/3rdparty/tvm-ffi/3rdparty/libbacktrace")
  list(APPEND HG_BACKEND_LIBS log atomic m)
  # TVM_FFI_USE_LIBBACKTRACE=0: use the built-in backtrace stub instead of
  # linking libbacktrace into the app.
  list(APPEND HG_BACKEND_DEFS HG_USE_TVM TVM_LOG_CUSTOMIZE=1 TVM_FFI_USE_LIBBACKTRACE=0)
  set(HG_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../models/tvm")
  set(HG_EMBED_DEFS)
  set(HG_MODEL_FILES
    canned_gesture_classifier.so
    gesture_embedder_torch.so
    hand_detector.so
    hand_landmarks_detector.so)
elseif(HG_BACKEND STREQUAL "tvm019")
  # TVM v0.19 (Relay + GraphRuntime): models are directories holding
  # graph.json / params.bin / <name>.so; the classic TVM runtime is compiled
  # into libhand_gesture.so from the v0.19 sources.
  set(TVM019_SRC "${TVM019_ROOT}/src/runtime")
  list(APPEND HG_PIPELINE_SOURCES
    ${HG_CORE_DIR}/src/tvm019_backend.cpp
    ${TVM019_SRC}/c_runtime_api.cc
    ${TVM019_SRC}/cpu_device_api.cc
    ${TVM019_SRC}/dso_library.cc
    ${TVM019_SRC}/file_utils.cc
    ${TVM019_SRC}/graph_executor/graph_executor.cc
    ${TVM019_SRC}/library_module.cc
    ${TVM019_SRC}/logging.cc
    ${TVM019_SRC}/memory/memory_manager.cc
    ${TVM019_SRC}/module.cc
    ${TVM019_SRC}/ndarray.cc
    ${TVM019_SRC}/object.cc
    ${TVM019_SRC}/registry.cc
    ${TVM019_SRC}/system_library.cc
    ${TVM019_SRC}/thread_pool.cc
    ${TVM019_SRC}/threading_backend.cc
    ${TVM019_SRC}/workspace_pool.cc)
  list(APPEND HG_BACKEND_INCLUDES
    "${TVM019_ROOT}/include"
    "${TVM019_ROOT}/src"
    "${TVM019_ROOT}/3rdparty/dlpack/include"
    "${TVM019_ROOT}/3rdparty/dmlc-core/include"
    "${TVM019_ROOT}/3rdparty/rang/include"
    "${TVM019_ROOT}/3rdparty/compiler-rt")
  list(APPEND HG_BACKEND_LIBS log atomic m)
  list(APPEND HG_BACKEND_DEFS
    HG_USE_TVM019
    TVM_USE_LIBBACKTRACE=0
    DMLC_USE_LOGGING_LIBRARY=<tvm/runtime/logging.h>)
  set(HG_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../models/tvm-v019")
  set(HG_EMBED_DEFS)
  set(HG_MODEL_FILES
    canned_gesture_classifier
    gesture_embedder_torch
    hand_detector
    hand_landmarks_detector)
else()
  message(FATAL_ERROR "Unsupported HG_BACKEND='${HG_BACKEND}' (use mnn, ncnn, onnx, tvm or tvm019)")
endif()

message(STATUS "HandGestureAndroid inference backend: ${HG_BACKEND}")

find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(HG_EMBED_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/embedded_models")
file(REMOVE_RECURSE "${HG_EMBED_OUT_DIR}")
set(HG_GEN_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/generate_embedded_models.py")
if(NOT HG_BACKEND STREQUAL "tvm" AND NOT HG_BACKEND STREQUAL "tvm019")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${HG_GEN_SCRIPT}"
            "${HG_MODEL_DIR}" "${HG_EMBED_OUT_DIR}" ${HG_MODEL_FILES}
    RESULT_VARIABLE HG_EMBED_RET)
  if(NOT HG_EMBED_RET EQUAL 0)
    message(FATAL_ERROR "Failed to generate embedded model headers")
  endif()
else()
  # TVM models ship as APK assets; no C-array embedding needed.
  file(WRITE "${HG_EMBED_OUT_DIR}/embedded_models_generated.h"
       "#pragma once\n// TVM backend: models are loaded from APK assets, not embedded.\n")
endif()

add_library(hand_gesture SHARED ${HG_PIPELINE_SOURCES})
target_include_directories(hand_gesture PRIVATE
  ${HG_CORE_DIR}/include
  ${HG_EMBED_OUT_DIR}
  ${HG_BACKEND_INCLUDES}
)
target_compile_definitions(hand_gesture PRIVATE
  HG_BUILD_DLL HG_EMBEDDED_MODELS ${HG_BACKEND_DEFS} ${HG_EMBED_DEFS})
target_link_libraries(hand_gesture PRIVATE ${HG_BACKEND_LIBS} log)
target_link_options(hand_gesture PRIVATE "-Wl,--exclude-libs,ALL")

if(HG_BACKEND STREQUAL "ncnn")
  target_link_options(hand_gesture PRIVATE "-fopenmp" "-static-openmp")
elseif(HG_BACKEND STREQUAL "tvm")
  # Export tvm-ffi runtime symbols so dlopened model .so files can resolve them.
  target_link_options(hand_gesture PRIVATE "-rdynamic")
elseif(HG_BACKEND STREQUAL "tvm019")
  # Model .so files reference TVM backend symbols (TVMBackendAllocWorkspace,
  # TVMFuncCall, ...) provided by libhand_gesture.so.
  target_link_options(hand_gesture PRIVATE "-rdynamic")
endif()

add_library(hand_gesture_jni SHARED ${CMAKE_CURRENT_SOURCE_DIR}/hand_gesture_jni.cpp)
target_include_directories(hand_gesture_jni PRIVATE ${HG_CORE_DIR}/include)
target_link_libraries(hand_gesture_jni PRIVATE hand_gesture log)

set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/output-${HG_BACKEND}" CACHE PATH "Output prefix")
install(TARGETS hand_gesture hand_gesture_jni LIBRARY DESTINATION lib)
install(FILES ${HG_CORE_DIR}/include/hand_gesture_api.h DESTINATION include)
if(HG_BACKEND STREQUAL "onnx")
  install(FILES "${ORT_ANDROID_ROOT}/lib/libonnxruntime.so" DESTINATION lib)
endif()
