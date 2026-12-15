cmake_minimum_required(VERSION 3.16)
project(HandGestureAndroid LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(HG_BACKEND "mnn" CACHE STRING "Inference backend: mnn, ncnn, onnx")
set_property(CACHE HG_BACKEND PROPERTY STRINGS mnn ncnn onnx)

set(MNN_ANDROID_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../FaceProject_shared/3rdparty/mnn"
    CACHE PATH "MNN SDK root (include/ + android/armv8/lib/libMNN.a)")
set(NCNN_ANDROID_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/ncnn-static-sdk"
    CACHE PATH "ncnn Android SDK root (prepare with tools/prepare_android_sdks.sh)")
set(ORT_ANDROID_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/onnxruntime-sdk"
    CACHE PATH "onnxruntime Android SDK root (include/ + lib/libonnxruntime.so)")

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
else()
  message(FATAL_ERROR "Unsupported HG_BACKEND='${HG_BACKEND}' (use mnn, ncnn or onnx)")
endif()

message(STATUS "HandGestureAndroid inference backend: ${HG_BACKEND}")

find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(HG_EMBED_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/embedded_models")
file(REMOVE_RECURSE "${HG_EMBED_OUT_DIR}")
set(HG_GEN_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/generate_embedded_models.py")
execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${HG_GEN_SCRIPT}"
          "${HG_MODEL_DIR}" "${HG_EMBED_OUT_DIR}" ${HG_MODEL_FILES}
  RESULT_VARIABLE HG_EMBED_RET)
if(NOT HG_EMBED_RET EQUAL 0)
  message(FATAL_ERROR "Failed to generate embedded model headers")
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
