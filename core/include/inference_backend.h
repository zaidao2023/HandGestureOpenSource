#ifndef HAND_INFERENCE_BACKEND_H
#define HAND_INFERENCE_BACKEND_H

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

/*
 * Compile-time inference backend selection.
 * Define exactly one of HG_USE_ONNX / HG_USE_NCNN / HG_USE_MNN / HG_USE_TVM
 * (CMake option HG_BACKEND does this). Defaults to ONNX.
 */
#if defined(HG_USE_NCNN)
#include "ncnn_backend.h"
typedef NcnnBackend InferenceBackend;
#define HG_BACKEND_NAME "ncnn"
#define HG_MODEL_EXT ".param"
#elif defined(HG_USE_MNN)
#include "mnn_backend.h"
typedef MnnBackend InferenceBackend;
#define HG_BACKEND_NAME "mnn"
#define HG_MODEL_EXT ".mnn"
#elif defined(HG_USE_TVM)
#include "tvm_backend.h"
typedef TvmBackend InferenceBackend;
#define HG_BACKEND_NAME "tvm"
#define HG_MODEL_EXT ".so"
#elif defined(HG_USE_TVM019)
#include "tvm019_backend.h"
typedef Tvm019Backend InferenceBackend;
#define HG_BACKEND_NAME "tvm019"
#define HG_MODEL_EXT ""
#else
#include "onnx_backend.h"
typedef OrtBackend InferenceBackend;
#define HG_BACKEND_NAME "onnx"
#define HG_MODEL_EXT ".onnx"
#endif

#endif /* HAND_INFERENCE_BACKEND_H */
