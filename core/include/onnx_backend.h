#ifndef HAND_ORT_BACKEND_H
#define HAND_ORT_BACKEND_H

#include <string>
#include <vector>
#include <memory>
#include <onnxruntime_cxx_api.h>

#include "hand_common.h"

/**
 * Thin RAII wrapper around a single-input ONNX model.
 * Mirrors the FaceProject_shared ONNXBK_INFERENCE interface, minus the
 * multi-backend dispatch: this project only deploys ONNX.
 */
class OrtBackend {
public:
    explicit OrtBackend(const std::string& log_id = "hg");
    ~OrtBackend();

    /** Load a model from disk. Returns HG_OK on success. */
    i32_t init(const std::string& model_path);

    /** Load one of the models embedded in this library. */
    i32_t initEmbedded(const char* model_name);

    size_t inputCount()  const { return inpNames_.size(); }
    size_t outputCount() const { return outNames_.size(); }
    std::vector<int64_t> inputShape(size_t i)  const { return inpDims_[i]; }
    std::vector<int64_t> outputShape(size_t i) const { return outDims_[i]; }
    const std::vector<int64_t>& inputShape0() const { return inpShape0_; }

    /**
     * Run inference for a single float input tensor.
     * `in` must hold exactly numel(inputShape0()) floats.
     * On success `out` holds one contiguous float buffer per output tensor.
     */
    i32_t forward(const std::vector<f32_t>& in,
                  std::vector<std::vector<f32_t>>& out);

    /** Multi-input variant: `ins[i]` must match inputShape(i) in size. */
    i32_t forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                       std::vector<std::vector<f32_t>>& out);

    void setIntraOpThreads(int n) { intraOpThreads_ = n; }

    /** Wall time of the most recent session Run in milliseconds. */
    double lastRunMs() const { return lastRunMs_; }

private:
    void gatherIoInfo();

    std::string logId_;
    int intraOpThreads_ = 1;
    double lastRunMs_ = 0.0;

    Ort::Env env_{nullptr};
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memInfo_{nullptr};

    std::vector<const char*> inpNames_;
    std::vector<const char*> outNames_;
    std::vector<Ort::AllocatedStringPtr> inpNamePtrs_;
    std::vector<Ort::AllocatedStringPtr> outNamePtrs_;
    std::vector<std::vector<int64_t>> inpDims_;
    std::vector<std::vector<int64_t>> outDims_;
    std::vector<int64_t> inpShape0_;

    OrtBackend(const OrtBackend&) = delete;
    OrtBackend& operator=(const OrtBackend&) = delete;
};

#endif /* HAND_ORT_BACKEND_H */
