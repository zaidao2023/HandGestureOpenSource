#ifndef HAND_TVM_BACKEND_H
#define HAND_TVM_BACKEND_H

#include <string>
#include <vector>
#include <memory>

#include "hand_common.h"

/**
 * TVM inference backend.
 *
 * Each model is compiled ahead of time by TVM into a standalone Android
 * shared library (.so) holding a Relax VM executable. At runtime this
 * backend loads the .so through the Relax virtual machine compiled into
 * libhand_gesture.so, feeds the input tensors to the VM's "main" function,
 * and reads back the outputs.
 *
 * The interface intentionally mirrors OrtBackend/MnnBackend/NcnnBackend so
 * the pipeline can switch backends at compile time via HG_USE_TVM.
 */
class TvmBackend {
public:
    explicit TvmBackend(const std::string& log_id = "hg");
    ~TvmBackend();

    /** Load a compiled model .so from disk. Returns HG_OK on success. */
    i32_t init(const std::string& model_path);

    /**
     * Embedded-model entry point kept for interface parity with the other
     * backends. The TVM flow ships models in APK assets and passes a real
     * directory to init(), so this returns HG_ERR_MODEL with a clear log.
     */
    i32_t initEmbedded(const char* model_name);

    size_t inputCount()  const { return spec_ ? spec_->inShapes.size() : 0; }
    size_t outputCount() const { return spec_ ? spec_->outShapes.size() : 0; }
    std::vector<int64_t> inputShape(size_t i)  const;
    std::vector<int64_t> outputShape(size_t i) const;
    const std::vector<int64_t>& inputShape0() const;

    i32_t forward(const std::vector<f32_t>& in,
                  std::vector<std::vector<f32_t>>& out);
    i32_t forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                       std::vector<std::vector<f32_t>>& out);

    void setIntraOpThreads(int n) { intraOpThreads_ = n; }

    double lastRunMs() const { return lastRunMs_; }

private:
    struct Impl;
    struct ModelSpec {
        std::vector<std::vector<int64_t>> inShapes;
        std::vector<std::vector<int64_t>> outShapes;
    };

    bool loadSpec(const std::string& model_path);

    std::string logId_;
    int intraOpThreads_ = 1;
    double lastRunMs_ = 0.0;
    std::unique_ptr<ModelSpec> spec_;
    std::vector<int64_t> inpShape0_;
    std::unique_ptr<Impl> impl_;

    TvmBackend(const TvmBackend&) = delete;
    TvmBackend& operator=(const TvmBackend&) = delete;
};

#endif /* HAND_TVM_BACKEND_H */
