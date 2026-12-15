#ifndef HAND_MNN_BACKEND_H
#define HAND_MNN_BACKEND_H

#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>

#include "hand_common.h"

/**
 * MNN backend with the same interface as OrtBackend.
 * Loads a single .mnn file and runs on the CPU backend.
 */
class MnnBackend {
public:
    explicit MnnBackend(const std::string& log_id = "hg");
    ~MnnBackend();

    i32_t init(const std::string& model_path);

    /** Load one of the models embedded in this library. */
    i32_t initEmbedded(const char* model_name);

    size_t inputCount() const { return inpNames_.size(); }
    size_t outputCount() const { return outNames_.size(); }
    std::vector<int64_t> inputShape(size_t i) const;
    std::vector<int64_t> outputShape(size_t i) const;
    const std::vector<int64_t>& inputShape0() const { return inpShape0_; }

    i32_t forward(const std::vector<f32_t>& in,
                  std::vector<std::vector<f32_t>>& out);

    i32_t forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                       std::vector<std::vector<f32_t>>& out);

    void setIntraOpThreads(int n) { intraOpThreads_ = n; }

    double lastRunMs() const { return lastRunMs_; }

private:
    void release();
    i32_t setupSession(const std::string& source);

    std::string logId_;
    int intraOpThreads_ = 1;
    double lastRunMs_ = 0.0;

    MNN::Interpreter* interpreter_ = nullptr;
    MNN::Session* session_ = nullptr;

    std::vector<std::string> inpNames_;
    std::vector<std::string> outNames_;
    std::vector<std::vector<int64_t>> inpDims_;
    std::vector<std::vector<int64_t>> outDims_;
    std::vector<int64_t> inpShape0_;

    MnnBackend(const MnnBackend&) = delete;
    MnnBackend& operator=(const MnnBackend&) = delete;
};

#endif /* HAND_MNN_BACKEND_H */
