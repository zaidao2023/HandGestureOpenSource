#ifndef HAND_NCNN_BACKEND_H
#define HAND_NCNN_BACKEND_H

#include <memory>
#include <string>
#include <vector>
#include <ncnn/net.h>
#include <ncnn/gpu.h>

#include "hand_common.h"

/**
 * ncnn backend with the same interface as OrtBackend.
 * init() accepts either:
 *   - a directory containing model.param + model.bin, or
 *   - a .param file path (sibling .bin is derived automatically).
 */
class NcnnBackend {
public:
    explicit NcnnBackend(const std::string& log_id = "hg");
    ~NcnnBackend();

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
    static std::vector<int64_t> inferInputShape(const std::string& name,
                                                size_t elems);
    static ncnn::Mat makeInputMat(const std::vector<int64_t>& shape,
                                  const std::vector<f32_t>& data);
    static void flattenOutput(const ncnn::Mat& mat,
                              std::vector<f32_t>& out,
                              std::vector<int64_t>& shape);

    std::string logId_;
    int intraOpThreads_ = 1;
    double lastRunMs_ = 0.0;

    std::unique_ptr<ncnn::Net> net_;
    std::vector<std::string> inpNames_;
    std::vector<std::string> outNames_;
    std::vector<std::vector<int64_t>> inpDims_;
    std::vector<std::vector<int64_t>> outDims_;
    std::vector<int64_t> inpShape0_;

    NcnnBackend(const NcnnBackend&) = delete;
    NcnnBackend& operator=(const NcnnBackend&) = delete;
};

#endif /* HAND_NCNN_BACKEND_H */
