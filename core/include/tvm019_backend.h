#ifndef HAND_TVM019_BACKEND_H
#define HAND_TVM019_BACKEND_H

#include <memory>
#include <string>
#include <vector>

#include "hand_common.h"

/**
 * TVM v0.19 后端（Relay + GraphRuntime）。
 *
 * 与 tvm_backend（tvm-tirx 变体）不同，这里使用经典 TVM 的部署形态：
 *   - 每个模型一个目录，内含 graph.json / params.bin / <name>.so；
 *   - 运行时用 "tvm.graph_executor.create" 创建 GraphExecutor，
 *     set_input / run / get_output 完成推理；
 *   - TVM 运行时（c_runtime_api、graph_executor、ndarray 等）编译进
 *     libhand_gesture.so，见 android/CMakeLists.txt 的 HG_BACKEND=tvm019。
 *
 * 接口与其它后端一致，管线零改动。
 */
class Tvm019Backend {
public:
    explicit Tvm019Backend(const std::string& log_id = "hg");
    ~Tvm019Backend();

    /** model_path 是模型目录（含 graph.json / params.bin / <name>.so）。 */
    i32_t init(const std::string& model_path);
    i32_t initEmbedded(const char* model_name);

    size_t inputCount()  const { return spec_ ? spec_->inShapes.size() : 0; }
    size_t outputCount() const { return spec_ ? spec_->outShapes.size() : 0; }
    std::vector<int64_t> inputShape(size_t i) const;
    std::vector<int64_t> outputShape(size_t i) const;
    const std::vector<int64_t>& inputShape0() const;

    i32_t forward(const std::vector<f32_t>& in,
                  std::vector<std::vector<f32_t>>& out);
    i32_t forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                       std::vector<std::vector<f32_t>>& out);

    /** 映射到 TVM v0.19 运行时的最大并发线程数。 */
    void setIntraOpThreads(int n);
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

    Tvm019Backend(const Tvm019Backend&) = delete;
    Tvm019Backend& operator=(const Tvm019Backend&) = delete;
};

#endif /* HAND_TVM019_BACKEND_H */