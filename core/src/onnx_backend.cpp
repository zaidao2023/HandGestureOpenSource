#include "onnx_backend.h"

#ifdef HG_EMBEDDED_MODELS
#include "embedded_models.h"
#endif

#include <chrono>
#include <cstring>
#include <exception>
#include <iostream>

#ifdef HG_EMBEDDED_MODELS
namespace {

const unsigned char* FindEmbeddedModel(const char* name, size_t& size) {
#ifdef HG_EMBED_ONNX_CANNED
    if (std::strcmp(name, "canned_gesture_classifier.onnx") == 0) {
        size = kCanned_gesture_classifier_onnxSize;
        return hg::EmbeddedModelBytes(kCanned_gesture_classifier_onnx);
    }
#endif
#ifdef HG_EMBED_ONNX_GEM
    if (std::strcmp(name, "gesture_embedder_torch.onnx") == 0) {
        size = kGesture_embedder_torch_onnxSize;
        return hg::EmbeddedModelBytes(kGesture_embedder_torch_onnx);
    }
#endif
#ifdef HG_EMBED_ONNX_HD
    if (std::strcmp(name, "hand_detector.onnx") == 0) {
        size = kHand_detector_onnxSize;
        return hg::EmbeddedModelBytes(kHand_detector_onnx);
    }
#endif
#ifdef HG_EMBED_ONNX_HLD
    if (std::strcmp(name, "hand_landmarks_detector.onnx") == 0) {
        size = kHand_landmarks_detector_onnxSize;
        return hg::EmbeddedModelBytes(kHand_landmarks_detector_onnx);
    }
#endif
    return nullptr;
}

}  // namespace
#endif

OrtBackend::OrtBackend(const std::string& log_id) : logId_(log_id) {}

OrtBackend::~OrtBackend() {
    session_.reset();
}

i32_t OrtBackend::initEmbedded(const char* name) {
#ifdef HG_EMBEDDED_MODELS
    if (name == nullptr || name[0] == '\0') {
        name = "canned_gesture_classifier.onnx";
    }
    size_t size = 0;
    const unsigned char* data = FindEmbeddedModel(name, size);
    if (data == nullptr || size == 0) {
        std::cerr << "[" << logId_ << "] embedded onnx model not found: " << name
                  << std::endl;
        return HG_ERR_MODEL;
    }

    session_.reset();
    env_ = Ort::Env(ORT_LOGGING_LEVEL_ERROR, logId_.c_str());
    if (!env_) {
        std::cerr << "[" << logId_ << "] Ort::Env init failed" << std::endl;
        return HG_ERR_MODEL;
    }
    memInfo_ = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(intraOpThreads_);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    try {
        session_.reset(new Ort::Session(env_, data, size, opts));
    } catch (const std::exception& e) {
        std::cerr << "[" << logId_ << "] embedded session create failed ("
                  << name << "): " << e.what() << std::endl;
        session_.reset();
        return HG_ERR_MODEL;
    }
    if (!session_) {
        std::cerr << "[" << logId_ << "] embedded session create failed: "
                  << name << std::endl;
        return HG_ERR_MODEL;
    }

    gatherIoInfo();
    if (inpNames_.empty()) {
        return HG_ERR_MODEL;
    }
    return HG_OK;
#else
    (void)name;
    return HG_ERR_MODEL;
#endif
}

i32_t OrtBackend::init(const std::string& model_path) {
    session_.reset();
    env_ = Ort::Env(ORT_LOGGING_LEVEL_ERROR, logId_.c_str());
    if (!env_) {
        std::cerr << "[" << logId_ << "] Ort::Env init failed" << std::endl;
        return HG_ERR_MODEL;
    }
    memInfo_ = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(intraOpThreads_);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    try {
#ifdef _WIN32
        std::wstring wpath(model_path.begin(), model_path.end());
        session_.reset(new Ort::Session(env_, wpath.c_str(), opts));
#else
        session_.reset(new Ort::Session(env_, model_path.c_str(), opts));
#endif
    } catch (const std::exception& e) {
        std::cerr << "[" << logId_ << "] session create failed (" << model_path
                  << "): " << e.what() << std::endl;
        session_.reset();
        return HG_ERR_MODEL;
    }

    if (!session_) {
        std::cerr << "[" << logId_ << "] session create failed: " << model_path
                  << std::endl;
        return HG_ERR_MODEL;
    }

    gatherIoInfo();
    if (inpNames_.empty()) {
        return HG_ERR_MODEL;
    }
    return HG_OK;
}

i32_t OrtBackend::forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                               std::vector<std::vector<f32_t>>& out) {
    out.clear();
    if (!session_ || ins.size() != inpNames_.size()) {
        return HG_ERR_MODEL;
    }

    // Same call shape as forward(): an array of Ort::Value.
    std::vector<Ort::Value> tensors;
    tensors.reserve(ins.size());
    for (size_t i = 0; i < ins.size(); ++i) {
        int64_t expected = 1;
        for (int64_t d : inpDims_[i]) {
            expected *= (d > 0 ? d : 1);
        }
        if ((int64_t)ins[i].size() != expected) {
            std::cerr << "[" << logId_ << "] input[" << i << "] size mismatch: got "
                      << ins[i].size() << " expected " << expected << std::endl;
            return HG_ERR_INPUT;
        }
        tensors.push_back(Ort::Value::CreateTensor<f32_t>(
            memInfo_, const_cast<f32_t*>(ins[i].data()), ins[i].size(),
            inpDims_[i].data(), inpDims_[i].size()));
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Ort::Value> outs =
        session_->Run(Ort::RunOptions{nullptr},
                      inpNames_.data(), tensors.data(), tensors.size(),
                      outNames_.data(), outNames_.size());
    lastRunMs_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();

    out.resize(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        int64_t n = 1;
        for (int64_t d : outDims_[i]) {
            n *= (d > 0 ? d : 1);
        }
        f32_t* src = outs[i].GetTensorMutableData<f32_t>();
        out[i].assign(src, src + n);
    }
    return HG_OK;
}

void OrtBackend::gatherIoInfo() {
    Ort::AllocatorWithDefaultOptions alloc;

    inpNames_.clear();
    outNames_.clear();
    inpNamePtrs_.clear();
    outNamePtrs_.clear();
    inpDims_.clear();
    outDims_.clear();

    const size_t nIn = session_->GetInputCount();
    for (size_t i = 0; i < nIn; ++i) {
        Ort::AllocatedStringPtr name =
            session_->GetInputNameAllocated(i, alloc);
        inpNamePtrs_.push_back(std::move(name));
        inpNames_.push_back(inpNamePtrs_.back().get());

        auto info = session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        inpDims_.push_back(info.GetShape());
    }

    const size_t nOut = session_->GetOutputCount();
    for (size_t i = 0; i < nOut; ++i) {
        Ort::AllocatedStringPtr name =
            session_->GetOutputNameAllocated(i, alloc);
        outNamePtrs_.push_back(std::move(name));
        outNames_.push_back(outNamePtrs_.back().get());

        auto info = session_->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
        outDims_.push_back(info.GetShape());
    }

    inpShape0_ = inpDims_.empty() ? std::vector<int64_t>() : inpDims_[0];
}

i32_t OrtBackend::forward(const std::vector<f32_t>& in,
                          std::vector<std::vector<f32_t>>& out) {
    out.clear();
    if (!session_ || inpNames_.empty()) {
        return HG_ERR_MODEL;
    }

    int64_t expected = 1;
    for (int64_t d : inpShape0_) {
        expected *= (d > 0 ? d : 1);
    }
    if ((int64_t)in.size() != expected) {
        std::cerr << "[" << logId_ << "] input size mismatch: got "
                  << in.size() << " expected " << expected << std::endl;
        return HG_ERR_INPUT;
    }

    Ort::Value inTensor = Ort::Value::CreateTensor<f32_t>(
        memInfo_, const_cast<f32_t*>(in.data()), in.size(),
        inpShape0_.data(), inpShape0_.size());

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Ort::Value> tensors =
        session_->Run(Ort::RunOptions{nullptr},
                      inpNames_.data(), &inTensor, 1,
                      outNames_.data(), outNames_.size());
    lastRunMs_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();

    out.resize(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        int64_t n = 1;
        for (int64_t d : outDims_[i]) {
            n *= (d > 0 ? d : 1);
        }
        f32_t* src = tensors[i].GetTensorMutableData<f32_t>();
        out[i].assign(src, src + n);
    }
    return HG_OK;
}
