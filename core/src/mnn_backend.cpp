#include "mnn_backend.h"

#ifdef HG_EMBEDDED_MODELS
#include "embedded_models.h"
#endif

#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>

namespace {

#ifdef HG_EMBEDDED_MODELS
const unsigned char* FindEmbeddedModel(const char* name, size_t& size) {
#ifdef HG_EMBED_MNN_CANNED
    if (std::strcmp(name, "canned_gesture_classifier.mnn") == 0) {
        size = kCanned_gesture_classifier_mnnSize;
        return hg::EmbeddedModelBytes(kCanned_gesture_classifier_mnn);
    }
#endif
#ifdef HG_EMBED_MNN_GEM
    if (std::strcmp(name, "gesture_embedder_torch.mnn") == 0) {
        size = kGesture_embedder_torch_mnnSize;
        return hg::EmbeddedModelBytes(kGesture_embedder_torch_mnn);
    }
#endif
#ifdef HG_EMBED_MNN_HD
    if (std::strcmp(name, "hand_detector.mnn") == 0) {
        size = kHand_detector_mnnSize;
        return hg::EmbeddedModelBytes(kHand_detector_mnn);
    }
#endif
#ifdef HG_EMBED_MNN_HLD
    if (std::strcmp(name, "hand_landmarks_detector.mnn") == 0) {
        size = kHand_landmarks_detector_mnnSize;
        return hg::EmbeddedModelBytes(kHand_landmarks_detector_mnn);
    }
#endif
    return nullptr;
}
#endif

std::vector<int64_t> ShapeOf(const MNN::Tensor* t) {
    std::vector<int64_t> dims;
    if (!t) {
        return dims;
    }
    const std::vector<int> s = t->shape();
    dims.reserve(s.size());
    for (int d : s) {
        dims.push_back((int64_t)d);
    }
    return dims;
}

int64_t Numel(const std::vector<int64_t>& dims) {
    int64_t n = 1;
    for (int64_t d : dims) {
        n *= (d > 0 ? d : 1);
    }
    return n;
}

}  // namespace

MnnBackend::MnnBackend(const std::string& log_id) : logId_(log_id) {}

MnnBackend::~MnnBackend() {
    release();
}

void MnnBackend::release() {
    if (interpreter_ != nullptr) {
        if (session_ != nullptr) {
            interpreter_->releaseSession(session_);
            session_ = nullptr;
        }
        delete interpreter_;
        interpreter_ = nullptr;
    }
}

i32_t MnnBackend::initEmbedded(const char* name) {
#ifdef HG_EMBEDDED_MODELS
    if (name == nullptr || name[0] == '\0') {
        name = "canned_gesture_classifier.mnn";
    }
    size_t size = 0;
    const unsigned char* data = FindEmbeddedModel(name, size);
    if (data == nullptr || size == 0) {
        std::cerr << "[" << logId_ << "] embedded mnn model not found: " << name
                  << std::endl;
        return HG_ERR_MODEL;
    }
    release();
    // Generated arrays live for the whole process, so the buffer stays valid
    // for the interpreter lifetime.
    interpreter_ = MNN::Interpreter::createFromBuffer(data, size);
    if (interpreter_ == nullptr) {
        std::cerr << "[" << logId_ << "] MNN createFromBuffer failed: " << name
                  << std::endl;
        return HG_ERR_MODEL;
    }
    return setupSession(name);
#else
    (void)name;
    return HG_ERR_MODEL;
#endif
}

i32_t MnnBackend::init(const std::string& model_path) {
    release();

    interpreter_ = MNN::Interpreter::createFromFile(model_path.c_str());
    if (interpreter_ == nullptr) {
        std::cerr << "[" << logId_ << "] MNN createFromFile failed: "
                  << model_path << std::endl;
        return HG_ERR_MODEL;
    }
    return setupSession(model_path);
}

i32_t MnnBackend::setupSession(const std::string& source) {
    MNN::ScheduleConfig cfg;
    cfg.numThread = intraOpThreads_;
    cfg.type = MNN_FORWARD_CPU;
    session_ = interpreter_->createSession(cfg);
    if (session_ == nullptr) {
        std::cerr << "[" << logId_ << "] MNN createSession failed: " << source
                  << std::endl;
        release();
        return HG_ERR_MODEL;
    }

    inpNames_.clear();
    outNames_.clear();
    inpDims_.clear();
    outDims_.clear();

    const auto& inputs = interpreter_->getSessionInputAll(session_);
    for (const auto& kv : inputs) {
        inpNames_.push_back(kv.first);
        inpDims_.push_back(ShapeOf(kv.second));
    }
    const auto& outputs = interpreter_->getSessionOutputAll(session_);
    for (const auto& kv : outputs) {
        outNames_.push_back(kv.first);
        outDims_.push_back(ShapeOf(kv.second));
    }

    if (inpNames_.empty() || outNames_.empty()) {
        std::cerr << "[" << logId_ << "] MNN model has no inputs/outputs"
                  << std::endl;
        release();
        return HG_ERR_MODEL;
    }
    inpShape0_ = inpDims_.empty() ? std::vector<int64_t>() : inpDims_[0];
    return HG_OK;
}

std::vector<int64_t> MnnBackend::inputShape(size_t i) const {
    return i < inpDims_.size() ? inpDims_[i] : std::vector<int64_t>();
}

std::vector<int64_t> MnnBackend::outputShape(size_t i) const {
    return i < outDims_.size() ? outDims_[i] : std::vector<int64_t>();
}

i32_t MnnBackend::forward(const std::vector<f32_t>& in,
                          std::vector<std::vector<f32_t>>& out) {
    const std::vector<std::vector<f32_t>> ins = {in};
    return forwardMulti(ins, out);
}

i32_t MnnBackend::forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                               std::vector<std::vector<f32_t>>& out) {
    out.clear();
    if (interpreter_ == nullptr || session_ == nullptr ||
        ins.size() != inpNames_.size()) {
        return HG_ERR_MODEL;
    }

    for (size_t i = 0; i < ins.size(); ++i) {
        MNN::Tensor* input =
            interpreter_->getSessionInput(session_, inpNames_[i].c_str());
        if (input == nullptr) {
            return HG_ERR_MODEL;
        }
        const int64_t expected = Numel(inpDims_[i]);
        if ((int64_t)ins[i].size() != expected) {
            std::cerr << "[" << logId_ << "] input[" << i
                      << "] size mismatch: got " << ins[i].size()
                      << " expected " << expected << std::endl;
            return HG_ERR_INPUT;
        }
        std::unique_ptr<MNN::Tensor> host(
            new MNN::Tensor(input, input->getDimensionType()));
        std::memcpy(host->host<void>(), ins[i].data(),
                    ins[i].size() * sizeof(f32_t));
        if (!input->copyFromHostTensor(host.get())) {
            return HG_ERR_INPUT;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int ret = interpreter_->runSession(session_);
    lastRunMs_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();
    if (ret != MNN::NO_ERROR) {
        std::cerr << "[" << logId_ << "] MNN runSession failed (" << ret << ")"
                  << std::endl;
        return HG_ERR_INPUT;
    }

    out.resize(outNames_.size());
    for (size_t i = 0; i < outNames_.size(); ++i) {
        MNN::Tensor* tensor =
            interpreter_->getSessionOutput(session_, outNames_[i].c_str());
        if (tensor == nullptr) {
            out.clear();
            return HG_ERR_INPUT;
        }
        const std::vector<int64_t> dims = ShapeOf(tensor);
        if (!dims.empty()) {
            outDims_[i] = dims;
        }
        std::unique_ptr<MNN::Tensor> host(
            new MNN::Tensor(tensor, tensor->getDimensionType()));
        if (!tensor->copyToHostTensor(host.get())) {
            out.clear();
            return HG_ERR_INPUT;
        }
        const int64_t n = Numel(dims);
        const f32_t* src = host->host<f32_t>();
        if (src == nullptr || n <= 0) {
            out.clear();
            return HG_ERR_INPUT;
        }
        out[i].assign(src, src + n);
    }
    return HG_OK;
}
