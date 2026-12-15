#include "ncnn_backend.h"

#ifdef HG_EMBEDDED_MODELS
#include "embedded_models.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {

bool EndsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool IsPerfectSquare(int64_t v, int64_t& root) {
    if (v <= 0) {
        return false;
    }
    int64_t r = (int64_t)std::llround(std::sqrt((double)v));
    if (r * r == v) {
        root = r;
        return true;
    }
    return false;
}

#if NCNN_VULKAN
void EnsureGpuInstance() {
    static bool once = []() {
        ncnn::create_gpu_instance();
        return true;
    }();
    (void)once;
}
#endif

}  // namespace

NcnnBackend::NcnnBackend(const std::string& log_id) : logId_(log_id) {}

NcnnBackend::~NcnnBackend() {
    net_.reset();
}

#ifdef HG_EMBEDDED_MODELS
namespace {

const unsigned char* FindEmbeddedModel(const char* name, size_t& size) {
#ifdef HG_EMBED_NCNN_CANNED
    if (std::strcmp(name, "canned_gesture_classifier.param") == 0) {
        size = kCanned_gesture_classifier_paramSize;
        return hg::EmbeddedModelBytes(kCanned_gesture_classifier_param);
    }
    if (std::strcmp(name, "canned_gesture_classifier.bin") == 0) {
        size = kCanned_gesture_classifier_binSize;
        return hg::EmbeddedModelBytes(kCanned_gesture_classifier_bin);
    }
#endif
#ifdef HG_EMBED_NCNN_GEM
    if (std::strcmp(name, "gesture_embedder_torch.param") == 0) {
        size = kGesture_embedder_torch_paramSize;
        return hg::EmbeddedModelBytes(kGesture_embedder_torch_param);
    }
    if (std::strcmp(name, "gesture_embedder_torch.bin") == 0) {
        size = kGesture_embedder_torch_binSize;
        return hg::EmbeddedModelBytes(kGesture_embedder_torch_bin);
    }
#endif
#ifdef HG_EMBED_NCNN_HD
    if (std::strcmp(name, "hand_detector.param") == 0) {
        size = kHand_detector_paramSize;
        return hg::EmbeddedModelBytes(kHand_detector_param);
    }
    if (std::strcmp(name, "hand_detector.bin") == 0) {
        size = kHand_detector_binSize;
        return hg::EmbeddedModelBytes(kHand_detector_bin);
    }
#endif
#ifdef HG_EMBED_NCNN_HLD
    if (std::strcmp(name, "hand_landmarks_detector.param") == 0) {
        size = kHand_landmarks_detector_paramSize;
        return hg::EmbeddedModelBytes(kHand_landmarks_detector_param);
    }
    if (std::strcmp(name, "hand_landmarks_detector.bin") == 0) {
        size = kHand_landmarks_detector_binSize;
        return hg::EmbeddedModelBytes(kHand_landmarks_detector_bin);
    }
#endif
    return nullptr;
}

}  // namespace

i32_t NcnnBackend::initEmbedded(const char* name) {
    if (name == nullptr || name[0] == '\0') {
        name = "canned_gesture_classifier.param";
    }
    net_.reset(new ncnn::Net());
#if NCNN_VULKAN
    EnsureGpuInstance();
    net_->opt.use_vulkan_compute = true;
#else
    net_->opt.use_vulkan_compute = false;
#endif
    net_->opt.use_fp16_arithmetic = false;
    net_->opt.num_threads = intraOpThreads_;

    std::string binName;
    if (EndsWith(name, ".param")) {
        binName = std::string(name, std::strlen(name) - 6) + ".bin";
    }
    size_t paramSize = 0;
    size_t binSize = 0;
    const unsigned char* param = FindEmbeddedModel(name, paramSize);
    const unsigned char* bin =
        binName.empty() ? nullptr : FindEmbeddedModel(binName.c_str(), binSize);
    if (param == nullptr || bin == nullptr || paramSize == 0 || binSize == 0) {
        std::cerr << "[" << logId_ << "] embedded ncnn model not found: "
                  << name << std::endl;
        net_.reset();
        return HG_ERR_MODEL;
    }

    // Generated param arrays carry a trailing zero word, so they are valid
    // NUL-terminated strings. load_model() references the weight memory
    // without copying; the generated arrays live for the whole process.
    if (net_->load_param_mem(reinterpret_cast<const char*>(param)) != 0 ||
        net_->load_model(bin) == 0) {
        std::cerr << "[" << logId_ << "] embedded ncnn load failed: " << name
                  << std::endl;
        net_.reset();
        return HG_ERR_MODEL;
    }

    inpNames_.clear();
    outNames_.clear();
    inpDims_.clear();
    outDims_.clear();
    inpShape0_.clear();

    const std::vector<const char*>& inNames = net_->input_names();
    for (size_t i = 0; i < inNames.size(); ++i) {
        inpNames_.push_back(inNames[i] ? inNames[i] : "");
        inpDims_.push_back(std::vector<int64_t>());
    }
    const std::vector<const char*>& outNames = net_->output_names();
    for (size_t i = 0; i < outNames.size(); ++i) {
        outNames_.push_back(outNames[i] ? outNames[i] : "");
        outDims_.push_back(std::vector<int64_t>());
    }
    std::sort(inpNames_.begin(), inpNames_.end());
    std::sort(outNames_.begin(), outNames_.end());
    if (inpNames_.empty() || outNames_.empty()) {
        std::cerr << "[" << logId_ << "] embedded ncnn model has no I/O"
                  << std::endl;
        net_.reset();
        return HG_ERR_MODEL;
    }
    return HG_OK;
}
#else
i32_t NcnnBackend::initEmbedded(const char*) {
    return HG_ERR_MODEL;
}
#endif

i32_t NcnnBackend::init(const std::string& model_path) {
    if (model_path.empty()) {
        return initEmbedded(nullptr);
    }

    std::string paramPath;
    std::string binPath;
    if (EndsWith(model_path, ".param")) {
        paramPath = model_path;
        binPath = model_path.substr(0, model_path.size() - 6) + ".bin";
    } else if (EndsWith(model_path, ".bin")) {
        binPath = model_path;
        paramPath = model_path.substr(0, model_path.size() - 4) + ".param";
    } else {
        std::string dir = model_path;
        if (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) {
            dir.pop_back();
        }
        paramPath = dir + "/model.param";
        binPath = dir + "/model.bin";
    }

    net_.reset(new ncnn::Net());
#if NCNN_VULKAN
    EnsureGpuInstance();
    net_->opt.use_vulkan_compute = true;
#else
    net_->opt.use_vulkan_compute = false;
#endif
    net_->opt.use_fp16_arithmetic = false;
    net_->opt.num_threads = intraOpThreads_;

    int ret = net_->load_param(paramPath.c_str());
    if (ret != 0) {
        std::cerr << "[" << logId_ << "] ncnn load_param failed (" << ret
                  << "): " << paramPath << std::endl;
        net_.reset();
        return HG_ERR_MODEL;
    }
    ret = net_->load_model(binPath.c_str());
    if (ret != 0) {
        std::cerr << "[" << logId_ << "] ncnn load_model failed (" << ret
                  << "): " << binPath << std::endl;
        net_.reset();
        return HG_ERR_MODEL;
    }

    inpNames_.clear();
    outNames_.clear();
    inpDims_.clear();
    outDims_.clear();
    inpShape0_.clear();

    const std::vector<const char*>& inNames = net_->input_names();
    for (size_t i = 0; i < inNames.size(); ++i) {
        inpNames_.push_back(inNames[i] ? inNames[i] : "");
        inpDims_.push_back(std::vector<int64_t>());
    }
    const std::vector<const char*>& outNames = net_->output_names();
    for (size_t i = 0; i < outNames.size(); ++i) {
        outNames_.push_back(outNames[i] ? outNames[i] : "");
        outDims_.push_back(std::vector<int64_t>());
    }
    // onnx2ncnn declares output blobs in layer order, which differs from the
    // original ONNX output order (Identity, Identity_1, ...). Restore the ONNX
    // ordering used by the pipeline (lexicographic).
    std::sort(inpNames_.begin(), inpNames_.end());
    std::sort(outNames_.begin(), outNames_.end());
    if (inpNames_.empty() || outNames_.empty()) {
        std::cerr << "[" << logId_ << "] ncnn model has no inputs/outputs"
                  << std::endl;
        net_.reset();
        return HG_ERR_MODEL;
    }
    return HG_OK;
}

std::vector<int64_t> NcnnBackend::inputShape(size_t i) const {
    return i < inpDims_.size() ? inpDims_[i] : std::vector<int64_t>();
}

std::vector<int64_t> NcnnBackend::outputShape(size_t i) const {
    return i < outDims_.size() ? outDims_[i] : std::vector<int64_t>();
}

std::vector<int64_t> NcnnBackend::inferInputShape(const std::string& name,
                                                  size_t elems) {
    if (elems >= 3 && (elems % 3 == 0)) {
        int64_t side = 0;
        if (IsPerfectSquare((int64_t)(elems / 3), side)) {
            return {1, 3, side, side};
        }
    }
    if (name == "hand" && elems == 21 * 3) {
        return {1, 21, 3};
    }
    return {1, (int64_t)elems};
}

ncnn::Mat NcnnBackend::makeInputMat(const std::vector<int64_t>& shape,
                                    const std::vector<f32_t>& data) {
    std::vector<int64_t> d = shape;
    while (d.size() > 1 && d[0] == 1) {
        d.erase(d.begin());
    }
    f32_t* ptr = const_cast<f32_t*>(data.data());
    if (d.size() == 3) {
        // ONNX [C,H,W] -> ncnn Mat(W,H,C), planar CHW (matches row-major NCHW).
        return ncnn::Mat((int)d[2], (int)d[1], (int)d[0], ptr);
    }
    if (d.size() == 2) {
        return ncnn::Mat((int)d[1], (int)d[0], ptr);
    }
    return ncnn::Mat((int)d[0], ptr);
}

void NcnnBackend::flattenOutput(const ncnn::Mat& mat,
                                std::vector<f32_t>& out,
                                std::vector<int64_t>& shape) {
    const int pack = mat.elempack > 0 ? mat.elempack : 1;
    shape.clear();
    if (mat.dims == 1) {
        shape = {1, (int64_t)mat.w * pack};
    } else if (mat.dims == 2) {
        shape = {1, (int64_t)mat.h, (int64_t)mat.w * pack};
    } else if (mat.dims == 3) {
        shape = {1, (int64_t)mat.c, (int64_t)mat.h, (int64_t)mat.w * pack};
    } else {
        shape = {1, (int64_t)mat.c, (int64_t)mat.d,
                 (int64_t)mat.h, (int64_t)mat.w * pack};
    }

    const size_t plane = (size_t)mat.w * mat.h * mat.d * pack;
    out.resize(plane * (mat.dims >= 3 ? (size_t)mat.c : 1));
    if (mat.dims <= 2) {
        std::memcpy(out.data(), mat.data, out.size() * sizeof(f32_t));
        return;
    }
    size_t offset = 0;
    for (int c = 0; c < mat.c; ++c) {
        ncnn::Mat ch = mat.channel(c);
        std::memcpy(out.data() + offset, ch.data, plane * sizeof(f32_t));
        offset += plane;
    }
}

i32_t NcnnBackend::forward(const std::vector<f32_t>& in,
                           std::vector<std::vector<f32_t>>& out) {
    const std::vector<std::vector<f32_t>> ins = {in};
    return forwardMulti(ins, out);
}

i32_t NcnnBackend::forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                                std::vector<std::vector<f32_t>>& out) {
    out.clear();
    if (!net_ || ins.size() != inpNames_.size() || inpNames_.empty()) {
        return HG_ERR_MODEL;
    }

    std::vector<ncnn::Mat> mats;
    mats.reserve(ins.size());
    for (size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].empty()) {
            return HG_ERR_INPUT;
        }
        if (inpDims_[i].empty()) {
            inpDims_[i] = inferInputShape(inpNames_[i], ins[i].size());
            int64_t n = 1;
            for (int64_t d : inpDims_[i]) {
                n *= d;
            }
            if ((int64_t)ins[i].size() != n) {
                inpDims_[i] = {1, (int64_t)ins[i].size()};
            }
            if (inpDims_[0].size() > 0) {
                inpShape0_ = inpDims_[0];
            }
        }
        int64_t expected = 1;
        for (int64_t d : inpDims_[i]) {
            expected *= d;
        }
        if ((int64_t)ins[i].size() != expected) {
            std::cerr << "[" << logId_ << "] input[" << i
                      << "] size mismatch: got " << ins[i].size()
                      << " expected " << expected << std::endl;
            return HG_ERR_INPUT;
        }
        mats.push_back(makeInputMat(inpDims_[i], ins[i]));
    }

    ncnn::Extractor ex = net_->create_extractor();
    for (size_t i = 0; i < mats.size(); ++i) {
        ex.input(inpNames_[i].c_str(), mats[i]);
    }

    const auto t0 = std::chrono::steady_clock::now();
    out.resize(outNames_.size());
    outDims_.resize(outNames_.size());
    for (size_t i = 0; i < outNames_.size(); ++i) {
        ncnn::Mat om;
        int ret = ex.extract(outNames_[i].c_str(), om);
        if (ret != 0 || om.empty()) {
            out.clear();
            return HG_ERR_INPUT;
        }
        flattenOutput(om, out[i], outDims_[i]);
    }
    lastRunMs_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();
    return HG_OK;
}
