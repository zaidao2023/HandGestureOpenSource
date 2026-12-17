#include "tvm019_backend.h"

#include <tvm/runtime/ndarray.h>
#include <tvm/runtime/module.h>
#include <tvm/runtime/packed_func.h>
#include <tvm/runtime/registry.h>
#include <tvm/runtime/threading_backend.h>
// GraphExecutor 的 C++ 类在 v0.19 中是内部头（未安装到 include/），
// 直接包含源码树中的声明，避免走 packed func 的返回值转换。
#include <runtime/graph_executor/graph_executor.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#define HG019_LOG(fmt, ...) \
    __android_log_print(ANDROID_LOG_INFO, "HG_TVM019", fmt, ##__VA_ARGS__)
#else
#define HG019_LOG(fmt, ...) std::fprintf(stderr, fmt "\n", ##__VA_ARGS__)
#endif

namespace {

int64_t Numel(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

std::string JoinPath(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    char last = dir.back();
    if (last == '/' || last == '\\') return dir + name;
    return dir + "/" + name;
}

std::string ReadText(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open " + path);
    std::string s((std::istreambuf_iterator<char>(ifs)),
                  std::istreambuf_iterator<char>());
    return s;
}

std::vector<char> ReadBytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open " + path);
    return std::vector<char>((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
}

// 模型名 -> I/O 形状（与 tools/compile_tvm_models_v019.py 的 shape_dict 一致）
bool LookupModelSpec(const std::string& model_dir,
                     std::vector<std::vector<int64_t>>& inShapes,
                     std::vector<std::vector<int64_t>>& outShapes) {
    size_t slash = model_dir.find_last_of("/\\");
    std::string base = (slash == std::string::npos)
                           ? model_dir
                           : model_dir.substr(slash + 1);

    if (base == "hand_detector") {
        inShapes = {{1, 3, 192, 192}};
        outShapes = {{1, 2016, 18}, {1, 2016, 1}};
    } else if (base == "hand_landmarks_detector") {
        inShapes = {{1, 3, 224, 224}};
        outShapes = {{1, 63}, {1, 1}, {1, 1}, {1, 63}};
    } else if (base == "gesture_embedder_torch") {
        inShapes = {{1, 21, 3}, {1, 1}};
        outShapes = {{1, 128}};
    } else if (base == "canned_gesture_classifier") {
        inShapes = {{1, 128}};
        outShapes = {{1, 8}};
    } else {
        return false;
    }
    return true;
}

}  // namespace

struct Tvm019Backend::Impl {
    tvm::runtime::Module executor;
    tvm::runtime::PackedFunc setInput;
    tvm::runtime::PackedFunc run;
    tvm::runtime::PackedFunc getOutput;
    std::vector<int> inputIndices;
    bool ready = false;
};

Tvm019Backend::Tvm019Backend(const std::string& log_id)
    : logId_(log_id), impl_(new Impl()) {}

Tvm019Backend::~Tvm019Backend() = default;

bool Tvm019Backend::loadSpec(const std::string& model_path) {
    std::vector<std::vector<int64_t>> in, out;
    if (!LookupModelSpec(model_path, in, out)) {
        HG019_LOG("[%s] unknown TVM(v0.19) model dir: %s", logId_.c_str(),
                  model_path.c_str());
        return false;
    }
    spec_.reset(new ModelSpec{std::move(in), std::move(out)});
    inpShape0_ = spec_->inShapes.empty() ? std::vector<int64_t>()
                                         : spec_->inShapes[0];
    return true;
}

i32_t Tvm019Backend::init(const std::string& model_path) {
    *impl_ = Impl();
    lastRunMs_ = 0.0;

    if (!loadSpec(model_path)) return HG_ERR_MODEL;

    size_t slash = model_path.find_last_of("/\\");
    std::string base = (slash == std::string::npos)
                           ? model_path
                           : model_path.substr(slash + 1);

    const std::string graph_path = JoinPath(model_path, "graph.json");
    const std::string params_path = JoinPath(model_path, "params.bin");
    const std::string lib_path = JoinPath(model_path, base + ".so");

    try {
        const std::string graph_json = ReadText(graph_path);
        const std::vector<char> params = ReadBytes(params_path);

        tvm::runtime::Module lib =
            tvm::runtime::Module::LoadFromFile(lib_path);

        auto exec = tvm::runtime::make_object<tvm::runtime::GraphExecutor>();
        exec->Init(graph_json, lib, {tvm::Device{kDLCPU, 0}});
        impl_->executor = tvm::runtime::Module(exec);

        impl_->setInput = impl_->executor.GetFunction("set_input");
        impl_->run = impl_->executor.GetFunction("run");
        impl_->getOutput = impl_->executor.GetFunction("get_output");
        if (!impl_->setInput.defined() || !impl_->run.defined() ||
            !impl_->getOutput.defined()) {
            throw std::runtime_error("executor missing set_input/run/get_output");
        }

        auto load_params = impl_->executor.GetFunction("load_params");
        if (load_params != nullptr && !params.empty()) {
            TVMByteArray arr{params.data(), params.size()};
            load_params(arr);
        }

        impl_->inputIndices.resize(spec_->inShapes.size());
        for (size_t i = 0; i < spec_->inShapes.size(); ++i) {
            impl_->inputIndices[i] = static_cast<int>(i);
        }
        impl_->ready = true;
        HG019_LOG("[%s] TVM(v0.19) model ready: %s", logId_.c_str(),
                  model_path.c_str());
    } catch (const std::exception& e) {
        HG019_LOG("[%s] TVM(v0.19) init failed (%s): %s", logId_.c_str(),
                  model_path.c_str(), e.what());
        *impl_ = Impl();
        return HG_ERR_MODEL;
    }
    return HG_OK;
}

void Tvm019Backend::setIntraOpThreads(int n) {
    intraOpThreads_ = n;
    if (n > 0) {
        tvm::runtime::threading::SetMaxConcurrency(n);
    }
}

i32_t Tvm019Backend::initEmbedded(const char* name) {
    (void)name;
    HG019_LOG("[%s] TVM(v0.19) backend does not embed models; pass the "
              "assets model directory to init()", logId_.c_str());
    return HG_ERR_MODEL;
}

std::vector<int64_t> Tvm019Backend::inputShape(size_t i) const {
    return (spec_ && i < spec_->inShapes.size()) ? spec_->inShapes[i]
                                                 : std::vector<int64_t>();
}
std::vector<int64_t> Tvm019Backend::outputShape(size_t i) const {
    return (spec_ && i < spec_->outShapes.size()) ? spec_->outShapes[i]
                                                  : std::vector<int64_t>();
}
const std::vector<int64_t>& Tvm019Backend::inputShape0() const {
    return inpShape0_;
}

namespace {

void RunExecutor(const tvm::runtime::Module& executor,
                 const tvm::runtime::PackedFunc& setInput,
                 const tvm::runtime::PackedFunc& run,
                 const tvm::runtime::PackedFunc& getOutput,
                 const std::vector<int>& inputIndices,
                 const std::vector<const std::vector<f32_t>*>& ins,
                 const std::vector<std::vector<int64_t>>& inShapes,
                 const std::vector<std::vector<int64_t>>& outShapes,
                 std::vector<std::vector<f32_t>>& out) {
    for (size_t i = 0; i < ins.size(); ++i) {
        if ((int64_t)ins[i]->size() != Numel(inShapes[i])) {
            throw std::runtime_error("tvm(v0.19) input size mismatch");
        }
        tvm::runtime::NDArray arr = tvm::runtime::NDArray::Empty(
            tvm::runtime::ShapeTuple(inShapes[i].begin(), inShapes[i].end()),
            DLDataType{kDLFloat, 32, 1}, DLDevice{kDLCPU, 0});
        arr.CopyFromBytes(ins[i]->data(), ins[i]->size() * sizeof(f32_t));
        setInput(static_cast<int64_t>(inputIndices[i]), arr);
    }

    run();

    out.resize(outShapes.size());
    for (size_t i = 0; i < outShapes.size(); ++i) {
        tvm::runtime::NDArray arr = getOutput(static_cast<int64_t>(i));
        const int64_t n = Numel(outShapes[i]);
        out[i].resize(static_cast<size_t>(n));
        arr.CopyToBytes(out[i].data(), static_cast<size_t>(n) * sizeof(f32_t));
    }
}

}  // namespace

i32_t Tvm019Backend::forward(const std::vector<f32_t>& in,
                             std::vector<std::vector<f32_t>>& out) {
    out.clear();
    if (!impl_->ready || spec_ == nullptr) return HG_ERR_MODEL;
    if (spec_->inShapes.size() != 1) return HG_ERR_INPUT;

    const auto t0 = std::chrono::steady_clock::now();
    try {
        RunExecutor(impl_->executor, impl_->setInput, impl_->run,
                    impl_->getOutput, impl_->inputIndices, {&in},
                    spec_->inShapes, spec_->outShapes, out);
    } catch (const std::exception& e) {
        HG019_LOG("[%s] tvm(v0.19) forward failed: %s", logId_.c_str(),
                  e.what());
        return HG_ERR_INPUT;
    }
    lastRunMs_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();
    return HG_OK;
}

i32_t Tvm019Backend::forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                                  std::vector<std::vector<f32_t>>& out) {
    out.clear();
    if (!impl_->ready || spec_ == nullptr) return HG_ERR_MODEL;
    if (ins.size() != spec_->inShapes.size()) return HG_ERR_INPUT;

    std::vector<const std::vector<f32_t>*> ptrs;
    ptrs.reserve(ins.size());
    for (auto& v : ins) ptrs.push_back(&v);

    const auto t0 = std::chrono::steady_clock::now();
    try {
        RunExecutor(impl_->executor, impl_->setInput, impl_->run,
                    impl_->getOutput, impl_->inputIndices, ptrs,
                    spec_->inShapes, spec_->outShapes, out);
    } catch (const std::exception& e) {
        HG019_LOG("[%s] tvm(v0.19) forwardMulti failed: %s", logId_.c_str(),
                  e.what());
        return HG_ERR_INPUT;
    }
    lastRunMs_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();
    return HG_OK;
}