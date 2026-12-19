#include "tvm_backend.h"

#include <tvm/ffi/tvm_ffi.h>
#include <tvm/ffi/extra/module.h>

#include <runtime/threading_backend.h>

#include <dlfcn.h>

#ifdef __ANDROID__
#include <android/log.h>
#define HG_TVM_LOG(tag, fmt, ...) \
    __android_log_print(ANDROID_LOG_INFO, tag, fmt, ##__VA_ARGS__)
#else
#define HG_TVM_LOG(tag, fmt, ...) std::fprintf(stderr, fmt "\n", ##__VA_ARGS__)
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Raw memory view over a caller-owned float buffer: no copy, no ownership.
// The source buffer must outlive the Tensor object (true for inference calls,
// where the input vectors stay alive until forward returns).
struct RawViewAlloc {
    const void* data = nullptr;
    void AllocData(DLTensor* t) const { t->data = const_cast<void*>(data); }
    void FreeData(DLTensor*) const {}
};

DLDataType Float32Type() { return DLDataType{kDLFloat, 32, 1}; }
DLDevice CpuDevice() { return DLDevice{kDLCPU, 0}; }

int64_t Numel(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

// Model name -> I/O shapes, matching models/tvm/*.so compiled with the same
// shape_dict used by tools/compile_tvm_models.py.
bool LookupModelSpec(const std::string& model_path,
                     std::vector<std::vector<int64_t>>& inShapes,
                     std::vector<std::vector<int64_t>>& outShapes) {
    size_t slash = model_path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? model_path
                                                    : model_path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);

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

tvm::ffi::Tensor MakeInputTensor(const f32_t* data,
                                 const std::vector<int64_t>& shape) {
    return tvm::ffi::Tensor::FromNDAlloc(
        RawViewAlloc{data}, tvm::ffi::ShapeView(shape.data(), shape.size()),
        Float32Type(), CpuDevice());
}

}  // namespace

struct TvmBackend::Impl {
    // Loaded model library and the Relax VM that executes it.
    // Module is non-nullable in tvm-ffi, so store them as Optionals.
    tvm::ffi::Optional<tvm::ffi::Module> rtMod;
    tvm::ffi::Optional<tvm::ffi::Module> vmMod;
    // VM entry points (see src/runtime/vm/vm.cc vtable).
    tvm::ffi::Function vmInit;
    tvm::ffi::Function setInput;
    tvm::ffi::Function invokeStateful;
    tvm::ffi::Function getOutputArity;
    tvm::ffi::Function getOutput;
};

TvmBackend::TvmBackend(const std::string& log_id)
    : logId_(log_id), impl_(new Impl()) {}

TvmBackend::~TvmBackend() = default;

void TvmBackend::setIntraOpThreads(int n) {
    intraOpThreads_ = n;
    // TIR 并行内核走运行时线程池；不设置时默认用 MaxConcurrency()（=CPU 核数），
    // 在本机大小核上 8 线程反而比 2 线程慢，必须显式压到 2。
    if (n > 0) {
        tvm::runtime::threading::SetMaxConcurrency(n);
    }
}

bool TvmBackend::loadSpec(const std::string& model_path) {
    std::vector<std::vector<int64_t>> in, out;
    if (!LookupModelSpec(model_path, in, out)) {
        HG_TVM_LOG("HG_TVM", "[%s] unknown TVM model: %s", logId_.c_str(),
                   model_path.c_str());
        return false;
    }
    spec_.reset(new ModelSpec{std::move(in), std::move(out)});
    inpShape0_ = spec_->inShapes.empty() ? std::vector<int64_t>()
                                         : spec_->inShapes[0];
    return true;
}

i32_t TvmBackend::init(const std::string& model_path) {
    *impl_ = Impl();
    lastRunMs_ = 0.0;

    if (!loadSpec(model_path)) {
        return HG_ERR_MODEL;
    }

    // 模型 .so 由 TVM 以 RTLD_LOCAL 方式 dlopen，其引用的 tvm-ffi 符号位于
    // 本库（libhand_gesture.so）。先把本库提升为 RTLD_GLOBAL，使这些符号能被
    // 后续 dlopen 的模型解析到（与官方 JVM 胶水的做法一致）。
    if (dlopen("libhand_gesture.so", RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD) ==
        nullptr) {
        HG_TVM_LOG("HG_TVM", "[%s] promote libhand_gesture.so to GLOBAL failed: %s",
                   logId_.c_str(), dlerror());
    }

    try {
        impl_->rtMod =
            tvm::ffi::Module::LoadFromFile(tvm::ffi::String(model_path));
    } catch (const std::exception& e) {
        HG_TVM_LOG("HG_TVM", "[%s] TVM module load failed (%s): %s",
                   logId_.c_str(), model_path.c_str(), e.what());
        return HG_ERR_MODEL;
    }

    try {
        tvm::ffi::Module rt = *impl_->rtMod;
        // The exported Relax executable is consumed by a Relax VirtualMachine.
        auto loadFn = rt->GetFunction("vm_load_executable");
        if (!loadFn.has_value()) {
            throw std::runtime_error("vm_load_executable not found");
        }
        tvm::ffi::Any vmAny;
        (*loadFn)->CallPacked(nullptr, 0, &vmAny);
        impl_->vmMod = vmAny.as<tvm::ffi::Module>().value();

        tvm::ffi::Module vm = *impl_->vmMod;
        impl_->vmInit = vm->GetFunction("vm_initialization").value();
        impl_->setInput = vm->GetFunction("set_input").value();
        impl_->invokeStateful = vm->GetFunction("invoke_stateful").value();
        impl_->getOutputArity = vm->GetFunction("get_output_arity").value();
        impl_->getOutput = vm->GetFunction("get_output").value();

        // Initialize the CPU device: (device_type=kDLCPU(1), device_id=0).
        tvm::ffi::Any initArgs[2] = {tvm::ffi::Any{int64_t(1)},
                                    tvm::ffi::Any{int64_t(0)}};
        tvm::ffi::AnyView initViews[2] = {initArgs[0], initArgs[1]};
        tvm::ffi::Any unused;
        impl_->vmInit->CallPacked(initViews, 2, &unused);
        HG_TVM_LOG("HG_TVM", "[%s] TVM model ready: %s", logId_.c_str(),
                   model_path.c_str());
    } catch (const std::exception& e) {
        HG_TVM_LOG("HG_TVM", "[%s] TVM VM init failed (%s): %s",
                   logId_.c_str(), model_path.c_str(), e.what());
        *impl_ = Impl();
        return HG_ERR_MODEL;
    }
    return HG_OK;
}

i32_t TvmBackend::initEmbedded(const char* name) {
    (void)name;
    HG_TVM_LOG("HG_TVM",
               "[%s] TVM backend does not embed models; pass the assets "
               "model directory to init()", logId_.c_str());
    return HG_ERR_MODEL;
}

std::vector<int64_t> TvmBackend::inputShape(size_t i) const {
    return (spec_ && i < spec_->inShapes.size()) ? spec_->inShapes[i]
                                                 : std::vector<int64_t>();
}
std::vector<int64_t> TvmBackend::outputShape(size_t i) const {
    return (spec_ && i < spec_->outShapes.size()) ? spec_->outShapes[i]
                                                  : std::vector<int64_t>();
}
const std::vector<int64_t>& TvmBackend::inputShape0() const { return inpShape0_; }

namespace {

// TVM 要求张量数据按 64 字节对齐；调用方的 vector 只保证 4/16 字节对齐，
// 因此先拷贝到对齐缓冲再构造零拷贝视图。
struct AlignedBuffer {
    void* p = nullptr;
    explicit AlignedBuffer(size_t bytes) {
        size_t aligned = ((bytes + 63) / 64) * 64;
        if (posix_memalign(&p, 64, aligned == 0 ? 64 : aligned) != 0) {
            p = nullptr;
        }
    }
    ~AlignedBuffer() { free(p); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept : p(other.p) {
        other.p = nullptr;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            free(p);
            p = other.p;
            other.p = nullptr;
        }
        return *this;
    }
};

// Run one VM invocation: set inputs, execute "main", collect outputs.
std::vector<tvm::ffi::Tensor> RunVm(const tvm::ffi::Function& setInput,
                                    const tvm::ffi::Function& invokeStateful,
                                    const tvm::ffi::Function& getOutputArity,
                                    const tvm::ffi::Function& getOutput,
                                    const std::vector<const std::vector<f32_t>*>& ins,
                                    const std::vector<std::vector<int64_t>>& inShapes,
                                    const std::vector<std::vector<int64_t>>& outShapes) {
    // set_input(func_name, tensor...)
    std::vector<AlignedBuffer> staged;
    staged.reserve(ins.size());
    std::vector<tvm::ffi::Any> setArgs;
    setArgs.reserve(ins.size() + 1);
    setArgs.emplace_back(std::string("main"));
    for (size_t i = 0; i < ins.size(); ++i) {
        if ((int64_t)ins[i]->size() != Numel(inShapes[i])) {
            throw std::runtime_error("tvm input size mismatch");
        }
        staged.emplace_back(ins[i]->size() * sizeof(f32_t));
        if (staged.back().p == nullptr) {
            throw std::runtime_error("tvm input alloc failed");
        }
        memcpy(staged.back().p, ins[i]->data(), ins[i]->size() * sizeof(f32_t));
        setArgs.emplace_back(
            MakeInputTensor(static_cast<const f32_t*>(staged.back().p),
                            inShapes[i]));
    }
    std::vector<tvm::ffi::AnyView> setViews;
    setViews.reserve(setArgs.size());
    for (auto& a : setArgs) setViews.emplace_back(a);
    tvm::ffi::Any unused;
    setInput->CallPacked(setViews.data(), (int32_t)setViews.size(), &unused);

    // invoke_stateful(func_name)
    tvm::ffi::Any nameArg{std::string("main")};
    tvm::ffi::AnyView nameView{nameArg};
    invokeStateful->CallPacked(&nameView, 1, &unused);

    // 单输出模型的输出不是数组，get_output 不能带下标；先用 arity 判断。
    tvm::ffi::Any arityAny;
    getOutputArity->CallPacked(&nameView, 1, &arityAny);
    int64_t arity = -1;
    if (auto a64 = arityAny.as<int64_t>()) arity = *a64;

    std::vector<tvm::ffi::Tensor> outs;
    if (arity < 0) {
        tvm::ffi::Any outAny;
        getOutput->CallPacked(&nameView, 1, &outAny);
        outs.push_back(outAny.as<tvm::ffi::Tensor>().value());
    } else {
        for (int64_t i = 0; i < arity; ++i) {
            tvm::ffi::Any idxArg{i};
            tvm::ffi::AnyView getViews[2] = {nameView, idxArg};
            tvm::ffi::Any outAny;
            getOutput->CallPacked(getViews, 2, &outAny);
            outs.push_back(outAny.as<tvm::ffi::Tensor>().value());
        }
    }
    if (outs.size() != outShapes.size()) {
        throw std::runtime_error("tvm output count mismatch");
    }
    return outs;
}

}  // namespace

i32_t TvmBackend::forward(const std::vector<f32_t>& in,
                          std::vector<std::vector<f32_t>>& out) {
    out.clear();
    if (!impl_->vmMod.has_value() || spec_ == nullptr) return HG_ERR_MODEL;
    if (spec_->inShapes.size() != 1) return HG_ERR_INPUT;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<tvm::ffi::Tensor> outs;
    try {
        outs = RunVm(impl_->setInput, impl_->invokeStateful,
                     impl_->getOutputArity, impl_->getOutput,
                     {&in}, spec_->inShapes, spec_->outShapes);
    } catch (const std::exception& e) {
        HG_TVM_LOG("HG_TVM", "[%s] tvm forward failed: %s", logId_.c_str(),
                   e.what());
        return HG_ERR_INPUT;
    }
    lastRunMs_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();

    out.resize(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        int64_t n = Numel(spec_->outShapes[i]);
        const f32_t* src = static_cast<const f32_t*>(outs[i].data_ptr());
        out[i].assign(src, src + n);
    }
    return HG_OK;
}

i32_t TvmBackend::forwardMulti(const std::vector<std::vector<f32_t>>& ins,
                               std::vector<std::vector<f32_t>>& out) {
    out.clear();
    if (!impl_->vmMod.has_value() || spec_ == nullptr) return HG_ERR_MODEL;
    if (ins.size() != spec_->inShapes.size()) return HG_ERR_INPUT;

    std::vector<const std::vector<f32_t>*> ptrs;
    ptrs.reserve(ins.size());
    for (auto& v : ins) ptrs.push_back(&v);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<tvm::ffi::Tensor> outs;
    try {
        outs = RunVm(impl_->setInput, impl_->invokeStateful,
                     impl_->getOutputArity, impl_->getOutput,
                     ptrs, spec_->inShapes, spec_->outShapes);
    } catch (const std::exception& e) {
        HG_TVM_LOG("HG_TVM", "[%s] tvm forwardMulti failed: %s",
                   logId_.c_str(), e.what());
        return HG_ERR_INPUT;
    }
    lastRunMs_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();

    out.resize(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        int64_t n = Numel(spec_->outShapes[i]);
        const f32_t* src = static_cast<const f32_t*>(outs[i].data_ptr());
        out[i].assign(src, src + n);
    }
    return HG_OK;
}
