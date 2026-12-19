#include <tvm/ffi/tvm_ffi.h>
#include <tvm/ffi/extra/module.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct RawViewAlloc {
    const void* data = nullptr;
    void AllocData(DLTensor* t) const { t->data = const_cast<void*>(data); }
    void FreeData(DLTensor*) const {}
};

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mname = argv[1];
    size_t nout = (size_t)(argc > 2 ? atoi(argv[2]) : 1);
    std::vector<std::vector<int64_t>> shapes;
    if (mname.find("hand_detector") != std::string::npos) shapes = {{1,3,192,192}};
    else if (mname.find("landmarks") != std::string::npos) shapes = {{1,3,224,224}};
    else if (mname.find("embedder") != std::string::npos) shapes = {{1,21,3},{1,1}};
    else shapes = {{1,128}};

    auto mod = tvm::ffi::Module::LoadFromFile(tvm::ffi::String(argv[1]));
    auto loadFn = mod->GetFunction("vm_load_executable").value();
    tvm::ffi::Any vmAny;
    loadFn->CallPacked(nullptr, 0, &vmAny);
    auto vm = vmAny.as<tvm::ffi::Module>().value();
    auto init = vm->GetFunction("vm_initialization").value();
    auto setInput = vm->GetFunction("set_input").value();
    auto invoke = vm->GetFunction("invoke_stateful").value();
    auto getOutput = vm->GetFunction("get_output").value();
    auto getArity = vm->GetFunction("get_output_arity").value();

    tvm::ffi::Any ia[2] = {tvm::ffi::Any{int64_t(1)}, tvm::ffi::Any{int64_t(0)}};
    tvm::ffi::AnyView iv[2] = {ia[0], ia[1]};
    tvm::ffi::Any u;
    init->CallPacked(iv, 2, &u);

    std::vector<void*> bufs;
    std::vector<tvm::ffi::Tensor> tensors;
    for (auto& sh : shapes) {
        size_t nf = 1; for (auto v : sh) nf *= (size_t)v;
        size_t bytes = ((nf * sizeof(float) + 63) / 64) * 64;
        void* p = nullptr;
        posix_memalign(&p, 64, bytes);
        memset(p, 0, bytes);
        for (size_t i = 0; i < nf; ++i) static_cast<float*>(p)[i] = 0.5f;
        bufs.push_back(p);
        tensors.push_back(tvm::ffi::Tensor::FromNDAlloc(
            RawViewAlloc{p}, tvm::ffi::ShapeView(sh.data(), sh.size()),
            DLDataType{kDLFloat, 32, 1}, DLDevice{kDLCPU, 0}));
    }
    tvm::ffi::Any name{std::string("main")};
    std::vector<tvm::ffi::Any> setArgs = {name};
    for (auto& t : tensors) setArgs.emplace_back(t);
    std::vector<tvm::ffi::AnyView> setViews;
    for (auto& a : setArgs) setViews.push_back(a);
    tvm::ffi::AnyView nv{name};

    auto run_once = [&]() {
        setInput->CallPacked(setViews.data(), (int32_t)setViews.size(), &u);
        invoke->CallPacked(&nv, 1, &u);
    };
    for (int i = 0; i < 3; ++i) run_once();

    tvm::ffi::Any arityAny;
    getArity->CallPacked(&nv, 1, &arityAny);
    int64_t arity = -1;
    if (auto a64 = arityAny.as<int64_t>()) arity = *a64;
    size_t realOut = (arity < 0) ? 1 : (size_t)arity;
    auto collect = [&]() {
        for (size_t i = 0; i < realOut && i < nout; ++i) {
            tvm::ffi::Any out;
            if (arity < 0) {
                getOutput->CallPacked(&nv, 1, &out);
            } else {
                tvm::ffi::Any idx{int64_t((long long)i)};
                tvm::ffi::AnyView gv[2] = {nv, idx};
                getOutput->CallPacked(gv, 2, &out);
            }
        }
    };

    auto t0 = std::chrono::steady_clock::now();
    int N = 20;
    for (int i = 0; i < N; ++i) { run_once(); collect(); }
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count() / N;
    printf("avg %.2f ms/iter over %d runs (%zu in, %zu out)\n", ms, N,
           shapes.size(), realOut);
    for (void* p : bufs) free(p);
    return 0;
}
