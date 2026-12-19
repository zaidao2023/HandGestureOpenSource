#include "tvm019_backend.h"
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    Tvm019Backend b;
    if (b.init(argv[1]) != 0) { printf("init FAILED\n"); return 2; }
    int64_t n = 1;
    for (auto d : b.inputShape0()) n *= d;
    std::vector<f32_t> in((size_t)n, 0.5f);
    std::vector<std::vector<f32_t>> out;
    std::vector<std::vector<f32_t>> ins;
    for (size_t i = 0; i < b.inputCount(); ++i) {
        int64_t ni = 1;
        for (auto d : b.inputShape(i)) ni *= d;
        ins.emplace_back((size_t)ni, 0.5f);
    }
    auto run_once = [&]() {
        if (b.inputCount() == 1) b.forward(in, out);
        else b.forwardMulti(ins, out);
    };
    for (int i = 0; i < 3; ++i) run_once();
    auto t0 = std::chrono::steady_clock::now();
    int N = 20;
    for (int i = 0; i < N; ++i) run_once();
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count() / N;
    printf("avg %.2f ms/iter, outs=%zu\n", ms, out.size());
    for (size_t i = 0; i < out.size(); ++i)
        printf("  out[%zu] size=%zu first=%.5f\n", i, out[i].size(),
               out[i].empty() ? 0.f : out[i][0]);
    return 0;
}
