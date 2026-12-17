#include "velta.h"
#include "cpp_options.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

int main(int argc, char **argv) {
    Options opt(argc, argv);
    char err[256];
    auto fail = [&] { std::fprintf(stderr, "%s\n", err); return 1; };
    std::unique_ptr<velta_program, decltype(&velta_free)> model(
        velta_load_file(argv[1], err, sizeof err), velta_free);
    auto *p = model.get();
    if (!p) return fail();
    std::unique_ptr<velta_ctx, decltype(&velta_ctx_free)> ctx(
        velta_ctx_create(p, &opt.ctx, err, sizeof err), velta_ctx_free);
    if (!ctx) return fail();

    std::vector<std::unique_ptr<unsigned char[]>> buffers;
    auto allocate = [&](size_t bytes) {
        return buffers.emplace_back(std::make_unique<unsigned char[]>(bytes)).get();
    };
    std::vector<const void *> inputs(velta_program_num_inputs(p));
    std::vector<void *> outputs(velta_program_num_outputs(p));
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto t = velta_program_input_info(p, i);
        auto *x = allocate(t.nbytes); // Zero observations, consecutive cache indices.
        if (t.dtype == VELTA_DTYPE_I32 && t.ndim == 1)
            for (size_t j = 0; j < t.shape[0]; ++j) {
                int32_t index = static_cast<int32_t>(j);
                std::memcpy(x + j * sizeof index, &index, sizeof index);
            }
        inputs[i] = x;
    }
    const void *first = nullptr;
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto t = velta_program_output_info(p, i);
        outputs[i] = allocate(t.nbytes);
        if (!first && t.dtype == VELTA_DTYPE_F32 && t.nbytes) first = outputs[i];
    }

    auto tick = [&] { return velta_run(ctx.get(), inputs.data(), outputs.data(), err, sizeof err); };
    if (tick()) return fail(); // Warm up before starting the timer.
    using Clock = std::chrono::steady_clock;
    double total = 0, maximum = 0;
    for (int i = 0; i < opt.samples; ++i) {
        auto start = Clock::now();
        if (tick()) return fail();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        total += ms;
        maximum = std::max(maximum, ms);
    }
    std::printf("mean ms %.6f\nmax ms %.6f\n", total / opt.samples, maximum);
    if (first) {
        float value;
        std::memcpy(&value, first, sizeof value);
        std::printf("first float %.9g\n", value);
    }
}
