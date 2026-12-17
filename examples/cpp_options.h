#pragma once
#include "velta.h"
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <string_view>

struct Options {
    int samples = 100;
    velta_ctx_options ctx = velta_ctx_options_default();

    Options(int argc, char **argv) {
        if (argc < 2 || argc % 2) usage();
        for (int i = 2; i < argc; i += 2) {
            std::string_view flag = argv[i], arg = argv[i + 1];
            if (flag == "--mode" && (arg == "exact" || arg == "fast"))
                ctx.mode = arg == "fast" ? VELTA_MODE_FAST : VELTA_MODE_EXACT;
            else if (flag == "--device") {
                if (arg == "cpu") ctx.device = VELTA_DEVICE_CPU;
                else if (arg == "cuda") ctx.device = VELTA_DEVICE_CUDA;
                else if (arg == "metal") ctx.device = VELTA_DEVICE_METAL;
                else usage();
            } else if (flag == "--threads" || flag == "--samples") {
                int &n = flag == "--threads" ? ctx.threads : samples;
                auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), n);
                if (ec != std::errc{} || end != arg.data() + arg.size() || n < 1) usage();
            } else usage();
        }
    }

    [[noreturn]] static void usage() {
        std::fprintf(stderr, "usage: cpp_minimal MODEL [--mode exact|fast] [--device cpu|cuda|metal] "
                             "[--threads T] [--samples N]\n");
        std::exit(2);
    }
};
