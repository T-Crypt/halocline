#include "halo/model/flags.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "halo/models/qwen4exp/options.hpp"
#include "models/qwen4exp/adapter.hpp"

#include <cstdio>

int main() {
    namespace cli = halo::models::qwen4exp::cli;
    using halo::models::qwen4exp::Options;
    char arg0[] = "halocline";
    char arg1[] = "--mflashkv";
    char* argv[] = {arg0, arg1};
    int index = 1;
    halo::model::FlagArgs args(2, argv, index);
    Options o;
    int code = 0;
    if (!parse_flag(argv[index], args, o, code) || !o.mflashkv || code != 0) {
        std::fprintf(stderr, "mflashkv_options_test: flag parse failed\n");
        return 1;
    }
    o.tokens = {1};
    o.batch = 0;
    o.kv_resident = 20480;
    const struct { const char* format; int mflashkv; int ram; } cases[] = {
        {"", 2, 0}, {"fp16", 2, 0}, {"q4", 2, 0}, {"q4_0", 2, 0}, {"k8v4", 2, 2}, {"int8", 0, 0},
    };
    for (const auto& c : cases) {
        o.kv = c.format;
        if (cli::prepare_input_options(o)) return 1;
        const int mflashkv = cli::validate_kv_streaming(o).value_or(0);
        o.mflashkv = false;
        const int ram = cli::validate_kv_streaming(o).value_or(0);
        o.mflashkv = true;
        if (mflashkv != c.mflashkv || ram != c.ram) {
            std::fprintf(stderr, "mflashkv_options_test: %s: MFlashKV=%d RAM=%d\n",
                         *c.format ? c.format : "default", mflashkv, ram);
            return 1;
        }
    }
    o.kv = "int8";
    o.kv_resident = 0;
    if (cli::validate_kv_streaming(o) != 2) {
        std::fprintf(stderr, "mflashkv_options_test: missing --kv-resident accepted\n");
        return 1;
    }
    o.kv_resident = 20480;
    o.batch = 2;
    if (cli::validate_kv_streaming(o) != 2) {
        std::fprintf(stderr, "mflashkv_options_test: --batch accepted\n");
        return 1;
    }
    std::puts("mflashkv_options_test: pass");
    return 0;
}
