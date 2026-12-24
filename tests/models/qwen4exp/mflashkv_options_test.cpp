#include "halo/model/flags.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "halo/models/qwen4exp/options.hpp"
#include "models/qwen4exp/adapter.hpp"

#include <cstdio>
#include <optional>
#include <string>

int main() {
    using namespace halo::models::qwen4exp;
    char arg0[] = "halocline";
    char arg1[] = "--mflashkv";
    char* argv[] = {arg0, arg1};
    int index = 0;
    halo::model::FlagArgs args(2, argv, index);
    Options o;
    int code = 0;
    if (!parse_flag("--mflashkv", args, o, code) || !o.mflashkv || code != 0) {
        std::fprintf(stderr, "mflashkv_options_test: flag parse failed\n");
        return 1;
    }
    o.batch = 0;
    o.kv_resident = 0;
    if (!halo::models::qwen4exp::cli::validate_kv_streaming(o)) {
        std::fprintf(stderr, "mflashkv_options_test: missing --kv-resident accepted\n");
        return 1;
    }
    o.kv_resident = 20480;
    if (halo::models::qwen4exp::cli::validate_kv_streaming(o)) {
        std::fprintf(stderr, "mflashkv_options_test: valid --kv-resident rejected\n");
        return 1;
    }
    o.kv = "k8v4";
    if (!halo::models::qwen4exp::cli::validate_kv_streaming(o)) {
        std::fprintf(stderr, "mflashkv_options_test: hybrid KV accepted\n");
        return 1;
    }
    o.kv.clear();
    o.batch = 2;
    if (!halo::models::qwen4exp::cli::validate_kv_streaming(o)) {
        std::fprintf(stderr, "mflashkv_options_test: --batch accepted\n");
        return 1;
    }
    std::puts("mflashkv_options_test: pass");
    return 0;
}
