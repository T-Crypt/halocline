// tests/models/mistral5/gdp_window_guard_test.cpp - the GDP window wrappers' pre-launch guards.
// The bitwise parity fixture for the window kernels (gdp_window_test) needs a device and joins the gpu
// suite. This cpu test runs each guard as a child process: the wrapper must reject before any launch, with
// the named message on stderr and a nonzero exit.
#include "halo/models/mistral5/kernels.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace halo::models::mistral5::kernels;

namespace {

int run_child(int argc, char** argv) {
    const std::string mode = argc > 2 ? argv[2] : "";
    if (mode == "rows") {
        rmsnorm_gated_groups_window(nullptr, nullptr, nullptr, 24, 64, 1e-6f, 0, 1536, nullptr, 1536, nullptr);
        std::printf("no abort\n");
        return 0;
    }
    if (mode == "geom") {
        gdp_recurrence_window(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 24, 96, 64, 3, 2, 0,
                              3072, 9216, 4608, nullptr, nullptr, 0, nullptr, 1536, nullptr);
        std::printf("no abort\n");
        return 0;
    }
    if (mode == "slot") {
        // slot_stride non-zero with no slot buffer.
        conv4_silu_window(nullptr, nullptr, nullptr, 3072, nullptr, nullptr, 4096, 0, 2, nullptr);
        std::printf("no abort\n");
        return 0;
    }
    return 0;
}

struct Expect {
    const char* mode;
    const char* substring;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--child") == 0) return run_child(argc, argv);

    const Expect expects[] = {{"rows", "bad rows T=0"},
                              {"geom", "unsupported geometry"},
                              {"slot", "missing slot buffer"}};
    int failures = 0;
    if (conv4_window_section_offset(3072) != 0 || conv4_window_section_offset(9216) != 3 * 3072 ||
        conv4_window_section_offset(4608) != 3 * 3072 + 3 * 9216 || conv4_window_section_offset(4096) != -1) {
        std::printf("conv4_window_section_offset: wrong section map\n");
        ++failures;
    }
    for (const auto& e : expects) {
        std::string cmd = std::string(argv[0]) + " --child " + e.mode + " 2>&1";
        FILE* p = popen(cmd.c_str(), "r");
        if (p == nullptr) {
            std::printf("popen failed for %s\n", e.mode);
            ++failures;
            continue;
        }
        std::string out;
        char buf[256];
        while (std::fgets(buf, sizeof buf, p) != nullptr) out += buf;
        const int status = pclose(p);
        const bool exited_nonzero = status != 0;
        if (!exited_nonzero || out.find(e.substring) == std::string::npos) {
            std::printf("guard %s: exit=%d output=[%s] want substring [%s]\n", e.mode, status, out.c_str(),
                        e.substring);
            ++failures;
        }
    }
    if (failures != 0) {
        std::printf("gdp_window guard test FAILED: %d\n", failures);
        return 1;
    }
    std::printf("gdp_window guard test ok\n");
    return 0;
}
