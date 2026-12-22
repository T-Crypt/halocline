// tests/program/start_refusal_test.cpp - a start refused for its settings ends with the distinct exit code, over a
// real refusal path that needs no GPU (a model's rope flag validation).
#include "halo/core/start_refusal.hpp"
#include "halo/model/rope_flags.hpp"

#include <cstdio>

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    using namespace halo;
    check(core::kExitSettingsRefused == 78, "the refusal code is 78");
    check(core::start_exit_code(0) == 0, "success keeps code 0");
    check(core::start_exit_code(1) == 1, "an ordinary failure keeps its code before any refusal");
    check(core::start_exit_code(2) == 2, "an argument error keeps its code before a refusal");
    check(core::refuse_settings("").empty() && !core::settings_refused(), "an empty reason does not mark a refusal");

    model::RopeFlags bad;
    bad.type = "bogus";
    const auto code = model::check_rope_flags(bad, "test");
    check(code && *code == 2, "a bad flag is refused with code 2");
    check(core::settings_refused(), "the refusal path marks the settings refused");
    check(core::start_exit_code(*code) == core::kExitSettingsRefused, "a refused start exits with 78");
    check(core::start_exit_code(0) == 0, "a successful run is not remapped after a refusal");
    return failures ? 1 : 0;
}
