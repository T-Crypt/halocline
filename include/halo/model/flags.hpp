// include/halo/model/flags.hpp - the argument cursor a model's flags read their values from.
#pragma once

#include "halo/core/start_refusal.hpp"
#include "halo/log.hpp"

#include <cstdlib>
#include <string>

namespace halo::model {

class FlagArgs {
public:
    FlagArgs(int argc, char** argv, int& i) : argc_(argc), argv_(argv), i_(i) {}
    /// The next argument, the value of flag `what`; a flag without one ends the program.
    const char* next(const char* what) {
        if (i_ + 1 >= argc_) {
            const std::string why = std::string(what) + " needs a value";
            halo::log::error("halo", "%s", halo::core::refuse_settings(why).c_str());
            std::exit(halo::core::start_exit_code(2));
        }
        return argv_[++i_];
    }
    /// The next argument, for a flag whose value is optional, or null; take() consumes it.
    const char* peek() const { return i_ + 1 < argc_ ? argv_[i_ + 1] : nullptr; }
    void take() { ++i_; }

private:
    int argc_;
    char** argv_;
    int& i_;
};

}  // namespace halo::model
