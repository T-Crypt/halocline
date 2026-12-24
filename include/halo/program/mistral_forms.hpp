// The Mistral 5 tool-call form: `[TOOL_CALLS]NAME[ARGS]{json}` calls with a JSON object for arguments.
#pragma once

#include "halo/program/grammar/tool_form.hpp"

namespace halo::program {

/// `[TOOL_CALLS]NAME[ARGS]{...}`; several calls follow one another without a closing delimiter.
inline grammar::ToolForm mistral5_tool_form() {
    grammar::ToolForm f;
    f.call_open = "[TOOL_CALLS]";
    f.fn_mid = "[ARGS]";
    f.arguments = grammar::ToolArguments::JsonObject;
    f.trigger = "[TOOL_CALLS]";
    return f;
}

}  // namespace halo::program
