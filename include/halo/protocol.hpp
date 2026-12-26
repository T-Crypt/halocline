// include/halo/protocol.hpp - the engine's protocol lines on stdout and its framed stdin input.
//
// The server reads stdout line by line. A line is built whole and written with one call, so lines from different
// threads never interleave and a line is never split by another. A line made of several pieces (a token list) is
// built into a string first and passed to `emit_text`.
//
// `InputReader` reads the engine's stdin framing (lines, PROMPT/GENT/SGENT/BGENT payloads and PROMPTI), hands payload
// tokenization to one worker thread in input order, and emits replies and queued lines in the same order the
// synchronous reader did. STOP is applied at once; EOF drains queued work and teardown joins the current tokenization.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "halo/log.hpp"
#include "halo/platform/format_check.hpp"
#include "halo/program/tokenizer.hpp"

namespace halo::protocol {

/// Writes `line` (its newline included) to stdout in one call and flushes.
inline void emit_text(const std::string& line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

inline void emit(const char* fmt, ...) HALO_PRINTF_FORMAT(1, 2);
inline void emit(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_text(halo::log::detail::format(fmt, ap));
    va_end(ap);
}

/// `ERR context_overflow prompt=N max_new=M context=C[ slot=S]: <message>`: the prompt and its answer do not fit the
/// context (a slot's own, when `slot` >= 0). The fields are the facts the server reads; the message is for people.
inline std::string context_overflow_line(long long prompt, long long max_new, long long context, int slot = -1) {
    std::string l = "ERR context_overflow prompt=" + std::to_string(prompt) + " max_new=" + std::to_string(max_new) +
                    " context=" + std::to_string(context);
    if (slot >= 0) l += " slot=" + std::to_string(slot);
    l += ": prompt (" + std::to_string(prompt) + " tokens) + max_new (" + std::to_string(max_new) + ") exceeds ";
    l += slot >= 0 ? "slot " + std::to_string(slot) + "'s context (" : "the context (";
    return l + std::to_string(context) + ")\n";
}

/// `context_no_room prompt=N context=C: <message>`: the same, for a caller that prints the `ERR ` itself.
inline std::string context_no_room_words(long long prompt, long long context) {
    return "context_no_room prompt=" + std::to_string(prompt) + " context=" + std::to_string(context) +
           ": prompt (" + std::to_string(prompt) + " tokens) leaves no room to answer in the context (" +
           std::to_string(context) + ")";
}

/// `ERR context_no_room prompt=N context=C: <message>`: the prompt leaves no room to answer.
inline std::string context_no_room_line(long long prompt, long long context) {
    return "ERR " + context_no_room_words(prompt, context) + "\n";
}

/// `CONV parked=N bytes=N evictions=N[ restored=N restored_ms=X]`: the conversation cache's RAM tier, after a park
/// or (with `restored` >= 0, the tokens a request got back and the ms it took) a restore.
inline std::string conversation_line(size_t parked, size_t bytes, size_t evictions, long long restored = -1,
                                     double restored_ms = 0) {
    std::string l = "CONV parked=" + std::to_string(parked) + " bytes=" + std::to_string(bytes) +
                    " evictions=" + std::to_string(evictions);
    if (restored >= 0) {
        char ms[32];
        std::snprintf(ms, sizeof ms, "%.1f", restored_ms);
        l += " restored=" + std::to_string(restored) + " restored_ms=" + ms;
    }
    return l + "\n";
}

/// Framed stdin reader with a dedicated FIFO tokenizer worker. `run` consumes until EOF or a read stops (-2), drains
/// queued jobs on EOF, and calls `input_ended`; all output and state callbacks happen in input order.
class InputReader {
public:
    struct Callbacks {
        /// Reads bytes into dst: >0 bytes read, 0 for EOF, -2 when the reader is stopping.
        std::function<std::ptrdiff_t(char*, size_t)> read_some;
        /// True once the runtime is tearing down (its destructor stops the reader).
        std::function<bool()> stop_requested;
        /// A STOP line arrived; applied at once so a running request sees it during tokenization.
        std::function<void()> stop;
        /// Tokenizes one payload as GENT/PROMPT does: parse_special on, plain spans preserved.
        std::function<bool(std::string_view, bool, const std::vector<halo::program::Tokenizer::Span>&,
                           std::vector<int32_t>&, std::string&)> encode;
        /// Holds a PROMPT text payload (media false) and returns its handle.
        std::function<uint64_t(std::vector<int32_t>&&)> hold_prompt;
        /// Stores a GENT/SGENT/BGENT payload's ids under the shared sequence and returns the sequence.
        std::function<uint64_t(std::vector<int32_t>&&)> hold_gent;
        /// Handles a PROMPTI line (the whole line) in input order.
        std::function<void(const std::string&)> prompt_ids;
        /// Writes a whole stdout line (already including its newline).
        std::function<void(const std::string&)> write_stdout;
        /// Queues one in_lines line in input order (line ordering relative to tokenized lines is preserved).
        std::function<void(std::string&&)> queue_line;
        /// Called once after all queued work is delivered (or dropped on stop).
        std::function<void()> input_ended;
    };
    struct Options {
        std::string tokenizer_note;
        size_t max_jobs = 8;
        size_t max_job_bytes = 64ull << 20;
        size_t max_ordered_lines = 256;
        size_t max_ordered_bytes = 8ull << 20;
    };

    InputReader(Callbacks cb, Options opt);
    ~InputReader();
    InputReader(const InputReader&) = delete;
    InputReader& operator=(const InputReader&) = delete;

    /// Runs the reader loop on the calling thread; owns and joins the tokenizer worker before returning.
    void run();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace halo::protocol
