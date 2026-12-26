// tests/program/protocol_input_test.cpp - the stdin protocol reader (include/halo/protocol.hpp): tokenizer worker
// FIFO ordering, PROMPT/PROMPTI replies, GENT/SGENT/BGENT rewriting and plain spans, control-line ordering, STOP
// during long tokenization, EOF drain, error strings and stop/join lifetime. CPU only.
#include "halo/protocol.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

struct Event {
    std::string kind;
    std::string text;
    std::vector<int32_t> ids;
};
struct EncodeCall {
    std::string payload;
    bool parse_special = false;
    std::vector<halo::program::Tokenizer::Span> spans;
};

struct Harness {
    std::mutex mu;
    std::condition_variable cv;
    std::string input;
    size_t read_pos = 0;
    bool eof = false;
    bool stop_reads = false;
    std::atomic<bool> reader_stopped{false};
    bool done = false;
    std::vector<Event> events;
    std::vector<EncodeCall> encodes;
    std::set<std::string> blocked;
    std::set<std::string> started;
    uint64_t seq = 0;

    halo::protocol::InputReader::Callbacks callbacks();

    void feed(const std::string& s) {
        std::lock_guard<std::mutex> lk(mu);
        input += s;
        cv.notify_all();
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_all();
    }
    void block(const std::string& payload) {
        std::lock_guard<std::mutex> lk(mu);
        blocked.insert(payload);
    }
    void unblock(const std::string& payload) {
        std::lock_guard<std::mutex> lk(mu);
        blocked.erase(payload);
        cv.notify_all();
    }
    void request_stop() {
        reader_stopped.store(true);
        std::lock_guard<std::mutex> lk(mu);
        stop_reads = true;
        cv.notify_all();
    }
    template <class F>
    bool wait_for(F&& pred, int ms = 5000) {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, std::chrono::milliseconds(ms), pred);
    }
    bool wait_started(const std::string& payload, int ms = 5000) {
        return wait_for([&] { return started.count(payload) != 0; }, ms);
    }
    int find_event_locked(const std::string& kind, const std::string& text = "") const {
        for (size_t i = 0; i < events.size(); ++i)
            if (events[i].kind == kind && (text.empty() || events[i].text == text)) return (int) i;
        return -1;
    }
    int find_event(const std::string& kind, const std::string& text = "") {
        std::lock_guard<std::mutex> lk(mu);
        return find_event_locked(kind, text);
    }
    bool wait_event(const std::string& kind, const std::string& text = "", int ms = 5000) {
        return wait_for([&] { return find_event_locked(kind, text) >= 0; }, ms);
    }
    int count_events_locked(const std::string& kind, const std::string& text = "") const {
        int n = 0;
        for (const Event& e : events)
            if (e.kind == kind && (text.empty() || e.text == text)) ++n;
        return n;
    }
    int count_events(const std::string& kind, const std::string& text = "") {
        std::lock_guard<std::mutex> lk(mu);
        return count_events_locked(kind, text);
    }
    std::vector<Event> snapshot() {
        std::lock_guard<std::mutex> lk(mu);
        return events;
    }
    bool wait_done(int ms = 5000) {
        return wait_for([&] { return done; }, ms);
    }
    void push(Event e) {
        std::lock_guard<std::mutex> lk(mu);
        events.push_back(std::move(e));
        cv.notify_all();
    }
};

halo::protocol::InputReader::Callbacks Harness::callbacks() {
    halo::protocol::InputReader::Callbacks cb;
    cb.read_some = [this](char* dst, size_t n) -> std::ptrdiff_t {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return stop_reads || read_pos < input.size() || eof; });
        if (stop_reads) return -2;
        if (read_pos < input.size()) {
            const size_t k = std::min(n, input.size() - read_pos);
            std::memcpy(dst, input.data() + read_pos, k);
            read_pos += k;
            cv.notify_all();
            return (std::ptrdiff_t) k;
        }
        return 0;
    };
    cb.stop_requested = [this] { return reader_stopped.load(); };
    cb.stop = [this] { push({"stop", "", {}}); };
    cb.encode = [this](std::string_view payload, bool parse_special,
                       const std::vector<halo::program::Tokenizer::Span>& spans, std::vector<int32_t>& ids,
                       std::string& err) {
        const std::string key(payload);
        {
            std::unique_lock<std::mutex> lk(mu);
            encodes.push_back({key, parse_special, spans});
            started.insert(key);
            cv.notify_all();
            cv.wait(lk, [&] { return blocked.count(key) == 0; });
        }
        if (key == "fail") {
            err = "bad piece";
            return false;
        }
        ids.clear();
        for (unsigned char c : key) ids.push_back((int32_t) c);
        return true;
    };
    cb.hold_prompt = [this](std::vector<int32_t>&& ids) -> uint64_t {
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t s = ++seq;
        events.push_back({"hold_prompt", std::to_string(s), std::move(ids)});
        cv.notify_all();
        return s;
    };
    cb.hold_gent = [this](std::vector<int32_t>&& ids) -> uint64_t {
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t s = ++seq;
        events.push_back({"hold_gent", std::to_string(s), std::move(ids)});
        cv.notify_all();
        return s;
    };
    cb.prompt_ids = [this](const std::string& line) { push({"prompt_ids", line, {}}); };
    cb.write_stdout = [this](const std::string& line) { push({"stdout", line, {}}); };
    cb.queue_line = [this](std::string&& line) { push({"line", std::move(line), {}}); };
    cb.input_ended = [this] { push({"ended", "", {}}); };
    return cb;
}

struct Run {
    Harness& h;
    halo::protocol::InputReader reader;
    std::thread th;

    Run(Harness& h_, halo::protocol::InputReader::Options opt)
        : h(h_), reader(h_.callbacks(), std::move(opt)),
          th([this] {
              reader.run();
              {
                  std::lock_guard<std::mutex> lk(h.mu);
                  h.done = true;
                  h.cv.notify_all();
              }
          }) {}
    ~Run() {
        {
            std::lock_guard<std::mutex> lk(h.mu);
            h.blocked.clear();
            h.eof = true;
            h.stop_reads = true;
            h.cv.notify_all();
        }
        h.reader_stopped.store(true);
        if (th.joinable()) th.join();
    }
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;
};

std::vector<int32_t> bytes_of(const std::string& s) {
    std::vector<int32_t> v;
    for (unsigned char c : s) v.push_back((int32_t) c);
    return v;
}

void ordering_and_replies() {
    Harness h;
    h.block("slow1");
    Run run(h, halo::protocol::InputReader::Options{});
    h.feed("PROMPT 5 plain=0:2\nslow1");
    check(h.wait_started("slow1"), "slow PROMPT reaches the tokenizer worker");

    h.feed("STOP\nPMATCH 1 4\n");
    check(h.wait_event("stop"), "STOP handled while a long PROMPT tokenizes");
    check(h.wait_event("line", "PMATCH 1 4"), "control line dequeued while a long PROMPT tokenizes");
    check(h.count_events("stdout") == 0, "PROMPT reply waits for its tokenization");

    h.feed("PROMPTI img 4,5\n");
    h.feed("GENT 3 k=1 2\nab");
    h.feed("PROMPT 2\nok");
    check(h.count_events("prompt_ids") == 0, "PROMPTI waits behind the earlier PROMPT");
    check(h.count_events("line", "GEN 3 k=1 @2") == 0, "rewritten GENT waits behind the earlier PROMPT");

    h.unblock("slow1");
    check(h.wait_event("stdout", "PROMPT 1 5\n"), "first PROMPT reply: handle 1, 5 tokens");
    check(h.wait_event("prompt_ids", "PROMPTI img 4,5"), "PROMPTI preserves its img line");
    check(h.wait_event("line", "GEN 3 k=1 @2"), "GENT rewritten from the shared sequence (2)");
    check(h.wait_event("stdout", "PROMPT 3 2\n"), "later PROMPT takes handle 3 after GENT's sequence 2");

    h.close();
    check(h.wait_done(), "EOF ends the reader");
    const auto ev = h.snapshot();
    std::vector<std::pair<std::string, std::string>> order;
    for (const Event& e : ev) order.push_back({e.kind, e.text});
    const std::vector<std::pair<std::string, std::string>> want = {
        {"stop", ""}, {"line", "PMATCH 1 4"}, {"hold_prompt", "1"}, {"stdout", "PROMPT 1 5\n"},
        {"prompt_ids", "PROMPTI img 4,5"}, {"hold_gent", "2"}, {"line", "GEN 3 k=1 @2"},
        {"hold_prompt", "3"}, {"stdout", "PROMPT 3 2\n"}, {"ended", ""},
    };
    check(order == want, "replies and rewritten lines keep input order");
    for (const Event& e : ev) {
        if (e.kind == "hold_prompt" && e.text == "1") check(e.ids == bytes_of("slow1"), "PROMPT ids keep payload bytes");
        if (e.kind == "hold_gent" && e.text == "2") check(e.ids == bytes_of("ab"), "GENT ids keep payload bytes");
        if (e.kind == "hold_prompt" && e.text == "3") check(e.ids == bytes_of("ok"), "later PROMPT ids keep payload bytes");
    }
    std::lock_guard<std::mutex> lk(h.mu);
    check(h.encodes.size() == 3, "only the three payloads were tokenized");
    if (h.encodes.size() == 3) {
        check(h.encodes[0].payload == "slow1" && h.encodes[0].parse_special &&
                  h.encodes[0].spans.size() == 1 && h.encodes[0].spans[0].begin == 0 &&
                  h.encodes[0].spans[0].end == 2,
              "PROMPT encode gets payload, parse_special and parsed plain spans");
        check(h.encodes[1].payload == "ab" && h.encodes[1].spans.empty(), "GENT encode gets its payload");
        check(h.encodes[2].payload == "ok" && h.encodes[2].spans.empty(), "later PROMPT encode gets its payload");
    }
}

void control_lines_order_behind_gent() {
    Harness h;
    h.block("slowgent");
    Run run(h, halo::protocol::InputReader::Options{});
    h.feed("VRAM\n");
    check(h.wait_event("line", "VRAM"), "plain line before tokenization queues at once");
    h.feed("GENT 4 8\nslowgent");
    check(h.wait_started("slowgent"), "slow GENT reaches the tokenizer worker");
    h.feed("PMATCH 1 4\nBSTOP 0\nSTOP\n");
    check(h.wait_event("stop"), "STOP handled during a long GENT tokenization");
    check(h.count_events("line") == 1, "no later control line passes a pending rewritten GENT line");
    h.unblock("slowgent");
    check(h.wait_event("line", "GEN 4 @1"), "GENT rewritten after tokenization");
    h.close();
    check(h.wait_done(), "EOF ends the reader");
    const auto ev = h.snapshot();
    std::vector<std::pair<std::string, std::string>> order;
    for (const Event& e : ev) order.push_back({e.kind, e.text});
    const std::vector<std::pair<std::string, std::string>> want = {
        {"line", "VRAM"}, {"stop", ""}, {"hold_gent", "1"}, {"line", "GEN 4 @1"},
        {"line", "PMATCH 1 4"}, {"line", "BSTOP 0"}, {"ended", ""},
    };
    check(order == want, "control lines stay behind the rewritten GENT line in input order");
    std::lock_guard<std::mutex> lk(h.mu);
    check(h.encodes.size() == 1 && h.encodes[0].payload == "slowgent" && h.encodes[0].parse_special,
          "GENT tokenized once with parse_special");
}

void prompt_ids_barrier() {
    Harness h;
    Run run(h, halo::protocol::InputReader::Options{});
    h.feed("PROMPTI img 4,5\nPMATCH 1 4\n");
    h.close();
    check(h.wait_done(), "EOF ends the PROMPTI ordering test");
    const auto ev = h.snapshot();
    std::vector<std::pair<std::string, std::string>> order;
    for (const Event& e : ev) order.push_back({e.kind, e.text});
    const std::vector<std::pair<std::string, std::string>> want = {
        {"prompt_ids", "PROMPTI img 4,5"}, {"line", "PMATCH 1 4"}, {"ended", ""},
    };
    check(order == want, "a control line after PROMPTI waits for the prompt to be held");
}

void gent_forms() {
    Harness h;
    Run run(h, halo::protocol::InputReader::Options{});
    h.feed("SGENT 2 5 plain=1:2 3\nabc");
    h.feed("BGENT 1 7 2\nab");
    h.feed("GENT 4 k=v 2\nhi");
    h.close();
    check(h.wait_done(), "EOF ends the forms test");
    const auto ev = h.snapshot();
    std::vector<std::pair<std::string, std::string>> order;
    for (const Event& e : ev) order.push_back({e.kind, e.text});
    const std::vector<std::pair<std::string, std::string>> want = {
        {"hold_gent", "1"}, {"line", "SGEN 2 5 @1"}, {"hold_gent", "2"}, {"line", "BGEN 1 7 @2"},
        {"hold_gent", "3"}, {"line", "GEN 4 k=v @3"}, {"ended", ""},
    };
    check(order == want, "SGENT/BGENT/GENT drop plain= and append @seq");
    std::lock_guard<std::mutex> lk(h.mu);
    check(h.encodes.size() == 3 && h.encodes[0].spans.size() == 1 && h.encodes[0].spans[0].begin == 1 &&
              h.encodes[0].spans[0].end == 2,
          "SGENT plain span parsed");
}

void error_paths() {
    {
        Harness h;
        Run run(h, halo::protocol::InputReader::Options{});
        h.feed("PROMPT plain=a:b\n");
        h.feed("GENT 5 plain=a:b\nGEN 1 2,3\n");
        h.feed("GENT 5 4\nfail");
        h.feed("PROMPT 4\nfail");
        h.feed("GENT 5 plain=1:3,4:5 4\nfail");
        h.feed("PROMPT 10\nabc");
        h.close();
        check(h.wait_done(), "EOF ends the error test");
        const auto ev = h.snapshot();
        int header_prompt = -1, header_gent = -1, plain_after = -1, fail_line = -1, fail_prompt = -1;
        int short_prompt = -1, ended = -1;
        for (size_t i = 0; i < ev.size(); ++i) {
            const Event& e = ev[i];
            if (e.kind == "stdout" && e.text == "PROMPT ERR bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...]\n")
                header_prompt = (int) i;
            if (e.kind == "line" && e.text == "ERR_GENT bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...]")
                header_gent = (int) i;
            if (e.kind == "line" && e.text == "GEN 1 2,3") plain_after = (int) i;
            if (e.kind == "line" && e.text == "ERR_GENT tokenizer: bad piece") fail_line = (int) i;
            if (e.kind == "stdout" && e.text == "PROMPT ERR tokenizer: bad piece\n") fail_prompt = (int) i;
            if (e.kind == "stdout" && e.text == "PROMPT ERR the prompt text was cut short\n") short_prompt = (int) i;
            if (e.kind == "ended") ended = (int) i;
        }
        check(header_prompt >= 0, "bad PROMPT header reports PROMPT ERR bad header");
        check(header_gent >= 0 && plain_after > header_gent, "bad GENT header line precedes the next line");
        check(h.count_events("line", "ERR_GENT tokenizer: bad piece") == 2 && fail_line >= 0, "GENT tokenizer errors");
        check(fail_prompt >= 0, "PROMPT tokenizer error reports PROMPT ERR tokenizer");
        check(short_prompt >= 0 && ended > short_prompt, "short PROMPT payload reports before EOF ends input");
        std::lock_guard<std::mutex> lk(h.mu);
        check(h.encodes.size() == 3, "only the valid-header fail payloads reached the tokenizer");
        if (h.encodes.size() == 3) {
            check(h.encodes[2].payload == "fail" && h.encodes[2].parse_special &&
                      h.encodes[2].spans.size() == 2 && h.encodes[2].spans[0].begin == 1 &&
                      h.encodes[2].spans[0].end == 3 && h.encodes[2].spans[1].begin == 4 &&
                      h.encodes[2].spans[1].end == 5,
                  "two plain spans parsed in order");
        }
    }
    {
        Harness h;
        halo::protocol::InputReader::Options opt;
        opt.tokenizer_note = "this pack has no tokenizer tables this engine can read";
        Run run(h, opt);
        h.feed("PROMPT 2\nab");
        h.feed("GENT 3 2\ncd");
        h.feed("PROMPTI img 1,2\n");
        h.close();
        check(h.wait_done(), "EOF ends the note-error test");
        const auto ev = h.snapshot();
        std::vector<std::pair<std::string, std::string>> order;
        for (const Event& e : ev) order.push_back({e.kind, e.text});
        const std::vector<std::pair<std::string, std::string>> want = {
            {"stdout", "PROMPT ERR this pack has no tokenizer tables this engine can read\n"},
            {"line", "ERR_GENT this pack has no tokenizer tables this engine can read"},
            {"prompt_ids", "PROMPTI img 1,2"},
            {"ended", ""},
        };
        check(order == want, "missing tokenizer tables refuse PROMPT/GENT with exact text and keep PROMPTI order");
        std::lock_guard<std::mutex> lk(h.mu);
        check(h.encodes.empty(), "no tokenizer call with missing tables");
    }
    {
        Harness h;
        Run run(h, halo::protocol::InputReader::Options{});
        h.feed("GENT 2 10\nabc");
        h.close();
        check(h.wait_done(), "EOF ends the GENT short-payload test");
        const auto ev = h.snapshot();
        std::vector<std::pair<std::string, std::string>> order;
        for (const Event& e : ev) order.push_back({e.kind, e.text});
        const std::vector<std::pair<std::string, std::string>> want = {
            {"line", "ERR_GENT the prompt text was cut short"}, {"ended", ""},
        };
        check(order == want, "short GENT payload reports its line before EOF ends input");
        check(h.count_events("hold_gent") == 0, "short GENT payload never holds ids");
    }
}

void stop_and_restart_lifetime() {
    Harness h;
    h.block("slowA");
    h.block("queuedB");
    Run run(h, halo::protocol::InputReader::Options{});
    h.feed("GENT 1 5\nslowA");
    h.feed("GENT 2 7\nqueuedB");
    h.feed("STOP\n");
    check(h.wait_event("stop"), "reader parsed both GENT jobs before the stop");
    check(h.wait_started("slowA"), "first GENT is tokenizing");
    h.request_stop();
    check(!h.wait_done(80), "stop waits for the tokenizing worker before returning");
    h.unblock("slowA");
    check(h.wait_done(), "stop joins the worker after its current tokenization");
    {
        std::lock_guard<std::mutex> lk(h.mu);
        check(h.encodes.size() == 1 && h.encodes[0].payload == "slowA", "queued second job is dropped on stop");
        check(h.count_events_locked("hold_gent", "1") == 1 && h.count_events_locked("hold_gent", "2") == 0,
              "stop keeps the finished job and drops the queued one");
        check(h.find_event_locked("ended") >= 0, "stop still reports input end");
    }
    {   // a fresh reader after the stop has no shared worker state
        Harness h2;
        Run run2(h2, halo::protocol::InputReader::Options{});
        h2.feed("PROMPT 2\nab");
        h2.close();
        check(h2.wait_done(), "fresh reader after stop ends");
        const auto ev = h2.snapshot();
        std::vector<std::pair<std::string, std::string>> order;
        for (const Event& e : ev) order.push_back({e.kind, e.text});
        const std::vector<std::pair<std::string, std::string>> want = {
            {"hold_prompt", "1"}, {"stdout", "PROMPT 1 2\n"}, {"ended", ""},
        };
        check(order == want, "fresh reader assigns handle 1 and replies in order");
    }
}

}  // namespace

int main() {
    ordering_and_replies();
    control_lines_order_behind_gent();
    prompt_ids_barrier();
    gent_forms();
    error_paths();
    stop_and_restart_lifetime();
    std::printf("protocol_input_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
