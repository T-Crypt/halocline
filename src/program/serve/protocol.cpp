// src/program/serve/protocol.cpp - protocol operations for the persistent engine.
#include "halo/protocol.hpp"
#include "state.hpp"

namespace halo::protocol {

// One tokenizer worker owns text_tokenizer.encode, so stdin framing (and STOP/BYIELD/BSTOP/PMATCH/PFREE lines) keeps
// running while a prompt tokenizes. Jobs are FIFO; lines that enter `in_lines` get an input-order sequence and are
// released only when every earlier line is ready, so a rewritten GENT line never passes a control line read after it.
struct InputReader::Impl {
    enum class Kind { prompt, prompt_ids, gent };
    struct Job {
        Kind kind = Kind::prompt;
        uint64_t line_seq = 0;
        bool barrier = false;  // no in_lines line, but later lines wait for this job's state change/reply
        std::string line;      // PROMPTI: the whole input line
        std::string head;      // GENT/SGENT/BGENT: the rewritten line's prefix
        std::string payload;
        std::vector<halo::program::Tokenizer::Span> spans;
        std::string error;     // immediate "ERR_GENT ..." result (header, note, cut payload)
        size_t bytes = 0;
    };

    Callbacks cb;
    Options opt;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> jobs;
    size_t queued_job_bytes = 0;
    bool worker_stop = false;
    bool closing = false;
    std::thread worker;
    struct PendingLine {
        bool has_line = false;
        std::string line;
    };
    std::map<uint64_t, PendingLine> pending_lines;
    size_t pending_line_bytes = 0;
    uint64_t next_line_seq = 0;

    Impl(Callbacks cb_, Options opt_) : cb(std::move(cb_)), opt(std::move(opt_)) {}
    ~Impl() { abort_worker(); }

    bool stopping() const { return cb.stop_requested && cb.stop_requested(); }

    void abort_locked() {
        worker_stop = true;
        jobs.clear();
        queued_job_bytes = 0;
    }

    void abort_worker() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            abort_locked();
            cv.notify_all();
        }
        worker.join();
    }

    bool enqueue_job(Job&& job, bool& aborted) {
        std::unique_lock<std::mutex> lk(mu);
        const auto space = [&] {
            if (jobs.size() >= opt.max_jobs) return false;
            return queued_job_bytes == 0 || queued_job_bytes + job.bytes <= opt.max_job_bytes;
        };
        cv.wait(lk, [&] { return worker_stop || stopping() || space(); });
        if (worker_stop || stopping()) {
            aborted = true;
            return false;
        }
        queued_job_bytes += job.bytes;
        jobs.push_back(std::move(job));
        cv.notify_all();
        return true;
    }

    void deliver(uint64_t seq, std::string line, bool has_line) {
        std::unique_lock<std::mutex> lk(mu);
        const auto room = [&] {
            if (!has_line) return true;
            if (pending_lines.size() >= opt.max_ordered_lines) return false;
            return pending_line_bytes == 0 || pending_line_bytes + line.size() <= opt.max_ordered_bytes;
        };
        while (seq != next_line_seq) {
            if (worker_stop || stopping()) return;
            if (room()) break;
            cv.wait(lk, [&] { return seq == next_line_seq || worker_stop || stopping() || room(); });
        }
        if (seq != next_line_seq) {
            if (worker_stop || stopping()) return;
            pending_line_bytes += has_line ? line.size() : 0;
            pending_lines.emplace(seq, PendingLine{has_line, has_line ? std::move(line) : std::string{}});
            return;
        }
        if (has_line && cb.queue_line) cb.queue_line(seq, std::move(line));
        ++next_line_seq;
        for (;;) {
            const auto it = pending_lines.find(next_line_seq);
            if (it == pending_lines.end()) break;
            const size_t n = it->second.line.size();
            const bool has = it->second.has_line;
            std::string next = std::move(it->second.line);
            pending_lines.erase(it);
            pending_line_bytes -= n;
            if (has && cb.queue_line) cb.queue_line(next_line_seq, std::move(next));
            ++next_line_seq;
        }
        cv.notify_all();
    }

    void deliver_line(uint64_t seq, std::string line) { deliver(seq, std::move(line), true); }
    void release_order(uint64_t seq) { deliver(seq, {}, false); }

    void process_job(Job& job) {
        if (job.kind == Kind::prompt_ids) {
            if (cb.prompt_ids) cb.prompt_ids(job.line);
            if (job.barrier) release_order(job.line_seq);
            return;
        }
        std::string out;
        if (!job.error.empty()) {
            out = std::move(job.error);
        } else {
            std::vector<int32_t> tids;
            std::string terr;
            if (!cb.encode(job.payload, true, job.spans, tids, terr)) {
                out = "ERR_GENT tokenizer: " + terr;
            } else if (job.kind == Kind::prompt) {
                const size_t n = tids.size();
                const uint64_t handle = cb.hold_prompt(std::move(tids));
                if (cb.write_stdout)
                    cb.write_stdout("PROMPT " + std::to_string((unsigned long long) handle) + " " +
                                    std::to_string(n) + "\n");
                return;
            } else {
                const uint64_t seq = cb.hold_gent(std::move(tids));
                out = job.head + " @" + std::to_string((unsigned long long) seq);
            }
        }
        if (job.kind == Kind::prompt) {
            const std::string msg = out.rfind("ERR_GENT ", 0) == 0 ? out.substr(9) : out;
            if (cb.write_stdout) cb.write_stdout("PROMPT ERR " + msg + "\n");
            if (job.barrier) release_order(job.line_seq);
        } else {
            deliver_line(job.line_seq, std::move(out));
        }
    }

    void worker_loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return worker_stop || closing || !jobs.empty(); });
                if (worker_stop) break;
                if (jobs.empty()) break;   // closing and drained
                job = std::move(jobs.front());
                jobs.pop_front();
                queued_job_bytes -= job.bytes;
                cv.notify_all();
            }
            process_job(job);
            if (stopping()) {
                std::lock_guard<std::mutex> lk(mu);
                abort_locked();
                cv.notify_all();
                break;
            }
        }
    }

    void finish_worker(bool abort) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (abort) abort_locked();
            else closing = true;
            cv.notify_all();
        }
        if (worker.joinable()) worker.join();
    }

    void run() {
        worker = std::thread([this] { worker_loop(); });
        bool hard_stop = false;
        bool aborted = false;
        std::string buf;
        std::string line;
        char chunk[4096];
        uint64_t next_seq = 0;

        const auto read_chunk = [&]() -> std::ptrdiff_t {
            const std::ptrdiff_t n = cb.read_some(chunk, sizeof chunk);
            if (n == -2) hard_stop = true;
            return n;
        };
        const auto getline_fd = [&](std::string& out) -> bool {
            for (;;) {
                const size_t nlpos = buf.find('\n');
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    return true;
                }
                const std::ptrdiff_t n = read_chunk();
                if (n == -2) return false;
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    return true;
                }
                buf.append(chunk, (size_t) n);
            }
        };
        const auto read_exact = [&](size_t n, std::string& out) -> bool {
            while (buf.size() < n) {
                const std::ptrdiff_t got = read_chunk();
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) return false;
                buf.append(chunk, (size_t) got);
            }
            out.assign(buf, 0, n);
            buf.erase(0, n);
            return true;
        };

        while (getline_fd(line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "STOP") {
                if (cb.stop) cb.stop(next_seq);
                continue;
            }
            if (line.rfind("PROMPTI", 0) == 0) {
                Job job;
                job.kind = Kind::prompt_ids;
                job.line_seq = next_seq++;
                job.barrier = true;
                job.line = std::move(line);
                job.bytes = job.line.size();
                if (!enqueue_job(std::move(job), aborted)) break;
                continue;
            }
            if (line.rfind("GENT ", 0) == 0 || line.rfind("SGENT ", 0) == 0 || line.rfind("BGENT ", 0) == 0 ||
                line.rfind("PROMPT ", 0) == 0) {
                // PROMPT <nbytes> [plain=a:b,...] + text answers PROMPT <handle> <n> (or PROMPT ERR <why>).
                // GENT/SGENT/BGENT <...> <max_new> [k=v ...] <nbytes> [plain=a:b,...] + text rewrites to
                // GEN/SGEN/BGEN with "@<seq>" where the ids would be. False below: the input ended inside the payload.
                const bool prompt = line.rfind("PROMPT ", 0) == 0;
                Job job;
                job.kind = prompt ? Kind::prompt : Kind::gent;
                if (!prompt) job.line_seq = next_seq++;
                bool framed = true;
                std::vector<std::string> tk;
                {
                    std::istringstream is(line);
                    for (std::string w; is >> w;) tk.push_back(w);
                }
                const size_t lead = tk[0] == "PROMPT" ? 1 : tk[0] == "GENT" ? 2 : 3;
                std::string head = tk[0] == "PROMPT" ? tk[0] : tk[0].substr(0, tk[0].size() - 1);
                long long nbytes = -1;
                std::string plain_text;
                for (size_t i = 1; i < tk.size(); ++i) {
                    if (i < lead) head += " " + tk[i];
                    else if (tk[i].rfind("plain=", 0) == 0) plain_text = tk[i].substr(6);
                    else if (tk[i].find('=') != std::string::npos) head += " " + tk[i];
                    else if (nbytes < 0) nbytes = std::atoll(tk[i].c_str());
                }
                if (!prompt) job.head = std::move(head);
                if (tk.size() < lead || nbytes < 0 || nbytes > (1LL << 31)) {
                    job.error = "ERR_GENT bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...]";
                } else {
                    std::string payload;
                    if (!read_exact((size_t) nbytes, payload)) {
                        job.error = "ERR_GENT the prompt text was cut short";
                        framed = false;
                    } else if (!opt.tokenizer_note.empty()) {
                        job.error = "ERR_GENT " + opt.tokenizer_note;
                    } else {
                        std::vector<halo::program::Tokenizer::Span> spans;
                        for (size_t p = 0; p < plain_text.size();) {
                            char* e1 = nullptr;
                            const unsigned long long a = std::strtoull(plain_text.c_str() + p, &e1, 10);
                            if (*e1 != ':') break;
                            char* e2 = nullptr;
                            const unsigned long long b = std::strtoull(e1 + 1, &e2, 10);
                            spans.push_back({(size_t) a, (size_t) b});
                            p = (size_t) (e2 - plain_text.c_str());
                            if (p < plain_text.size() && plain_text[p] == ',') ++p;
                        }
                        job.payload = std::move(payload);
                        job.spans = std::move(spans);
                    }
                }
                if (prompt && !job.error.empty()) {
                    job.line_seq = next_seq++;
                    job.barrier = true;
                }
                job.bytes = job.payload.size() + job.line.size() + job.head.size() + job.error.size();
                if (!enqueue_job(std::move(job), aborted)) break;
                if (!framed) break;
                continue;
            }
            const uint64_t seq = next_seq++;
            deliver_line(seq, std::move(line));
            if (stopping()) {
                aborted = true;
                break;
            }
        }
        const bool stop_now = hard_stop || aborted || stopping();
        finish_worker(stop_now);
        if (stop_now || stopping()) {
            std::lock_guard<std::mutex> lk(mu);
            pending_lines.clear();
            pending_line_bytes = 0;
        }
        if (cb.input_ended) cb.input_ended();
    }
};

InputReader::InputReader(Callbacks cb, Options opt)
    : impl_(std::make_unique<Impl>(std::move(cb), std::move(opt))) {}
InputReader::~InputReader() = default;
void InputReader::run() { impl_->run(); }

}  // namespace halo::protocol

namespace halo::program::serve {

// ---- what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard
};
MemSample mem_sample() {
    const halo::platform::ProcessMemory p = halo::platform::process_memory();
    MemSample m;
    m.faults = p.faults;
    m.rss_mib = p.rss_mib;
    m.avail_mib = p.avail_mib;
    m.commit_mib = p.commit_mib;
    return m;
}

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in
std::string stage_text() {
    const halo::core::Progress& p = halo::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

// the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): many threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    const halo::platform::ThreadWaits w = halo::platform::threads_in_disk_wait();
    if (w.threads == 0) return;
    std::string list;
    for (const auto& [name, n] : w.where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", w.waiting, w.threads, list.c_str(),
                 w.waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (--ple-io ram), or a drive too slow for the reads asked of it" : "");
}

void stall_report(std::FILE* f, uint64_t layers_during) {
    halo::core::Progress& p = halo::core::progress();
    std::fprintf(f, "halo serve: error: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", HALO_VERSION, stage_text().c_str(),
                 (long long) ((halo::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = halo::core::diag_pool_fn().load()) fn(f);
        if (auto fn = halo::core::diag_verify_fn().load()) fn(f);
        disk_wait_threads(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
        );
        std::fflush(f);
    }
}

void Runtime::report_conversations(long long restored, double restored_ms) {
    if (!conversations) return;
    halo::protocol::emit_text(halo::protocol::conversation_line(conversations->size(), conversations->bytes(),
                                                                    conversations->evictions(), restored, restored_ms));
}

bool Runtime::next_line(std::string& out) {
    std::unique_lock<std::mutex> lk(in_mu);
    in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
    return pop_line(out);
}

// the same, waiting at most `ms`: 1 a line, 0 none came, -1 the input ended
int Runtime::next_line_within(std::string& out, int ms) {
    std::unique_lock<std::mutex> lk(in_mu);
    if (!in_cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return !in_lines.empty() || in_eof; }))
        return 0;
    return pop_line(out) ? 1 : -1;
}

bool Runtime::pop_line(std::string& out) {
    if (in_lines.empty()) return false;
    InputLine item = std::move(in_lines.front());
    in_lines.pop_front();
    current_seq.store(item.seq);
    out = std::move(item.text);
    return true;
}

bool Runtime::stopped() const {
    return stdin_lost.load() || current_seq.load() < stop_before.load();
}

bool Runtime::halted() {
    if (stopped()) return true;
    if (halo::platform::ram_guard_level() != halo::platform::RamLevel::Critical) return false;
    ram_stop.store(true);
    return true;
}

bool Runtime::try_next_line(std::string& out) {
    std::lock_guard<std::mutex> lk(in_mu);
    return pop_line(out);
}

int Runtime::init_protocol() {

    text_tokenizer_note = "this pack has no tokenizer tables this engine can read";
    {
        std::vector<uint8_t> tj_raw;
        std::string terr;
        const auto trange = model_file.range("tokenizer/tekken.json");
        if (!trange.empty() && halo::core::read_range(trange, tj_raw, terr)) {
            text_tokenizer.set_pretokenize(pre_.split);
            if (text_tokenizer.load_tekken(std::string_view((const char*) tj_raw.data(), tj_raw.size()), terr))
                text_tokenizer_note.clear();
            else
                text_tokenizer_note = terr;
        }
    }
    if (!text_tokenizer.loaded()) {
        std::vector<uint8_t> vj, mj, tj, cj;
        std::string terr;
        if (halo::core::read_range(model_file.range("tokenizer/vocab.json"), vj, terr) &&
            halo::core::read_range(model_file.range("tokenizer/merges.txt"), mj, terr) &&
            halo::core::read_range(model_file.range("tokenizer/token_type.json"), tj, terr) &&
            halo::core::read_range(model_file.range("tokenizer/tokenizer.json"), cj, terr) &&
            std::string_view((const char*) cj.data(), cj.size()).find("\"pre\": \"" + std::string(pre_.name) + "\"") != std::string_view::npos) {
            text_tokenizer.set_pretokenize(pre_.split);
            if (text_tokenizer.load(std::string_view((const char*) vj.data(), vj.size()),
                                    std::string_view((const char*) mj.data(), mj.size()),
                                    std::string_view((const char*) tj.data(), tj.size()), terr))
                text_tokenizer_note.clear();
            else
                text_tokenizer_note = terr;
        }
    }

    gent_seq = 0;
    stop_before.store(0);
    current_seq.store(0);
    stdin_lost.store(false);   // set once at EOF: the peer is gone, so no request keeps running

    in_eof = false;
    // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
    // away, or pressed Esc): the cutoff is checked between prompt chunks and between verify windows.
    reader_stop_.store(false);
    reader_ = std::thread([this] {
        // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for
        // stdin's lock, which getline holds while it waits for input - an engine ending on an error (every
        // std::exit) would hang in exit(), and the server would wait for it forever
        halo::protocol::InputReader::Callbacks cb;
        // the next bytes of stdin, waited for in slices so that the runtime's end stops this thread before its state
        // goes; -2 when it has
        cb.read_some = [this](char* dst, size_t n) -> std::ptrdiff_t {
            while (!halo::platform::pipe_wait_readable(0, 100))
                if (reader_stop_.load()) return -2;
            return (std::ptrdiff_t) halo::platform::pipe_read(0, dst, n);
        };
        cb.stop_requested = [this] { return reader_stop_.load(); };
        cb.stop = [this](uint64_t before) { stop_before.store(before); };
        cb.encode = [this](std::string_view payload, bool parse_special,
                           const std::vector<halo::program::Tokenizer::Span>& spans, std::vector<int32_t>& ids,
                           std::string& terr) {
            return text_tokenizer.encode(payload, parse_special, spans, ids, terr);
        };
        cb.hold_prompt = [this](std::vector<int32_t>&& ids) -> uint64_t {
            return hold_prompt(HeldPrompt{std::move(ids), false});
        };
        cb.hold_gent = [this](std::vector<int32_t>&& ids) -> uint64_t {
            std::lock_guard<std::mutex> lk(gent_mu);
            const uint64_t seq = ++gent_seq;
            gent_ids[seq] = std::move(ids);
            while (gent_ids.size() > 8) gent_ids.erase(gent_ids.begin());   // a request that never claimed its ids
            return seq;
        };
        cb.prompt_ids = [this](const std::string& line) { take_prompt_ids(line); };
        cb.write_stdout = [](const std::string& line) { halo::protocol::emit_text(line); };
        cb.queue_line = [this](uint64_t seq, std::string&& line) {
            std::lock_guard<std::mutex> lk(in_mu);
            in_lines.push_back(InputLine{seq, std::move(line)});
            in_cv.notify_one();
        };
        cb.input_ended = [this] {
            stdin_lost.store(true);
            std::lock_guard<std::mutex> lk(in_mu);
            in_eof = true;
            in_cv.notify_one();
        };
        halo::protocol::InputReader::Options opt;
        opt.tokenizer_note = text_tokenizer_note;
        halo::protocol::InputReader reader(std::move(cb), std::move(opt));
        reader.run();
    });

    // a request also stops when the RAM guard judges the RAM critical; `ram_stop` keeps that it did, so the request
    // ends on an error instead of a cancel
    ram_stop.store(false);

    after_input_start();
    {
        // what is left once everything is allocated: a GPU filled to the brim may not fail but page, and a page-in
        // while the verify graph spins on a host flag stalls the request for good
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const int64_t free_mib = (int64_t) (free_b >> 20);
        if (free_mib >= vram_floor_mib()) {
            halo::log::info("halo serve", "%lld MiB of VRAM free with everything loaded", (long long) free_mib);
        } else {
            halo::log::warn("halo", "only %lld MiB of VRAM free, requests may stall; close other "
                                 "programs that use the GPU", (long long) free_mib);
        }
    }
    return 0;
}

int Runtime::announce() {
    print_info();
    {
        std::string ends;
        for (const int64_t id : o.eos_ids) ends += (ends.empty() ? "" : ",") + std::to_string((long long) id);
        std::printf("INFO eos_ids=%s\n", ends.c_str());
    }
    if (text_tokenizer_note.empty()) std::printf("INFO text_prompt=1\n");
    if (!o.lossy.empty()) {   // the flags that change the output, for a client that labels what it measures
        std::string flags;
        for (const auto& f : o.lossy) flags += (flags.empty() ? "" : ",") + f.flag;
        std::printf("INFO lossy=%s\n", flags.c_str());
    }
    // a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on a flag nobody
    // will raise - end the engine with where it was, so the server starts it again instead of the GPU spinning
    // forever.  Before it does, it reports what every part was doing (stall_report), so one occurrence says where
    // the wait is.
    {
        const int limit = 60;   // one step (a prompt layer, a verify window) takes seconds
        if (limit > 0)
            std::thread([limit] {
                halo::core::Progress& p = halo::core::progress();
                uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = p.beats.load();
                    if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    halo::log::error("halo serve", "no progress for %d s during a request (%s) - stopping "
                                         "the engine so the server starts it again",
                                 limit, stage_text().c_str());
                    stall_report(halo::log::stream(), p.ticks.load() - ticks_at);
                    halo::core::release_gpu_waits(halo::log::stream());   // no spin kernel outlives the process
                    std::abort();
                }
            }).detach();
    }
    return 0;
}

}  // namespace halo::program::serve
