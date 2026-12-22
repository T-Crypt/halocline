// tests/program/ppl_gate_test.cpp - the quality gate over a small base file: its shape checks, and the row of a chunk it reads.
// Run plain it reads a llama.cpp base ("_logits_", scored from n_ctx/2); with the argument `depth` it reads a depth base
// ("_logitsF", scored from kDepthFirst). PplGate is one per process, so the plain run starts the depth run as a child.
#include "halo/platform/system.hpp"
#include "halo/program/ppl_gate.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using halo::program::PplGate;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

// Odd vocabulary, so a row carries its padding. Each row's log-probs are a normalized ramp that depends on the chunk and the row.
constexpr int kCtx = 8, kVocab = 7, kChunks = 2, kDepthFirst = 3;   // != kCtx / 2, so a reader that assumes the middle fails
static int g_first = kCtx / 2;   // the scored window's start of the base this run writes

static float base_lp(int chunk, int row, int i) {
    double sum = 0.0;
    for (int j = 0; j < kVocab; ++j) sum += std::exp(-0.5 * j);
    return (float) (-0.5 * ((i + chunk + row) % kVocab) - std::log(sum));
}

static void write_base(const std::string& path, bool depth) {
    std::ofstream f(path, std::ios::binary);
    f.write(depth ? "_logitsF" : "_logits_", 8);
    const uint32_t ctx = kCtx;
    const int32_t v = kVocab, c = kChunks, first = g_first;
    f.write((const char*) &ctx, 4);
    f.write((const char*) &v, 4);
    f.write((const char*) &c, 4);
    if (depth) f.write((const char*) &first, 4);
    const int kRows = kCtx - 1 - g_first;
    for (int k = 0; k < kChunks; ++k)
        for (int i = 0; i < kCtx; ++i) {
            const int32_t t = (k * 3 + i) % kVocab;
            f.write((const char*) &t, 4);
        }
    const float scale = 0.001f, lo = -20.0f;
    for (int k = 0; k < kChunks; ++k)
        for (int r = 0; r < kRows; ++r) {
            f.write((const char*) &scale, 4);
            f.write((const char*) &lo, 4);
            for (int i = 0; i < kVocab + 1; ++i) {
                const uint16_t q = i < kVocab ? (uint16_t) std::lround((base_lp(k, r, i) - lo) / scale) : 0;
                f.write((const char*) &q, 2);
            }
        }
}

// Score rows with a large top_k while another thread prints T lines to stdout: every line must stay whole.
constexpr int kSplitVocab = 512, kSplitTopK = 200, kSplitRows = 120;

static int run_split_child() {
    PplGate& g = PplGate::get();
    std::string err;
    const std::vector<int64_t> sp = {1}, sc((size_t) kSplitRows, 2);
    if (!g.begin_score(sp.data(), 1, sc.data(), kSplitRows, kSplitVocab, kSplitTopK, err)) return 1;
    std::atomic<bool> stop{false};
    std::thread noise([&] {
        int i = 0;
        while (!stop.load()) {
            std::printf("T %d\n", i++ % 1000);
            if ((i & 63) == 0) std::fflush(stdout);
        }
    });
    std::vector<float> lg((size_t) kSplitVocab);
    bool ok = true;
    for (int pos = 0; pos < kSplitRows && ok; ++pos) {
        for (int i = 0; i < kSplitVocab; ++i)
            lg[(size_t) i] = 0.001f * (float) ((i * 7 + pos * 13) % kSplitVocab);
        ok = g.score(pos, std::vector<float>(lg), err);
    }
    ok = g.finish(err) && ok;
    stop.store(true);
    noise.join();
    std::fflush(stdout);
    return ok ? 0 : 1;
}

static void check_split(const std::string& out_path) {
    const int kTopK = kSplitTopK, kRows = kSplitRows;
    std::ifstream in(out_path);
    std::string line;
    std::vector<int> seen((size_t) kRows, 0);
    int bad = 0, rows = 0, tlines = 0;
    while (std::getline(in, line)) {
        if (line.rfind("T ", 0) == 0) {
            const std::string n = line.substr(2);
            if (n.empty() || n.find_first_not_of("0123456789") != std::string::npos) ++bad;
            ++tlines;
            continue;
        }
        std::istringstream ss(line);
        std::vector<std::string> tok;
        for (std::string x; ss >> x;) tok.push_back(x);
        bool ok = !tok.empty() && tok[0] == "S";
        if (ok && tok.size() != (size_t) (4 + kTopK)) ok = false;
        if (ok) {
            char* end = nullptr;
            const long pos = std::strtol(tok[1].c_str(), &end, 10);
            ok = end != tok[1].c_str() && *end == '\0' && pos >= 0 && pos < kRows;
            if (ok) {
                ++seen[(size_t) pos];
                if (tok[2].find_first_not_of("0123456789") != std::string::npos) ok = false;
                std::strtod(tok[3].c_str(), &end);
                if (end == tok[3].c_str() || *end != '\0' || !std::isfinite(std::strtod(tok[3].c_str(), nullptr))) ok = false;
                for (int k = 4; ok && k < (int) tok.size(); ++k) {
                    const std::string& fld = tok[(size_t) k];
                    const size_t colon = fld.find(':');
                    if (colon == std::string::npos || colon == 0 || colon + 1 == fld.size() ||
                        fld.substr(0, colon).find_first_not_of("0123456789") != std::string::npos ||
                        fld.find_first_not_of("0123456789.-", colon + 1) != std::string::npos)
                        ok = false;
                }
            }
        }
        if (!ok) ++bad;
        else ++rows;
    }
    for (int p = 0; p < kRows; ++p) if (seen[(size_t) p] != 1) ++bad;
    CHECK(bad == 0);
    CHECK(rows == kRows);
    CHECK(tlines > 0);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "split") return run_split_child();
    const bool depth = argc > 1 && std::string(argv[1]) == "depth";
    if (depth) g_first = kDepthFirst;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("halo-ppl-gate-" + std::string(depth ? "depth-" : "") + std::to_string((long long) halo::platform::process_id()));
    std::filesystem::create_directories(dir);
    const std::string base = (dir / "base.kld").string(), out = (dir / "rows.tsv").string();
    write_base(base, depth);
    PplGate::configure(base, out);
    PplGate& g = PplGate::get();
    CHECK(g.available());
    CHECK(g.first() == g_first);
    CHECK(g.end() == kCtx - 1);

    std::vector<int64_t> prompt;
    for (int i = 0; i <= g_first; ++i) prompt.push_back((3 + i) % kVocab);   // chunk 1's tokens before the scored window
    std::string err;
    CHECK(!g.begin(1, prompt.data(), (int64_t) prompt.size(), kVocab + 1, err));          // another vocabulary
    CHECK(!g.begin(kChunks, prompt.data(), (int64_t) prompt.size(), kVocab, err));        // no such chunk
    CHECK(!g.begin(1, prompt.data(), (int64_t) prompt.size() - 1, kVocab, err));          // a short prompt
    CHECK(!g.begin(0, prompt.data(), (int64_t) prompt.size(), kVocab, err));              // another chunk's tokens
    CHECK(g.begin(1, prompt.data(), (int64_t) prompt.size(), kVocab, err));
    CHECK(g.token(kCtx - 1) == (3 + kCtx - 1) % kVocab);

    // The base's own row scores nothing; the row before it, read in its place, scores more.
    std::vector<float> own(kVocab), other(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        own[(size_t) i] = base_lp(1, 2, i);
        other[(size_t) i] = base_lp(1, 1, i);
    }
    CHECK(g.score(g.first() + 2, std::vector<float>(own), err));
    CHECK(g.score(g.first() + 2, std::vector<float>(other), err));
    CHECK(g.finish(err));

    std::ifstream rows(out);
    std::string line;
    std::vector<std::vector<std::string>> got;
    while (std::getline(rows, line)) {
        std::istringstream in(line);
        std::vector<std::string> c;
        for (std::string x; std::getline(in, x, '\t');) c.push_back(x);
        got.push_back(c);
    }
    CHECK(got.size() == 2);
    if (got.size() == 2) {
        CHECK(got[0][0] == "1");
        CHECK(got[0][1] == std::to_string(g_first + 2));
        CHECK(std::atof(got[0][4].c_str()) > 0.0);
        const double same = std::atof(got[0][5].c_str()), moved = std::atof(got[1][5].c_str());
        CHECK(std::fabs(same) < 2e-2);
        CHECK(moved > same + 0.01);
        CHECK(got[0][6] == "1");
    }
    // Score mode needs no base file: prompt ids come first, the continuation ids are scored after them.
    const std::vector<int64_t> sp = {1, 0}, sc = {2, 3};
    CHECK(g.begin_score(sp.data(), (int64_t) sp.size(), sc.data(), (int64_t) sc.size(), kVocab, 2, err));
    CHECK(g.first() == 1 && g.end() == 3);
    CHECK(g.token(0) == 1 && g.token(3) == 3);
    std::vector<float> slg(kVocab, 0.0f);
    CHECK(g.score(g.first(), std::vector<float>(slg), err));
    CHECK(g.finish(err));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (!depth) {   // the same checks over a depth base, in a process of its own
        const int rc = std::system(("\"" + std::string(argv[0]) + "\" depth").c_str());
        CHECK(rc == 0);
        const auto split = std::filesystem::temp_directory_path() /
                           ("halo-ppl-split-" + std::to_string((long long) halo::platform::process_id()) + ".txt");
        const int src = std::system(("\"" + std::string(argv[0]) + "\" split > \"" + split.string() + "\"").c_str());
        CHECK(src == 0);
        check_split(split.string());
        std::filesystem::remove_all(split, ec);
    }
    if (g_fail == 0) std::printf("ppl_gate_test%s OK\n", depth ? " (depth base)" : "");
    return g_fail == 0 ? 0 : 1;
}
