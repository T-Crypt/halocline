// include/halo/core/telemetry_writer.hpp - shared lifecycle, viewer gate and sampler thread for the glass-box page.
//
// A model owns one TelemWriter.  open() maps /dev/shm/halo-telem-<HALO_TELEM_PORT>; start() runs the idle sampler
// thread; close() joins it and unmaps the page.  begin_pack() is the viewer gate: one relaxed viewer_ns load, a
// 2 s freshness test, a 10 Hz rate limit and a try-lock, shared by the progress hook and the sampler thread.  The
// model packs only after begin_pack() returns true and always calls end_pack().
#pragma once

#include "halo/core/telemetry_shm.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <utility>

namespace halo::core {

class TelemWriter {
public:
    TelemWriter() = default;
    ~TelemWriter() { close(); }
    TelemWriter(const TelemWriter&) = delete;
    TelemWriter& operator=(const TelemWriter&) = delete;

    /// Map the page for HALO_TELEM_PORT (or env_name) when the variable is set.  No thread yet.
    bool open(const char* env_name = "HALO_TELEM_PORT") {
        if (page_.load(std::memory_order_acquire) != nullptr) return true;
        const char* env = std::getenv(env_name);
        if (env == nullptr || *env == '\0') return false;
        const int port = std::atoi(env);
        if (port <= 0 || port > 65535) return false;
        const std::string path = telem_path(port);
        bool created = false;
        HaloTelemShm* page = telem_map(path.c_str(), true, &created);
        if (page == nullptr) return false;
        (void) created;
        page_.store(page, std::memory_order_release);
        return true;
    }

    /// Start the idle sampler thread: poll() now, then every 100 ms while a viewer is fresh and 1 s otherwise.
    void start(std::function<void()> poll) {
        if (page_.load(std::memory_order_acquire) == nullptr || thread_.joinable()) return;
        poll_ = std::move(poll);
        stop_.store(false, std::memory_order_relaxed);
        thread_ = std::thread([this] {
            for (;;) {
                if (stop_.load(std::memory_order_relaxed)) return;
                if (poll_) poll_();
                const HaloTelemShm* page = page_.load(std::memory_order_acquire);
                const bool fresh = page != nullptr && telem_viewer_fresh(*page, telem_now_ns());
                std::this_thread::sleep_for(std::chrono::milliseconds(fresh ? 100 : 1000));
            }
        });
    }

    void close() {
        stop_.store(true, std::memory_order_relaxed);
        if (thread_.joinable()) thread_.join();
        HaloTelemShm* page = page_.exchange(nullptr, std::memory_order_acq_rel);
        if (page == nullptr) return;
        // Wait out a pack that began before page_ went null, so unmap never races a write.
        while (busy_.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
        telem_unmap(page);
        busy_.clear(std::memory_order_release);
    }

    bool active() const { return page_.load(std::memory_order_acquire) != nullptr; }
    HaloTelemShm* page() const { return page_.load(std::memory_order_acquire); }

    /// The viewer gate.  One relaxed viewer_ns load and return false when nobody watches, or the value is stale or
    /// unchanged since the last stale check; at most 10 Hz and one pack at a time while watched.
    bool begin_pack(uint64_t& now_out) {
        HaloTelemShm* page = page_.load(std::memory_order_acquire);
        if (page == nullptr) return false;
        const uint64_t v = telem_viewer_load(page->header);
        if (v == 0) return false;
        if (v == stale_v_.load(std::memory_order_relaxed)) return false;
        const uint64_t now = telem_now_ns();
        if (now < v || now - v > kHaloTelemViewerMaxAgeNs) {
            stale_v_.store(v, std::memory_order_relaxed);
            return false;
        }
        stale_v_.store(0, std::memory_order_relaxed);
        const uint64_t last = last_pack_ns_.load(std::memory_order_relaxed);
        if (last != 0 && now - last < 100000000ull) return false;
        if (busy_.test_and_set(std::memory_order_acquire)) return false;
        if (page_.load(std::memory_order_acquire) != page) {   // closed while we waited for the gate
            busy_.clear(std::memory_order_release);
            return false;
        }
        now_out = now;
        return true;
    }

    void end_pack(uint64_t now) {
        last_pack_ns_.store(now, std::memory_order_relaxed);
        busy_.clear(std::memory_order_release);
    }

    void abort_pack() { busy_.clear(std::memory_order_release); }

private:
    std::atomic<HaloTelemShm*> page_{nullptr};
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> stale_v_{0};
    std::atomic<uint64_t> last_pack_ns_{0};
    std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
    std::function<void()> poll_;
};

}  // namespace halo::core
