#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <semaphore>
#include <thread>

namespace halo::models::mistral5 {

template <size_t Bytes>
class ExpertStage {
    static_assert(Bytes > 0 && Bytes % 2 == 0);
    static constexpr size_t half = Bytes / 2;
    std::binary_semaphore start_{0}, done_{0};
    const uint8_t* src_ = nullptr;
    uint8_t* dst_ = nullptr;
    std::jthread worker_{[this](std::stop_token stop) {
        for (;;) {
            start_.acquire();
            if (stop.stop_requested()) return;
            std::memcpy(dst_, src_, half);
            done_.release();
        }
    }};

public:
    ~ExpertStage() {
        worker_.request_stop();
        start_.release();
    }

    template <typename Send>
    bool upload(uint8_t* buffer, const uint8_t* source, Send send) {
        src_ = source + half;
        dst_ = buffer + half;
        start_.release();
        std::memcpy(buffer, source, half);
        const bool first = send(0, half);
        // Even a failed submission must retire the worker before the caller can reuse this slot.
        done_.acquire();
        return first && send(half, half);
    }
};

}  // namespace halo::models::mistral5
