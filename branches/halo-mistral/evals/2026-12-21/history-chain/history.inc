    void profile_history(const int32_t* tokens, int count, bool batched) {
        const auto require = [](bool ok, int line) {
            if (!ok) {
                std::fprintf(stderr, "history failed at %d\n", line);
                std::exit(3);
            }
        };
        const auto check = [](cudaError_t e) {
            if (e != cudaSuccess) {
                std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
                std::exit(4);
            }
        };
        std::fprintf(stderr, "prefill=%d batched=%d window=%d\n", count, int(batched), int(max_window()));
        require(batched && count == 32 && kMtpHistoryTile == 8 && max_window() == 4, __LINE__);
        std::vector<uint16_t> kv(2 * max_ctx_ * kSparseHeadDim), ik(max_ctx_ * kIdxDim);
        std::vector<uint16_t> ref_kv, ref_ik;
        std::vector<float> tail(kH), ref_tail(kH);
        const auto update = [&](bool tile, int n) {
            tail_cell_ = -1;
            require(tile ? update_mtp_history_batched(tokens, 0, n) : update_mtp_history(tokens, 0, n), __LINE__);
            require(tail_cell_ == n - 1, __LINE__);
        };
        for (int n : {2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17, 32}) {
            for (bool tile : {false, true}) {
                check(cudaMemsetAsync(mtp_kv_cache_, 0xa5, kv.size() * 2, stream_));
                check(cudaMemsetAsync(mtp_ik_cache_, 0xa5, ik.size() * 2, stream_));
                update(tile, n);
                check(cudaMemcpyAsync(kv.data(), mtp_kv_cache_, kv.size() * 2, cudaMemcpyDeviceToHost, stream_));
                check(cudaMemcpyAsync(ik.data(), mtp_ik_cache_, ik.size() * 2, cudaMemcpyDeviceToHost, stream_));
                check(cudaMemcpyAsync(tail.data(), tail_, kH * 4, cudaMemcpyDeviceToHost, stream_));
                check(cudaMemcpyAsync(ref_tail.data(), hid_ + (n - 1) * kH, kH * 4, cudaMemcpyDeviceToHost, stream_));
                check(cudaStreamSynchronize(stream_));
                require(!std::memcmp(tail.data(), ref_tail.data(), kH * 4), __LINE__);
                const auto validate = [&](const uint16_t* p, int width) {
                    for (int i = 0; i < n - 1; ++i)
                        require(std::any_of(p + i * width, p + (i + 1) * width, [](uint16_t v) { return v != 0xa5a5; }), __LINE__);
                    require(std::all_of(p + (n - 1) * width, p + max_ctx_ * width, [](uint16_t v) { return v == 0xa5a5; }), __LINE__);
                };
                validate(kv.data(), kSparseHeadDim);
                validate(kv.data() + max_ctx_ * kSparseHeadDim, kSparseHeadDim);
                validate(ik.data(), kIdxDim);
                if (!tile) {
                    ref_kv = kv;
                    ref_ik = ik;
                } else {
                    const auto differences = [](const auto& a, const auto& b) {
                        int diff = 0;
                        for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
                        return diff;
                    };
                    std::fprintf(stderr, "parity %d kv %d ik %d\n", n - 1, differences(kv, ref_kv), differences(ik, ref_ik));
                }
            }
        }
        cudaEvent_t a, b;
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
        for (int n : {2, 9, 10, 32}) {
            for (int round = 0; round < 5; ++round) {
                for (int mode : {0, 1, 1, 0}) {
                    const int reps = 512 / (n - 1);
                    for (int i = 0; i < 4; ++i) update(mode, n);
                    check(cudaEventRecord(a, stream_));
                    for (int i = 0; i < reps; ++i) update(mode, n);
                    check(cudaEventRecord(b, stream_));
                    check(cudaEventSynchronize(b));
                    float ms = 0;
                    check(cudaEventElapsedTime(&ms, a, b));
                    require(std::isfinite(ms) && ms > 0, __LINE__);
                    std::fprintf(stderr, "sample %d %d %d %d %.6f\n", n - 1, round, mode, reps, 1000.0 * ms / reps);
                }
            }
        }
        check(cudaEventDestroy(a));
        check(cudaEventDestroy(b));
        std::fprintf(stderr, "history complete\n");
        std::exit(0);
    }
