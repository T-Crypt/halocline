    struct HistoryProbe {
        static constexpr int width[7] = {2 * kH, kH, kH, 256, 256, kIdxDim, kIdxDim};
        std::vector<float> data[7];
        std::vector<int> calls;
        int next = 0;
    };
    HistoryProbe* probe_ = nullptr;

    static void checked(cudaError_t e) {
        if (e == cudaSuccess) return;
        std::fprintf(stderr, "history CUDA error: %s\n", cudaGetErrorString(e));
        std::exit(4);
    }
    static void require_history(bool ok, int line) {
        if (ok) return;
        std::fprintf(stderr, "history check failed at line %d\n", line);
        std::exit(3);
    }
    void record_history(int cell, int rows, bool tile) {
        if (!probe_) return;
        const float* src[] = {tile ? mtp_hist_cat_ : mtp_cat_, tile ? mtp_hist_x_ : mtp_x_,
                              tile ? mtp_hist_normed_ : mtp_normed_, tile ? mtp_hist_k_ : mtp_k_,
                              tile ? mtp_hist_v_ : mtp_v_, tile ? mtp_hist_ikraw_ : mtp_idx_kraw_,
                              tile ? mtp_hist_ik_ : mtp_idx_k_};
        require_history(cell == probe_->next && rows > 0 && cell + rows <= 31, __LINE__);
        require_history(tile || rows == 1, __LINE__);
        probe_->next += rows;
        probe_->calls.push_back(rows);
        for (int i = 0; i < 7; ++i) {
            const int width = HistoryProbe::width[i];
            checked(cudaMemcpyAsync(probe_->data[i].data() + cell * width, src[i], rows * width * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_));
        }
    }
    void check_history(const int32_t* tokens, int count) {
        const bool tc = hk::bf16_tc_on();
        const bool eligible = tile_history_;
        std::fprintf(stderr, "history rows=%d tc=%d enabled=%d tile=%d\n", count, int(tc), int(tc_enabled_), int(eligible));
        require_history(count == 32 && tc == tc_enabled_ && !kv_fp8_ && mtp_weights_are_bf16(), __LINE__);
        require_history(tail_cell_ == 31 && dirty_drafter_.end() == 31 && max_window() == 4, __LINE__);
        struct Capture {
            HistoryProbe probe;
            std::vector<uint16_t> kv, index;
            std::vector<float> tail;
        };
        const auto run = [&](bool allow, int n, int split) {
            Capture c;
            c.kv.resize(2 * max_ctx_ * kSparseHeadDim);
            c.index.resize(max_ctx_ * kIdxDim);
            c.tail.resize(kH);
            for (int i = 0; i < 7; ++i) c.probe.data[i].resize((n - 1) * HistoryProbe::width[i]);
            checked(cudaMemsetAsync(mtp_kv_cache_, 0xa5, c.kv.size() * 2, stream_));
            checked(cudaMemsetAsync(mtp_ik_cache_, 0xa5, c.index.size() * 2, stream_));
            tail_cell_ = -1;
            dirty_drafter_.cleared();
            tile_history_ = allow;
            probe_ = &c.probe;
            require_history(update_mtp_history(tokens, 0, split), __LINE__);
            require_history(tail_cell_ == split - 1 && dirty_drafter_.end() == split - 1, __LINE__);
            if (split < n) {
                float* const original = hid_;
                hid_ += split * kH;
                require_history(update_mtp_history(tokens + split, split, n - split), __LINE__);
                hid_ = original;
            }
            probe_ = nullptr;
            tile_history_ = eligible;
            require_history(c.probe.next == n - 1 && tail_cell_ == n - 1 && dirty_drafter_.end() == n - 1, __LINE__);
            checked(cudaMemcpyAsync(c.kv.data(), mtp_kv_cache_, c.kv.size() * 2, cudaMemcpyDeviceToHost, stream_));
            checked(cudaMemcpyAsync(c.index.data(), mtp_ik_cache_, c.index.size() * 2, cudaMemcpyDeviceToHost, stream_));
            checked(cudaMemcpyAsync(c.tail.data(), tail_, kH * 4, cudaMemcpyDeviceToHost, stream_));
            checked(cudaStreamSynchronize(stream_));
            for (const auto& v : c.probe.data)
                require_history(std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }), __LINE__);
            return c;
        };
        const auto compare = [&](const Capture& a, const Capture& b, int n, int split) {
            const auto diff = [](const auto& x, const auto& y) {
                require_history(x.size() == y.size(), __LINE__);
                int changed = 0;
                for (size_t j = 0; j < x.size(); ++j) changed += std::memcmp(&x[j], &y[j], sizeof(x[j])) != 0;
                return changed;
            };
            std::fprintf(stderr, "CHECK %d %d", n, split);
            int sum = 0;
            for (int i = 0; i < 7; ++i) {
                const int d = diff(a.probe.data[i], b.probe.data[i]);
                std::fprintf(stderr, " %d", d);
                sum += d;
            }
            for (int d : {diff(a.kv, b.kv), diff(a.index, b.index), diff(a.tail, b.tail)}) {
                std::fprintf(stderr, " %d", d);
                sum += d;
            }
            std::fprintf(stderr, " calls");
            for (int rows : b.probe.calls) std::fprintf(stderr, " %d", rows);
            std::fprintf(stderr, "\n");
            require_history(sum == 0, __LINE__);
            require_history(a.probe.calls == std::vector<int>(n - 1, 1), __LINE__);
        };
        const Capture full = run(false, count, count);
        compare(full, run(eligible, count, count), count, count);
        require_history(eligible == !tc, __LINE__);
        for (int n = 1; n < count; ++n) {
            const auto reference = run(false, n, n);
            compare(reference, run(eligible, n, n), n, n);
            compare(full, run(eligible, count, n), count, n);
        }
        require_history(reset_state() && dirty_drafter_.end() == 0, __LINE__);
        std::vector<uint16_t> kv(full.kv.size()), index(full.index.size());
        checked(cudaMemcpy(kv.data(), mtp_kv_cache_, kv.size() * 2, cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(index.data(), mtp_ik_cache_, index.size() * 2, cudaMemcpyDeviceToHost));
        const auto guard = [&](const uint16_t* data, int width) {
            for (int i = 0; i < max_ctx_ * width; ++i)
                require_history(data[i] == (i < 31 * width ? 0 : 0xa5a5), __LINE__);
        };
        guard(kv.data(), kSparseHeadDim);
        guard(kv.data() + max_ctx_ * kSparseHeadDim, kSparseHeadDim);
        guard(index.data(), kIdxDim);
        std::fprintf(stderr, "history complete\n");
        std::exit(0);
    }
