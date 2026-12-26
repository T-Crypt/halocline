    void compare_history(const int32_t* tokens, int count, bool batched) {
        auto require = [](bool ok, int line) {
            if (ok) return;
            std::fprintf(stderr, "history: failed at %d\n", line);
            std::exit(3);
        };
        std::fprintf(stderr, "history: rows=%d tile=%d fp8=%d tc=%d batched=%d\n", count, kMtpHistoryTile,
                     int(kv_fp8_), int(tc_enabled_), int(batched));
        require(batched && count >= 12 && max_window() == 4 && tail_cell_ == count - 1, __LINE__);
        constexpr int rows = 11;
        auto read = [&](auto* dst, const auto* src, size_t n) {
            require(cudaMemcpyAsync(dst, src, n * sizeof(*dst), cudaMemcpyDeviceToHost, stream_) == cudaSuccess, __LINE__);
            require(cudaStreamSynchronize(stream_) == cudaSuccess, __LINE__);
        };
        std::vector<float> hidden(rows * kH), tail(kH);
        read(hidden.data(), hid_, hidden.size());
        std::vector<uint16_t> kv(2 * max_ctx_ * kSparseHeadDim), ik(max_ctx_ * kIdxDim);
        std::vector<uint16_t> ref_kv, ref_ik;
        int32_t reference[3] = {};
        for (int mode = 0; mode < 3; ++mode) {
            const bool split = mode == 2;
            std::fprintf(stderr, "history: mode=%d\n", mode);
            tail_cell_ = -1;
            n_draft_ = 0;
            require(cudaMemsetAsync(mtp_kv_cache_, 0xa5, kv.size() * 2, stream_) == cudaSuccess, __LINE__);
            require(cudaMemsetAsync(mtp_ik_cache_, 0xa5, ik.size() * 2, stream_) == cudaSuccess, __LINE__);
            const std::vector<int> chunks = split ? std::vector<int>{9, 1, 1} : std::vector<int>{rows};
            int pos = 0;
            for (int size : chunks) {
                require(cudaMemcpyAsync(hid_, hidden.data() + pos * kH, size * kH * sizeof(float),
                                        cudaMemcpyHostToDevice, stream_) == cudaSuccess, __LINE__);
                require(mode == 0 ? update_mtp_history(tokens + pos, pos, size)
                                  : update_mtp_history_batched(tokens + pos, pos, size), __LINE__);
                pos += size;
                read(tail.data(), tail_, kH);
                require(tail_cell_ == pos - 1 && !std::memcmp(tail.data(), hidden.data() + (pos - 1) * kH,
                                                              kH * sizeof(float)), __LINE__);
                read(kv.data(), mtp_kv_cache_, kv.size());
                read(ik.data(), mtp_ik_cache_, ik.size());
                auto check = [&](const char* name, const auto& data, const auto& ref, size_t start, int width) {
                    int changed = 0;
                    for (int cell = 0; cell < pos - 1; ++cell) {
                        const auto i = start + cell * width;
                        require(std::any_of(data.begin() + i, data.begin() + i + width,
                                            [](uint16_t v) { return v != 0xa5a5; }), __LINE__);
                        if (mode) {
                            for (int j = 0; j < width; ++j) changed += data[i + j] != ref[i + j];
                        }
                    }
                    require(std::all_of(data.begin() + start + (pos - 1) * width, data.begin() + start + max_ctx_ * width,
                                        [](uint16_t v) { return v == 0xa5a5; }), __LINE__);
                    std::fprintf(stderr, "history: %s cells=%d guard=ok tail=%d changed=%d\n", name, pos - 1, pos - 1, changed);
                };
                check("K", kv, ref_kv, 0, kSparseHeadDim);
                check("V", kv, ref_kv, max_ctx_ * kSparseHeadDim, kSparseHeadDim);
                check("IK", ik, ref_ik, 0, kIdxDim);
            }
            require(pos == rows, __LINE__);
            int32_t ids[3] = {};
            float conf[3] = {};
            int produced = 0;
            require(draft_begin(tokens[rows], rows, 3).ok() && draft_end(ids, conf, 3, produced).ok(), __LINE__);
            require(produced == 3 && tail_cell_ == -1, __LINE__);
            for (int j = 0; j < 3; ++j)
                require(ids[j] >= 0 && ids[j] < kVocab && std::isfinite(conf[j]), __LINE__);
            if (mode == 0) {
                ref_kv = kv;
                ref_ik = ik;
                std::copy_n(ids, 3, reference);
            }
            std::fprintf(stderr, "history: anchor=%d drafts=%d,%d,%d equal=%d\n", tokens[rows], ids[0], ids[1], ids[2],
                         int(std::equal(ids, ids + 3, reference)));
        }
        std::fprintf(stderr, "history: complete\n");
        std::exit(0);
    }
