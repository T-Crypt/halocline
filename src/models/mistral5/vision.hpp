// src/models/mistral5/vision.hpp - Pixtral vision tower and projector for mistral5.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace halo::core {
struct FileRange;
}

namespace halo::models::mistral5::vision {

/// The Pixtral image patch grid: patch 14, 2x2 spatial merge, longest side 1540 pixels.
struct Fit {
    int nx = 0, ny = 0;   ///< merged tokens across and down (the [IMG] grid)
    int w = 0, h = 0;     ///< resized canvas in pixels (nx*28 by ny*28)
};

/// mistral-common ImageEncoder._image_to_num_tokens: the resized canvas is tok*28 on each side.
Fit fit_size(int w, int h);

/// Decodes, fits, area-resizes, normalizes and cuts a picture into raster-order patches (CPU only).
bool preprocess_image(const uint8_t* data, size_t bytes, Fit& fit, std::vector<float>& patches, std::string& err);

/// Encodes pictures with the Pixtral ViT (30 layers, 16 heads, hidden 2048, FFN 6144) followed by
/// pre_mm_projector_norm, patch_merger 8192->2048, and vision_language_adapter 2048->3072 (GELU tanh) ->3072.
class Encoder {
public:
    Encoder();
    ~Encoder();
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    /// Opens the vision/mmproj GGUF section and checks the projector hyper-parameters and tensors.
    bool open(const core::FileRange& range, bool on_demand, std::string& err);

    /// Decodes, resizes (area), normalizes (CLIP mean/std), patches in raster order and encodes.
    /// rows: [grid_nx*grid_ny][3072] floats; n_rows: grid_nx*grid_ny.
    bool encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, int& grid_nx,
                      int& grid_ny, std::string& err);

    /// patches: [patch_rows*patch_cols][3*14*14] floats in raster order (channel, row, column).
    bool encode_patches(const std::vector<float>& patches, int patch_rows, int patch_cols, std::vector<float>& rows,
                        std::string& err);

    /// Gives the device workspace back (called after a request's pictures are encoded).
    void release_workspace();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace halo::models::mistral5::vision
