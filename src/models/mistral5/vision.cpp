// src/models/mistral5/vision.cpp - Pixtral preprocessing (CPU) around the CUDA encoder.
//
// The reference is mistral-common 2.0.0rc1 ImageEncoder/transform_image: RGBA composited on white, resize the
// float32 RGB image with area interpolation to nx*28 by ny*28 pixels, normalize with the CLIP mean/std, and cut
// 14x14 patches in raster order (channel, row, column). OpenCV was not installed in the Mistral venv, so the area
// resampler here is a separable box filter (the exact integral cv2.INTER_AREA computes for downscaling); parity
// against cv2 on upscales and real images still needs the reference venv with opencv.
#include "vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

// vision_core supplies the decoder. Pixtral needs RGBA for the white composite.
#define STBI_NO_STDIO
#include "vision/stb_image.h"

namespace halo::models::mistral5::vision {
namespace {

constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
constexpr int kPatch = 14, kMerge = 2, kMaxSide = 1540;
constexpr int64_t kMaxImagePixels = 64ll << 20;

struct ImageF {
    int w = 0, h = 0;
    std::vector<float> rgb;   // interleaved float32 0..255, as cv2.resize receives
};

bool decode_rgb_white(const uint8_t* data, size_t len, ImageF& out, std::string& err) {
    if (data == nullptr || len == 0) { err = "empty image"; return false; }
    const int n = (int) std::min<size_t>(len, 0x7fffffff);
    int w = 0, h = 0, c = 0;
    if (!stbi_info_from_memory(data, n, &w, &h, &c)) {
        err = stbi_failure_reason() ? stbi_failure_reason() : "unreadable image";
        return false;
    }
    if ((int64_t) w * (int64_t) h > kMaxImagePixels) {
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + " pixels; the limit is " +
              std::to_string(kMaxImagePixels >> 20) + " megapixels";
        return false;
    }
    uint8_t* px = stbi_load_from_memory(data, n, &w, &h, &c, 4);
    if (!px) {
        err = stbi_failure_reason() ? stbi_failure_reason() : "unreadable image";
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.resize((size_t) w * h * 3);
    for (size_t i = 0, np = (size_t) w * h; i < np; ++i) {
        const float a = (float) px[i * 4 + 3] / 255.0f;
        for (int ch = 0; ch < 3; ++ch) {
            const float v = (float) px[i * 4 + ch] * a + 255.0f * (1.0f - a);
            out.rgb[i * 3 + ch] = (float) std::lround(v);
        }
    }
    stbi_image_free(px);
    return true;
}

void resample_axis_f(const float* src, int sw, int sh, int dw, int dh, bool horiz, std::vector<float>& dst) {
    if (horiz) {
        dst.assign((size_t) dw * (size_t) sh * 3, 0.f);
        const double scale = (double) sw / (double) dw;
        std::vector<std::pair<int, double>> taps;
        for (int x = 0; x < dw; ++x) {
            const double a = x * scale, b = (x + 1) * scale;
            taps.clear();
            const int i0 = std::max(0, (int) std::floor(a));
            const int i1 = std::min(sw, (int) std::ceil(b));
            double sum = 0.0;
            for (int i = i0; i < i1; ++i) {
                const double lo = std::max(a, (double) i), hi = std::min(b, (double) (i + 1));
                if (hi > lo) { taps.push_back({i, hi - lo}); sum += hi - lo; }
            }
            if (sum <= 0.0) { taps.push_back({std::min(sw - 1, std::max(0, (int) a)), 1.0}); sum = 1.0; }
            for (int y = 0; y < sh; ++y) {
                const float* row = src + ((size_t) y * sw) * 3;
                float* out = dst.data() + ((size_t) y * dw + x) * 3;
                for (int ch = 0; ch < 3; ++ch) {
                    double acc = 0.0;
                    for (const auto& t : taps) acc += row[(size_t) t.first * 3 + ch] * t.second;
                    out[ch] = (float) (acc / sum);
                }
            }
        }
    } else {
        dst.assign((size_t) sw * (size_t) dh * 3, 0.f);
        const double scale = (double) sh / (double) dh;
        std::vector<std::pair<int, double>> taps;
        for (int y = 0; y < dh; ++y) {
            const double a = y * scale, b = (y + 1) * scale;
            taps.clear();
            const int i0 = std::max(0, (int) std::floor(a));
            const int i1 = std::min(sh, (int) std::ceil(b));
            double sum = 0.0;
            for (int i = i0; i < i1; ++i) {
                const double lo = std::max(a, (double) i), hi = std::min(b, (double) (i + 1));
                if (hi > lo) { taps.push_back({i, hi - lo}); sum += hi - lo; }
            }
            if (sum <= 0.0) { taps.push_back({std::min(sh - 1, std::max(0, (int) a)), 1.0}); sum = 1.0; }
            for (int x = 0; x < sw * 3; ++x) {
                double acc = 0.0;
                for (const auto& t : taps) acc += src[(size_t) t.first * sw * 3 + x] * t.second;
                dst[(size_t) y * sw * 3 + x] = (float) (acc / sum);
            }
        }
    }
}

ImageF resize_area_f(const ImageF& src, int dw, int dh) {
    ImageF out;
    out.w = dw;
    out.h = dh;
    if (src.w == dw && src.h == dh) {
        out.rgb = src.rgb;
        return out;
    }
    const float* cur = src.rgb.data();
    int cw = src.w, ch = src.h;
    std::vector<float> mid, fin;
    if (cw != dw) {
        resample_axis_f(cur, cw, ch, dw, ch, true, mid);
        cur = mid.data();
        cw = dw;
    }
    if (ch != dh) {
        resample_axis_f(cur, cw, ch, cw, dh, false, fin);
        cur = fin.data();
        ch = dh;
    }
    out.rgb.assign(cur, cur + (size_t) dw * dh * 3);
    return out;
}

// Normalize to planar [3][h][w] and cut raster-order 14x14 patches (channel, row, column order per patch).
void patchify_raster(const ImageF& img, std::vector<float>& patches) {
    const int pw = img.w / kPatch, ph = img.h / kPatch;
    const size_t plane = (size_t) img.w * img.h;
    std::vector<float> planar(plane * 3);
    for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c)
            planar[c * plane + i] = (img.rgb[i * 3 + c] / 255.0f - kMean[c]) / kStd[c];
    const size_t row = (size_t) 3 * kPatch * kPatch;
    patches.assign((size_t) pw * ph * row, 0.f);
    size_t n = 0;
    for (int py = 0; py < ph; ++py)
        for (int px = 0; px < pw; ++px, ++n) {
            float* d = patches.data() + n * row;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < kPatch; ++ky)
                    std::copy_n(&planar[c * plane + (size_t) ((py * kPatch + ky) * img.w + px * kPatch)], kPatch,
                                d + ((size_t) c * kPatch + ky) * kPatch);
        }
}

}  // namespace

Fit fit_size(int w, int h) {
    if (w <= 0 || h <= 0) return {};
    double fw = w, fh = h;
    const double ratio = std::max(fh / kMaxSide, fw / kMaxSide);
    if (ratio > 1.0) {
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    const int side = kPatch * kMerge;
    const int iw = std::max((int) fw, 1), ih = std::max((int) fh, 1);
    const int nx = (iw - 1) / side + 1;
    const int ny = (ih - 1) / side + 1;
    return {nx, ny, nx * side, ny * side};
}

bool preprocess_image(const uint8_t* data, size_t bytes, Fit& fit, std::vector<float>& patches, std::string& err) {
    ImageF img;
    if (!decode_rgb_white(data, bytes, img, err)) return false;
    fit = fit_size(img.w, img.h);
    if (fit.nx <= 0 || fit.ny <= 0) {
        err = "bad image size";
        return false;
    }
    const ImageF canvas = resize_area_f(img, fit.w, fit.h);
    patchify_raster(canvas, patches);
    return true;
}

}  // namespace halo::models::mistral5::vision
