#include "image_process.h"

#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline f32_t hgClamp(f32_t v, f32_t lo, f32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline void hgBilinear(const u8_t* s, i32_t w, i32_t h,
                              f32_t x, f32_t y, f32_t* out) {
    x = hgClamp(x, 0.0f, (f32_t)(w - 1));
    y = hgClamp(y, 0.0f, (f32_t)(h - 1));
    i32_t x0 = (i32_t)std::floor(x);
    i32_t y0 = (i32_t)std::floor(y);
    i32_t x1 = std::min(x0 + 1, w - 1);
    i32_t y1 = std::min(y0 + 1, h - 1);
    f32_t fx = x - (f32_t)x0;
    f32_t fy = y - (f32_t)y0;

    for (i32_t c = 0; c < 3; ++c) {
        f32_t v00 = (f32_t)s[(y0 * w + x0) * 3 + c];
        f32_t v01 = (f32_t)s[(y0 * w + x1) * 3 + c];
        f32_t v10 = (f32_t)s[(y1 * w + x0) * 3 + c];
        f32_t v11 = (f32_t)s[(y1 * w + x1) * 3 + c];
        f32_t top = v00 + (v01 - v00) * fx;
        f32_t bot = v10 + (v11 - v10) * fx;
        out[c] = top + (bot - top) * fy;
    }
}

void hgResizeNorm(const u8_t* src, i32_t srcW, i32_t srcH,
                  f32_t* dst, i32_t dstW, i32_t dstH,
                  f32_t mean, f32_t scale, bool keep_aspect) {
    f32_t sxF, syF;
    if (keep_aspect) {
        const f32_t s = std::min((f32_t)dstW / (f32_t)srcW,
                                 (f32_t)dstH / (f32_t)srcH);
        const f32_t padX = ((f32_t)dstW - (f32_t)srcW * s) * 0.5f;
        const f32_t padY = ((f32_t)dstH - (f32_t)srcH * s) * 0.5f;
        sxF = syF = 1.0f / s;
        // Half-pixel sampling identical to the stretch branch (so a square /
        // matching-aspect input with zero padding is bit-identical to stretch).
        for (i32_t y = 0; y < dstH; ++y) {
            const f32_t sy = ((f32_t)y + 0.5f - padY) * sxF - 0.5f;
            for (i32_t x = 0; x < dstW; ++x) {
                const f32_t sx = ((f32_t)x + 0.5f - padX) * sxF - 0.5f;
                const i32_t di = y * dstW + x;
                if (sy < 0.0f || sx < 0.0f || sy > (f32_t)(srcH - 1) ||
                    sx > (f32_t)(srcW - 1)) {
                    dst[di] = (0.0f - mean) * scale;
                    dst[dstW * dstH + di] = (0.0f - mean) * scale;
                    dst[2 * dstW * dstH + di] = (0.0f - mean) * scale;
                    continue;
                }
                f32_t px[3];
                hgBilinear(src, srcW, srcH, sx, sy, px);
                dst[di] = (px[0] - mean) * scale;
                dst[dstW * dstH + di] = (px[1] - mean) * scale;
                dst[2 * dstW * dstH + di] = (px[2] - mean) * scale;
            }
        }
        return;
    }
    sxF = (f32_t)srcW / (f32_t)dstW;
    syF = (f32_t)srcH / (f32_t)dstH;
    for (i32_t y = 0; y < dstH; ++y) {
        const f32_t sy = ((f32_t)y + 0.5f) * syF - 0.5f;
        for (i32_t x = 0; x < dstW; ++x) {
            const f32_t sx = ((f32_t)x + 0.5f) * sxF - 0.5f;
            f32_t px[3];
            hgBilinear(src, srcW, srcH, sx, sy, px);
            const i32_t di = y * dstW + x;
            dst[di] = (px[0] - mean) * scale;
            dst[dstW * dstH + di] = (px[1] - mean) * scale;
            dst[2 * dstW * dstH + di] = (px[2] - mean) * scale;
        }
    }
}

void hgRotateCrop(const u8_t* src, i32_t srcW, i32_t srcH,
                  f32_t cx, f32_t cy, f32_t angleRad,
                  f32_t halfSide, i32_t dstS, u8_t* dst) {
    const f32_t cosA = std::cos(angleRad);
    const f32_t sinA = std::sin(angleRad);
    // Source pixels per destination pixel: the crop covers 2*halfSide source
    // pixels mapped onto dstS output pixels.
    const f32_t scale = (2.0f * halfSide) / (f32_t)dstS;

    for (i32_t y = 0; y < dstS; ++y) {
        for (i32_t x = 0; x < dstS; ++x) {
            // Offset from crop centre in source pixels (rotated frame).
            const f32_t dx = ((f32_t)x + 0.5f) * scale - halfSide;
            const f32_t dy = ((f32_t)y + 0.5f) * scale - halfSide;
            const f32_t rcx = dx * cosA + dy * sinA;
            const f32_t rcy = -dx * sinA + dy * cosA;
            const f32_t sx = cx + rcx;
            const f32_t sy = cy + rcy;

            const i32_t di = (y * dstS + x) * 3;
            if (sx < 0.0f || sy < 0.0f || sx > (f32_t)(srcW - 1) ||
                sy > (f32_t)(srcH - 1)) {
                dst[di] = dst[di + 1] = dst[di + 2] = 0;
                continue;
            }
            f32_t px[3];
            hgBilinear(src, srcW, srcH, sx, sy, px);
            dst[di]     = (u8_t)hgClamp(px[0], 0.0f, 255.0f);
            dst[di + 1] = (u8_t)hgClamp(px[1], 0.0f, 255.0f);
            dst[di + 2] = (u8_t)hgClamp(px[2], 0.0f, 255.0f);
        }
    }
}
