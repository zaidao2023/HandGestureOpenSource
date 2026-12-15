#include "hand_landmark_detector.h"
#include "image_process.h"

#include <algorithm>
#include <cmath>

namespace {
// MediaPipe hand landmark RectTransformationCalculator values.
constexpr float kRectScaleX = 2.6f;
constexpr float kRectScaleY = 2.6f;
constexpr float kRectShiftY = -0.5f;
constexpr float kLmPixelScale = 1.0f / (float)HG_LM_INPUT_SIZE;  // model outputs pixels
}  // namespace

i32_t HandLandmarkDetector::init(const std::string& model_path) {
    i32_t ret = InferenceBackend::init(model_path);
    if (ret != HG_OK) {
        return ret;
    }
    input_.assign((size_t)HG_LM_INPUT_SIZE * HG_LM_INPUT_SIZE * 3, 0.0f);
    crop_.assign((size_t)HG_LM_INPUT_SIZE * HG_LM_INPUT_SIZE * 3, 0);
    return HG_OK;
}

i32_t HandLandmarkDetector::initEmbedded(const char* model_name) {
#ifdef HG_EMBEDDED_MODELS
    i32_t ret = InferenceBackend::initEmbedded(model_name);
    if (ret != HG_OK) {
        return ret;
    }
    input_.assign((size_t)HG_LM_INPUT_SIZE * HG_LM_INPUT_SIZE * 3, 0.0f);
    crop_.assign((size_t)HG_LM_INPUT_SIZE * HG_LM_INPUT_SIZE * 3, 0);
    return HG_OK;
#else
    (void)model_name;
    return HG_ERR_MODEL;
#endif
}

// Reproduces MediaPipe's RectTransformationCalculator + LandmarkProjection:
// the palm rect is squared/scaled/rotated, the hand is cropped, and the 21
// landmarks (normalised to the 224 crop) are projected back to the full frame.
void HandLandmarkDetector::preprocess(const u8_t* rgb, i32_t w, i32_t h,
                                      const HgRect& palmRect, f32_t rotation) {
    const f32_t longSide = std::max(palmRect.w * (f32_t)w,
                                    palmRect.h * (f32_t)h);
    const f32_t newW = (longSide / (f32_t)w) * kRectScaleX;
    const f32_t newH = (longSide / (f32_t)h) * kRectScaleY;
    const f32_t cx = palmRect.x + palmRect.w * 0.5f;
    const f32_t cy = palmRect.y + palmRect.h * 0.5f + palmRect.h * kRectShiftY;

    const f32_t cxPx = cx * (f32_t)w;
    const f32_t cyPx = cy * (f32_t)h;
    const f32_t sidePx = std::max(newW * (f32_t)w, newH * (f32_t)h);

    // Rotate the palm crop so the hand is upright for the landmark model.
    // hgRotateCrop samples source = R(-angle) * crop, so the palm rotation is
    // negated relative to MediaPipe's RectTransformation rotation value.
    const f32_t cropAngle = -rotation;
    hgRotateCrop(rgb, w, h, cxPx, cyPx, cropAngle, sidePx * 0.5f,
                 HG_LM_INPUT_SIZE, crop_.data());

    hgResizeNorm(crop_.data(), HG_LM_INPUT_SIZE, HG_LM_INPUT_SIZE,
                 input_.data(), HG_LM_INPUT_SIZE, HG_LM_INPUT_SIZE,
                 HG_LM_MEAN, HG_LM_SCALE);

    cxPx_ = cxPx;
    cyPx_ = cyPx;
    sidePx_ = sidePx;
    imgW_ = (f32_t)w;
    imgH_ = (f32_t)h;
    cropCos_ = std::cos(cropAngle);
    cropSin_ = std::sin(cropAngle);
}

i32_t HandLandmarkDetector::detect(const u8_t* rgb, i32_t w, i32_t h,
                                   const HgRect& palmRect, f32_t rotation,
                                   HgHandLandmarks& out) {
    out = HgHandLandmarks();
    preprocess(rgb, w, h, palmRect, rotation);

    std::vector<std::vector<f32_t>> raw;
    i32_t ret = forward(input_, raw);
    if (ret != HG_OK || raw.size() < 3) {
        return ret == HG_OK ? HG_ERR_INPUT : ret;
    }

    const std::vector<f32_t>& lm = raw[0];   // [1,63], pixel coords in 224 crop
    out.points.resize(HG_LM_NUM_POINTS);
    for (int i = 0; i < HG_LM_NUM_POINTS; ++i) {
        // Model outputs pixel coords (~0..224). Normalise by 224, convert to
        // crop-centre offsets, then map back through the same rotation used to
        // build the crop.
        const f32_t lx = lm[i * 3 + 0] * kLmPixelScale;
        const f32_t ly = lm[i * 3 + 1] * kLmPixelScale;
        const f32_t lz = lm[i * 3 + 2] * kLmPixelScale;
        const f32_t dx = (lx - 0.5f) * sidePx_;
        const f32_t dy = (ly - 0.5f) * sidePx_;
        const f32_t px = cxPx_ + dx * cropCos_ + dy * cropSin_;
        const f32_t py = cyPx_ - dx * cropSin_ + dy * cropCos_;
        out.points[i] = HgPoint(px / imgW_, py / imgH_,
                                lz * (sidePx_ / imgW_));  // z shares x scale
    }
    out.presence   = raw[1][0];
    out.handedness = raw[2][0] > 0.5f ? 1.0f : 0.0f;
    // raw[3] = metric world landmarks (wrist-centred, metres). The model
    // predicts them in the ROI crop frame, so rotate x/y back to the image
    // frame with the same inverse of the crop rotation used for points.
    if (raw.size() >= 4 && raw[3].size() >= (size_t)(HG_LM_NUM_POINTS * 3)) {
        out.world.resize(HG_LM_NUM_POINTS);
        for (int i = 0; i < HG_LM_NUM_POINTS; ++i) {
            const f32_t wx = raw[3][i * 3 + 0];
            const f32_t wy = raw[3][i * 3 + 1];
            const f32_t wz = raw[3][i * 3 + 2];
            out.world[i] = HgPoint(wx * cropCos_ + wy * cropSin_,
                                   -wx * cropSin_ + wy * cropCos_, wz);
        }
    }
    return HG_OK;
}
