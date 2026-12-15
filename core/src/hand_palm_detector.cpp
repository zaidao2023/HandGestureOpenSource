#include "hand_palm_detector.h"
#include "image_process.h"

#include <algorithm>
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

// hand_detector.tflite output layout (confirmed vs a numpy reference evaluator):
//   rows 0..1151    stride-8,  24x24 cells, 2 anchors/cell
//   rows 1152..2015 stride-16, 12x12 cells, 6 anchors/cell
// Decode is LINEAR box size (apply_exponential_on_box_size=false) in YXHW order.
constexpr int kInputSize = 192;
constexpr float kAnchorOffset = 0.5f;
constexpr int kNumBoxes = 2016;
constexpr int kNumCoords = 18;
constexpr int kKeypointCoordOffset = 4;
constexpr int kNumKeypoints = 7;
constexpr float kCoordScale = 192.0f;

// Same hand fires on adjacent anchors; those boxes overlap at IoU ~0.25-0.29,
// just under the 0.3 weighted-NMS threshold, so they survive as duplicates.
// Collapsing them at 0.2 (dropping the weaker box, no averaging) keeps the
// exact top box while removing the spurious second hand.
constexpr float kDedupIoU = 0.2f;

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline float NormalizeRadians(float a) {
    return a - 2.0f * (float)M_PI * std::floor((a - (-(float)M_PI)) /
                                                (2.0f * (float)M_PI));
}

}  // namespace

i32_t PalmDetector::init(const std::string& model_path, f32_t score_thresh,
                         f32_t nms_thresh) {
    scoreThresh_ = score_thresh;
    nmsThresh_   = nms_thresh;
    i32_t ret = InferenceBackend::init(model_path);
    if (ret != HG_OK) {
        return ret;
    }
    genAnchors();
    input_.assign((size_t)kInputSize * kInputSize * 3, 0.0f);
    return HG_OK;
}

i32_t PalmDetector::initEmbedded(const char* model_name) {
#ifdef HG_EMBEDDED_MODELS
    i32_t ret = InferenceBackend::initEmbedded(model_name);
    if (ret != HG_OK) {
        return ret;
    }
    genAnchors();
    input_.assign((size_t)kInputSize * kInputSize * 3, 0.0f);
    return HG_OK;
#else
    (void)model_name;
    return HG_ERR_MODEL;
#endif
}

// Emit anchors in the exact row order of the model outputs (see layout note).
void PalmDetector::genAnchors() {
    anchors_.clear();
    anchors_.reserve((size_t)kNumBoxes * 4);

    // stride-8 block: 24x24 cells, 2 anchors per cell.
    for (int y = 0; y < 24; ++y) {
        for (int x = 0; x < 24; ++x) {
            const float xc = ((float)x + kAnchorOffset) / 24.0f;
            const float yc = ((float)y + kAnchorOffset) / 24.0f;
            for (int k = 0; k < 2; ++k) {
                anchors_.push_back(xc);
                anchors_.push_back(yc);
                anchors_.push_back(1.0f);   // fixed_anchor_size
                anchors_.push_back(1.0f);
            }
        }
    }
    // stride-16 block: 12x12 cells, 6 anchors per cell (3 pyramid levels x 2).
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 12; ++x) {
            const float xc = ((float)x + kAnchorOffset) / 12.0f;
            const float yc = ((float)y + kAnchorOffset) / 12.0f;
            for (int k = 0; k < 6; ++k) {
                anchors_.push_back(xc);
                anchors_.push_back(yc);
                anchors_.push_back(1.0f);
                anchors_.push_back(1.0f);
            }
        }
    }
}

void PalmDetector::decode(const std::vector<f32_t>& raw,
                          const std::vector<f32_t>& score,
                          std::vector<HgPalmDetection>& out) const {
    out.clear();
    const size_t n = anchors_.size() / 4;
    for (size_t i = 0; i < n; ++i) {
        const f32_t s = Sigmoid(score[i]);
        if (s < scoreThresh_) {
            continue;
        }
        const f32_t* r = &raw[i * kNumCoords];
        const f32_t acx = anchors_[i * 4 + 0];
        const f32_t acy = anchors_[i * 4 + 1];
        const f32_t aw  = anchors_[i * 4 + 2];   // 1.0
        const f32_t ah  = anchors_[i * 4 + 3];   // 1.0

        // reverse_output_order = true -> (y, x, h, w); LINEAR size (no exp).
        const f32_t yc = r[0] / kCoordScale * ah + acy;
        const f32_t xc = r[1] / kCoordScale * aw + acx;
        const f32_t h  = r[2] / kCoordScale * ah;
        const f32_t w  = r[3] / kCoordScale * aw;

        if (w <= 0.0f || h <= 0.0f) {
            continue;
        }

        const f32_t ymin = yc - h * 0.5f;
        const f32_t xmin = xc - w * 0.5f;

        HgPalmDetection d;
        d.score = s;
        d.box = HgRect(xmin, ymin, w, h);

        // 7 keypoints as (x, y) pairs starting at kKeypointCoordOffset.
        d.keypoints.reserve(kNumKeypoints);
        for (int k = 0; k < kNumKeypoints; ++k) {
            const f32_t kx = r[kKeypointCoordOffset + k * 2 + 0] /
                                 kCoordScale * aw + acx;
            const f32_t ky = r[kKeypointCoordOffset + k * 2 + 1] /
                                 kCoordScale * ah + acy;
            d.keypoints.push_back(HgPoint(kx, ky));
        }

        // MediaPipe ComputeRotation: wrist(0) -> MCP(2), target +90 deg.
        if (d.keypoints.size() >= 3) {
            const f32_t x0 = d.keypoints[0].x;
            const f32_t y0 = d.keypoints[0].y;
            const f32_t x1 = d.keypoints[2].x;
            const f32_t y1 = d.keypoints[2].y;
            d.rotation = NormalizeRadians((float)M_PI * 0.5f -
                                           std::atan2(-(y1 - y0), x1 - x0));
        } else {
            d.rotation = 0.0f;
        }
        out.push_back(d);
    }
}

void PalmDetector::nms(std::vector<HgPalmDetection>& dets) const {
    std::sort(dets.begin(), dets.end(),
              [](const HgPalmDetection& a, const HgPalmDetection& b) {
                  return a.score > b.score;
              });
    std::vector<HgPalmDetection> kept;

    auto iou = [](const HgRect& a, const HgRect& b) {
        const f32_t x1 = std::max(a.x, b.x);
        const f32_t y1 = std::max(a.y, b.y);
        const f32_t x2 = std::min(a.x + a.w, b.x + b.w);
        const f32_t y2 = std::min(a.y + a.h, b.y + b.h);
        const f32_t inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
        const f32_t uni = a.w * a.h + b.w * b.h - inter;
        return uni > 0.0f ? inter / uni : 0.0f;
    };

    // MediaPipe NonMaxSuppressionCalculator: WEIGHTED with IoU threshold.
    std::vector<bool> suppressed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        HgPalmDetection acc = dets[i];
        f32_t wsum = dets[i].score;
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (suppressed[j]) {
                continue;
            }
            if (iou(dets[i].box, dets[j].box) > nmsThresh_) {
                suppressed[j] = true;
                const f32_t w = dets[j].score;
                acc.box.x = (acc.box.x * wsum + dets[j].box.x * w) / (wsum + w);
                acc.box.y = (acc.box.y * wsum + dets[j].box.y * w) / (wsum + w);
                acc.box.w = (acc.box.w * wsum + dets[j].box.w * w) / (wsum + w);
                acc.box.h = (acc.box.h * wsum + dets[j].box.h * w) / (wsum + w);
                acc.score = std::max(acc.score, dets[j].score);
                wsum += w;
            }
        }
        kept.push_back(acc);
    }
    dets.swap(kept);

    // Same-hand dedup: `dets` is score-descending, so keep the highest box and
    // drop any later box overlapping it (no averaging -> top box stays intact).
    std::vector<HgPalmDetection> fin;
    for (size_t i = 0; i < dets.size(); ++i) {
        bool dup = false;
        for (size_t j = 0; j < fin.size(); ++j) {
            if (iou(fin[j].box, dets[i].box) > kDedupIoU) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            fin.push_back(dets[i]);
        }
    }
    dets.swap(fin);
}

i32_t PalmDetector::detect(const u8_t* rgb, i32_t w, i32_t h,
                           std::vector<HgPalmDetection>& out) {
    out.clear();
    // [0,1] normalization (x/255) with LETTERBOX to 192x192. Non-square inputs
    // (e.g. 16:9 video) must not be stretched: aspect distortion collapses the
    // detector scores. Uniform fit + zero padding preserves geometry.
    hgResizeNorm(rgb, w, h, input_.data(), kInputSize, kInputSize,
                 0.0f, 1.0f / 255.0f, /*keep_aspect=*/true);

    std::vector<std::vector<f32_t>> raw;
    i32_t ret = forward(input_, raw);
    if (ret != HG_OK || raw.size() < 2) {
        return ret == HG_OK ? HG_ERR_INPUT : ret;
    }
    // decode()/nms() operate in the 192x192 letterboxed frame (uniform scale,
    // so IoU there equals IoU in source pixels).
    decode(raw[0], raw[1], out);
    nms(out);

    // Map kept boxes/keypoints from letterboxed-192 normalised space back to
    // source-image normalised space for the landmark ROI crop.
    const f32_t s = std::min((f32_t)kInputSize / (f32_t)w,
                             (f32_t)kInputSize / (f32_t)h);
    const f32_t padX = ((f32_t)kInputSize - (f32_t)w * s) * 0.5f;
    const f32_t padY = ((f32_t)kInputSize - (f32_t)h * s) * 0.5f;
    const f32_t invW = 1.0f / (s * (f32_t)w);
    const f32_t invH = 1.0f / (s * (f32_t)h);
    const f32_t K = (f32_t)kInputSize;
    auto mapx = [&](f32_t cx) { return (cx * K - padX) * invW; };
    auto mapy = [&](f32_t cy) { return (cy * K - padY) * invH; };
    for (auto& d : out) {
        const f32_t w0 = d.box.w, h0 = d.box.h;
        d.box.x = mapx(d.box.x);
        d.box.y = mapy(d.box.y);
        d.box.w = w0 * K * invW;
        d.box.h = h0 * K * invH;
        for (auto& kp : d.keypoints) {
            kp.x = mapx(kp.x);
            kp.y = mapy(kp.y);
        }
    }
    return HG_OK;
}
