#include "hand_gesture_api.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "hand_gesture_pipeline.h"

struct HgPipelineImpl {
    HandGesturePipeline impl;
};

namespace {

void copyPoint(const HgPoint& src, HgApiPoint& dst) {
    dst.x = src.x;
    dst.y = src.y;
    dst.z = src.z;
}

template <typename T>
int clampCount(size_t n, size_t limit) {
    return (int)(n < limit ? n : limit);
}

}  // namespace

extern "C" {

HG_API const char* hg_backend_name(void) {
    return HG_BACKEND_NAME;
}

HG_API HgPipeline hg_pipeline_create(void) {
    return new HgPipelineImpl();
}

HG_API int hg_pipeline_init(HgPipeline handle, const char* model_dir,
                            int intra_op_threads) {
    if (handle == nullptr) {
        return HG_ERR_INPUT;
    }
    return handle->impl.init(model_dir == nullptr ? std::string() : std::string(model_dir),
                             intra_op_threads > 0 ? intra_op_threads : 1);
}

HG_API int hg_pipeline_process(HgPipeline handle, const uint8_t* rgb,
                               int width, int height, HgApiFrame* out_frame) {
    if (handle == nullptr || rgb == nullptr || out_frame == nullptr ||
        width <= 0 || height <= 0) {
        return HG_ERR_INPUT;
    }
    std::memset(out_frame, 0, sizeof(*out_frame));

    std::vector<HgGestureResult> results;
    const i32_t ret = handle->impl.process(rgb, width, height, results);
    if (ret < 0) {
        return ret;
    }

    const HgModelTiming& t = handle->impl.lastTiming();
    out_frame->timing.palm_ms = t.palm_ms;
    out_frame->timing.landmark_ms = t.landmark_ms;
    out_frame->timing.embedder_ms = t.embedder_ms;
    out_frame->timing.classifier_ms = t.classifier_ms;

    const std::vector<HgPalmDetection>& palms = handle->impl.lastPalms();
    out_frame->num_palms =
        clampCount<HgApiPalm>(palms.size(), HG_API_MAX_PALMS);
    for (int i = 0; i < out_frame->num_palms; ++i) {
        const HgPalmDetection& p = palms[(size_t)i];
        HgApiPalm& d = out_frame->palms[i];
        d.box.x = p.box.x;
        d.box.y = p.box.y;
        d.box.w = p.box.w;
        d.box.h = p.box.h;
        d.score = p.score;
        d.rotation = p.rotation;
        d.num_keypoints = clampCount<HgApiPoint>(
            p.keypoints.size(), HG_API_MAX_PALM_KP);
        for (int k = 0; k < d.num_keypoints; ++k) {
            copyPoint(p.keypoints[(size_t)k], d.keypoints[k]);
        }
    }

    const std::vector<HgHandLandmarks>& marks = handle->impl.lastMarks();
    out_frame->num_marks =
        clampCount<HgApiLandmarks>(marks.size(), HG_API_MAX_MARKS);
    for (int i = 0; i < out_frame->num_marks; ++i) {
        const HgHandLandmarks& m = marks[(size_t)i];
        HgApiLandmarks& d = out_frame->marks[i];
        d.presence = m.presence;
        d.handedness = m.handedness;
        const int npts = clampCount<HgApiPoint>(
            m.points.size(), HG_API_MAX_LANDMARKS);
        for (int k = 0; k < npts; ++k) {
            copyPoint(m.points[(size_t)k], d.points[k]);
        }
        const int nworld = clampCount<HgApiPoint>(
            m.world.size(), HG_API_MAX_LANDMARKS);
        for (int k = 0; k < nworld; ++k) {
            copyPoint(m.world[(size_t)k], d.world[k]);
        }
    }

    out_frame->num_results =
        clampCount<HgApiResult>(results.size(), HG_API_MAX_RESULTS);
    for (int i = 0; i < out_frame->num_results; ++i) {
        const HgGestureResult& r = results[(size_t)i];
        HgApiResult& d = out_frame->results[i];
        const size_t copy_len =
            std::min(r.label.size(), (size_t)HG_API_LABEL_LEN - 1);
        std::memcpy(d.label, r.label.data(), copy_len);
        d.label[copy_len] = '\0';
        d.score = r.score;
        d.hand_index = r.hand_index;
    }

    return ret;
}

HG_API void hg_pipeline_destroy(HgPipeline handle) {
    delete handle;
}

}  // extern "C"
