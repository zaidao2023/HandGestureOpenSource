#include "hand_gesture_recognizer.h"

#include <algorithm>

static const char* kLabels[HG_GESTURE_NUM] = {
    "None", "Closed_Fist", "Open_Palm", "Pointing_Up",
    "Thumb_Down", "Thumb_Up", "Victory", "ILoveYou"
};

const char* GestureRecognizer::label(int idx) {
    if (idx < 0 || idx >= HG_GESTURE_NUM) {
        return "Unknown";
    }
    return kLabels[idx];
}

i32_t GestureRecognizer::init(const std::string& embedder_path,
                              const std::string& classifier_path) {
    i32_t ret = embedder_.init(embedder_path);
    if (ret != HG_OK) {
        return ret;
    }
    ret = classifier_.init(classifier_path);
    if (ret != HG_OK) {
        return ret;
    }
    // gesture_embedder.onnx takes hand[1,63] plus handedness[1,1].
    embIn_.assign(21 * 3, 0.0f);
    embHanded_.assign(1, 0.0f);
    return HG_OK;
}

i32_t GestureRecognizer::initEmbedded(const char* embedder_name,
                                      const char* classifier_name) {
#ifdef HG_EMBEDDED_MODELS
    i32_t ret = embedder_.initEmbedded(embedder_name);
    if (ret != HG_OK) {
        return ret;
    }
    ret = classifier_.initEmbedded(classifier_name);
    if (ret != HG_OK) {
        return ret;
    }
    embIn_.assign(21 * 3, 0.0f);
    embHanded_.assign(1, 0.0f);
    return HG_OK;
#else
    (void)embedder_name;
    (void)classifier_name;
    return HG_ERR_MODEL;
#endif
}

i32_t GestureRecognizer::embed(const HgHandLandmarks& lm, f32_t handedness,
                               std::vector<f32_t>& embedding) {
    if (lm.points.size() < HG_LM_NUM_POINTS) {
        return HG_ERR_INPUT;
    }
    const int N = HG_LM_NUM_POINTS;

    // The gesture embedder is fed the model's metric WORLD landmarks (raw[3] of
    // the landmark net), per-axis min-max normalised, with depth dropped. This
    // matches MediaPipe's internal preprocessing on its own landmarks (~93%
    // label agreement) far better than raw image coordinates, and keeps the
    // reference gesture labels correct. Handedness is passed through as-is
    // (the landmark net's raw[2] > 0.5 already gives the embedder's convention).
    const std::vector<HgPoint>& src =
        (lm.world.size() >= (size_t)N) ? lm.world : lm.points;

    f32_t xs[N], ys[N];
    for (int i = 0; i < N; ++i) { xs[i] = src[i].x; ys[i] = src[i].y; }
    auto minmax = [&](f32_t* a) {
        f32_t lo = a[0], hi = a[0];
        for (int i = 1; i < N; ++i) {
            lo = std::min(lo, a[i]);
            hi = std::max(hi, a[i]);
        }
        const f32_t r = (hi - lo) + 1e-6f;
        for (int i = 0; i < N; ++i) a[i] = (a[i] - lo) / r;
    };
    minmax(xs);
    minmax(ys);
    for (int i = 0; i < N; ++i) {
        embIn_[i * 3 + 0] = xs[i];
        embIn_[i * 3 + 1] = ys[i];
        embIn_[i * 3 + 2] = 0.0f;
    }
    embHanded_[0] = handedness;

    const std::vector<std::vector<f32_t>> ins = {embIn_, embHanded_};
    std::vector<std::vector<f32_t>> out;
    i32_t ret = embedder_.forwardMulti(ins, out);
    if (ret != HG_OK || out.empty()) {
        return ret == HG_OK ? HG_ERR_INPUT : ret;
    }
    embedding = out[0];
    return HG_OK;
}

i32_t GestureRecognizer::recognize(const HgHandLandmarks& landmarks,
                                   f32_t handedness,
                                   HgGestureResult& out) {
    out = HgGestureResult();
    if (embed(landmarks, handedness, embOut_) != HG_OK) {
        return HG_ERR_MODEL;
    }

    std::vector<std::vector<f32_t>> cls;
    i32_t ret = classifier_.forward(embOut_, cls);
    if (ret != HG_OK || cls.empty() || cls[0].empty()) {
        return ret == HG_OK ? HG_ERR_INPUT : ret;
    }

    const std::vector<f32_t>& prob = cls[0];
    int best = 0;
    f32_t bestScore = prob[0];
    for (size_t i = 1; i < prob.size(); ++i) {
        if (prob[i] > bestScore) {
            bestScore = prob[i];
            best = (int)i;
        }
    }
    out.label = label(best);
    out.score = bestScore;
    out.hand_index = 0;
    return HG_OK;
}
