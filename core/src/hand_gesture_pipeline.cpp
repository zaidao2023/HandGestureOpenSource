#include "hand_gesture_pipeline.h"

#include <algorithm>

namespace {

std::string ModelPath(const std::string& dir, const char* base) {
#if defined(HG_USE_NCNN)
    return dir + base + ".param";
#elif defined(HG_USE_MNN)
    return dir + base + ".mnn";
#elif defined(HG_USE_TVM)
    return dir + base + ".so";
#elif defined(HG_USE_TVM019)
    // TVM v0.19 的每个模型是一个目录（graph.json/params.bin/<name>.so）
    return dir + base;
#else
    return dir + base + ".onnx";
#endif
}

}  // namespace

i32_t HandGesturePipeline::init(const std::string& model_dir, int intra_op_threads) {
#ifdef HG_EMBEDDED_MODELS
    if (model_dir.empty() || model_dir == "embedded") {
        return initEmbedded(intra_op_threads);
    }
#endif
    const std::string join =
        model_dir + (!model_dir.empty() && (model_dir.back() == '/' ||
                                            model_dir.back() == '\\')
                         ? "" : "/");

    palm_.setIntraOpThreads(intra_op_threads);
    landmark_.setIntraOpThreads(intra_op_threads);

    i32_t ret = palm_.init(ModelPath(join, "hand_detector"));
    if (ret != HG_OK) { return ret; }

    ret = landmark_.init(ModelPath(join, "hand_landmarks_detector"));
    if (ret != HG_OK) { return ret; }

    ret = recognizer_.init(ModelPath(join, "gesture_embedder_torch"),
                           ModelPath(join, "canned_gesture_classifier"));
    if (ret != HG_OK) { return ret; }

    return HG_OK;
}

i32_t HandGesturePipeline::initEmbedded(int intra_op_threads) {
#ifdef HG_EMBEDDED_MODELS
    palm_.setIntraOpThreads(intra_op_threads);
    landmark_.setIntraOpThreads(intra_op_threads);

#if defined(HG_USE_NCNN)
    const char* palmModel = "hand_detector.param";
    const char* landmarkModel = "hand_landmarks_detector.param";
    const char* embedderModel = "gesture_embedder_torch.param";
    const char* classifierModel = "canned_gesture_classifier.param";
#elif defined(HG_USE_MNN)
    const char* palmModel = "hand_detector.mnn";
    const char* landmarkModel = "hand_landmarks_detector.mnn";
    const char* embedderModel = "gesture_embedder_torch.mnn";
    const char* classifierModel = "canned_gesture_classifier.mnn";
#else
    const char* palmModel = "hand_detector.onnx";
    const char* landmarkModel = "hand_landmarks_detector.onnx";
    const char* embedderModel = "gesture_embedder_torch.onnx";
    const char* classifierModel = "canned_gesture_classifier.onnx";
#endif

    i32_t ret = palm_.initEmbedded(palmModel);
    if (ret != HG_OK) { return ret; }
    ret = landmark_.initEmbedded(landmarkModel);
    if (ret != HG_OK) { return ret; }
    ret = recognizer_.initEmbedded(embedderModel, classifierModel);
    if (ret != HG_OK) { return ret; }
    return HG_OK;
#else
    (void)intra_op_threads;
    return HG_ERR_MODEL;
#endif
}

i32_t HandGesturePipeline::process(const u8_t* rgb, i32_t w, i32_t h,
                                   std::vector<HgGestureResult>& results) {
    results.clear();
    marks_.clear();
    timing_ = HgModelTiming();

    if (w <= 0 || h <= 0) {
        return HG_ERR_INPUT;
    }

    i32_t ret = palm_.detect(rgb, w, h, palms_);
    timing_.palm_ms += palm_.lastRunMs();
    if (ret != HG_OK) {
        return ret;
    }

    const f32_t aspect = (f32_t)w / (f32_t)h;
    for (size_t i = 0; i < palms_.size(); ++i) {
        HgHandLandmarks lm;
        ret = landmark_.detect(rgb, w, h, palms_[i].box,
                               palms_[i].rotation, lm);
        timing_.landmark_ms += landmark_.lastRunMs();
        if (ret != HG_OK) {
            continue;
        }
        marks_.push_back(lm);

        HgGestureResult g;
        if (recognizer_.recognize(lm, lm.handedness, g) == HG_OK) {
            g.hand_index = (int)i;
            results.push_back(g);
        }
        timing_.embedder_ms += recognizer_.lastEmbedderMs();
        timing_.classifier_ms += recognizer_.lastClassifierMs();
    }
    return (i32_t)results.size();
}
