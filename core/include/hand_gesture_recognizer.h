#ifndef HAND_GESTURE_RECOGNIZER_H
#define HAND_GESTURE_RECOGNIZER_H

#include <string>
#include <vector>
#include "hand_common.h"
#include "inference_backend.h"

/**
 * Gesture recognition = embedder + canned classifier.
 *
 * Models:
 *   gesture_embedder_torch.onnx      hand[1,21,3] + handedness[1,1] -> [1,128]
 *   canned_gesture_classifier.onnx   [1,128] -> [1,8] softmax
 *
 * The eight canned labels, in output-index order:
 *   0 None, 1 Closed_Fist, 2 Open_Palm, 3 Pointing_Up,
 *   4 Thumb_Down, 5 Thumb_Up, 6 Victory, 7 ILoveYou
 */
class GestureRecognizer {
public:
    explicit GestureRecognizer(const std::string& log_id = "gesture")
        : embedder_(log_id + "_emb"), classifier_(log_id + "_cls") {}

    i32_t init(const std::string& embedder_path,
               const std::string& classifier_path);

    i32_t initEmbedded(const char* embedder_name,
                       const char* classifier_name);

    /**
     * Classify one hand.
     * @param landmarks  21 normalised landmarks
     * @param handedness 1 = right, 0 = left
     * @param label/out  winning gesture
     */
    i32_t recognize(const HgHandLandmarks& landmarks, f32_t handedness,
                    HgGestureResult& out);

    static const char* label(int idx);

    double lastEmbedderMs() const { return embedder_.lastRunMs(); }
    double lastClassifierMs() const { return classifier_.lastRunMs(); }

private:
    i32_t embed(const HgHandLandmarks& lm, f32_t handedness,
                std::vector<f32_t>& embedding);

    InferenceBackend embedder_;
    InferenceBackend classifier_;
    std::vector<f32_t> embIn_;
    std::vector<f32_t> embHanded_;
    std::vector<f32_t> embOut_;
    std::vector<f32_t> clsOut_;
};

#endif /* HAND_GESTURE_RECOGNIZER_H */
