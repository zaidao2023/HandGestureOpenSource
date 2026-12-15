#ifndef HAND_GESTURE_PIPELINE_H
#define HAND_GESTURE_PIPELINE_H

#include <string>
#include <vector>
#include "hand_common.h"
#include "hand_palm_detector.h"
#include "hand_landmark_detector.h"
#include "hand_gesture_recognizer.h"

/**
 * End-to-end gesture recognition:
 *   RGB frame -> PalmDetector -> HandLandmarkDetector -> GestureRecognizer
 */
class HandGesturePipeline {
public:
    HandGesturePipeline() = default;

    /**
     * Load all four models. `model_dir` is the folder holding:
     *   hand_detector.onnx
     *   hand_landmarks_detector.onnx
     *   gesture_embedder_torch.onnx
     *   canned_gesture_classifier.onnx
     */
    i32_t init(const std::string& model_dir, int intra_op_threads = 1);

    i32_t initEmbedded(int intra_op_threads = 1);

    /**
     * Recognise gestures in one RGB frame.
     * @return number of hands recognised (>=0), or a negative error code.
     */
    i32_t process(const u8_t* rgb, i32_t w, i32_t h,
                  std::vector<HgGestureResult>& results);

    const std::vector<HgPalmDetection>& lastPalms()  const { return palms_; }
    const std::vector<HgHandLandmarks>& lastMarks()  const { return marks_; }
    const HgModelTiming& lastTiming() const { return timing_; }

private:
    PalmDetector         palm_;
    HandLandmarkDetector landmark_;
    GestureRecognizer    recognizer_;

    std::vector<HgPalmDetection> palms_;
    std::vector<HgHandLandmarks> marks_;
    HgModelTiming                timing_;
};

#endif /* HAND_GESTURE_PIPELINE_H */
