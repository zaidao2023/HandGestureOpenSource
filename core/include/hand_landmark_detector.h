#ifndef HAND_LANDMARK_DETECTOR_H
#define HAND_LANDMARK_DETECTOR_H

#include <vector>
#include "hand_common.h"
#include "inference_backend.h"

/**
 * MediaPipe hand landmark model.
 *
 * Model: hand_landmarks_detector.onnx (hand_landmark_full.tflite)
 *   input  : [1,3,224,224] float, mean 127.5 / scale 1/127.5
 *   outputs: [1,63] landmarks (21 x y z, normalised to the 224 crop)
 *            [1,1]  hand presence
 *            [1,1]  handedness
 *            [1,63] world landmarks
 */
class HandLandmarkDetector : public InferenceBackend {
public:
    explicit HandLandmarkDetector(const std::string& log_id = "landmark")
        : InferenceBackend(log_id) {}

    i32_t init(const std::string& model_path);

    i32_t initEmbedded(const char* model_name);

    /**
     * Detect 21 landmarks for one hand.
     * @param rgb        full RGB frame
     * @param w,h        frame size
     * @param palmRect   palm box in normalised coords (from PalmDetector)
     * @param rotation   MediaPipe palm rotation in radians (wrist->MCP vs +90 deg)
     * @param out        landmarks in normalised frame coords
     */
    i32_t detect(const u8_t* rgb, i32_t w, i32_t h,
                 const HgRect& palmRect, f32_t rotation,
                 HgHandLandmarks& out);

private:
    void preprocess(const u8_t* rgb, i32_t w, i32_t h,
                    const HgRect& palmRect, f32_t rotation);

    std::vector<f32_t> input_;
    std::vector<u8_t>  crop_;
    f32_t cxPx_ = 0.0f, cyPx_ = 0.0f, sidePx_ = 0.0f;
    f32_t imgW_ = 1.0f, imgH_ = 1.0f;
    f32_t cropCos_ = 1.0f, cropSin_ = 0.0f;
};

#endif /* HAND_LANDMARK_DETECTOR_H */
