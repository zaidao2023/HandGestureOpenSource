#ifndef HAND_PALM_DETECTOR_H
#define HAND_PALM_DETECTOR_H

#include <vector>
#include "hand_common.h"
#include "inference_backend.h"

/**
 * MediaPipe BlazePalm hand detector.
 *
 * Model: hand_detector.onnx (palm_detection_full.tflite)
 *   input  : [1,3,192,192] float, normalised with mean 127.5 / scale 1/127.5
 *   outputs: [1,2016,18] raw bbox+score+keypoints
 *            [1,2016,1]  class score
 */
class PalmDetector : public InferenceBackend {
public:
    explicit PalmDetector(const std::string& log_id = "palm")
        : InferenceBackend(log_id) {}

    i32_t init(const std::string& model_path,
               f32_t score_thresh = HG_PALM_SCORE_THRESH,
               f32_t nms_thresh   = HG_PALM_NMS_THRESH);

    i32_t initEmbedded(const char* model_name);

    /**
     * Detect palms in an RGB image.
     * @param rgb      interleaved RGB, row-major
     * @param w,h      image size
     * @param out      detections sorted by score, boxes in normalised coords
     */
    i32_t detect(const u8_t* rgb, i32_t w, i32_t h,
                 std::vector<HgPalmDetection>& out);

private:
    void genAnchors();
    void decode(const std::vector<f32_t>& raw,
                const std::vector<f32_t>& score,
                std::vector<HgPalmDetection>& out) const;
    void nms(std::vector<HgPalmDetection>& dets) const;

    f32_t scoreThresh_ = HG_PALM_SCORE_THRESH;
    f32_t nmsThresh_   = HG_PALM_NMS_THRESH;

    std::vector<f32_t> anchors_;   // 2016 * 4 (cx,cy,w,h), w=h=1.0
    std::vector<f32_t> input_;
};

#endif /* HAND_PALM_DETECTOR_H */
