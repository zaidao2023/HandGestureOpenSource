#ifndef HAND_GESTURE_COMMON_H
#define HAND_GESTURE_COMMON_H

#include <stdint.h>
#include <vector>
#include <string>

typedef int32_t  i32_t;
typedef uint8_t  u8_t;
typedef float    f32_t;

#define HG_OK            0
#define HG_ERR_MODEL    -1
#define HG_ERR_INPUT    -2
#define HG_ERR_NMS      -3

/* ---- Palm detector (MediaPipe BlazePalm parameters) ---- */
#define HG_PALM_INPUT_SIZE      192
#define HG_PALM_NUM_LAYERS      4
#define HG_PALM_MIN_SCALE       0.1484375f
#define HG_PALM_MAX_SCALE       0.75f
#define HG_PALM_INPUT_W         192
#define HG_PALM_INPUT_H         192
#define HG_PALM_ANCHOR_OFFSET   0.5f
#define HG_PALM_NUM_ANCHORS     2016
#define HG_PALM_SCORE_THRESH    0.5f
#define HG_PALM_NMS_THRESH      0.3f
#define HG_PALM_NUM_KEYPOINTS   7

/* ---- Hand landmark ---- */
#define HG_LM_INPUT_SIZE        224
#define HG_LM_NUM_POINTS        21
#define HG_LM_MEAN              127.5f
#define HG_LM_SCALE             (1.0f / 127.5f)

/* ---- Gesture classifier ---- */
#define HG_EMBED_DIM            128
#define HG_GESTURE_NUM          8

struct HgPoint {
    f32_t x, y, z;
    HgPoint() : x(0), y(0), z(0) {}
    HgPoint(f32_t _x, f32_t _y, f32_t _z = 0.0f) : x(_x), y(_y), z(_z) {}
};

struct HgRect {
    f32_t x, y, w, h;
    HgRect() : x(0), y(0), w(0), h(0) {}
    HgRect(f32_t _x, f32_t _y, f32_t _w, f32_t _h)
        : x(_x), y(_y), w(_w), h(_h) {}
};

/** One palm detection: box in normalised [0,1] image coords + 7 keypoints. */
struct HgPalmDetection {
    HgRect               box;
    f32_t                score;
    f32_t                rotation;     // radians, from wrist->MCP vs +90 deg
    std::vector<HgPoint> keypoints;   // HG_PALM_NUM_KEYPOINTS
};

/** 21 hand landmarks in normalised [0,1] image coords. */
struct HgHandLandmarks {
    std::vector<HgPoint> points;      // HG_LM_NUM_POINTS, image-normalised
    std::vector<HgPoint> world;       // HG_LM_NUM_POINTS, metric world landmarks
    f32_t                presence;    // hand-presence score
    f32_t                handedness;  // 1 = right, 0 = left
};

struct HgGestureResult {
    std::string label;
    f32_t       score;
    int         hand_index;
};

/** Inference time per model for the most recent frame, in milliseconds. */
struct HgModelTiming {
    double palm_ms = 0.0;        // hand_detector
    double landmark_ms = 0.0;    // hand_landmarks_detector
    double embedder_ms = 0.0;    // gesture_embedder
    double classifier_ms = 0.0;  // canned_gesture_classifier
};

#endif /* HAND_GESTURE_COMMON_H */
