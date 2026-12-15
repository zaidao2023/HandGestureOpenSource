#ifndef HAND_GESTURE_API_H
#define HAND_GESTURE_API_H

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(HG_BUILD_DLL)
#    define HG_API __declspec(dllexport)
#  else
#    define HG_API __declspec(dllimport)
#  endif
#else
#  if defined(HG_BUILD_DLL)
#    define HG_API __attribute__((visibility("default")))
#  else
#    define HG_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HG_API_MAX_PALMS      16
#define HG_API_MAX_MARKS      16
#define HG_API_MAX_RESULTS    16
#define HG_API_MAX_LANDMARKS  21
#define HG_API_MAX_PALM_KP    7
#define HG_API_LABEL_LEN      64

#define HG_API_OK             0
#define HG_API_ERR_MODEL     (-1)
#define HG_API_ERR_INPUT     (-2)

typedef struct HgApiPoint {
    float x;
    float y;
    float z;
} HgApiPoint;

typedef struct HgApiRect {
    float x;
    float y;
    float w;
    float h;
} HgApiRect;

typedef struct HgApiTiming {
    double palm_ms;
    double landmark_ms;
    double embedder_ms;
    double classifier_ms;
} HgApiTiming;

typedef struct HgApiPalm {
    HgApiRect box;
    float score;
    float rotation;
    HgApiPoint keypoints[HG_API_MAX_PALM_KP];
    int num_keypoints;
} HgApiPalm;

typedef struct HgApiLandmarks {
    HgApiPoint points[HG_API_MAX_LANDMARKS];
    HgApiPoint world[HG_API_MAX_LANDMARKS];
    float presence;
    float handedness;
} HgApiLandmarks;

typedef struct HgApiResult {
    char label[HG_API_LABEL_LEN];
    float score;
    int hand_index;
} HgApiResult;

typedef struct HgApiFrame {
    int num_palms;
    int num_marks;
    int num_results;
    HgApiPalm palms[HG_API_MAX_PALMS];
    HgApiLandmarks marks[HG_API_MAX_MARKS];
    HgApiResult results[HG_API_MAX_RESULTS];
    HgApiTiming timing;
} HgApiFrame;

typedef struct HgPipelineImpl* HgPipeline;

HG_API const char* hg_backend_name(void);

HG_API HgPipeline hg_pipeline_create(void);

HG_API int hg_pipeline_init(HgPipeline handle, const char* model_dir,
                            int intra_op_threads);

HG_API int hg_pipeline_process(HgPipeline handle, const uint8_t* rgb,
                               int width, int height, HgApiFrame* out_frame);

HG_API void hg_pipeline_destroy(HgPipeline handle);

#ifdef __cplusplus
}
#endif

#endif /* HAND_GESTURE_API_H */
