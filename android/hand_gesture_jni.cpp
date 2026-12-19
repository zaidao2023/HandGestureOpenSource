#include <jni.h>
#include <android/log.h>

#include "hand_gesture_api.h"
#include "hand_common.h"

#include <cstring>
#include <string>
#include <vector>

#define LOG_TAG "HandGesture"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

const char* kLabels[HG_GESTURE_NUM] = {
    "None", "Closed_Fist", "Open_Palm", "Pointing_Up",
    "Thumb_Down", "Thumb_Up", "Victory", "ILoveYou"
};

int LabelIndex(const char* s) {
    if (s == nullptr) return 0;
    for (int i = 0; i < HG_GESTURE_NUM; ++i) {
        if (std::strcmp(s, kLabels[i]) == 0) return i;
    }
    return 0;
}

inline jbyte Clamp8(float v) {
    if (v < 0.f) return 0;
    if (v > 255.f) return (jbyte)255;
    return (jbyte)(v + 0.5f);
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_handgesture_HandGestureNative_nativeBackendName(JNIEnv* env, jobject) {
    const char* name = hg_backend_name();
    return env->NewStringUTF(name != nullptr ? name : "");
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handgesture_HandGestureNative_nativeInit(JNIEnv* env, jobject,
                                                            jstring modelDir,
                                                            jint threads) {
    const char* dir = modelDir != nullptr
                          ? env->GetStringUTFChars(modelDir, nullptr)
                          : nullptr;
    HgPipeline handle = hg_pipeline_create();
    int ret = HG_API_ERR_INPUT;
    if (handle != nullptr) {
        ret = hg_pipeline_init(handle, dir, threads > 0 ? threads : 1);
    }
    if (dir != nullptr) {
        env->ReleaseStringUTFChars(modelDir, dir);
    }
    if (ret != HG_API_OK) {
        LOGE("hg_pipeline_init failed ret=%d", ret);
        if (handle != nullptr) hg_pipeline_destroy(handle);
        return 0;
    }
    LOGI("hg pipeline ready threads=%d backend=%s", threads, hg_backend_name());
    return (jlong)(intptr_t)handle;
}

// YUV_420_888 planes -> rotated RGBA (for preview) + RGB (for inference).
extern "C" JNIEXPORT jintArray JNICALL
Java_com_example_handgesture_HandGestureNative_nativeConvertNv21(JNIEnv* env, jobject,
        jlong /*handle*/, jobject yBuf, jobject uBuf, jobject vBuf,
        jint w, jint h, jint yRow, jint yPix, jint uRow, jint uPix,
        jint vRow, jint vPix, jint rotation, jobject outRgba, jobject outRgb) {
    jint dims[2] = {0, 0};
    jintArray ra = env->NewIntArray(2);
    if (w <= 0 || h <= 0) {
        env->SetIntArrayRegion(ra, 0, 2, dims);
        return ra;
    }
    const uint8_t* yPlane = (const uint8_t*)env->GetDirectBufferAddress(yBuf);
    const uint8_t* uPlane = (const uint8_t*)env->GetDirectBufferAddress(uBuf);
    const uint8_t* vPlane = (const uint8_t*)env->GetDirectBufferAddress(vBuf);
    uint8_t* rgba = (uint8_t*)env->GetDirectBufferAddress(outRgba);
    uint8_t* rgb = (uint8_t*)env->GetDirectBufferAddress(outRgb);
    if (yPlane == nullptr || uPlane == nullptr || vPlane == nullptr ||
        rgba == nullptr || rgb == nullptr) {
        env->SetIntArrayRegion(ra, 0, 2, dims);
        return ra;
    }

    int rot = ((rotation % 360) + 360) % 360;
    if (rot != 0 && rot != 90 && rot != 180 && rot != 270) rot = 0;
    const int ow = (rot == 90 || rot == 270) ? h : w;
    const int oh = (rot == 90 || rot == 270) ? w : h;

    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            int sx, sy;
            switch (rot) {
                case 90:  sx = y;         sy = h - 1 - x; break;
                case 180: sx = w - 1 - x; sy = h - 1 - y; break;
                case 270: sx = w - 1 - y; sy = x;         break;
                default:  sx = x;         sy = y;         break;
            }
            const int yv = yPlane[(size_t)sy * yRow + sx * yPix];
            const int u = uPlane[(size_t)(sy / 2) * uRow + (sx / 2) * uPix];
            const int v = vPlane[(size_t)(sy / 2) * vRow + (sx / 2) * vPix];
            const float r = yv + 1.402f * (v - 128);
            const float g = yv - 0.344136f * (u - 128) - 0.714136f * (v - 128);
            const float b = yv + 1.772f * (u - 128);
            const int idx = y * ow + x;
            rgba[idx * 4 + 0] = Clamp8(r);
            rgba[idx * 4 + 1] = Clamp8(g);
            rgba[idx * 4 + 2] = Clamp8(b);
            rgba[idx * 4 + 3] = (jbyte)255;
            rgb[idx * 3 + 0] = rgba[idx * 4 + 0];
            rgb[idx * 3 + 1] = rgba[idx * 4 + 1];
            rgb[idx * 3 + 2] = rgba[idx * 4 + 2];
        }
    }

    dims[0] = ow;
    dims[1] = oh;
    env->SetIntArrayRegion(ra, 0, 2, dims);
    return ra;
}

// Float layout:
// [0] ret, [1] numPalms, [2] numMarks, [3] numResults
// per palm: x,y,w,h,score,rot, 7*(x,y)
// per mark: 21*(x,y), presence, handedness
// per result: labelIndex, score
// timing: palm_ms, landmark_ms, embedder_ms, classifier_ms, total_ms
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_example_handgesture_HandGestureNative_nativeProcess(JNIEnv* env, jobject,
                                                               jlong handle,
                                                               jobject rgbDirect,
                                                               jint w, jint h) {
    HgPipeline pipeline = (HgPipeline)(intptr_t)handle;
    const uint8_t* rgb = rgbDirect != nullptr
                             ? (const uint8_t*)env->GetDirectBufferAddress(rgbDirect)
                             : nullptr;
    HgApiFrame frame;
    std::memset(&frame, 0, sizeof(frame));
    int ret = HG_API_ERR_INPUT;
    if (pipeline != nullptr && rgb != nullptr && w > 0 && h > 0) {
        ret = hg_pipeline_process(pipeline, rgb, w, h, &frame);
    }

    const int np = ret >= 0 ? frame.num_palms : 0;
    const int nm = ret >= 0 ? frame.num_marks : 0;
    const int nr = ret >= 0 ? frame.num_results : 0;
    const int total = 4 + np * 20 + nm * 44 + nr * 2 + 5;
    std::vector<jfloat> buf(total, 0.f);
    int o = 0;
    buf[o++] = (jfloat)ret;
    buf[o++] = (jfloat)np;
    buf[o++] = (jfloat)nm;
    buf[o++] = (jfloat)nr;

    for (int p = 0; p < np; ++p) {
        const HgApiPalm& palm = frame.palms[p];
        buf[o++] = palm.box.x;
        buf[o++] = palm.box.y;
        buf[o++] = palm.box.w;
        buf[o++] = palm.box.h;
        buf[o++] = palm.score;
        buf[o++] = palm.rotation;
        for (int k = 0; k < HG_API_MAX_PALM_KP; ++k) {
            buf[o++] = palm.keypoints[k].x;
            buf[o++] = palm.keypoints[k].y;
        }
    }
    for (int m = 0; m < nm; ++m) {
        const HgApiLandmarks& lm = frame.marks[m];
        for (int k = 0; k < HG_API_MAX_LANDMARKS; ++k) {
            buf[o++] = lm.points[k].x;
            buf[o++] = lm.points[k].y;
        }
        buf[o++] = lm.presence;
        buf[o++] = lm.handedness;
    }
    for (int r = 0; r < nr; ++r) {
        const HgApiResult& res = frame.results[r];
        buf[o++] = (jfloat)LabelIndex(res.label);
        buf[o++] = res.score;
    }

    const double timingTotal = frame.timing.palm_ms + frame.timing.landmark_ms +
                               frame.timing.embedder_ms +
                               frame.timing.classifier_ms;
    buf[o++] = (jfloat)frame.timing.palm_ms;
    buf[o++] = (jfloat)frame.timing.landmark_ms;
    buf[o++] = (jfloat)frame.timing.embedder_ms;
    buf[o++] = (jfloat)frame.timing.classifier_ms;
    buf[o++] = (jfloat)timingTotal;

    // 调试验证用：定期输出分段耗时；检测到手势时输出标签与分数。
    static int sFrameCount = 0;
    if (sFrameCount < 3 || (sFrameCount % 60) == 0) {
        LOGI("frame %d palms=%d marks=%d results=%d | palm=%.1f lm=%.1f emb=%.1f cls=%.1f total=%.1f ms",
             sFrameCount, frame.num_palms, frame.num_marks, frame.num_results,
             frame.timing.palm_ms, frame.timing.landmark_ms,
             frame.timing.embedder_ms, frame.timing.classifier_ms, timingTotal);
    }
    if (nr > 0 && frame.num_results > 0) {
        LOGI("gesture label=%s score=%.4f", frame.results[0].label,
             frame.results[0].score);
    }
    sFrameCount++;

    jfloatArray out = env->NewFloatArray(total);
    env->SetFloatArrayRegion(out, 0, total, buf.data());
    return out;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handgesture_HandGestureNative_nativeRelease(JNIEnv*, jobject,
                                                               jlong handle) {
    HgPipeline pipeline = (HgPipeline)(intptr_t)handle;
    if (pipeline != nullptr) {
        hg_pipeline_destroy(pipeline);
    }
}
