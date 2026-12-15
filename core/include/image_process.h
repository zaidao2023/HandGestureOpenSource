#ifndef HAND_IMAGE_PROCESS_H
#define HAND_IMAGE_PROCESS_H

#include <vector>
#include "hand_common.h"

/**
 * Resize + normalise an interleaved 3-channel image into NCHW float data.
 *
 * keep_aspect = false : stretch to dstW x dstH (used when the input is
 *                        already a square crop, e.g. the landmark model).
 * keep_aspect = true  : MediaPipe "FIT" behaviour - uniform scale to fit,
 *                        centred with zero padding on the letterbox area.
 */
void hgResizeNorm(const u8_t* src, i32_t srcW, i32_t srcH,
                  f32_t* dst, i32_t dstW, i32_t dstH,
                  f32_t mean, f32_t scale, bool keep_aspect = false);

/**
 * Crop a rotated square out of `src`, matching MediaPipe's
 * ImageTransformation: rotate the whole frame about the FRAME centre, then
 * take the square centred at (cx, cy).
 */
void hgRotateCrop(const u8_t* src, i32_t srcW, i32_t srcH,
                  f32_t cx, f32_t cy, f32_t angleRad,
                  f32_t halfSide, i32_t dstS, u8_t* dst);

#endif /* HAND_IMAGE_PROCESS_H */
