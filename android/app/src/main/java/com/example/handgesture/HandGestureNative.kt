package com.example.handgesture

import java.nio.ByteBuffer

object HandGestureNative {
    init {
        System.loadLibrary("hand_gesture_jni")
    }

    external fun nativeInit(modelDir: String, threads: Int): Long
    external fun nativeBackendName(): String
    external fun nativeConvertNv21(
        handle: Long,
        y: ByteBuffer, u: ByteBuffer, v: ByteBuffer,
        width: Int, height: Int,
        yRow: Int, yPix: Int, uRow: Int, uPix: Int, vRow: Int, vPix: Int,
        rotation: Int, outRgba: ByteBuffer, outRgb: ByteBuffer
    ): IntArray
    external fun nativeProcess(handle: Long, rgb: ByteBuffer, width: Int, height: Int): FloatArray
    external fun nativeRelease(handle: Long)
}
