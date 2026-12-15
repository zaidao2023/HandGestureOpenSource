package com.example.handgesture

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

data class HandPalm(
    val rect: RectF,
    val score: Float,
    val rotation: Float,
    val keypoints: FloatArray
)

data class HandMark(
    val points: FloatArray,
    val presence: Float,
    val handedness: Float
)

data class HandGestureOverlay(
    val palms: List<HandPalm>,
    val marks: List<HandMark>,
    val label: String,
    val score: Float
)

class PreviewCanvasView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null
) : View(context, attrs) {

    private var frame: Bitmap? = null
    private var handOverlay: HandGestureOverlay? = null
    private var handDetW = 0
    private var handDetH = 0

    private val palmPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        color = Color.rgb(255, 165, 0)
    }
    private val lmPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.rgb(0, 255, 0)
    }
    private val lmLinkPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        color = Color.rgb(0, 200, 255)
    }
    private val handTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 34f
        isFakeBoldText = true
        setShadowLayer(4f, 0f, 0f, Color.BLACK)
    }

    private val lmLinks = arrayOf(
        intArrayOf(0, 1), intArrayOf(1, 2), intArrayOf(2, 3), intArrayOf(3, 4),
        intArrayOf(0, 5), intArrayOf(5, 6), intArrayOf(6, 7), intArrayOf(7, 8),
        intArrayOf(5, 9), intArrayOf(9, 10), intArrayOf(10, 11), intArrayOf(11, 12),
        intArrayOf(9, 13), intArrayOf(13, 14), intArrayOf(14, 15), intArrayOf(15, 16),
        intArrayOf(13, 17), intArrayOf(17, 18), intArrayOf(18, 19), intArrayOf(19, 20),
        intArrayOf(0, 17)
    )

    fun setFrame(b: Bitmap) {
        frame = b
        invalidate()
    }

    fun setHandGesture(overlay: HandGestureOverlay?, w: Int = 0, h: Int = 0) {
        handOverlay = overlay
        if (w > 0 && h > 0) {
            handDetW = w
            handDetH = h
        }
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val b = frame ?: return
        canvas.save()
        canvas.scale(-1f, 1f, width / 2f, 0f) // 前摄镜像
        canvas.drawBitmap(b, null, RectF(0f, 0f, width.toFloat(), height.toFloat()), null)

        val ho = handOverlay
        if (ho != null) {
            val sx = if (handDetW > 0) width.toFloat() / handDetW else 1f
            val sy = if (handDetH > 0) height.toFloat() / handDetH else 1f
            for (palm in ho.palms) {
                canvas.drawRect(
                    palm.rect.left * sx, palm.rect.top * sy,
                    palm.rect.right * sx, palm.rect.bottom * sy, palmPaint
                )
            }
            for (mark in ho.marks) {
                val pts = mark.points
                for (link in lmLinks) {
                    val a = link[0] * 2
                    val b = link[1] * 2
                    if (b + 1 < pts.size) {
                        canvas.drawLine(
                            pts[a] * sx, pts[a + 1] * sy,
                            pts[b] * sx, pts[b + 1] * sy, lmLinkPaint
                        )
                    }
                }
                var i = 0
                while (i + 1 < pts.size) {
                    canvas.drawCircle(pts[i] * sx, pts[i + 1] * sy, 8f, lmPaint)
                    i += 2
                }
            }
        }
        canvas.restore()

        if (ho != null && ho.label.isNotEmpty()) {
            canvas.drawText(
                String.format(java.util.Locale.US, "%s  %.2f", ho.label, ho.score),
                16f, 70f, handTextPaint
            )
        }
    }
}
