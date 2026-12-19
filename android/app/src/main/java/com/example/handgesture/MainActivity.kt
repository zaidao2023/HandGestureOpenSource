package com.example.handgesture

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.RectF
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.media.ImageReader
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.util.Locale
import kotlin.math.abs

class MainActivity : AppCompatActivity() {

    private lateinit var handText: TextView
    private lateinit var previewCanvas: PreviewCanvasView

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var previewSize: Size? = null
    private var sensorOrientation = 0

    private var handHandle = 0L
    private var camThread: HandlerThread? = null
    private var camHandler: Handler? = null
    private var handThread: HandlerThread? = null
    private var handHandler: Handler? = null

    private var rgbaBuf: ByteBuffer? = null
    private var rgbBuf: ByteBuffer? = null
    private var handSnap: ByteBuffer? = null
    private var bmpA: Bitmap? = null
    private var bmpB: Bitmap? = null
    private var useA = true
    private var outW = 0
    private var outH = 0

    @Volatile private var gestureBusy = false
    @Volatile private var gestureEnabled = false
    private var frameCount = 0
    private var gestureLogCount = 0
    private val gestureLabels = arrayOf(
        "None", "Closed_Fist", "Open_Palm", "Pointing_Up",
        "Thumb_Down", "Thumb_Up", "Victory", "ILoveYou"
    )

    private val frontIds = mutableListOf<String>()
    private var frontIdx = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        handText = findViewById(R.id.handText)
        previewCanvas = findViewById(R.id.previewCanvas)
        findViewById<Button>(R.id.gestureButton).setOnClickListener { toggleGesture() }
        findViewById<Button>(R.id.camButton).setOnClickListener { switchCamera() }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 1)
        } else {
            initOnce()
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) initOnce()
    }

    private var inited = false

    /**
     * TVM 后端把预编译产物放进 APK assets，首次启动拷贝到缓存目录后由 Native
     * 侧按路径加载：
     *  - tvm019：每个模型一个目录（graph.json / params.bin / <name>.so）
     *  - tvm：   4 个独立 .so
     * 其它后端模型内嵌在 libhand_gesture.so 中，这里返回 "embedded"。
     */
    private fun resolveHandModelDir(): String {
        val names019 = try {
            assets.list("tvm019") ?: emptyArray()
        } catch (_: Exception) {
            emptyArray()
        }
        if (names019.isNotEmpty()) {
            val dir = File(cacheDir, "tvm019_models")
            dir.deleteRecursively()
            dir.mkdirs()
            for (name in names019) {
                try {
                    copyAssetTree("tvm019/$name", File(dir, name))
                } catch (e: Exception) {
                    Log.e("HandGesture", "extract tvm019 model $name failed", e)
                    return "embedded"
                }
            }
            return dir.absolutePath
        }

        val names = try {
            assets.list("tvm") ?: emptyArray()
        } catch (_: Exception) {
            emptyArray()
        }
        if (names.isEmpty()) return "embedded"
        val dir = File(cacheDir, "tvm_models")
        dir.mkdirs()
        // 先清掉旧副本：APK 更新后缓存里的 .so 可能是旧版本（例如换了链接方式）。
        dir.listFiles()?.forEach { it.delete() }
        for (name in names.filter { it.endsWith(".so") }) {
            val out = File(dir, name)
            try {
                assets.open("tvm/$name").use { input ->
                    FileOutputStream(out).use { output -> input.copyTo(output) }
                }
            } catch (e: Exception) {
                Log.e("HandGesture", "extract tvm model $name failed", e)
                return "embedded"
            }
        }
        return dir.absolutePath
    }

    /** 递归拷贝 assets 中的一个文件/目录。 */
    private fun copyAssetTree(assetPath: String, outFile: File) {
        val children = try {
            assets.list(assetPath) ?: emptyArray()
        } catch (_: Exception) {
            emptyArray()
        }
        if (children.isEmpty()) {
            outFile.parentFile?.mkdirs()
            assets.open(assetPath).use { input ->
                FileOutputStream(outFile).use { output -> input.copyTo(output) }
            }
        } else {
            outFile.mkdirs()
            for (child in children) {
                copyAssetTree("$assetPath/$child", File(outFile, child))
            }
        }
    }

    private fun initOnce() {
        if (inited) return
        inited = true
        camThread = HandlerThread("camera").also { it.start() }
        camHandler = Handler(camThread!!.looper)
        handThread = HandlerThread("hand").also { it.start() }
        handHandler = Handler(handThread!!.looper)
        handHandler?.post {
            val modelDir = resolveHandModelDir()
            // 线程数可由 intent 覆盖，便于真机 A/B：
            //   adb shell am start -n com.example.handgesture/.MainActivity --ei threads 4
            // 两个后端的甜点不同（真机实测）：v0.19 的 arm_cpu 调度 2 线程最优，
            // tirx 的 TIR 并行粒度粗，8 线程更快。
            val defaultThreads = if (HandGestureNative.nativeBackendName() == "tvm") 8 else 2
            val threads = intent.getIntExtra("threads", defaultThreads)
            handHandle = HandGestureNative.nativeInit(modelDir, threads)
            Log.i("HandGesture", "hand nativeInit handle=$handHandle threads=$threads modelDir=$modelDir")
            runOnUiThread { if (handHandle == 0L) handText.text = "hand init failed" }
        }
        openCamera()
    }

    private fun switchCamera() {
        if (frontIds.size < 2) return
        frontIdx = (frontIdx + 1) % frontIds.size
        captureSession?.close(); captureSession = null
        imageReader?.close(); imageReader = null
        cameraDevice?.close(); cameraDevice = null
        releaseBuffers()
        openCamera()
    }

    private fun releaseBuffers() {
        gestureBusy = false
        rgbaBuf = null; rgbBuf = null; handSnap = null
        bmpA = null; bmpB = null
        outW = 0; outH = 0
    }

    private fun openCamera() {
        val mgr = getSystemService(CAMERA_SERVICE) as CameraManager
        frontIds.clear()
        for (id in mgr.cameraIdList) {
            val ch = mgr.getCameraCharacteristics(id)
            if (ch.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT) {
                frontIds.add(id)
            }
        }
        if (frontIds.isEmpty()) frontIds.add(mgr.cameraIdList[0])
        frontIdx %= frontIds.size
        val cameraId = frontIds[frontIdx]
        val chars = mgr.getCameraCharacteristics(cameraId)
        sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0

        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val sizes = map?.getOutputSizes(ImageFormat.YUV_420_888) ?: emptyArray()
        previewSize = pickNativeSize(sizes)
        Log.i("HandGesture", "camera=$cameraId previewSize=$previewSize so=$sensorOrientation")

        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) return
        mgr.openCamera(cameraId, object : CameraDevice.StateCallback() {
            override fun onOpened(cam: CameraDevice) { cameraDevice = cam; createSession() }
            override fun onDisconnected(cam: CameraDevice) { cam.close() }
            override fun onError(cam: CameraDevice, err: Int) {
                runOnUiThread { handText.text = "camera error $err" }
                cam.close()
            }
        }, camHandler)
    }

    private fun pickNativeSize(sizes: Array<Size>): Size {
        if (sizes.isEmpty()) return Size(1280, 720)
        val dm = resources.displayMetrics
        val tw = previewCanvas.width.takeIf { it > 0 } ?: dm.widthPixels
        val th = previewCanvas.height.takeIf { it > 0 } ?: dm.heightPixels
        val target = th.toFloat() / tw
        var best = sizes[0]
        var bestScore = Float.MAX_VALUE
        for (s in sizes) {
            val score = abs(s.width.toFloat() / s.height - target)
            if (score < bestScore - 0.01f ||
                (abs(score - bestScore) <= 0.01f && s.width.toLong() * s.height > best.width.toLong() * best.height)
            ) {
                best = s; bestScore = score
            }
        }
        return best
    }

    private fun createSession() {
        val cam = cameraDevice ?: return
        val ps = previewSize ?: return
        val reader = ImageReader.newInstance(ps.width, ps.height, ImageFormat.YUV_420_888, 3)
        imageReader?.close()
        imageReader = reader
        reader.setOnImageAvailableListener({ r -> onImage(r) }, camHandler)
        val surface = reader.surface
        cam.createCaptureSession(listOf(surface), object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(session: CameraCaptureSession) {
                captureSession = session
                val req = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    addTarget(surface)
                }.build()
                session.setRepeatingRequest(req, null, camHandler)
            }
            override fun onConfigureFailed(session: CameraCaptureSession) {
                runOnUiThread { handText.text = "session failed" }
            }
        }, camHandler)
    }

    private fun rotationOutSize(w: Int, h: Int): Pair<Int, Int> {
        val rot = ((sensorOrientation % 360) + 360) % 360
        return if (rot == 90 || rot == 270) Pair(h, w) else Pair(w, h)
    }

    private fun onImage(reader: ImageReader) {
        val img = try { reader.acquireLatestImage() } catch (e: Exception) { null } ?: return
        try {
            val w = img.width
            val h = img.height
            val (ow, oh) = rotationOutSize(w, h)
            if (ow <= 0 || oh <= 0) return

            var rgba = rgbaBuf
            var rgb = rgbBuf
            if (rgba == null || rgba.capacity() < ow * oh * 4) {
                rgba = ByteBuffer.allocateDirect(ow * oh * 4)
                rgbaBuf = rgba
            }
            if (rgb == null || rgb.capacity() < ow * oh * 3) {
                rgb = ByteBuffer.allocateDirect(ow * oh * 3)
                rgbBuf = rgb
            }
            rgba.clear(); rgb.clear()

            val yp = img.planes[0]; val up = img.planes[1]; val vp = img.planes[2]
            val tConv0 = System.nanoTime()
            val dims = HandGestureNative.nativeConvertNv21(
                0L, yp.buffer, up.buffer, vp.buffer, w, h,
                yp.rowStride, yp.pixelStride, up.rowStride, up.pixelStride,
                vp.rowStride, vp.pixelStride, sensorOrientation, rgba, rgb
            )
            val convMs = (System.nanoTime() - tConv0) / 1e6
            val dimW = dims[0]; val dimH = dims[1]
            if (dimW <= 0 || dimH <= 0) return
            if (dimW != outW || dimH != outH) {
                outW = dimW; outH = dimH
                bmpA = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
                bmpB = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            }
            val bmp = if (useA) bmpA!! else bmpB!!
            useA = !useA
            rgba.position(0); rgba.limit(outW * outH * 4)
            val tCopy0 = System.nanoTime()
            bmp.copyPixelsFromBuffer(rgba)
            val copyMs = (System.nanoTime() - tCopy0) / 1e6
            previewCanvas.post { previewCanvas.setFrame(bmp) }
            if (++frameCount % 60 == 0) {
                Log.i("HandGesture", "preprocess conv=${"%.1f".format(convMs)}ms copy=${"%.1f".format(copyMs)}ms ${outW}x${outH}")
            }

            if (gestureEnabled && handHandle != 0L && !gestureBusy) {
                val need = outW * outH * 3
                var snap = handSnap
                if (snap == null || snap.capacity() < need) {
                    snap = ByteBuffer.allocateDirect(need)
                    handSnap = snap
                }
                snap.clear()
                rgb.position(0); rgb.limit(need)
                snap.put(rgb)
                snap.rewind()
                gestureBusy = true
                handHandler?.post {
                    val r = HandGestureNative.nativeProcess(handHandle, snap, outW, outH)
                    gestureBusy = false
                    if (r.size >= 4) {
                        if (gestureLogCount++ % 30 == 0) {
                            Log.i("HandGesture", "process ret=${r[0].toInt()} palms=${r[1].toInt()} marks=${r[2].toInt()} results=${r[3].toInt()}")
                        }
                        if (r[0] >= 0f) onHandResult(r)
                    }
                }
            }
        } catch (e: Exception) {
            Log.w("HandGesture", "onImage err ${e.message}")
        } finally {
            img.close()
        }
    }

    private fun onHandResult(r: FloatArray) {
        val np = r[1].toInt()
        val nm = r[2].toInt()
        val nr = r[3].toInt()
        var o = 4
        val dw = outW
        val dh = outH
        val palms = ArrayList<HandPalm>(np)
        repeat(np) {
            val x = r[o++] * dw; val y = r[o++] * dh
            val w = r[o++] * dw; val h = r[o++] * dh
            val score = r[o++]; val rot = r[o++]
            val kp = FloatArray(14)
            for (i in 0 until 14) {
                kp[i] = if (i % 2 == 0) r[o++] * dw else r[o++] * dh
            }
            palms.add(HandPalm(RectF(x, y, x + w, y + h), score, rot, kp))
        }
        val marks = ArrayList<HandMark>(nm)
        repeat(nm) {
            val pts = FloatArray(42)
            for (i in 0 until 42) {
                pts[i] = if (i % 2 == 0) r[o++] * dw else r[o++] * dh
            }
            val pres = r[o++]
            val handed = r[o++]
            marks.add(HandMark(pts, pres, handed))
        }
        var label = "None"
        var score = 0f
        repeat(nr) {
            val li = r[o++].toInt()
            val sc = r[o++]
            if (li in gestureLabels.indices) {
                label = gestureLabels[li]
                score = sc
            }
        }
        val palmMs = r[o++].toDouble()
        val landmarkMs = r[o++].toDouble()
        val embedderMs = r[o++].toDouble()
        val classifierMs = r[o++].toDouble()
        val totalMs = r[o++].toDouble()
        val overlay = HandGestureOverlay(palms, marks, label, score)
        if (gestureLogCount++ % 30 == 0) {
            Log.i("HandGesture", "overlay palms=${palms.size} marks=${marks.size} label=$label score=$score total=${"%.1f".format(totalMs)}ms")
        }
        runOnUiThread {
            previewCanvas.setHandGesture(overlay, dw, dh)
            handText.text = String.format(
                Locale.US,
                "手势 %.1f ms | palm %.1f lm %.1f emb %.1f cls %.1f | %s %.2f",
                totalMs, palmMs, landmarkMs, embedderMs, classifierMs, label, score
            )
        }
    }

    private fun toggleGesture() {
        gestureEnabled = !gestureEnabled
        if (!gestureEnabled) {
            gestureBusy = false
            handSnap = null
            previewCanvas.setHandGesture(null)
            handText.text = ""
        }
        findViewById<Button>(R.id.gestureButton).text =
            if (gestureEnabled) "手势: 开" else "手势: 关"
    }

    override fun onDestroy() {
        super.onDestroy()
        captureSession?.close()
        imageReader?.close()
        cameraDevice?.close()
        if (handHandle != 0L) HandGestureNative.nativeRelease(handHandle)
        camThread?.quitSafely()
        handThread?.quitSafely()
    }
}
