package com.pict2obj.capture

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import com.google.ar.core.Session
import com.google.ar.core.SharedCamera
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs

/** A full-resolution photo grabbed from the shared camera stream. */
class HighResShot(
    val nv21: ByteArray,
    val width: Int,
    val height: Int,
    /** Lens and sensor settings of this exact frame (focus, exposure, distortion), when known. */
    val camera: JSONObject?,
    /** Full-resolution frame time minus the photo's ARCore frame time (0 = same sensor frame). */
    val offsetNs: Long = 0L,
)

/**
 * Runs ARCore through Camera2 "shared camera" so that an extra full-resolution YUV stream can be
 * added next to ARCore's own (tracking keeps using ARCore's 1080p image). The extra stream has the
 * same aspect ratio as ARCore's CPU image, so its intrinsics are ARCore's scaled by width ratio.
 * Every capture request feeds all streams, so a photo and an ARCore frame share a sensor timestamp.
 */
class HighResCamera(private val context: Context) {
    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var device: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private val recent = ArrayDeque<Image>()
    /** Timestamps of photos being taken: their full-resolution frames must not be dropped. */
    private val pinned = HashSet<Long>()
    private var request: CaptureRequest.Builder? = null
    private var aeLockAvailable = false
    /** Sensor areas (pixel-array coordinates) used to map the lens calibration onto our images. */
    @Volatile private var activeArray: Rect? = null
    @Volatile private var preCorrectionArray: Rect? = null
    private var awbLockAvailable = false
    @Volatile private var locksWanted = false
    @Volatile private var arActive = false

    /** Size of the extra stream, or null when only ARCore's stream is available. */
    @Volatile var size: Size? = null
        private set

    var onError: ((String) -> Unit)? = null

    /** Capture results of the last frames, by sensor timestamp (focus breathing changes the focal length). */
    private val results = LinkedHashMap<Long, JSONObject>()

    private val captureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            val timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
            val meta = try {
                describe(result)
            } catch (e: Exception) {
                return
            }
            synchronized(results) {
                results[timestamp] = meta
                while (results.size > KEEP_RESULTS) results.remove(results.keys.first())
            }
        }
    }

    private fun describe(r: TotalCaptureResult): JSONObject = JSONObject().apply {
        r.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { put("focus_distance_diopters", it.toDouble()) }
        r.get(CaptureResult.LENS_STATE)?.let { put("lens_moving", it == CaptureResult.LENS_STATE_MOVING) }
        r.get(CaptureResult.CONTROL_AF_STATE)?.let { put("af_state", it) }
        r.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { put("exposure_time_ns", it) }
        r.get(CaptureResult.SENSOR_SENSITIVITY)?.let { put("iso", it) }
        r.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let {
            put("wb_gains_rggb", JSONArray(listOf(it.red, it.greenEven, it.greenOdd, it.blue).map(Float::toDouble)))
        }
        r.get(CaptureResult.LENS_INTRINSIC_CALIBRATION)?.let { put("lens_intrinsic_calibration", JSONArray(it.map(Float::toDouble))) }
        activeArray?.let { put("active_array", JSONArray(listOf(it.left, it.top, it.width(), it.height()))) }
        preCorrectionArray?.let { put("pre_correction_array", JSONArray(listOf(it.left, it.top, it.width(), it.height()))) }
        r.get(CaptureResult.SCALER_CROP_REGION)?.let { put("crop_region", JSONArray(listOf(it.left, it.top, it.width(), it.height()))) }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            r.get(CaptureResult.LENS_DISTORTION)?.let { put("lens_distortion", JSONArray(it.map(Float::toDouble))) }
            r.get(CaptureResult.DISTORTION_CORRECTION_MODE)?.let { put("distortion_correction_mode", it) }
        }
    }

    /**
     * Real intrinsics (fx, fy, cx, cy) of a [width] × [height] image of this stream, from the lens
     * calibration of that frame ([meta] from [cameraInfo]). They follow focus breathing, unlike
     * ARCore's fixed values (which were up to 8 % off on some sessions). Null when unknown.
     * The calibration is in pre-correction array pixels; the stream is the crop region, cut to
     * the stream's aspect ratio around its centre, then scaled.
     */
    fun intrinsicsFor(meta: JSONObject?, width: Int, height: Int): FloatArray? {
        val calib = meta?.optJSONArray("lens_intrinsic_calibration") ?: return null
        val active = activeArray ?: return null
        if (calib.length() < 4 || width <= 0 || height <= 0) return null
        val pre = preCorrectionArray
        // Pre-correction → active-array coordinates.
        val offX = if (pre != null) (active.left - pre.left).toDouble() else 0.0
        val offY = if (pre != null) (active.top - pre.top).toDouble() else 0.0
        val crop = meta.optJSONArray("crop_region")
        var rx = crop?.optDouble(0, 0.0) ?: 0.0
        var ry = crop?.optDouble(1, 0.0) ?: 0.0
        var rw = crop?.optDouble(2, active.width().toDouble()) ?: active.width().toDouble()
        var rh = crop?.optDouble(3, active.height().toDouble()) ?: active.height().toDouble()
        if (rw <= 0 || rh <= 0) return null
        val aspect = width.toDouble() / height
        if (rw / rh > aspect) {
            val w = rh * aspect
            rx += (rw - w) / 2
            rw = w
        } else {
            val h = rw / aspect
            ry += (rh - h) / 2
            rh = h
        }
        val s = width / rw
        val fx = calib.optDouble(0) * s
        val fy = calib.optDouble(1) * s
        // Pixel-centre convention, as in ScanWriter.Intrinsics.scaled.
        val cx = (calib.optDouble(2) - offX - rx + 0.5) * s - 0.5
        val cy = (calib.optDouble(3) - offY - ry + 0.5) * s - 0.5
        if (listOf(fx, fy, cx, cy).any { it.isNaN() || it.isInfinite() } || fx <= 0 || fy <= 0) return null
        return floatArrayOf(fx.toFloat(), fy.toFloat(), cx.toFloat(), cy.toFloat())
    }

    /** The capture result closest to [timestampNs], within the matching tolerance. */
    fun cameraInfo(timestampNs: Long): JSONObject? = synchronized(results) {
        results.entries.minByOrNull { abs(it.key - timestampNs) }
            ?.takeIf { abs(it.key - timestampNs) <= MATCH_TOLERANCE_NS }?.value
    }

    @SuppressLint("MissingPermission")
    fun open(session: Session) {
        val t = HandlerThread("high-res-camera").also { it.start() }
        thread = t
        val h = Handler(t.looper)
        handler = h
        val shared = session.sharedCamera
        val cameraId = session.cameraConfig.cameraId
        val cpu = session.cameraConfig.imageSize
        val manager = context.getSystemService(CameraManager::class.java)
        try {
            val characteristics = manager.getCameraCharacteristics(cameraId)
            aeLockAvailable = characteristics.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) == true
            activeArray = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            preCorrectionArray = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                characteristics.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
            } else {
                null
            }
            awbLockAvailable = characteristics.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) == true
            val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val aspect = cpu.width.toFloat() / cpu.height
            val best = map?.getOutputSizes(ImageFormat.YUV_420_888)
                ?.filter { abs(it.width.toFloat() / it.height - aspect) < 0.02f && it.width > cpu.width }
                ?.maxByOrNull { it.width.toLong() * it.height }
            if (best != null) {
                reader = ImageReader.newInstance(best.width, best.height, ImageFormat.YUV_420_888, KEEP_IMAGES + MAX_PINNED + 2).apply {
                    setOnImageAvailableListener({ r -> onImage(r) }, h)
                }
                size = best
                shared.setAppSurfaces(cameraId, listOf(reader!!.surface))
            } else {
                shared.setAppSurfaces(cameraId, emptyList())
            }
            manager.openCamera(cameraId, shared.createARDeviceStateCallback(deviceCallback(session, shared), h), h)
        } catch (e: Exception) {
            Log.e(TAG, "Opening shared camera failed", e)
            onError?.invoke(e.message ?: "camera")
        }
    }

    private fun deviceCallback(session: Session, shared: SharedCamera) = object : CameraDevice.StateCallback() {
        override fun onOpened(camera: CameraDevice) {
            device = camera
            createCaptureSession(session, shared, camera, withExtraStream = reader != null)
        }

        override fun onDisconnected(camera: CameraDevice) {
            camera.close()
            device = null
        }

        override fun onError(camera: CameraDevice, error: Int) {
            Log.e(TAG, "Camera error $error")
            camera.close()
            device = null
            onError?.invoke("camera error $error")
        }
    }

    private fun createCaptureSession(session: Session, shared: SharedCamera, camera: CameraDevice, withExtraStream: Boolean) {
        try {
            val builder = camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
            val surfaces = shared.arCoreSurfaces.toMutableList()
            if (withExtraStream) reader?.surface?.let { surfaces += it }
            surfaces.forEach { builder.addTarget(it) }
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
            // Never lock on a fresh session: exposure has not converged yet (relocked in onActive).
            applyLocks(builder, false)
            request = builder
            val callback = object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(cs: CameraCaptureSession) {
                    captureSession = cs
                    try {
                        cs.setRepeatingRequest(builder.build(), captureCallback, handler)
                    } catch (e: Exception) {
                        Log.e(TAG, "setRepeatingRequest failed", e)
                    }
                }

                override fun onConfigureFailed(cs: CameraCaptureSession) {
                    Log.w(TAG, "Capture session refused (extra stream: $withExtraStream)")
                    if (withExtraStream) {
                        // The camera cannot add a full-resolution stream: carry on with ARCore's only.
                        size = null
                        shared.setAppSurfaces(session.cameraConfig.cameraId, emptyList())
                        createCaptureSession(session, shared, camera, withExtraStream = false)
                    } else {
                        onError?.invoke("capture session")
                    }
                }

                override fun onActive(cs: CameraCaptureSession) {
                    if (arActive) return
                    try {
                        session.resume()
                        arActive = true
                        shared.setCaptureCallback(captureCallback, handler)
                        // Back from a pause during a capture: let exposure settle, then lock again.
                        if (locksWanted) handler?.postDelayed({ if (locksWanted) setExposureLocked(true) }, RELOCK_DELAY_MS)
                    } catch (e: Exception) {
                        Log.e(TAG, "ARCore resume failed", e)
                        onError?.invoke("resume")
                    }
                }
            }
            camera.createCaptureSession(surfaces, shared.createARSessionStateCallback(callback, handler), handler)
        } catch (e: Exception) {
            Log.e(TAG, "createCaptureSession failed", e)
            onError?.invoke(e.message ?: "capture session")
        }
    }

    /**
     * Freezes (or releases) auto-exposure and auto white balance at their current values, so every
     * photo of the scan has the same brightness and colours. Focus stays automatic.
     * Returns false when the camera cannot lock them (or is not open in shared mode).
     */
    fun setExposureLocked(locked: Boolean): Boolean {
        locksWanted = locked
        val h = handler ?: return false
        if (!aeLockAvailable && !awbLockAvailable) return false
        h.post {
            val builder = request ?: return@post
            val cs = captureSession ?: return@post
            try {
                applyLocks(builder, locked)
                cs.setRepeatingRequest(builder.build(), captureCallback, h)
            } catch (e: Exception) {
                Log.w(TAG, "Exposure lock failed", e)
            }
        }
        return true
    }

    private fun applyLocks(builder: CaptureRequest.Builder, locked: Boolean) {
        if (aeLockAvailable) builder.set(CaptureRequest.CONTROL_AE_LOCK, locked)
        if (awbLockAvailable) builder.set(CaptureRequest.CONTROL_AWB_LOCK, locked)
    }

    private fun onImage(r: ImageReader) {
        val image = try {
            r.acquireNextImage()
        } catch (e: IllegalStateException) {
            null
        } ?: return
        synchronized(recent) {
            recent.addLast(image)
            // Drop the oldest frames, except those a photo in progress is waiting for.
            val iterator = recent.iterator()
            var excess = recent.size - KEEP_IMAGES
            while (excess > 0 && iterator.hasNext()) {
                val old = iterator.next()
                if (pinned.none { abs(old.timestamp - it) <= NEAR_TOLERANCE_NS }) {
                    iterator.remove()
                    old.close()
                }
                excess--
            }
            // Never hold every buffer of the reader, or the camera would drop the next frames.
            // Drop first the frame farthest from every photo in progress.
            while (recent.size > KEEP_IMAGES + MAX_PINNED) {
                val drop = recent.maxByOrNull { img -> pinned.minOfOrNull { abs(img.timestamp - it) } ?: Long.MAX_VALUE } ?: break
                recent.remove(drop)
                drop.close()
            }
        }
    }

    /**
     * Call on the GL thread when a photo is triggered: keeps the full-resolution frame with this
     * timestamp until [take] collects it, even if the saving thread is slow (heavy CPU load made
     * close-ups fall back to 1080p).
     */
    fun pin(timestampNs: Long) {
        if (size == null) return
        synchronized(recent) {
            if (pinned.size >= MAX_PINNED) pinned.minOrNull()?.let { pinned.remove(it) }
            pinned += timestampNs
        }
    }

    /**
     * The full-resolution photo taken at [timestampNs], waiting briefly for it if needed.
     * Returns null when it does not arrive (then the caller falls back to ARCore's image).
     */
    fun take(timestampNs: Long, timeoutMs: Long = 800): HighResShot? {
        if (size == null) return null
        try {
            return takePinned(timestampNs, timeoutMs)
        } finally {
            synchronized(recent) { pinned.remove(timestampNs) }
        }
    }

    /** Why the last [take] found no full-resolution frame (for the scan's debug notes), or null. */
    @Volatile var lastMiss: String? = null
        private set

    /**
     * Prefers the frame of the same sensor exposure; when the full-resolution stream skipped it
     * (glb-build-179: 43 of 96 close-ups fell back to 1080p although that exposure had a capture
     * result), takes the nearest frame within [NEAR_TOLERANCE_NS]. The photo is taken while the
     * phone is held still, so a frame or two later shows the same view.
     */
    private fun takePinned(timestampNs: Long, timeoutMs: Long): HighResShot? {
        val deadline = System.currentTimeMillis() + timeoutMs
        lastMiss = null
        while (true) {
            val (match, newest) = synchronized(recent) {
                val nearest = recent.minByOrNull { abs(it.timestamp - timestampNs) }
                val newestTs = recent.lastOrNull()?.timestamp ?: 0L
                val d = nearest?.let { abs(it.timestamp - timestampNs) } ?: Long.MAX_VALUE
                // Exact frame, or the best near one once no closer frame can still arrive.
                val pick = nearest?.takeIf {
                    d <= MATCH_TOLERANCE_NS || (d <= NEAR_TOLERANCE_NS && newestTs > timestampNs + MATCH_TOLERANCE_NS)
                }
                pick?.let { recent.remove(it) }
                pick to newestTs
            }
            if (match != null) {
                return try {
                    HighResShot(
                        ImageQuality.toNv21(match), match.width, match.height,
                        cameraInfo(match.timestamp), match.timestamp - timestampNs,
                    )
                } finally {
                    match.close()
                }
            }
            val late = newest > timestampNs + NEAR_TOLERANCE_NS
            if (late || System.currentTimeMillis() > deadline) {
                val (oldest, count) = synchronized(recent) { (recent.firstOrNull()?.timestamp ?: 0L) to recent.size }
                lastMiss = "no full-res frame within ${NEAR_TOLERANCE_NS / 1_000_000} ms: " +
                    (if (late) "stream moved on" else "timed out") +
                    ", kept $count frames from ${(oldest - timestampNs) / 1_000_000} to ${(newest - timestampNs) / 1_000_000} ms"
                return null
            }
            Thread.sleep(5)
        }
    }

    /** Call after ARCore's session.pause(). */
    fun close() {
        arActive = false
        try {
            captureSession?.close()
        } catch (e: Exception) {
            Log.w(TAG, "close capture session", e)
        }
        captureSession = null
        request = null
        device?.close()
        device = null
        synchronized(recent) {
            recent.forEach { it.close() }
            recent.clear()
            pinned.clear()
        }
        reader?.close()
        reader = null
        thread?.quitSafely()
        thread = null
        handler = null
    }

    private companion object {
        const val TAG = "HighResCamera"
        const val KEEP_IMAGES = 4
        const val MATCH_TOLERANCE_NS = 20_000_000L
        /** A frame this close in time to the photo still shows the same view (phone held still). */
        const val NEAR_TOLERANCE_NS = 70_000_000L
        const val RELOCK_DELAY_MS = 1000L
        const val MAX_PINNED = 3
        const val KEEP_RESULTS = 60
    }
}
