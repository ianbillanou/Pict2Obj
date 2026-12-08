package com.pict2obj.ar

import android.app.Activity
import android.content.Context
import android.graphics.Bitmap
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.Log
import android.view.MotionEvent
import android.view.Surface
import android.view.ViewConfiguration
import com.google.ar.core.Anchor
import com.google.ar.core.ArCoreApk
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.LightEstimate
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.UnavailableDeviceNotCompatibleException
import com.google.ar.core.exceptions.UnavailableUserDeclinedInstallationException
import com.pict2obj.capture.EngineError
import com.pict2obj.render.BackgroundRenderer
import com.pict2obj.render.PrimitiveRenderer
import com.pict2obj.render.VertexBatch
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import javax.microedition.khronos.egl.EGL10
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.egl.EGLDisplay
import javax.microedition.khronos.opengles.GL10
import kotlin.math.atan2
import kotlin.math.hypot

enum class ArGuidance { Starting, FindSurface, TapToPlace, Ready, TrackingLost, TooDark, MovingTooFast, NotEnoughDetail }

data class ArPhotoState(
    val guidance: ArGuidance = ArGuidance.Starting,
    val placed: Boolean = false,
    val scalePercent: Int = 100,
    val recording: Boolean = false,
    val recordingSeconds: Int = 0,
    val error: EngineError? = null,
)

sealed interface ArPhotoEvent {
    data class PhotoSaved(val file: File) : ArPhotoEvent
    data class VideoSaved(val file: File) : ArPhotoEvent
    data object SaveFailed : ArPhotoEvent
}

/**
 * AR photo/video mode: shows the object's 3D model standing on a real surface, at real size,
 * anchored in the room, and saves photos or videos of the mix into the object's folder.
 * ARCore and GL work run on the GLSurfaceView thread; JPEG encoding runs on [io].
 */
class ArPhotoEngine(
    context: Context,
    private val scanDir: File,
    model: GlbModel,
) : GLSurfaceView.Renderer {
    private val appContext = context.applicationContext
    private val _state = MutableStateFlow(ArPhotoState())
    val state: StateFlow<ArPhotoState> = _state.asStateFlow()

    private val _events = Channel<ArPhotoEvent>(Channel.BUFFERED)
    val events = _events.receiveAsFlow()

    private var session: Session? = null
    private var installRequested = false
    private var surfaceView: GLSurfaceView? = null

    private val background = BackgroundRenderer()
    private val primitives = PrimitiveRenderer()
    private val modelRenderer = ModelRenderer(model)
    private val batch = VertexBatch()
    private var textureBoundTo: Session? = null
    private var viewportWidth = 1
    private var viewportHeight = 1
    private var geometryDirty = true

    private val projection = FloatArray(16)
    private val view = FloatArray(16)
    private val viewProjection = FloatArray(16)
    private val modelMatrix = FloatArray(16)
    private val tint = floatArrayOf(1f, 1f, 1f)

    // Object placement. Position/yaw/scale are set on the UI thread and read on the GL thread.
    private var anchor: Anchor? = null
    private var dragPosition: FloatArray? = null
    private var dragOffset: FloatArray? = null
    @Volatile private var yaw = 0f
    @Volatile private var scale = 1f
    private val modelCenterX = (model.min[0] + model.max[0]) / 2
    private val modelCenterZ = (model.min[2] + model.max[2]) / 2
    private val modelFloor = model.min[1]

    private sealed interface GlAction {
        data class Tap(val x: Float, val y: Float) : GlAction
        data class Drag(val x: Float, val y: Float) : GlAction
        data object DragEnd : GlAction
    }
    private val actions = ConcurrentLinkedQueue<GlAction>()

    @Volatile private var photoRequested = false
    @Volatile private var recordRequested = false
    @Volatile private var stopRequested = false
    @Volatile private var recorder: VideoRecorder? = null
    private val io = Executors.newSingleThreadExecutor()

    // ---- Lifecycle (main thread) ----

    fun attach(view: GLSurfaceView) {
        surfaceView = view
    }

    fun resume(activity: Activity) {
        if (session == null) {
            try {
                if (ArCoreApk.getInstance().requestInstall(activity, !installRequested) ==
                    ArCoreApk.InstallStatus.INSTALL_REQUESTED
                ) {
                    installRequested = true
                    return
                }
                session = createSession(activity)
            } catch (e: UnavailableUserDeclinedInstallationException) {
                fail(EngineError.ArCoreDeclined, e)
                return
            } catch (e: UnavailableDeviceNotCompatibleException) {
                fail(EngineError.DeviceNotSupported, e)
                return
            } catch (e: Exception) {
                fail(EngineError.Unknown, e)
                return
            }
        }
        try {
            session?.resume()
        } catch (e: CameraNotAvailableException) {
            fail(EngineError.CameraUnavailable, e)
            session = null
            return
        }
        surfaceView?.onResume()
    }

    fun pause() {
        finishRecordingNow()
        surfaceView?.onPause()
        session?.pause()
    }

    fun close() {
        pause()
        io.shutdown()
        session?.close()
        session = null
        surfaceView = null
    }

    private fun createSession(activity: Activity): Session {
        val s = Session(activity)
        val filter = CameraConfigFilter(s).setFacingDirection(CameraConfig.FacingDirection.BACK)
        // The photo is made from the GPU camera texture: take the sharpest one.
        s.getSupportedCameraConfigs(filter)
            .maxWithOrNull(
                compareBy<CameraConfig> { it.textureSize.width * it.textureSize.height }
                    .thenByDescending { it.imageSize.width * it.imageSize.height },
            )
            ?.let { s.cameraConfig = it }
        val config = Config(s).apply {
            focusMode = Config.FocusMode.AUTO
            planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
            updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            lightEstimationMode = Config.LightEstimationMode.AMBIENT_INTENSITY
        }
        s.configure(config)
        return s
    }

    private fun fail(error: EngineError, e: Exception) {
        Log.e(TAG, "AR session error", e)
        _state.update { it.copy(error = error) }
    }

    // ---- UI commands (main thread) ----

    fun takePhoto() {
        photoRequested = true
    }

    fun toggleRecording() {
        if (_state.value.recording) stopRequested = true else recordRequested = true
    }

    fun resetScale() {
        scale = 1f
        publishScale()
    }

    private fun publishScale() {
        val percent = Math.round(scale * 100)
        if (_state.value.scalePercent != percent) _state.update { it.copy(scalePercent = percent) }
    }

    /** Stops a running video before the GL thread pauses, so that the file is complete. */
    private fun finishRecordingNow() {
        val view = surfaceView ?: return
        if (recorder == null && !recordRequested) return
        recordRequested = false
        val done = CountDownLatch(1)
        view.queueEvent {
            stopRecording()
            done.countDown()
        }
        done.await(3, TimeUnit.SECONDS)
    }

    // ---- Touch (main thread) ----

    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private var downX = 0f
    private var downY = 0f
    private var dragging = false
    private var multiTouch = false
    private var lastAngle = 0f
    private var lastSpan = 0f

    fun onTouch(event: MotionEvent) {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                dragging = false
                multiTouch = false
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                if (dragging) actions.add(GlAction.DragEnd)
                dragging = false
                multiTouch = true
                if (event.pointerCount >= 2) {
                    lastAngle = angle(event)
                    lastSpan = span(event)
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (multiTouch) {
                    if (event.pointerCount < 2 || !_state.value.placed) return
                    val angle = angle(event)
                    val span = span(event)
                    var delta = angle - lastAngle
                    if (delta > Math.PI) delta -= (2 * Math.PI).toFloat()
                    if (delta < -Math.PI) delta += (2 * Math.PI).toFloat()
                    // Screen angles grow clockwise; turning the fingers clockwise turns the object clockwise seen from above.
                    yaw -= delta
                    if (lastSpan > 0f && span > 0f) {
                        scale = (scale * span / lastSpan).coerceIn(MIN_SCALE, MAX_SCALE)
                        publishScale()
                    }
                    lastAngle = angle
                    lastSpan = span
                } else {
                    if (!dragging && hypot(event.x - downX, event.y - downY) > touchSlop && _state.value.placed) {
                        dragging = true
                        actions.add(GlAction.Drag(downX, downY))
                    }
                    if (dragging) actions.add(GlAction.Drag(event.x, event.y))
                }
            }
            MotionEvent.ACTION_UP -> {
                if (dragging) {
                    actions.add(GlAction.DragEnd)
                } else if (!multiTouch) {
                    actions.add(GlAction.Tap(event.x, event.y))
                }
                dragging = false
                multiTouch = false
            }
            MotionEvent.ACTION_CANCEL -> {
                if (dragging) actions.add(GlAction.DragEnd)
                dragging = false
                multiTouch = false
            }
        }
    }

    private fun angle(e: MotionEvent) = atan2(e.getY(1) - e.getY(0), e.getX(1) - e.getX(0))

    private fun span(e: MotionEvent) = hypot(e.getX(1) - e.getX(0), e.getY(1) - e.getY(0))

    // ---- GL thread ----

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        background.createOnGlThread()
        primitives.createOnGlThread()
        modelRenderer.createOnGlThread()
        textureBoundTo = null
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        viewportWidth = width
        viewportHeight = height
        geometryDirty = true
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val s = session ?: return
        if (textureBoundTo !== s) {
            s.setCameraTextureName(background.textureId)
            textureBoundTo = s
            geometryDirty = true
        }
        if (geometryDirty) {
            s.setDisplayGeometry(Surface.ROTATION_0, viewportWidth, viewportHeight)
            geometryDirty = false
        }
        val frame = try {
            s.update()
        } catch (e: Exception) {
            Log.w(TAG, "session.update failed", e)
            return
        }
        val camera = frame.camera
        val tracking = camera.trackingState == TrackingState.TRACKING
        if (tracking) {
            camera.getProjectionMatrix(projection, 0, 0.01f, 50f)
            camera.getViewMatrix(view, 0)
            Matrix.multiplyMM(viewProjection, 0, projection, 0, view, 0)
            updateTint(frame.lightEstimate)
            handleActions(s, frame)
            updateGuidance(s)
        } else {
            actions.clear()
            setGuidance(trackingGuidance(camera.trackingFailureReason))
        }
        val position = objectPosition()
        if (position != null) computeModelMatrix(position)
        val showObject = tracking && position != null

        if (photoRequested) {
            photoRequested = false
            drawScene(frame, showObject, overlays = false)
            capturePhoto()
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        }
        drawScene(frame, showObject, overlays = tracking)

        if (stopRequested) {
            stopRequested = false
            stopRecording()
        }
        if (recordRequested) {
            recordRequested = false
            startRecording()
        }
        recorder?.let { rec ->
            rec.drawFrame {
                GLES20.glViewport(0, 0, rec.width, rec.height)
                GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
                drawScene(frame, showObject, overlays = false)
            }
            GLES20.glViewport(0, 0, viewportWidth, viewportHeight)
            val seconds = (rec.elapsedMs / 1000).toInt()
            if (_state.value.recordingSeconds != seconds) _state.update { it.copy(recordingSeconds = seconds) }
        }
    }

    private fun drawScene(frame: Frame, showObject: Boolean, overlays: Boolean) {
        background.draw(frame)
        if (overlays && anchor == null) drawPlanes()
        if (showObject) modelRenderer.draw(viewProjection, modelMatrix, tint)
    }

    private fun handleActions(session: Session, frame: Frame) {
        while (true) {
            when (val action = actions.poll() ?: break) {
                is GlAction.Tap -> placeAt(frame, action.x, action.y)
                is GlAction.Drag -> {
                    val floorY = anchor?.pose?.ty() ?: continue
                    val hit = floorPoint(action.x, action.y, floorY) ?: continue
                    val offset = dragOffset ?: run {
                        val current = objectPosition() ?: return@run floatArrayOf(0f, 0f, 0f)
                        floatArrayOf(current[0] - hit[0], 0f, current[2] - hit[2]).also { dragOffset = it }
                    }
                    dragPosition = floatArrayOf(hit[0] + offset[0], floorY, hit[2] + offset[2])
                }
                GlAction.DragEnd -> {
                    dragPosition?.let { p ->
                        anchor?.detach()
                        anchor = session.createAnchor(Pose.makeTranslation(p[0], p[1], p[2]))
                    }
                    dragPosition = null
                    dragOffset = null
                }
            }
        }
    }

    /** A tap puts the object on the surface under the finger (first placement or move). */
    private fun placeAt(frame: Frame, x: Float, y: Float) {
        val hit = frame.hitTest(x, y).firstOrNull { hit ->
            val trackable = hit.trackable
            trackable is Plane && trackable.type == Plane.Type.HORIZONTAL_UPWARD_FACING && trackable.subsumedBy == null
        } ?: return
        val first = anchor == null
        anchor?.detach()
        // Keep only the position: the object stays upright whatever the plane's slight tilt.
        val p = hit.hitPose.translation
        anchor = hit.trackable.createAnchor(Pose.makeTranslation(p[0], p[1], p[2]))
        if (first) {
            // Face the camera with the side that was photographed first.
            val cam = frame.camera.pose.translation
            yaw = atan2(cam[0] - p[0], cam[2] - p[2])
            _state.update { it.copy(placed = true) }
        }
    }

    private fun objectPosition(): FloatArray? {
        dragPosition?.let { return it }
        val a = anchor ?: return null
        if (a.trackingState == TrackingState.STOPPED) return null
        return a.pose.translation
    }

    private fun computeModelMatrix(position: FloatArray) {
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.translateM(modelMatrix, 0, position[0], position[1], position[2])
        Matrix.rotateM(modelMatrix, 0, Math.toDegrees(yaw.toDouble()).toFloat(), 0f, 1f, 0f)
        val s = scale
        Matrix.scaleM(modelMatrix, 0, s, s, s)
        Matrix.translateM(modelMatrix, 0, -modelCenterX, -modelFloor, -modelCenterZ)
    }

    /** Where the ray under screen point (x, y) meets the horizontal plane at height [floorY]. */
    private fun floorPoint(x: Float, y: Float, floorY: Float): FloatArray? {
        val inverse = FloatArray(16)
        if (!Matrix.invertM(inverse, 0, viewProjection, 0)) return null
        val ndcX = 2f * x / viewportWidth - 1f
        val ndcY = 1f - 2f * y / viewportHeight
        val near = unproject(inverse, ndcX, ndcY, -1f)
        val far = unproject(inverse, ndcX, ndcY, 1f)
        val dy = far[1] - near[1]
        if (dy >= -1e-6f) return null // Looking at or above the horizon.
        val t = (floorY - near[1]) / dy
        if (t < 0f) return null
        return floatArrayOf(near[0] + t * (far[0] - near[0]), floorY, near[2] + t * (far[2] - near[2]))
    }

    private fun unproject(inverse: FloatArray, x: Float, y: Float, z: Float): FloatArray {
        val out = FloatArray(4)
        Matrix.multiplyMV(out, 0, inverse, 0, floatArrayOf(x, y, z, 1f), 0)
        return floatArrayOf(out[0] / out[3], out[1] / out[3], out[2] / out[3])
    }

    /** Mild colour correction so the model follows the room's light (its colours come from photos). */
    private fun updateTint(estimate: LightEstimate) {
        if (estimate.state != LightEstimate.State.VALID) return
        val cc = FloatArray(4)
        estimate.getColorCorrection(cc, 0)
        val intensity = cc[3] / MID_GREY
        for (i in 0..2) {
            val target = (1f + LIGHT_STRENGTH * (cc[i] * intensity - 1f)).coerceIn(0.7f, 1.25f)
            tint[i] += 0.1f * (target - tint[i])
        }
    }

    private fun drawPlanes() {
        val s = session ?: return
        s.getAllTrackables(Plane::class.java)
            .filter { it.trackingState == TrackingState.TRACKING && it.subsumedBy == null && it.type == Plane.Type.HORIZONTAL_UPWARD_FACING }
            .forEach { plane ->
                val model = FloatArray(16).also { plane.centerPose.toMatrix(it, 0) }
                val polygon = plane.polygon
                val count = polygon.limit() / 2
                if (count < 3) return@forEach
                batch.clear()
                val local = FloatArray(4)
                val world = FloatArray(4)
                fun add(x: Float, z: Float) {
                    local[0] = x; local[1] = 0f; local[2] = z; local[3] = 1f
                    Matrix.multiplyMV(world, 0, model, 0, local, 0)
                    batch.add(world[0], world[1], world[2], COLOR_PLANE)
                }
                add(0f, 0f)
                for (i in 0..count) {
                    val j = i % count
                    add(polygon.get(j * 2), polygon.get(j * 2 + 1))
                }
                GLES20.glEnable(GLES20.GL_BLEND)
                GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
                primitives.draw(GLES20.GL_TRIANGLE_FAN, batch.toArray(), viewProjection)
                GLES20.glDisable(GLES20.GL_BLEND)
            }
    }

    private fun updateGuidance(session: Session) {
        val guidance = when {
            anchor != null -> ArGuidance.Ready
            session.getAllTrackables(Plane::class.java).any {
                it.trackingState == TrackingState.TRACKING && it.type == Plane.Type.HORIZONTAL_UPWARD_FACING
            } -> ArGuidance.TapToPlace
            else -> ArGuidance.FindSurface
        }
        setGuidance(guidance)
    }

    private fun setGuidance(guidance: ArGuidance) {
        if (_state.value.guidance != guidance) _state.update { it.copy(guidance = guidance) }
    }

    private fun trackingGuidance(reason: TrackingFailureReason): ArGuidance = when (reason) {
        TrackingFailureReason.INSUFFICIENT_LIGHT -> ArGuidance.TooDark
        TrackingFailureReason.EXCESSIVE_MOTION -> ArGuidance.MovingTooFast
        TrackingFailureReason.INSUFFICIENT_FEATURES -> ArGuidance.NotEnoughDetail
        TrackingFailureReason.NONE ->
            if (_state.value.guidance == ArGuidance.Starting) ArGuidance.Starting else ArGuidance.TrackingLost
        else -> ArGuidance.TrackingLost
    }

    private fun capturePhoto() {
        val width = viewportWidth
        val height = viewportHeight
        val pixels = ByteBuffer.allocateDirect(width * height * 4).order(ByteOrder.nativeOrder())
        GLES20.glReadPixels(0, 0, width, height, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, pixels)
        val file = ArMedia.newPhotoFile(scanDir)
        io.execute {
            try {
                val raw = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                pixels.position(0)
                raw.copyPixelsFromBuffer(pixels)
                // GL rows start at the bottom.
                val flip = android.graphics.Matrix().apply { postScale(1f, -1f) }
                val photo = Bitmap.createBitmap(raw, 0, 0, width, height, flip, false)
                raw.recycle()
                val tmp = File(file.path + ".tmp")
                tmp.outputStream().buffered().use { photo.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, it) }
                photo.recycle()
                check(tmp.renameTo(file)) { "rename failed" }
                _events.trySend(ArPhotoEvent.PhotoSaved(file))
            } catch (e: Exception) {
                Log.e(TAG, "Saving photo failed", e)
                file.delete()
                _events.trySend(ArPhotoEvent.SaveFailed)
            }
        }
    }

    private fun startRecording() {
        if (recorder != null) return
        val file = ArMedia.newVideoFile(scanDir)
        try {
            recorder = VideoRecorder.start(appContext, file, viewportWidth, viewportHeight)
            _state.update { it.copy(recording = true, recordingSeconds = 0) }
        } catch (e: Exception) {
            Log.e(TAG, "Starting video failed", e)
            _events.trySend(ArPhotoEvent.SaveFailed)
        }
    }

    private fun stopRecording() {
        val rec = recorder ?: return
        recorder = null
        val ok = rec.stop()
        _state.update { it.copy(recording = false, recordingSeconds = 0) }
        _events.trySend(if (ok) ArPhotoEvent.VideoSaved(rec.file) else ArPhotoEvent.SaveFailed)
    }

    /** Picks an RGBA8888 + depth config that a video encoder surface can also use. */
    class RecordableConfigChooser : GLSurfaceView.EGLConfigChooser {
        override fun chooseConfig(egl: EGL10, display: EGLDisplay): EGLConfig {
            val base = intArrayOf(
                EGL10.EGL_RED_SIZE, 8, EGL10.EGL_GREEN_SIZE, 8, EGL10.EGL_BLUE_SIZE, 8, EGL10.EGL_ALPHA_SIZE, 8,
                EGL10.EGL_DEPTH_SIZE, 16, EGL10.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
            )
            choose(egl, display, base + intArrayOf(VideoRecorder.RECORDABLE_ATTRIBUTE, 1, EGL10.EGL_NONE))?.let { return it }
            return checkNotNull(choose(egl, display, base + intArrayOf(EGL10.EGL_NONE))) { "No EGL config" }
        }

        private fun choose(egl: EGL10, display: EGLDisplay, attributes: IntArray): EGLConfig? {
            val configs = arrayOfNulls<EGLConfig>(1)
            val count = IntArray(1)
            if (!egl.eglChooseConfig(display, attributes, configs, 1, count) || count[0] == 0) return null
            return configs[0]
        }

        private companion object {
            const val EGL_OPENGL_ES2_BIT = 4
        }
    }

    private companion object {
        const val TAG = "ArPhotoEngine"
        const val MIN_SCALE = 0.1f
        const val MAX_SCALE = 10f
        const val MID_GREY = 0.466f
        const val LIGHT_STRENGTH = 0.5f
        const val JPEG_QUALITY = 95
        val COLOR_PLANE = floatArrayOf(1f, 1f, 1f, 0.25f)
    }
}
