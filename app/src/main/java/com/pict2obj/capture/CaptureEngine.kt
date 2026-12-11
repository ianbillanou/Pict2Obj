package com.pict2obj.capture

import android.app.Activity
import android.content.Context
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.Log
import android.view.Surface
import com.google.ar.core.Anchor
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Camera
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import com.google.ar.core.exceptions.UnavailableDeviceNotCompatibleException
import com.google.ar.core.exceptions.UnavailableUserDeclinedInstallationException
import com.pict2obj.render.BackgroundRenderer
import com.pict2obj.render.PrimitiveRenderer
import com.pict2obj.render.VertexBatch
import com.pict2obj.scans.ScanRepository
import com.pict2obj.scans.ScanWriter
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import java.util.EnumSet

enum class CapturePhase { Placing, Capturing, Finished }

/** Overview: one walk-around with the whole object in frame. Close: detail photos of the surface. */
enum class CapturePass { Overview, Close }

enum class DistanceStatus { TooClose, Good, TooFar }

enum class EngineError { DeviceNotSupported, ArCoreDeclined, CameraUnavailable, Unknown }

data class CaptureEngineState(
    val phase: CapturePhase = CapturePhase.Placing,
    val guidance: Guidance = Guidance.StartingCamera,
    val boxPlaced: Boolean = false,
    val box: CaptureBox = CaptureBox(),
    val photoCount: Int = 0,
    val filledSectors: Int = 0,
    val totalSectors: Int = 0,
    val lastIssue: QualityIssue? = null,
    val error: EngineError? = null,
    val imageSize: String = "",
    val sheetPhotoCount: Int = 0,
    val sheetVisible: Boolean = false,
    val boxOnSheet: Boolean = false,
    val coverage: List<Boolean> = emptyList(),
    val currentSector: Int? = null,
    /** Camera azimuth around the object, rounded to [AZIMUTH_STEP_DEG] to limit UI updates. */
    val cameraAzimuthDeg: Float = 0f,
    val pass: CapturePass = CapturePass.Overview,
    val distanceStatus: DistanceStatus? = null,
    /** Current camera-to-object-centre distance, in centimetres. */
    val distanceCm: Int = 0,
    val goodDistanceCm: IntRange = 0..0,
    /** 0..1 share of the close-up direction tiles filled (each wants 3 sharp photos). */
    val surfaceProgress: Float = 0f,
    /** Close pass: screen direction (degrees, 0 = right, 90 = down) of the least-covered tile, null when on screen. */
    val targetArrowDeg: Float? = null,
    val highResolution: Boolean = false,
)

const val AZIMUTH_STEP_DEG = 5f

sealed interface CaptureEvent {
    data object PhotoTaken : CaptureEvent
    data class PhotoRejected(val issue: QualityIssue) : CaptureEvent
}

/**
 * Owns the ARCore session and renders the AR view. The ARCore/GL work runs on the
 * GLSurfaceView render thread; JPEG encoding and quality checks run on [io].
 */
class CaptureEngine(
    private val repository: ScanRepository,
    context: Context,
    private val wantHighResolution: Boolean,
    private val wantExposureLock: Boolean = true,
    /** Sheet format chosen in Settings, recorded in the scan (detection recognises both). */
    private val sheetFormat: SheetFormat = SheetFormat.A4,
) : GLSurfaceView.Renderer {
    private val _state = MutableStateFlow(CaptureEngineState())
    val state: StateFlow<CaptureEngineState> = _state.asStateFlow()

    private val _events = Channel<CaptureEvent>(Channel.BUFFERED)
    val events = _events.receiveAsFlow()

    private var session: Session? = null
    private val highRes = HighResCamera(context.applicationContext).apply {
        onError = { Log.e(TAG, "High-res camera: $it"); _state.update { s -> s.copy(error = EngineError.CameraUnavailable) } }
    }
    private var sharedCamera = false
    @Volatile private var cameraOpenPending = false
    private var installRequested = false
    private var surfaceView: GLSurfaceView? = null

    private val background = BackgroundRenderer()
    private val primitives = PrimitiveRenderer()
    private val batch = VertexBatch()
    private var textureBoundTo: Session? = null
    private var viewportWidth = 0
    private var viewportHeight = 0
    private var geometryDirty = true

    private val projection = FloatArray(16)
    private val view = FloatArray(16)
    private val viewProjection = FloatArray(16)

    private val taps = ConcurrentLinkedQueue<FloatArray>()
    @Volatile private var phase = CapturePhase.Placing
    @Volatile private var box = CaptureBox()
    @Volatile private var manualShotRequested = false
    private var anchor: Anchor? = null
    private var anchorPoseAtStart: Pose? = null

    // Live marker-sheet tracking: the box is auto-placed on the sheet and then follows it on screen.
    private val tracker = Executors.newSingleThreadExecutor()
    private val trackerBusy = AtomicBoolean(false)
    private var lastTrackNs = 0L
    @Volatile private var liveSheet: Pose? = null
    @Volatile private var liveSheetTimeNs = 0L
    @Volatile private var boxOnSheet = false
    @Volatile private var lastFrameTimestamp = 0L

    private val coverage = CoverageModel()
    @Volatile private var pass = CapturePass.Overview
    private var surface: DirectionCoverage? = null
    val sectors: List<CoverageModel.Sector> get() = coverage.sectors
    // io only grabs the full-resolution frame (fast) so the next shot can trigger right away;
    // saver does the slow part (quality check, sheet detection, JPEG) in order.
    private val io = Executors.newSingleThreadExecutor()
    private val saver = Executors.newSingleThreadExecutor()
    private val savesPending = AtomicInteger(0)
    private var writer: ScanWriter? = null
    private val shotInFlight = AtomicBoolean(false)
    private var lastShotTimeNs = 0L
    private val acceptedSharpness = mutableListOf<Double>()
    private val acceptedSharpnessFull = mutableListOf<Double>()

    private var previousPose: Pose? = null
    private var previousTimestamp = 0L
    private var smoothedLinearSpeed = 0f
    private var smoothedAngularSpeed = 0f

    init {
        _state.update { it.copy(totalSectors = coverage.size, coverage = coverage.snapshot().toList()) }
    }

    fun actions(): CaptureActions = object : CaptureActions {
        override fun onBoxChange(box: CaptureBox) = updateBox(box)
        override fun onConfirmBox() = startCapture()
        override fun onStartClosePass() = startClosePass()
        override fun onManualShot() = requestManualShot()
        override fun onFinish() = finish()
    }

    fun attach(view: GLSurfaceView) {
        surfaceView = view
    }

    /** Call from Activity onResume. Returns false while ARCore is being installed. */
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
            // In shared-camera mode ARCore is resumed by HighResCamera once Camera2 is streaming.
            if (sharedCamera) cameraOpenPending = true else session?.resume()
        } catch (e: CameraNotAvailableException) {
            fail(EngineError.CameraUnavailable, e)
            session = null
            return
        }
        surfaceView?.onResume()
    }

    fun pause() {
        surfaceView?.onPause()
        session?.pause()
        if (sharedCamera) {
            highRes.close()
            cameraOpenPending = false
        }
    }

    fun close() {
        pause()
        io.execute {
            saver.execute { writer?.finish() }
            saver.shutdown()
        }
        io.shutdown()
        tracker.shutdown()
        session?.close()
        session = null
        surfaceView = null
    }

    private fun createSession(activity: Activity): Session {
        val s = if (wantHighResolution) {
            try {
                Session(activity, EnumSet.of(Session.Feature.SHARED_CAMERA)).also { sharedCamera = true }
            } catch (e: Exception) {
                Log.w(TAG, "Shared camera unavailable, using ARCore's image only", e)
                Session(activity)
            }
        } else {
            Session(activity)
        }
        val filter = CameraConfigFilter(s).setFacingDirection(CameraConfig.FacingDirection.BACK)
        s.getSupportedCameraConfigs(filter)
            .maxByOrNull { it.imageSize.width * it.imageSize.height }
            ?.let { best ->
                s.cameraConfig = best
                _state.update { it.copy(imageSize = "${best.imageSize.width}×${best.imageSize.height}") }
            }
        val config = Config(s).apply {
            focusMode = Config.FocusMode.AUTO
            planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
            updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            lightEstimationMode = Config.LightEstimationMode.DISABLED
        }
        s.configure(config)
        return s
    }

    private fun fail(error: EngineError, e: Exception) {
        Log.e(TAG, "AR session error", e)
        _state.update { it.copy(error = error) }
    }

    // ---- UI commands (main thread) ----

    fun onTap(x: Float, y: Float) {
        if (phase == CapturePhase.Placing) taps.add(floatArrayOf(x, y))
    }

    fun updateBox(newBox: CaptureBox) {
        box = newBox
        _state.update { it.copy(box = newBox) }
    }

    /** Runs on the GL thread, between ARCore updates, so the anchor can be moved safely. */
    fun startCapture() {
        val view = surfaceView
        if (view != null) view.queueEvent { startCaptureOnGlThread() } else startCaptureOnGlThread()
    }

    private fun startCaptureOnGlThread() {
        if (phase != CapturePhase.Placing) return
        // The box followed the live sheet while placing; pin it there for the whole capture.
        // During the capture it stays on this anchor: close-ups see only a few markers at a
        // grazing angle, and following those detections made the box jump (build 133-144).
        val s = session
        val sheet = if (boxOnSheet) freshSheet(lastFrameTimestamp) else null
        if (s != null && sheet != null) {
            try {
                val pinned = s.createAnchor(sheet)
                anchor?.detach()
                anchor = pinned
            } catch (e: Exception) {
                Log.w(TAG, "Re-anchoring on the sheet failed", e)
            }
        }
        val start = anchor?.pose ?: return
        anchorPoseAtStart = start
        val base = start.translation
        surface = DirectionCoverage()
        writer = ScanWriter(repository.newScanDirectory(), box, base, highRes.size?.let { "${it.width}x${it.height}" })
        // The camera is never locked any more: re-issuing the Camera2 request with AE/AWB lock
        // disturbed ARCore tracking (the box moved, reported on glb-build-168). Instead the 3D step
        // equalises brightness and colours from each photo's exposure, ISO and white-balance gains.
        writer?.exposureLocked = false
        writer?.equalizeColors = wantExposureLock && sharedCamera
        writer?.selectedSheetFormat = sheetFormat.name
        phase = CapturePhase.Capturing
        _state.update { it.copy(phase = CapturePhase.Capturing) }
    }

    fun startClosePass() {
        pass = CapturePass.Close
        _state.update { it.copy(pass = CapturePass.Close) }
    }

    fun requestManualShot() {
        manualShotRequested = true
    }

    fun finish() {
        phase = CapturePhase.Finished
        io.execute { saver.execute { writer?.finish() } }
        _state.update { it.copy(phase = CapturePhase.Finished, guidance = Guidance.Finished) }
    }

    // ---- GL thread ----

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        background.createOnGlThread()
        primitives.createOnGlThread()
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
        if (sharedCamera && cameraOpenPending) {
            cameraOpenPending = false
            highRes.open(s)
            _state.update { it.copy(highResolution = highRes.size != null) }
        }
        val frame = try {
            s.update()
        } catch (e: Exception) {
            Log.w(TAG, "session.update failed", e)
            return
        }
        val camera = frame.camera
        background.draw(frame)

        if (camera.trackingState != TrackingState.TRACKING) {
            taps.clear()
            previousPose = null
            setGuidance(trackingGuidance(camera.trackingFailureReason))
            return
        }

        camera.getProjectionMatrix(projection, 0, 0.03f, 30f)
        camera.getViewMatrix(view, 0)
        Matrix.multiplyMM(viewProjection, 0, projection, 0, view, 0)

        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)

        lastFrameTimestamp = frame.timestamp
        trackSheet(frame, camera)

        when (phase) {
            CapturePhase.Placing -> drawPlacing(s, frame)
            CapturePhase.Capturing -> drawCapturing(frame, camera)
            CapturePhase.Finished -> boxBase(frame.timestamp)?.let { drawBox(it, COLOR_BOX_DONE) }
        }
    }

    /** Where the box stands: on the live sheet when it was placed there, else on its anchor. */
    private fun boxBase(nowNs: Long): FloatArray? {
        if (boxOnSheet && phase == CapturePhase.Placing) freshSheet(nowNs)?.let { return it.translation }
        return anchor?.pose?.translation
    }

    private fun freshSheet(nowNs: Long): Pose? =
        liveSheet?.takeIf { abs(nowNs - liveSheetTimeNs) < SHEET_MAX_AGE_NS }

    private fun placeBoxOnSheet(session: Session, sheet: Pose) {
        anchor = session.createAnchor(sheet)
        boxOnSheet = true
        // Align the box with the sheet edges; a box is symmetric under 180° turns.
        val x = sheet.xAxis
        val yaw = ((Math.toDegrees(atan2(x[2].toDouble(), x[0].toDouble())) % 180 + 180) % 180).toFloat()
        box = box.copy(yawDeg = yaw)
        _state.update { it.copy(boxPlaced = true, boxOnSheet = true, box = box) }
    }

    /** Looks for the marker sheet a few times per second, off the GL thread. */
    private fun trackSheet(frame: Frame, camera: Camera) {
        if (phase == CapturePhase.Finished) return
        if (frame.timestamp - lastTrackNs < SHEET_TRACK_INTERVAL_NS || !trackerBusy.compareAndSet(false, true)) return
        val image = try {
            frame.acquireCameraImage()
        } catch (e: Exception) {
            trackerBusy.set(false)
            return
        }
        val width = image.width
        val height = image.height
        val luma = try {
            ImageQuality.lumaPlane(image)
        } finally {
            image.close()
        }
        lastTrackNs = frame.timestamp
        val cameraPose = camera.pose
        val intr = camera.imageIntrinsics
        val focal = intr.focalLength
        val principal = intr.principalPoint
        val timestamp = frame.timestamp
        try {
            tracker.execute {
                try {
                    val k = sheetIntrinsics(timestamp, null, width, height, ScanWriter.Intrinsics(focal[0], focal[1], principal[0], principal[1])).first
                    MarkerSheet.locate(luma, width, height, k.fx, k.fy, k.cx, k.cy)?.let { found ->
                        val world = cameraPose.compose(found.cameraToSheet.inverse())
                        liveSheet = smooth(liveSheet?.takeIf { abs(timestamp - liveSheetTimeNs) < SHEET_MAX_AGE_NS }, world)
                        liveSheetTimeNs = timestamp
                        if (!_state.value.sheetVisible) _state.update { it.copy(sheetVisible = true) }
                    }
                } finally {
                    trackerBusy.set(false)
                }
            }
        } catch (e: java.util.concurrent.RejectedExecutionException) {
            trackerBusy.set(false)
        }
    }

    /** Light low-pass on the sheet position to hide detection jitter; rotation is taken as is. */
    private fun smooth(previous: Pose?, next: Pose): Pose {
        if (previous == null) return next
        val a = previous.translation
        val b = next.translation
        val t = FloatArray(3) { a[it] + 0.5f * (b[it] - a[it]) }
        return Pose(t, next.rotationQuaternion)
    }

    private fun drawPlacing(session: Session, frame: Frame) {
        val planes = session.getAllTrackables(Plane::class.java).filter {
            it.trackingState == TrackingState.TRACKING && it.subsumedBy == null &&
                it.type == Plane.Type.HORIZONTAL_UPWARD_FACING
        }
        planes.forEach { drawPlane(it) }
        if (anchor == null) drawFeaturePoints(frame)

        taps.poll()?.let { tap ->
            frame.hitTest(tap[0], tap[1]).firstOrNull { hit ->
                val trackable = hit.trackable
                // The detected polygon rarely extends under the object itself, so accept any hit
                // on the (infinite) table plane.
                trackable is Plane && trackable.type == Plane.Type.HORIZONTAL_UPWARD_FACING &&
                    trackable.subsumedBy == null
            }?.let { hit ->
                anchor?.detach()
                anchor = hit.createAnchor()
                boxOnSheet = false
                _state.update { it.copy(boxPlaced = true, boxOnSheet = false) }
            }
        }

        val sheet = freshSheet(frame.timestamp)
        if (sheet != null && anchor == null) placeBoxOnSheet(session, sheet)

        val base = boxBase(frame.timestamp)
        when {
            base != null -> {
                drawBox(base, COLOR_BOX)
                setGuidance(if (boxOnSheet) Guidance.AdjustBoxOnSheet else Guidance.AdjustBox)
            }
            planes.isEmpty() -> setGuidance(Guidance.MoveToFindSurface)
            else -> setGuidance(Guidance.TapToPlaceBox)
        }
    }

    private fun drawCapturing(frame: Frame, camera: Camera) {
        val base = boxBase(frame.timestamp) ?: return
        val b = box
        val center = b.center(base)
        val pose = camera.pose
        val camPos = pose.translation

        val dx = camPos[0] - center[0]
        val dy = camPos[1] - center[1]
        val dz = camPos[2] - center[2]
        val distance = sqrt(dx * dx + dy * dy + dz * dz)
        val elevationDeg = Math.toDegrees(asin((dy / distance).toDouble())).toFloat()
        val azimuthDeg = Math.toDegrees(atan2(dz.toDouble(), dx.toDouble())).toFloat()

        // Camera looks down its -Z axis.
        val z = pose.zAxis
        val forward = floatArrayOf(-z[0], -z[1], -z[2])
        val toCenter = floatArrayOf(-dx / distance, -dy / distance, -dz / distance)
        val aimDeg = Math.toDegrees(
            acos((forward[0] * toCenter[0] + forward[1] * toCenter[1] + forward[2] * toCenter[2]).coerceIn(-1f, 1f).toDouble()),
        )

        val intrinsics = camera.imageIntrinsics
        val dims = intrinsics.imageDimensions
        val focal = intrinsics.focalLength
        val halfFovRad = atan(min(dims[0], dims[1]) / 2f / max(focal[0], focal[1]))
        val halfFovDeg = Math.toDegrees(halfFovRad.toDouble())
        val objectHalfAngleDeg = Math.toDegrees(atan((b.boundingRadius / distance).toDouble()))
        val (linearSpeed, angularSpeed) = motion(pose, frame.timestamp)
        val steady = linearSpeed <= 0.5f && angularSpeed <= 1.2f

        drawBox(base, COLOR_BOX_CAPTURE)
        val guidance: Guidance
        var sector: Int? = null
        var contribution: DirectionCoverage.Contribution? = null

        if (pass == CapturePass.Overview) {
            sector = coverage.sectorIndexFor(elevationDeg, azimuthDeg)
            drawCoverage(center, b, camPos, sector)
            publishCoverage(sector, azimuthDeg)
            guidance = when {
                elevationDeg < 5f -> Guidance.RaisePhone
                aimDeg > 0.75 * halfFovDeg -> Guidance.AimAtObject
                objectHalfAngleDeg > 1.0 * halfFovDeg -> Guidance.MoveBack
                objectHalfAngleDeg < 0.2 * halfFovDeg -> Guidance.MoveCloser
                !steady -> Guidance.SlowDown
                sector == null || coverage.isFilled(sector) -> Guidance.MoveToEmptySpot
                else -> Guidance.HoldStill
            }
            publishDistance(null, distance, null)
            publishArrow(null)
        } else {
            val cover = surface ?: return
            // Close range, measured from the box surface (not its centre): about 12 cm, just above
            // the phone's focus limit. Big objects may stay a bit further so each photo still
            // shows a useful part of them.
            val overviewDistance = b.boundingRadius / sin(0.9f * halfFovRad)
            val gap = surfaceDistance(b, b.toLocal(camPos, base))
            val near = CLOSE_MIN_FROM_SURFACE_M
            val far = max(CLOSE_MAX_FROM_SURFACE_M, 0.5f * (overviewDistance - b.boundingRadius))
            val status = when {
                gap < near -> DistanceStatus.TooClose
                gap > far -> DistanceStatus.TooFar
                else -> DistanceStatus.Good
            }
            publishDistance(status, gap, near..far)
            val camDir = floatArrayOf(dx / distance, dy / distance, dz / distance)
            // Only sharp photos at the right distance count (blurry ones are withdrawn after analysis).
            contribution = if (status == DistanceStatus.Good) cover.contribution(elevationDeg, azimuthDeg) else null
            val currentTile = cover.tileIndexFor(elevationDeg, azimuthDeg)
            val target = cover.nextTarget(camDir)
            drawTiles(center, b, cover, camDir, currentTile, contribution != null, target)
            publishArrow(target?.takeIf { it != currentTile }?.let { arrowTowards(domePoint(center, b, cover.tiles[it].center)) })
            guidance = when {
                elevationDeg < 3f -> Guidance.RaisePhone
                status == DistanceStatus.TooFar -> Guidance.MoveCloserForDetail
                status == DistanceStatus.TooClose -> Guidance.MoveBack
                // Up close the object may be cut by the image border: only part of it must be in view.
                aimDeg > halfFovDeg + objectHalfAngleDeg -> Guidance.AimAtObject
                !steady -> Guidance.SlowDown
                contribution == null -> Guidance.MoveToUncovered
                else -> Guidance.HoldStill
            }
        }
        setGuidance(guidance)

        val cooledDown = frame.timestamp - lastShotTimeNs > MIN_SHOT_INTERVAL_NS
        val manual = manualShotRequested
        if ((guidance == Guidance.HoldStill || manual) && cooledDown && !shotInFlight.get() && savesPending.get() < MAX_PENDING_SAVES) {
            manualShotRequested = false
            takeShot(frame, camera, sector?.takeUnless { coverage.isFilled(it) }, contribution)
        }
    }

    /** Distance from a box-local point to the box surface (0 inside). */
    private fun surfaceDistance(b: CaptureBox, p: FloatArray): Float {
        val below = max(-p[1], 0f)
        return when (b.shape) {
            BoxShape.Cuboid -> {
                val dx = max(abs(p[0]) - b.width / 2f, 0f)
                val dy = max(below, p[1] - b.height)
                val dz = max(abs(p[2]) - b.depth / 2f, 0f)
                sqrt(dx * dx + dy * dy + dz * dz)
            }
            BoxShape.Dome -> {
                val r = b.domeRadius
                if (p[1] >= 0f) {
                    max(sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) - r, 0f)
                } else {
                    val radial = max(sqrt(p[0] * p[0] + p[2] * p[2]) - r, 0f)
                    sqrt(radial * radial + below * below)
                }
            }
        }
    }

    private fun publishDistance(status: DistanceStatus?, distance: Float, range: ClosedFloatingPointRange<Float>?) {
        val cm = (distance * 100).roundToInt() / 2 * 2
        val rangeCm = range?.let { (it.start * 100).roundToInt()..(it.endInclusive * 100).roundToInt() } ?: 0..0
        val current = _state.value
        if (current.distanceStatus != status || current.distanceCm != cm || current.goodDistanceCm != rangeCm) {
            _state.update { it.copy(distanceStatus = status, distanceCm = cm, goodDistanceCm = rangeCm) }
        }
    }

    private fun domeRadii(b: CaptureBox): Pair<Float, Float> =
        (0.5f * sqrt(b.width * b.width + b.depth * b.depth) + DOME_MARGIN_M) to (b.height / 2f + DOME_MARGIN_M)

    private fun domePoint(center: FloatArray, b: CaptureBox, d: FloatArray): FloatArray {
        val (h, v) = domeRadii(b)
        return floatArrayOf(center[0] + d[0] * h, center[1] + d[1] * v, center[2] + d[2] * h)
    }

    /**
     * Close pass: half-sphere of direction tiles hugging the box. A tile goes from faint white to
     * solid green as sharp close-up photos are taken from its direction. Outlines: cyan = the
     * camera's tile, about to be photographed; yellow = camera's tile, nothing new there;
     * orange = next tile to aim for.
     */
    private fun drawTiles(
        center: FloatArray,
        b: CaptureBox,
        cover: DirectionCoverage,
        camDir: FloatArray,
        current: Int?,
        willCapture: Boolean,
        target: Int?,
    ) {
        val counts = cover.counts()
        fun corner(t: DirectionCoverage.Tile, fe: Float, fa: Float): FloatArray {
            val e = t.elevationMinDeg + (t.elevationMaxDeg - t.elevationMinDeg) * fe
            val a = t.azimuthMinDeg + (t.azimuthMaxDeg - t.azimuthMinDeg) * fa
            return domePoint(center, b, DirectionCoverage.direction(e.coerceAtMost(89.5f), a))
        }
        batch.clear()
        cover.tiles.forEachIndexed { i, t ->
            val c = t.center
            val facing = c[0] * camDir[0] + c[1] * camDir[1] + c[2] * camDir[2]
            val fill = counts[i].coerceAtMost(DirectionCoverage.TARGET_VIEWS) / DirectionCoverage.TARGET_VIEWS.toFloat()
            var alpha = 0.16f + 0.54f * fill
            if (facing < 0f) alpha *= 0.45f
            // Tiles right in front of the camera sit over the object: keep them see-through.
            if (facing > 0.93f) alpha *= 0.5f
            val color = floatArrayOf(1f - 0.8f * fill, 1f - 0.1f * fill, 1f - 0.7f * fill, alpha)
            val lo = TILE_GAP
            val hi = 1f - TILE_GAP
            for (k in 0 until TILE_SEGMENTS) {
                val a0 = lo + (hi - lo) * k / TILE_SEGMENTS
                val a1 = lo + (hi - lo) * (k + 1) / TILE_SEGMENTS
                val p00 = corner(t, lo, a0); val p01 = corner(t, lo, a1)
                val p10 = corner(t, hi, a0); val p11 = corner(t, hi, a1)
                batch.add(p00, color); batch.add(p01, color); batch.add(p11, color)
                batch.add(p00, color); batch.add(p11, color); batch.add(p10, color)
            }
        }
        primitives.draw(GLES20.GL_TRIANGLES, batch.toArray(), viewProjection)

        fun outline(i: Int, color: FloatArray) {
            val t = cover.tiles[i]
            val path = ArrayList<FloatArray>()
            for (k in 0..TILE_SEGMENTS) path += corner(t, TILE_GAP, TILE_GAP + (1f - 2 * TILE_GAP) * k / TILE_SEGMENTS)
            for (k in TILE_SEGMENTS downTo 0) path += corner(t, 1f - TILE_GAP, TILE_GAP + (1f - 2 * TILE_GAP) * k / TILE_SEGMENTS)
            batch.clear()
            path.forEachIndexed { k, p ->
                batch.add(p, color)
                batch.add(path[(k + 1) % path.size], color)
            }
            primitives.draw(GLES20.GL_LINES, batch.toArray(), viewProjection, lineWidth = 6f)
        }
        if (target != null && target != current) outline(target, COLOR_TARGET_TILE)
        if (current != null) outline(current, if (willCapture) COLOR_WOULD_CAPTURE else COLOR_CURRENT)
    }

    /** Screen direction from the centre towards [world], or null when it is well inside the view. */
    private fun arrowTowards(world: FloatArray): Float? {
        val clip = FloatArray(4)
        Matrix.multiplyMV(clip, 0, viewProjection, 0, floatArrayOf(world[0], world[1], world[2], 1f), 0)
        var x = clip[0]
        var y = clip[1]
        if (clip[3] > 0f) {
            x /= clip[3]
            y /= clip[3]
            if (abs(x) < 0.75f && abs(y) < 0.75f) return null
        } else {
            x = -x
            y = -y
        }
        // NDC y points up, screen y points down.
        val deg = Math.toDegrees(atan2(-y.toDouble(), x.toDouble())).toFloat()
        return Math.round(deg / 10f) * 10f
    }

    private fun publishArrow(deg: Float?) {
        if (_state.value.targetArrowDeg != deg) _state.update { it.copy(targetArrowDeg = deg) }
    }

    /**
     * Smoothed camera speed. Raw frame-to-frame values are dominated by pose jitter
     * (a few mm over ~33 ms already reads as 0.1–0.2 m/s), which kept blocking auto-capture.
     */
    private fun motion(pose: Pose, timestamp: Long): Pair<Float, Float> {
        val previous = previousPose
        val dt = (timestamp - previousTimestamp) / 1e9f
        if (previous != null && dt <= 0f) return smoothedLinearSpeed to smoothedAngularSpeed
        previousPose = pose
        previousTimestamp = timestamp
        if (previous == null || dt > 0.5f) {
            smoothedLinearSpeed = 0f
            smoothedAngularSpeed = 0f
            return 0f to 0f
        }
        val a = pose.translation
        val b = previous.translation
        val linear = sqrt((a[0] - b[0]).sq() + (a[1] - b[1]).sq() + (a[2] - b[2]).sq()) / dt
        val dot = abs(pose.qx() * previous.qx() + pose.qy() * previous.qy() + pose.qz() * previous.qz() + pose.qw() * previous.qw())
        val angular = 2f * acos(dot.coerceAtMost(1f)) / dt
        val alpha = (dt / (SPEED_SMOOTHING_S + dt)).coerceIn(0f, 1f)
        smoothedLinearSpeed += alpha * (linear - smoothedLinearSpeed)
        smoothedAngularSpeed += alpha * (angular - smoothedAngularSpeed)
        return smoothedLinearSpeed to smoothedAngularSpeed
    }

    private fun takeShot(
        frame: Frame,
        camera: Camera,
        sector: Int?,
        contribution: DirectionCoverage.Contribution?,
    ) {
        if (anchor?.trackingState != TrackingState.TRACKING) return
        val image = try {
            frame.acquireCameraImage()
        } catch (e: NotYetAvailableException) {
            return
        } catch (e: Exception) {
            Log.w(TAG, "acquireCameraImage failed", e)
            return
        }
        val cpuWidth = image.width
        val cpuHeight = image.height
        val cpuNv21 = try {
            ImageQuality.toNv21(image)
        } finally {
            image.close()
        }
        val currentAnchor = anchor ?: return
        val startPose = anchorPoseAtStart ?: return
        // ARCore keeps correcting its world map while we walk around, which shifts the world
        // frame under the object. Expressing each camera pose relative to the object's anchor
        // (then back in the frame the box was defined in) removes that shift from the saved poses.
        val anchorNow = currentAnchor.pose
        val rawPose = camera.pose
        val objectRelative = startPose.compose(anchorNow.inverse()).compose(rawPose)
        val rawCameraToWorld = FloatArray(16).also { rawPose.toMatrix(it, 0) }
        val anchorMatrix = FloatArray(16).also { anchorNow.toMatrix(it, 0) }
        val intr = camera.imageIntrinsics
        val focal = intr.focalLength
        val principal = intr.principalPoint
        val cpuIntrinsics = ScanWriter.Intrinsics(focal[0], focal[1], principal[0], principal[1])
        val timestamp = frame.timestamp
        val shotPass = pass
        val target = writer ?: return

        shotInFlight.set(true)
        if (sharedCamera) highRes.pin(timestamp)
        lastShotTimeNs = timestamp
        // Count the views now so the dots update at once and the next shot aims elsewhere;
        // withdrawn below if the photo is rejected.
        if (shotPass == CapturePass.Close && contribution != null) surface?.commit(contribution)
        savesPending.incrementAndGet()
        io.execute {
            // Prefer the full-resolution frame with the same sensor timestamp; same field of
            // view as ARCore's image, so intrinsics scale with the width ratio.
            var miss: String? = null
            val full = try {
                if (sharedCamera) highRes.take(timestamp).also { if (it == null) miss = highRes.lastMiss } else null
            } catch (e: Exception) {
                Log.w(TAG, "Full-resolution grab failed", e)
                miss = "error: ${e.javaClass.simpleName}"
                null
            } finally {
                shotInFlight.set(false)
            }
            saver.execute {
                try {
                    val nv21 = full?.nv21 ?: cpuNv21
                    val width = full?.width ?: cpuWidth
                    val height = full?.height ?: cpuHeight
                    val arcoreIntrinsics = if (full != null) cpuIntrinsics.scaled(full.width.toFloat() / cpuWidth) else cpuIntrinsics
                    val cameraMeta = full?.camera ?: if (sharedCamera) highRes.cameraInfo(timestamp) else null
                    val (intrinsics, fromCamera2) = sheetIntrinsics(timestamp, cameraMeta, width, height, arcoreIntrinsics)

                    val report = ImageQuality.analyze(nv21, width, height)
                    val issue = qualityIssue(report, full != null)
                    if (issue != null) {
                        contribution?.let { surface?.withdraw(it) }
                        _state.update { it.copy(lastIssue = issue, surfaceProgress = surface?.progress() ?: 0f) }
                        _events.trySend(CaptureEvent.PhotoRejected(issue))
                    } else {
                        val sheet = MarkerSheet.locate(nv21, width, height, intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy)
                        target.addFrame(
                            nv21, width, height, objectRelative, sheet, rawCameraToWorld, anchorMatrix,
                            intrinsics, report.sharpness, sector, timestamp,
                            pass = if (shotPass == CapturePass.Overview) "overview" else "close",
                            imageSource = if (full != null) "full_resolution" else "arcore_cpu",
                            camera = cameraMeta,
                            intrinsicsSource = if (fromCamera2) "camera2" else "arcore",
                            arcoreIntrinsics = arcoreIntrinsics,
                            fullResOffsetMs = full?.let { it.offsetNs / 1e6 },
                            fullResMiss = miss,
                        )
                        (if (full != null) acceptedSharpnessFull else acceptedSharpness) += report.sharpness
                        sector?.let { coverage.markFilled(it) }
                        val overviewDone = coverage.filledCount() >= coverage.size * OVERVIEW_DONE_FRACTION
                        if (shotPass == CapturePass.Overview && overviewDone) {
                            pass = CapturePass.Close
                        }
                        _state.update {
                            it.copy(
                                photoCount = target.frameCount,
                                sheetPhotoCount = target.sheetFrameCount,
                                filledSectors = coverage.filledCount(),
                                coverage = coverage.snapshot().toList(),
                                surfaceProgress = surface?.progress() ?: 0f,
                                pass = pass,
                                imageSize = "${width}×$height",
                                lastIssue = null,
                            )
                        }
                        _events.trySend(CaptureEvent.PhotoTaken)
                    }
                } catch (e: Exception) {
                    contribution?.let { surface?.withdraw(it) }
                    Log.e(TAG, "Saving photo failed", e)
                } finally {
                    savesPending.decrementAndGet()
                }
            }
        }
    }

    /**
     * Intrinsics for a [width] × [height] image taken at [timestampNs]: the lens calibration of
     * that very frame when the shared camera gives it and it is plausible (within 15 % of ARCore's
     * focal length), else ARCore's. Second value: true when the Camera2 values were used.
     */
    private fun sheetIntrinsics(
        timestampNs: Long,
        meta: org.json.JSONObject?,
        width: Int,
        height: Int,
        arcore: ScanWriter.Intrinsics,
    ): Pair<ScanWriter.Intrinsics, Boolean> {
        if (!sharedCamera) return arcore to false
        val k = highRes.intrinsicsFor(meta ?: highRes.cameraInfo(timestampNs), width, height) ?: return arcore to false
        val plausible = abs(k[0] / arcore.fx - 1f) < 0.15f && abs(k[1] / arcore.fy - 1f) < 0.15f &&
            k[2] in 0f..width.toFloat() && k[3] in 0f..height.toFloat()
        return if (plausible) ScanWriter.Intrinsics(k[0], k[1], k[2], k[3]) to true else arcore to false
    }

    /** Runs on [saver]. Sharpness threshold adapts to this scene: it is relative to accepted photos. */
    private fun qualityIssue(report: QualityReport, fullResolution: Boolean): QualityIssue? {
        // Sharpness scales with resolution, so each image source keeps its own reference.
        val median = (if (fullResolution) acceptedSharpnessFull else acceptedSharpness).sorted().let { if (it.isEmpty()) 0.0 else it[it.size / 2] }
        return when {
            report.meanLuma < 40 -> QualityIssue.TooDark
            report.meanLuma > 220 || report.clippedFraction > 0.25 -> QualityIssue.TooBright
            report.sharpness < max(MIN_SHARPNESS, 0.35 * median) -> QualityIssue.Blurry
            else -> null
        }
    }

    private fun drawPlane(plane: Plane) {
        val model = FloatArray(16).also { plane.centerPose.toMatrix(it, 0) }
        val polygon = plane.polygon
        val count = polygon.limit() / 2
        if (count < 3) return
        batch.clear()
        val local = FloatArray(4)
        val world = FloatArray(4)
        fun addLocal(x: Float, z: Float) {
            local[0] = x; local[1] = 0f; local[2] = z; local[3] = 1f
            Matrix.multiplyMV(world, 0, model, 0, local, 0)
            batch.add(world[0], world[1], world[2], COLOR_PLANE)
        }
        addLocal(0f, 0f)
        for (i in 0..count) {
            val j = i % count
            addLocal(polygon.get(j * 2), polygon.get(j * 2 + 1))
        }
        primitives.draw(GLES20.GL_TRIANGLE_FAN, batch.toArray(), viewProjection)
    }

    private fun drawBox(base: FloatArray, color: FloatArray) {
        batch.clear()
        box.wireframe(base).forEach { (a, b) ->
            batch.add(a, color)
            batch.add(b, color)
        }
        primitives.draw(GLES20.GL_LINES, batch.toArray(), viewProjection, lineWidth = 6f)
    }

    /**
     * Dots on a dome hugging the box (not a large sphere), so they stay in the camera view while
     * the user aims at the object, whatever the box size. Dots on the far side are dimmed.
     */
    private fun drawCoverage(center: FloatArray, b: CaptureBox, camPos: FloatArray, current: Int?) {
        val horizontalRadius = 0.5f * sqrt(b.width * b.width + b.depth * b.depth) + DOME_MARGIN_M
        val verticalRadius = b.height / 2f + DOME_MARGIN_M
        val filled = coverage.snapshot()
        val toCamera = floatArrayOf(camPos[0] - center[0], camPos[1] - center[1], camPos[2] - center[2])
        val dotSize = max(viewportWidth / 34f, 20f)

        fun position(i: Int): FloatArray {
            val d = coverage.sectors[i].direction()
            return floatArrayOf(
                center[0] + d[0] * horizontalRadius,
                center[1] + d[1] * verticalRadius,
                center[2] + d[2] * horizontalRadius,
            )
        }

        batch.clear()
        coverage.sectors.indices.forEach { i ->
            if (i == current) return@forEach
            val d = coverage.sectors[i].direction()
            val facing = d[0] * toCamera[0] + d[1] * toCamera[1] + d[2] * toCamera[2] > 0f
            val base = if (filled[i]) COLOR_FILLED else COLOR_EMPTY
            val color = if (facing) base else floatArrayOf(base[0], base[1], base[2], 0.35f)
            batch.add(position(i), color)
        }
        primitives.draw(GLES20.GL_POINTS, batch.toArray(), viewProjection, pointSize = dotSize)
        if (current != null) {
            batch.clear()
            batch.add(position(current), if (filled[current]) COLOR_FILLED else COLOR_CURRENT)
            primitives.draw(GLES20.GL_POINTS, batch.toArray(), viewProjection, pointSize = dotSize * 1.7f)
        }
    }

    private fun drawFeaturePoints(frame: Frame) {
        frame.acquirePointCloud().use { cloud ->
            val points = cloud.points
            val count = points.remaining() / 4
            if (count == 0) return
            batch.clear()
            for (i in 0 until count) {
                if (points.get(i * 4 + 3) < 0.3f) continue
                batch.add(points.get(i * 4), points.get(i * 4 + 1), points.get(i * 4 + 2), COLOR_FEATURE)
            }
            primitives.draw(GLES20.GL_POINTS, batch.toArray(), viewProjection, pointSize = max(viewportWidth / 120f, 6f))
        }
    }

    private fun publishCoverage(sector: Int?, azimuthDeg: Float) {
        val rounded = Math.round(azimuthDeg / AZIMUTH_STEP_DEG) * AZIMUTH_STEP_DEG
        val current = _state.value
        if (current.currentSector != sector || current.cameraAzimuthDeg != rounded) {
            _state.update { it.copy(currentSector = sector, cameraAzimuthDeg = rounded) }
        }
    }

    private fun setGuidance(guidance: Guidance) {
        if (_state.value.guidance != guidance) _state.update { it.copy(guidance = guidance) }
    }

    private fun trackingGuidance(reason: TrackingFailureReason): Guidance = when (reason) {
        TrackingFailureReason.INSUFFICIENT_LIGHT -> Guidance.TooDark
        TrackingFailureReason.EXCESSIVE_MOTION -> Guidance.MovingTooFast
        TrackingFailureReason.INSUFFICIENT_FEATURES -> Guidance.NotEnoughDetail
        TrackingFailureReason.NONE -> if (_state.value.guidance == Guidance.StartingCamera) Guidance.StartingCamera else Guidance.TrackingLost
        else -> Guidance.TrackingLost
    }

    private fun Float.sq() = this * this

    private companion object {
        const val TAG = "CaptureEngine"
        const val MIN_SHOT_INTERVAL_NS = 300_000_000L
        const val SHEET_TRACK_INTERVAL_NS = 250_000_000L
        const val SHEET_MAX_AGE_NS = 2_000_000_000L
        const val SPEED_SMOOTHING_S = 0.2f
        const val MIN_SHARPNESS = 10.0
        /** Close-up photos: distance from the box surface, ~15 cm: depth of field, and more of the sheet in view. */
        const val CLOSE_MIN_FROM_SURFACE_M = 0.13f
        const val CLOSE_MAX_FROM_SURFACE_M = 0.18f
        const val MAX_PENDING_SAVES = 3
        const val OVERVIEW_DONE_FRACTION = 0.9f

        val COLOR_PLANE = floatArrayOf(1f, 1f, 1f, 0.25f)
        val COLOR_BOX = floatArrayOf(0.2f, 0.8f, 1f, 1f)
        val COLOR_BOX_CAPTURE = floatArrayOf(0.2f, 0.8f, 1f, 0.6f)
        val COLOR_BOX_DONE = floatArrayOf(0.3f, 1f, 0.4f, 0.8f)
        val COLOR_EMPTY = floatArrayOf(1f, 1f, 1f, 0.7f)
        val COLOR_FILLED = floatArrayOf(0.3f, 1f, 0.4f, 0.95f)
        val COLOR_CURRENT = floatArrayOf(1f, 0.85f, 0.1f, 1f)
        val COLOR_FEATURE = floatArrayOf(1f, 0.9f, 0.3f, 0.9f)
        val COLOR_TARGET_TILE = floatArrayOf(1f, 0.55f, 0.1f, 1f)
        const val TILE_GAP = 0.08f
        const val TILE_SEGMENTS = 4
        val COLOR_WOULD_CAPTURE = floatArrayOf(0.2f, 0.9f, 1f, 1f)
        const val DOME_MARGIN_M = 0.04f
    }
}
