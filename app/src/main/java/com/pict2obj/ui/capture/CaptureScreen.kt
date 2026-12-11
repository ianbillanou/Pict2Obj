package com.pict2obj.ui.capture

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.PackageManager
import android.opengl.GLSurfaceView
import android.view.MotionEvent
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.repeatOnLifecycle
import com.pict2obj.R
import com.pict2obj.capture.BoxShape
import com.pict2obj.capture.CaptureActions
import com.pict2obj.capture.CaptureBox
import com.pict2obj.capture.CapturePass
import com.pict2obj.capture.CaptureSettings
import com.pict2obj.capture.DistanceStatus
import com.pict2obj.capture.CaptureEngine
import com.pict2obj.capture.CaptureEngineState
import com.pict2obj.capture.CaptureEvent
import com.pict2obj.capture.CoverageModel
import com.pict2obj.capture.CapturePhase
import com.pict2obj.capture.EngineError
import com.pict2obj.capture.Guidance
import com.pict2obj.capture.QualityIssue
import com.pict2obj.scans.ScanRepository
import kotlin.math.roundToInt

@Composable
fun CaptureScreen(onExit: () -> Unit) {
    val context = LocalContext.current
    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED,
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        hasCameraPermission = it
    }
    LaunchedEffect(Unit) {
        if (!hasCameraPermission) permissionLauncher.launch(Manifest.permission.CAMERA)
    }
    BackHandler(onBack = onExit)

    if (hasCameraPermission) {
        ArCapture(onExit)
    } else {
        PermissionRequest(
            onRequest = { permissionLauncher.launch(Manifest.permission.CAMERA) },
            onExit = onExit,
        )
    }
}

/**
 * The ARCore session is tied to the activity and the GL surface, so the engine is UI-owned
 * framework state (remembered here) rather than living in a ViewModel.
 */
@Composable
private fun ArCapture(onExit: () -> Unit) {
    val context = LocalContext.current
    val activity = remember(context) { context.findActivity() }
    val engine = remember { CaptureEngine(ScanRepository(context), context, CaptureSettings.highResolution(context), CaptureSettings.lockExposure(context), CaptureSettings.sheetFormat(context)) }
    val actions = remember(engine) { engine.actions() }
    val state by engine.state.collectAsStateWithLifecycle()
    val haptics = LocalHapticFeedback.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle

    LifecycleResumeEffect(engine) {
        engine.resume(activity)
        onPauseOrDispose { engine.pause() }
    }
    DisposableEffect(engine) {
        onDispose { engine.close() }
    }
    LaunchedEffect(engine) {
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            engine.events.collect { event ->
                when (event) {
                    CaptureEvent.PhotoTaken -> haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                    is CaptureEvent.PhotoRejected -> haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
            }
        }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(
            factory = { ctx -> createArSurface(ctx, engine) },
            modifier = Modifier.fillMaxSize(),
        )
        CaptureOverlay(state = state, sectors = engine.sectors, actions = actions, onExit = onExit)
    }
}

@SuppressLint("ClickableViewAccessibility")
private fun createArSurface(context: Context, engine: CaptureEngine) = GLSurfaceView(context).apply {
    preserveEGLContextOnPause = true
    setEGLContextClientVersion(2)
    setEGLConfigChooser(8, 8, 8, 8, 16, 0)
    setRenderer(engine)
    renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
    setOnTouchListener { _, event ->
        if (event.action == MotionEvent.ACTION_UP) engine.onTap(event.x, event.y)
        true
    }
    engine.attach(this)
}

@Composable
private fun CaptureOverlay(
    state: CaptureEngineState,
    sectors: List<CoverageModel.Sector>,
    actions: CaptureActions,
    onExit: () -> Unit,
) {
    Box(Modifier.fillMaxSize()) {
    state.targetArrowDeg?.takeIf { state.phase == CapturePhase.Capturing && state.pass == CapturePass.Close }?.let {
        TargetArrow(it, Modifier.fillMaxSize())
    }
    Column(
        modifier = Modifier
            .fillMaxSize()
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .padding(12.dp),
    ) {
        Row(verticalAlignment = Alignment.Top) {
            OverlayPanel(Modifier.weight(1f)) {
                val error = state.error
                Text(
                    text = if (error != null) stringResource(error.textRes()) else stringResource(state.guidance.textRes()),
                    style = MaterialTheme.typography.titleMedium,
                    color = if (error != null) MaterialTheme.colorScheme.error else Color.White,
                )
                state.lastIssue?.takeIf { state.phase == CapturePhase.Capturing }?.let {
                    Text(stringResource(it.textRes()), color = Color(0xFFFFB74D), style = MaterialTheme.typography.bodyMedium)
                }
                if (state.phase == CapturePhase.Capturing) {
                    Spacer(Modifier.height(8.dp))
                    val overview = state.pass == CapturePass.Overview
                    Text(
                        stringResource(if (overview) R.string.capture_pass_overview else R.string.capture_pass_close),
                        style = MaterialTheme.typography.labelLarge,
                        color = Color(0xFF4FC3F7),
                    )
                    LinearProgressIndicator(
                        progress = {
                            if (overview) state.filledSectors / state.totalSectors.coerceAtLeast(1).toFloat() else state.surfaceProgress
                        },
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Text(
                        if (overview) {
                            stringResource(R.string.capture_progress, state.photoCount, state.filledSectors, state.totalSectors)
                        } else {
                            stringResource(R.string.capture_progress_close, state.photoCount, (state.surfaceProgress * 100).roundToInt())
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = Color.White,
                    )
                    state.distanceStatus?.let { DistanceIndicator(it, state.distanceCm, state.goodDistanceCm) }
                    if (state.photoCount > 0) {
                        Text(
                            stringResource(R.string.capture_sheet_seen, state.sheetPhotoCount, state.photoCount),
                            style = MaterialTheme.typography.bodySmall,
                            color = if (state.sheetPhotoCount > 0) Color(0xFF4CFF66) else Color.White.copy(alpha = 0.7f),
                        )
                    }
                }
            }
            Column(horizontalAlignment = Alignment.End) {
                TextButton(onClick = onExit) { Text(stringResource(R.string.capture_close), color = Color.White) }
                if (state.phase == CapturePhase.Capturing && state.pass == CapturePass.Overview) {
                    CoverageMap(
                        sectors = sectors,
                        filled = state.coverage,
                        currentSector = state.currentSector,
                        cameraAzimuthDeg = state.cameraAzimuthDeg,
                        modifier = Modifier.size(128.dp).padding(4.dp),
                    )
                }
            }
        }

        Spacer(Modifier.weight(1f))

        when (state.phase) {
            CapturePhase.Placing -> if (state.boxPlaced) {
                BoxControls(state.box, actions::onBoxChange, actions::onConfirmBox)
            }
            CapturePhase.Capturing -> CaptureControls(state, actions)
            CapturePhase.Finished -> FinishedPanel(state.photoCount, onExit)
        }
    }
    }
}

@Composable
private fun BoxControls(box: CaptureBox, onBoxChange: (CaptureBox) -> Unit, onConfirm: () -> Unit) {
    OverlayPanel(Modifier.fillMaxWidth()) {
        // A plain background makes the cut-out (object vs table) much more reliable.
        Text(
            stringResource(R.string.capture_plain_background_tip),
            style = MaterialTheme.typography.bodySmall,
            color = Color(0xFFFFD54F),
            modifier = Modifier.padding(bottom = 8.dp),
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            ShapeButton(R.string.capture_shape_cuboid, box.shape == BoxShape.Cuboid, Modifier.weight(1f)) {
                onBoxChange(box.withShape(BoxShape.Cuboid))
            }
            ShapeButton(R.string.capture_shape_dome, box.shape == BoxShape.Dome, Modifier.weight(1f)) {
                onBoxChange(box.withShape(BoxShape.Dome))
            }
        }
        if (box.shape == BoxShape.Cuboid) {
            LabeledSlider(R.string.capture_box_width, (box.width * 100).roundToInt(), box.width, 0.05f..1f) {
                onBoxChange(box.copy(width = it))
            }
            LabeledSlider(R.string.capture_box_depth, (box.depth * 100).roundToInt(), box.depth, 0.05f..1f) {
                onBoxChange(box.copy(depth = it))
            }
            LabeledSlider(R.string.capture_box_height, (box.height * 100).roundToInt(), box.height, 0.05f..1f) {
                onBoxChange(box.copy(height = it))
            }
            LabeledSlider(R.string.capture_box_rotation, box.yawDeg.roundToInt(), box.yawDeg, 0f..180f) {
                onBoxChange(box.copy(yawDeg = it))
            }
        } else {
            LabeledSlider(R.string.capture_box_diameter, (box.width * 100).roundToInt(), box.width, 0.05f..1f) {
                onBoxChange(box.asDome(it / 2f))
            }
        }
        Button(onClick = onConfirm, modifier = Modifier.fillMaxWidth().height(52.dp)) {
            Text(stringResource(R.string.capture_confirm_box))
        }
    }
}

@Composable
private fun LabeledSlider(
    @StringRes label: Int,
    displayValue: Int,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onChange: (Float) -> Unit,
) {
    Text(stringResource(label, displayValue), color = Color.White, style = MaterialTheme.typography.bodyMedium)
    Slider(value = value, onValueChange = onChange, valueRange = range, modifier = Modifier.height(36.dp))
}

@Composable
private fun CaptureControls(state: CaptureEngineState, actions: CaptureActions) {
    Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.fillMaxWidth()) {
        if (state.pass == CapturePass.Overview && state.photoCount > 0) {
            Button(onClick = actions::onStartClosePass, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.capture_go_close))
            }
            Spacer(Modifier.height(8.dp))
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Spacer(Modifier.size(110.dp))
            FilledTonalButton(
                onClick = actions::onManualShot,
                shape = CircleShape,
                // Default 24 dp side padding leaves too little room in a round button: "Phot/o".
                contentPadding = PaddingValues(0.dp),
                modifier = Modifier.size(84.dp),
            ) {
                Text(stringResource(R.string.capture_manual), maxLines = 1, softWrap = false)
            }
            OutlinedButton(
                onClick = actions::onFinish,
                enabled = state.photoCount > 0,
                modifier = Modifier.size(width = 110.dp, height = 48.dp),
            ) {
                Text(stringResource(R.string.capture_finish), color = Color.White)
            }
        }
    }
}

@Composable
private fun DistanceIndicator(status: DistanceStatus, distanceCm: Int, goodRangeCm: IntRange) {
    val (label, color) = when (status) {
        DistanceStatus.TooFar -> R.string.capture_distance_far to Color(0xFFFFB74D)
        DistanceStatus.Good -> R.string.capture_distance_good to Color(0xFF4CFF66)
        DistanceStatus.TooClose -> R.string.capture_distance_close to Color(0xFFFF6E6E)
    }
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
        Box(Modifier.size(12.dp).background(color, CircleShape))
        Spacer(Modifier.size(6.dp))
        Text(
            stringResource(label, distanceCm, goodRangeCm.first, goodRangeCm.last),
            style = MaterialTheme.typography.bodySmall,
            color = color,
        )
    }
}

@Composable
private fun ShapeButton(@StringRes label: Int, selected: Boolean, modifier: Modifier, onClick: () -> Unit) {
    if (selected) {
        Button(onClick = onClick, modifier = modifier) { Text(stringResource(label)) }
    } else {
        OutlinedButton(onClick = onClick, modifier = modifier) { Text(stringResource(label), color = Color.White) }
    }
}

@Composable
private fun FinishedPanel(photoCount: Int, onExit: () -> Unit) {
    OverlayPanel(Modifier.fillMaxWidth()) {
        Text(stringResource(R.string.capture_finished_title), style = MaterialTheme.typography.headlineSmall, color = Color.White)
        Text(stringResource(R.string.capture_finished_text, photoCount), color = Color.White)
        Spacer(Modifier.height(12.dp))
        Button(onClick = onExit, modifier = Modifier.fillMaxWidth()) { Text(stringResource(R.string.capture_back_home)) }
    }
}

@Composable
private fun OverlayPanel(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Surface(modifier = modifier, color = Color.Black.copy(alpha = 0.55f), shape = RoundedCornerShape(16.dp)) {
        Column(Modifier.padding(14.dp)) { content() }
    }
}

@Composable
private fun PermissionRequest(onRequest: () -> Unit, onExit: () -> Unit) {
    Surface(Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier.windowInsetsPadding(WindowInsets.safeDrawing).padding(24.dp),
            verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text(stringResource(R.string.capture_permission), textAlign = TextAlign.Center)
            Spacer(Modifier.height(16.dp))
            Button(onClick = onRequest) { Text(stringResource(R.string.capture_permission_button)) }
            TextButton(onClick = onExit) { Text(stringResource(R.string.capture_close)) }
        }
    }
}

@StringRes
private fun Guidance.textRes(): Int = when (this) {
    Guidance.StartingCamera -> R.string.guidance_starting
    Guidance.MoveToFindSurface -> R.string.guidance_find_surface
    Guidance.TapToPlaceBox -> R.string.guidance_tap_box
    Guidance.AdjustBox -> R.string.guidance_adjust_box
    Guidance.AdjustBoxOnSheet -> R.string.guidance_adjust_box_on_sheet
    Guidance.TrackingLost -> R.string.guidance_tracking_lost
    Guidance.TooDark -> R.string.guidance_too_dark
    Guidance.MovingTooFast -> R.string.guidance_moving_fast
    Guidance.NotEnoughDetail -> R.string.guidance_no_detail
    Guidance.RaisePhone -> R.string.guidance_raise
    Guidance.AimAtObject -> R.string.guidance_aim
    Guidance.MoveCloser -> R.string.guidance_closer
    Guidance.MoveBack -> R.string.guidance_back
    Guidance.SlowDown -> R.string.guidance_slow
    Guidance.MoveToEmptySpot -> R.string.guidance_empty_spot
    Guidance.MoveCloserForDetail -> R.string.guidance_closer_detail
    Guidance.MoveToUncovered -> R.string.guidance_uncovered
    Guidance.HoldStill -> R.string.guidance_hold
    Guidance.Finished -> R.string.guidance_finished
}

@StringRes
private fun QualityIssue.textRes(): Int = when (this) {
    QualityIssue.Blurry -> R.string.issue_blurry
    QualityIssue.TooDark -> R.string.issue_dark
    QualityIssue.TooBright -> R.string.issue_bright
}

@StringRes
private fun EngineError.textRes(): Int = when (this) {
    EngineError.DeviceNotSupported -> R.string.error_not_supported
    EngineError.ArCoreDeclined -> R.string.error_declined
    EngineError.CameraUnavailable -> R.string.error_camera
    EngineError.Unknown -> R.string.error_unknown
}

private tailrec fun Context.findActivity(): Activity = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> error("No activity")
}
