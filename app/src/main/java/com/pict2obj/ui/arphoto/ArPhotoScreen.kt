package com.pict2obj.ui.arphoto

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.PackageManager
import android.opengl.GLSurfaceView
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.StringRes
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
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
import com.pict2obj.ar.ArGuidance
import com.pict2obj.ar.ArMedia
import com.pict2obj.ar.ArPhotoEngine
import com.pict2obj.ar.ArPhotoEvent
import com.pict2obj.ar.ArPhotoState
import com.pict2obj.ar.GlbModel
import com.pict2obj.capture.EngineError
import com.pict2obj.scans.ScanRepository
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private sealed interface ModelLoad {
    data object Loading : ModelLoad
    data class Ready(val model: GlbModel, val demo: Boolean) : ModelLoad
    data object Failed : ModelLoad
}

/** AR photo/video mode for one object (scan). */
@Composable
fun ArPhotoScreen(scanId: String, onBack: () -> Unit) {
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
    BackHandler(onBack = onBack)

    val scanDir = remember(scanId) { ScanRepository(context).directory(scanId) }
    val load by produceState<ModelLoad>(ModelLoad.Loading, scanDir) {
        value = withContext(Dispatchers.IO) { loadModel(context, scanDir) }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        when {
            !hasCameraPermission -> Message(
                stringResource(R.string.ar_permission),
                actionLabel = stringResource(R.string.capture_permission_button),
                onAction = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                onBack = onBack,
            )
            load is ModelLoad.Loading -> Message(stringResource(R.string.ar_loading_model), progress = true, onBack = onBack)
            load is ModelLoad.Failed -> Message(stringResource(R.string.ar_model_error), onBack = onBack)
            else -> {
                val ready = load as ModelLoad.Ready
                ArSession(scanDir, ready.model, ready.demo, onBack)
            }
        }
    }
}

private fun loadModel(context: Context, scanDir: File): ModelLoad = try {
    val own = ArMedia.objectGlb(scanDir)
    val bytes = own?.readBytes() ?: context.assets.open(DEMO_ASSET).use { it.readBytes() }
    val model = GlbModel.parse(bytes)
    if (model.isEmpty) ModelLoad.Failed else ModelLoad.Ready(model, demo = own == null)
} catch (e: Exception) {
    android.util.Log.e("ArPhotoScreen", "Loading model failed", e)
    ModelLoad.Failed
}

@Composable
private fun ArSession(scanDir: File, model: GlbModel, demo: Boolean, onBack: () -> Unit) {
    val context = LocalContext.current
    val activity = remember(context) { context.findActivity() }
    val engine = remember(model) { ArPhotoEngine(context, scanDir, model) }
    val state by engine.state.collectAsStateWithLifecycle()
    val haptics = LocalHapticFeedback.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val scope = rememberCoroutineScope()
    val flash = remember { Animatable(0f) }
    var toast by remember { mutableStateOf<Int?>(null) }

    val view = LocalView.current
    DisposableEffect(Unit) {
        view.keepScreenOn = true
        onDispose { view.keepScreenOn = false }
    }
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
                toast = when (event) {
                    is ArPhotoEvent.PhotoSaved -> R.string.ar_photo_saved
                    is ArPhotoEvent.VideoSaved -> R.string.ar_video_saved
                    ArPhotoEvent.SaveFailed -> R.string.ar_save_failed
                }
            }
        }
    }
    LaunchedEffect(toast) {
        if (toast != null) {
            delay(2500)
            toast = null
        }
    }

    Box(Modifier.fillMaxSize()) {
        AndroidView(factory = { ctx -> createArSurface(ctx, engine) }, modifier = Modifier.fillMaxSize())
        Box(Modifier.fillMaxSize().alpha(flash.value).background(Color.White))
        ArOverlay(
            state = state,
            demo = demo,
            toast = toast,
            onBack = onBack,
            onResetScale = engine::resetScale,
            onPhoto = {
                haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                engine.takePhoto()
                scope.launch {
                    flash.snapTo(0.7f)
                    flash.animateTo(0f, tween(250))
                }
            },
            onVideo = {
                haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                engine.toggleRecording()
            },
        )
    }
}

@SuppressLint("ClickableViewAccessibility")
private fun createArSurface(context: Context, engine: ArPhotoEngine) = GLSurfaceView(context).apply {
    preserveEGLContextOnPause = true
    setEGLContextClientVersion(2)
    setEGLConfigChooser(ArPhotoEngine.RecordableConfigChooser())
    setRenderer(engine)
    renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
    setOnTouchListener { _, event ->
        engine.onTouch(event)
        true
    }
    engine.attach(this)
}

@Composable
internal fun ArOverlay(
    state: ArPhotoState,
    demo: Boolean,
    toast: Int?,
    onBack: () -> Unit,
    onResetScale: () -> Unit,
    onPhoto: () -> Unit,
    onVideo: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .padding(12.dp),
    ) {
        Row(verticalAlignment = Alignment.Top) {
            Panel(Modifier.weight(1f)) {
                val error = state.error
                Text(
                    text = if (error != null) stringResource(error.textRes()) else stringResource(state.guidance.textRes()),
                    style = MaterialTheme.typography.titleSmall,
                    color = if (error != null) MaterialTheme.colorScheme.error else Color.White,
                )
                if (demo) {
                    Text(stringResource(R.string.ar_demo_notice), color = Color(0xFFFFB74D), style = MaterialTheme.typography.bodySmall)
                }
            }
            TextButton(onClick = onBack, enabled = !state.recording) {
                Text(stringResource(R.string.capture_close), color = Color.White)
            }
        }
        if (state.recording) {
            Spacer(Modifier.height(8.dp))
            Surface(color = Color(0xFFD32F2F), shape = RoundedCornerShape(12.dp), modifier = Modifier.align(Alignment.CenterHorizontally)) {
                Text(
                    stringResource(R.string.ar_recording, state.recordingSeconds / 60, state.recordingSeconds % 60),
                    color = Color.White,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp),
                )
            }
        }

        Spacer(Modifier.weight(1f))

        toast?.let {
            Panel(Modifier.align(Alignment.CenterHorizontally)) {
                Text(stringResource(it), color = Color.White, textAlign = TextAlign.Center)
            }
            Spacer(Modifier.height(12.dp))
        }

        if (state.placed) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.align(Alignment.CenterHorizontally),
            ) {
                Panel {
                    Text(stringResource(R.string.ar_scale, state.scalePercent), color = Color.White)
                }
                if (state.scalePercent != 100) {
                    Spacer(Modifier.width(8.dp))
                    Button(onClick = onResetScale) { Text(stringResource(R.string.ar_scale_reset)) }
                }
            }
            Spacer(Modifier.height(16.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceEvenly,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedButton(
                    onClick = onVideo,
                    colors = ButtonDefaults.outlinedButtonColors(
                        containerColor = if (state.recording) Color(0xFFD32F2F) else Color.Black.copy(alpha = 0.4f),
                    ),
                    modifier = Modifier.size(width = 110.dp, height = 52.dp),
                ) {
                    Text(
                        stringResource(if (state.recording) R.string.ar_video_stop else R.string.ar_video_start),
                        color = Color.White,
                    )
                }
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier
                        .size(84.dp)
                        .border(4.dp, Color.White, CircleShape)
                        .padding(8.dp),
                ) {
                    Button(
                        onClick = onPhoto,
                        shape = CircleShape,
                        colors = ButtonDefaults.buttonColors(containerColor = Color.White, contentColor = Color.Black),
                        contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp),
                        modifier = Modifier.fillMaxSize(),
                    ) { Text(stringResource(R.string.ar_photo), style = MaterialTheme.typography.labelMedium) }
                }
                Spacer(Modifier.width(110.dp))
            }
        }
    }
}

@Composable
private fun Panel(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Surface(modifier = modifier, color = Color.Black.copy(alpha = 0.55f), shape = RoundedCornerShape(16.dp)) {
        Column(Modifier.padding(12.dp)) { content() }
    }
}

@Composable
private fun Message(
    text: String,
    onBack: () -> Unit,
    progress: Boolean = false,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null,
) {
    Column(
        modifier = Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing).padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        if (progress) {
            CircularProgressIndicator()
            Spacer(Modifier.height(16.dp))
        }
        Text(text, color = Color.White, textAlign = TextAlign.Center)
        Spacer(Modifier.height(16.dp))
        if (actionLabel != null && onAction != null) {
            Button(onClick = onAction) { Text(actionLabel) }
        }
        TextButton(onClick = onBack) { Text(stringResource(R.string.capture_close), color = Color.White) }
    }
}

@StringRes
private fun ArGuidance.textRes(): Int = when (this) {
    ArGuidance.Starting -> R.string.ar_guidance_starting
    ArGuidance.FindSurface -> R.string.ar_guidance_find_surface
    ArGuidance.TapToPlace -> R.string.ar_guidance_tap
    ArGuidance.Ready -> R.string.ar_guidance_ready
    ArGuidance.TrackingLost -> R.string.ar_guidance_lost
    ArGuidance.TooDark -> R.string.ar_guidance_dark
    ArGuidance.MovingTooFast -> R.string.ar_guidance_fast
    ArGuidance.NotEnoughDetail -> R.string.ar_guidance_detail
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

private const val DEMO_ASSET = "ar_demo.glb"
