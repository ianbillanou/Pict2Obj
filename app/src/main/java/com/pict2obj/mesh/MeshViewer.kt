package com.pict2obj.mesh

import android.graphics.Bitmap
import android.opengl.GLSurfaceView
import android.os.Handler
import android.os.Looper
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.viewinterop.AndroidView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Interactive view of a GLB mesh: one finger orbits, two fingers zoom.
 * [onCaptureReady] hands out a function that grabs the current view as a bitmap (on the main thread).
 */
@Composable
fun MeshViewer(
    glb: File,
    onCaptureReady: (((Bitmap) -> Unit) -> Unit) -> Unit,
    modifier: Modifier = Modifier,
) {
    val mesh by produceState<GlbMesh?>(null, glb) {
        value = withContext(Dispatchers.IO) { runCatching { GlbMesh.read(glb) }.getOrNull() }
    }
    Box(modifier = modifier.background(Color.White)) {
        val loaded = mesh
        if (loaded == null) {
            CircularProgressIndicator(modifier = Modifier.align(Alignment.Center))
            return@Box
        }
        val renderer = remember(loaded) { MeshRenderer(loaded) }
        val mainHandler = remember { Handler(Looper.getMainLooper()) }
        AndroidView(
            factory = { context ->
                GLSurfaceView(context).apply {
                    setEGLContextClientVersion(3)
                    setRenderer(renderer)
                    renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
                    renderer.requestRender = ::requestRender
                    onCaptureReady { deliver ->
                        renderer.capture { bitmap -> mainHandler.post { deliver(bitmap) } }
                        requestRender()
                    }
                }
            },
            modifier = Modifier.fillMaxSize(),
            update = { it.requestRender() },
        )
        Box(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(renderer) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        renderer.azimuthDeg -= pan.x * DEGREES_PER_PX
                        renderer.elevationDeg = (renderer.elevationDeg + pan.y * DEGREES_PER_PX).coerceIn(MIN_ELEVATION_DEG, 89f)
                        renderer.zoom = (renderer.zoom * zoom).coerceIn(0.5f, 4f)
                        renderer.requestRender?.invoke()
                    }
                },
        )
    }
}

private const val DEGREES_PER_PX = 0.35f

// Nothing below the table was photographed: the camera stays above it.
private const val MIN_ELEVATION_DEG = 3f
