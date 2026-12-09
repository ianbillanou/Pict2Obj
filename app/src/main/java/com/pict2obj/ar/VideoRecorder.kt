package com.pict2obj.ar

import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaRecorder
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.os.Build
import android.util.Log
import java.io.File
import kotlin.math.roundToInt

/**
 * Records what the AR view draws into an MP4 (H.264, no sound). It shares the GL context of the
 * view: every frame is drawn a second time into the encoder's surface. GL thread only.
 */
class VideoRecorder private constructor(
    val file: File,
    val width: Int,
    val height: Int,
    private val recorder: MediaRecorder,
    private val display: EGLDisplay,
    private val surface: EGLSurface,
) {
    private var frames = 0
    private val startNs = System.nanoTime()

    /** Draws one frame into the video; [draw] renders the scene at [width]×[height]. */
    fun drawFrame(draw: () -> Unit) {
        val previousDraw = EGL14.eglGetCurrentSurface(EGL14.EGL_DRAW)
        val previousRead = EGL14.eglGetCurrentSurface(EGL14.EGL_READ)
        val context = EGL14.eglGetCurrentContext()
        if (!EGL14.eglMakeCurrent(display, surface, surface, context)) {
            Log.w(TAG, "eglMakeCurrent(encoder) failed: ${EGL14.eglGetError()}")
            return
        }
        try {
            draw()
            // Absolute monotonic time: the encoder drops frames stamped before the recording started
            // (a relative time starting at 0 made every frame "too old", and the video was empty).
            EGLExt.eglPresentationTimeANDROID(display, surface, System.nanoTime())
            EGL14.eglSwapBuffers(display, surface)
            frames++
        } finally {
            EGL14.eglMakeCurrent(display, previousDraw, previousRead, context)
        }
    }

    val elapsedMs: Long get() = (System.nanoTime() - startNs) / 1_000_000

    /** Stops and finalises the file. Returns false (and deletes it) if nothing usable was recorded. */
    fun stop(): Boolean {
        var ok = frames > 0
        try {
            recorder.stop()
        } catch (e: RuntimeException) {
            Log.w(TAG, "MediaRecorder.stop failed", e)
            ok = false
        } finally {
            recorder.release()
            EGL14.eglDestroySurface(display, surface)
        }
        if (!ok) file.delete()
        return ok
    }

    companion object {
        private const val TAG = "VideoRecorder"
        private const val EGL_RECORDABLE_ANDROID = 0x3142
        private const val TARGET_WIDTH = 1080
        private const val FRAME_RATE = 30

        /** Must be called on the GL thread with the view's context current. */
        @Suppress("DEPRECATION")
        fun start(context: android.content.Context, file: File, viewWidth: Int, viewHeight: Int): VideoRecorder {
            val (width, height) = videoSize(viewWidth, viewHeight)
            val recorder = if (Build.VERSION.SDK_INT >= 31) MediaRecorder(context) else MediaRecorder()
            var eglSurface: EGLSurface? = null
            val display = EGL14.eglGetCurrentDisplay()
            try {
                recorder.setVideoSource(MediaRecorder.VideoSource.SURFACE)
                recorder.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                recorder.setVideoEncoder(MediaRecorder.VideoEncoder.H264)
                recorder.setVideoSize(width, height)
                recorder.setVideoFrameRate(FRAME_RATE)
                recorder.setVideoEncodingBitRate(width * height * 6)
                recorder.setOutputFile(file.path)
                recorder.prepare()

                val config = currentConfig(display)
                eglSurface = EGL14.eglCreateWindowSurface(
                    display, config, recorder.surface, intArrayOf(EGL14.EGL_NONE), 0,
                )
                check(eglSurface != null && eglSurface != EGL14.EGL_NO_SURFACE) {
                    "eglCreateWindowSurface failed: ${EGL14.eglGetError()}"
                }
                recorder.start()
                return VideoRecorder(file, width, height, recorder, display, eglSurface)
            } catch (e: Exception) {
                eglSurface?.let { EGL14.eglDestroySurface(display, it) }
                recorder.release()
                file.delete()
                throw e
            }
        }

        private fun currentConfig(display: EGLDisplay): EGLConfig {
            val id = IntArray(1)
            EGL14.eglQueryContext(display, EGL14.eglGetCurrentContext(), EGL14.EGL_CONFIG_ID, id, 0)
            val configs = arrayOfNulls<EGLConfig>(1)
            val count = IntArray(1)
            EGL14.eglChooseConfig(
                display, intArrayOf(EGL14.EGL_CONFIG_ID, id[0], EGL14.EGL_NONE), 0, configs, 0, 1, count, 0,
            )
            return checkNotNull(configs[0].takeIf { count[0] > 0 }) { "EGL config not found" }
        }

        /** Same shape as the screen, about [TARGET_WIDTH] wide, in a size the H.264 encoder accepts. */
        private fun videoSize(viewWidth: Int, viewHeight: Int): Pair<Int, Int> {
            val caps = encoderCapabilities()
            var width = minOf(TARGET_WIDTH, viewWidth)
            while (width >= 320) {
                val w = width / 16 * 16
                val h = (w.toFloat() * viewHeight / viewWidth / 16).roundToInt() * 16
                if (caps == null || caps.isSizeSupported(w, h)) return w to h
                width -= 120
            }
            return 720 to (720f * viewHeight / viewWidth / 16).roundToInt() * 16
        }

        private fun encoderCapabilities(): MediaCodecInfo.VideoCapabilities? = try {
            MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
                .firstOrNull { it.isEncoder && MediaFormat.MIMETYPE_VIDEO_AVC in it.supportedTypes }
                ?.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC)
                ?.videoCapabilities
        } catch (e: Exception) {
            null
        }

        /** EGL attribute asking for a config whose surfaces can feed a video encoder. */
        const val RECORDABLE_ATTRIBUTE = EGL_RECORDABLE_ANDROID
    }
}
