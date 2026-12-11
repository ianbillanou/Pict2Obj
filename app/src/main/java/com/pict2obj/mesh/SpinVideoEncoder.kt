package com.pict2obj.mesh

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLSurfaceView
import android.util.Log
import java.io.File
import javax.microedition.khronos.egl.EGL10

/**
 * Encodes frames drawn with the viewer's GL context into an MP4 (H.264, no sound) that messaging
 * apps play directly. Frames carry their own timestamps, so slow frames (photos still loading)
 * do not make the video jerky. GL thread only.
 */
internal class SpinVideoEncoder private constructor(
    val file: File,
    val size: Int,
    private val codec: MediaCodec,
    private val muxer: MediaMuxer,
    private val display: EGLDisplay,
    private val surface: EGLSurface,
) {
    private val info = MediaCodec.BufferInfo()
    private var track = -1
    private var muxing = false
    private var frames = 0
    private var released = false

    /** Draws one frame ([draw] renders at [size]×[size]) stamped [frameIndex] / [FRAME_RATE] s. */
    @Synchronized
    fun drawFrame(frameIndex: Int, draw: () -> Unit): Boolean {
        if (released) return false
        val previousDraw = EGL14.eglGetCurrentSurface(EGL14.EGL_DRAW)
        val previousRead = EGL14.eglGetCurrentSurface(EGL14.EGL_READ)
        val context = EGL14.eglGetCurrentContext()
        if (!EGL14.eglMakeCurrent(display, surface, surface, context)) {
            Log.w(TAG, "eglMakeCurrent(encoder) failed: ${EGL14.eglGetError()}")
            return false
        }
        try {
            draw()
            EGLExt.eglPresentationTimeANDROID(display, surface, frameIndex * 1_000_000_000L / FRAME_RATE)
            EGL14.eglSwapBuffers(display, surface)
            frames++
        } finally {
            EGL14.eglMakeCurrent(display, previousDraw, previousRead, context)
        }
        drain(endOfStream = false)
        return true
    }

    /** Finishes the file. False (file deleted) if nothing usable was written. */
    @Synchronized
    fun finish(): Boolean {
        if (released) return false
        var ok = frames > 0
        try {
            if (ok) {
                codec.signalEndOfInputStream()
                drain(endOfStream = true)
            }
        } catch (e: RuntimeException) {
            Log.w(TAG, "Finishing the video failed", e)
            ok = false
        }
        ok = ok && muxing
        release()
        if (!ok) file.delete()
        return ok
    }

    /** Stops without keeping the file. */
    @Synchronized
    fun cancel() {
        if (released) return
        release()
        file.delete()
    }

    private fun release() {
        released = true
        runCatching { codec.stop() }
        runCatching { codec.release() }
        if (muxing) runCatching { muxer.stop() }
        runCatching { muxer.release() }
        EGL14.eglDestroySurface(display, surface)
    }

    private fun drain(endOfStream: Boolean) {
        var idle = 0
        while (true) {
            val index = codec.dequeueOutputBuffer(info, if (endOfStream) 10_000L else 0L)
            when {
                index == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    // Up to ~3 s for the encoder to flush its last frames.
                    if (!endOfStream || ++idle > 300) return
                }
                index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!muxing) {
                        track = muxer.addTrack(codec.outputFormat)
                        muxer.start()
                        muxing = true
                    }
                }
                index >= 0 -> {
                    val buffer = codec.getOutputBuffer(index)
                    val config = (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                    if (buffer != null && info.size > 0 && !config && muxing) {
                        buffer.position(info.offset)
                        buffer.limit(info.offset + info.size)
                        muxer.writeSampleData(track, buffer, info)
                    }
                    codec.releaseOutputBuffer(index, false)
                    if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) return
                }
            }
        }
    }

    companion object {
        private const val TAG = "SpinVideoEncoder"
        const val FRAME_RATE = 30
        private const val BIT_RATE = 5_000_000
        private const val EGL_RECORDABLE_ANDROID = 0x3142

        /** Must be called on the GL thread with the viewer's context current. */
        fun start(file: File, size: Int): SpinVideoEncoder {
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, size, size).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, BIT_RATE)
                setInteger(MediaFormat.KEY_FRAME_RATE, FRAME_RATE)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            var muxer: MediaMuxer? = null
            var eglSurface: EGLSurface? = null
            val display = EGL14.eglGetCurrentDisplay()
            try {
                codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                val input = codec.createInputSurface()
                codec.start()
                file.parentFile?.mkdirs()
                muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                eglSurface = EGL14.eglCreateWindowSurface(display, currentConfig(display), input, intArrayOf(EGL14.EGL_NONE), 0)
                check(eglSurface != null && eglSurface != EGL14.EGL_NO_SURFACE) {
                    "eglCreateWindowSurface failed: ${EGL14.eglGetError()}"
                }
                return SpinVideoEncoder(file, size, codec, muxer, display, eglSurface)
            } catch (e: Exception) {
                eglSurface?.let { EGL14.eglDestroySurface(display, it) }
                runCatching { codec.stop() }
                codec.release()
                muxer?.release()
                file.delete()
                throw e
            }
        }

        private fun currentConfig(display: EGLDisplay): EGLConfig {
            val id = IntArray(1)
            EGL14.eglQueryContext(display, EGL14.eglGetCurrentContext(), EGL14.EGL_CONFIG_ID, id, 0)
            val configs = arrayOfNulls<EGLConfig>(1)
            val count = IntArray(1)
            EGL14.eglChooseConfig(display, intArrayOf(EGL14.EGL_CONFIG_ID, id[0], EGL14.EGL_NONE), 0, configs, 0, 1, count, 0)
            return checkNotNull(configs[0].takeIf { count[0] > 0 }) { "EGL config not found" }
        }
    }

    /** RGBA8888 + depth, OpenGL ES 3, preferably usable by a video encoder surface. */
    class ConfigChooser : GLSurfaceView.EGLConfigChooser {
        override fun chooseConfig(egl: EGL10, display: javax.microedition.khronos.egl.EGLDisplay): javax.microedition.khronos.egl.EGLConfig {
            for (renderable in intArrayOf(EGL_OPENGL_ES3_BIT, EGL_OPENGL_ES2_BIT)) {
                val base = intArrayOf(
                    EGL10.EGL_RED_SIZE, 8, EGL10.EGL_GREEN_SIZE, 8, EGL10.EGL_BLUE_SIZE, 8, EGL10.EGL_ALPHA_SIZE, 8,
                    EGL10.EGL_DEPTH_SIZE, 16, EGL10.EGL_RENDERABLE_TYPE, renderable,
                )
                choose(egl, display, base + intArrayOf(EGL_RECORDABLE_ANDROID, 1, EGL10.EGL_NONE))?.let { return it }
                choose(egl, display, base + intArrayOf(EGL10.EGL_NONE))?.let { return it }
            }
            error("No EGL config")
        }

        private fun choose(
            egl: EGL10,
            display: javax.microedition.khronos.egl.EGLDisplay,
            attributes: IntArray,
        ): javax.microedition.khronos.egl.EGLConfig? {
            val configs = arrayOfNulls<javax.microedition.khronos.egl.EGLConfig>(1)
            val count = IntArray(1)
            if (!egl.eglChooseConfig(display, attributes, configs, 1, count) || count[0] == 0) return null
            return configs[0]
        }

        private companion object {
            const val EGL_OPENGL_ES2_BIT = 4
            const val EGL_OPENGL_ES3_BIT = 0x40
        }
    }
}
