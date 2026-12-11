package com.pict2obj.mesh

import android.graphics.BitmapFactory
import android.opengl.GLES30
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Photo mode of the 3D viewer: instead of the baked texture, the real cut-out photos taken from
 * closest to the current viewpoint are projected onto the shape and blended (each hidden part is
 * found with a depth map rendered from the photo's camera). The baked texture fills what no
 * photo shows. Every GL call happens on the GL thread; photos are decoded on a worker thread.
 */
internal class PhotoProjection(
    private val photos: PhotoViews,
    private val scanDir: File,
    private val radius: Float,
    /** Point the orbit camera looks at (GLB frame): photo directions are taken from it. */
    private val center: FloatArray,
    /** Runs a block on the GL thread (GLSurfaceView.queueEvent). */
    private val queueEvent: (Runnable) -> Unit,
    private val requestRender: () -> Unit,
) {
    private class Slot(val view: Int, val photoTexture: Int, val depthTexture: Int, val near: Float, val far: Float) {
        var lastUsed = 0L
    }

    private val slots = mutableListOf<Slot>()
    private val pending = mutableSetOf<Int>()   // GL thread only
    private val failed = mutableSetOf<Int>()
    private val decoder = Executors.newSingleThreadExecutor()
    @Volatile private var released = false
    /** After [bind]: every photo wanted for that viewpoint was loaded (or could not be). */
    var ready = false
        private set
    private var frame = 0L
    private var depthProgram = 0
    private var depthFbo = 0
    private var depthPositions = 0
    private var vertexCount = 0
    private var indexBuffer = 0
    private var indexCount = 0

    /** Photo directions (unit, from the object centre). */
    private val directions = photos.views.map { v ->
        val d = floatArrayOf(v.eye[0] - center[0], v.eye[1] - center[1], v.eye[2] - center[2])
        val n = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).takeIf { it > 1e-6f } ?: 1f
        floatArrayOf(d[0] / n, d[1] / n, d[2] / n)
    }

    /** GL thread: geometry buffers of the mesh (shared with the main renderer). */
    fun onSurfaceCreated(positionBuffer: Int, vertices: Int, indices: Int, indexTotal: Int) {
        depthPositions = positionBuffer
        vertexCount = vertices
        indexBuffer = indices
        indexCount = indexTotal
        depthProgram = com.pict2obj.render.GlUtil.createProgram(DEPTH_VERTEX, DEPTH_FRAGMENT)
        val ids = IntArray(1)
        GLES30.glGenFramebuffers(1, ids, 0)
        depthFbo = ids[0]
        // A new GL context: textures of the old one are gone.
        slots.clear()
        pending.clear()
    }

    /**
     * GL thread: picks the photos to blend for a camera at [eye] (GLB frame), starts loading the
     * missing ones, and binds the loaded ones to [program]'s uniforms (texture units 1..8).
     * Returns how many were bound.
     */
    fun bind(program: Int, eye: FloatArray): Int {
        ready = false
        if (released) return 0
        frame++
        val d = floatArrayOf(eye[0] - center[0], eye[1] - center[1], eye[2] - center[2])
        val n = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).takeIf { it > 1e-6f } ?: return 0
        val dir = floatArrayOf(d[0] / n, d[1] / n, d[2] / n)
        val ranked = directions.indices
            .filter { it !in failed }
            .sortedByDescending { i -> dot(directions[i], dir) }
        ranked.take(PREFETCH).forEach(::ensureLoaded)
        val wanted = ranked.take(MAX_PHOTOS * 2)
        val loaded = wanted.mapNotNull { i -> slots.firstOrNull { it.view == i } }.take(MAX_PHOTOS)
        ready = ranked.take(MAX_PHOTOS).all { i -> slots.any { it.view == i } }
        if (loaded.isEmpty()) {
            GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uPhotoCount"), 0)
            return 0
        }
        val best = dot(directions[ranked.first()], dir)
        loaded.forEachIndexed { k, slot ->
            slot.lastUsed = frame
            val v = photos.views[slot.view]
            val weight = exp(SHARPNESS * (dot(directions[slot.view], dir) - best))
            GLES30.glActiveTexture(GLES30.GL_TEXTURE1 + k * 2)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, slot.photoTexture)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uPhoto$k"), 1 + k * 2)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE2 + k * 2)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, slot.depthTexture)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uDepth$k"), 2 + k * 2)
            GLES30.glUniformMatrix3fv(GLES30.glGetUniformLocation(program, "uR[$k]"), 1, true, v.rotation, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(program, "uT[$k]"), 1, v.translation, 0)
            GLES30.glUniform3f(GLES30.glGetUniformLocation(program, "uA0[$k]"), v.affine[0], v.affine[1], v.affine[2])
            GLES30.glUniform3f(GLES30.glGetUniformLocation(program, "uA1[$k]"), v.affine[3], v.affine[4], v.affine[5])
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(program, "uEye[$k]"), 1, v.eye, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(program, "uGain[$k]"), 1, v.gain, 0)
            GLES30.glUniform2f(GLES30.glGetUniformLocation(program, "uRange[$k]"), slot.near, slot.far)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uW[$k]"), weight)
        }
        GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uPhotoCount"), loaded.size)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uSize"), photos.size.toFloat())
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        return loaded.size
    }

    private fun ensureLoaded(view: Int) {
        if (slots.any { it.view == view } || view in pending || view in failed) return
        pending += view
        val v = photos.views[view]
        decoder.execute {
            val rgba = if (released) null else decode(File(scanDir, v.image), File(scanDir, v.mask), photos.size)
            queueEvent(
                Runnable {
                    pending -= view
                    if (released) return@Runnable
                    if (rgba == null) {
                        failed += view
                    } else {
                        upload(view, rgba)
                    }
                    requestRender()
                },
            )
        }
    }

    /** GL thread: photo texture + its depth map. Evicts the least recently used slot when full. */
    private fun upload(view: Int, rgba: ByteBuffer) {
        if (slots.size >= MAX_SLOTS) {
            slots.minByOrNull { it.lastUsed }?.let { old ->
                GLES30.glDeleteTextures(2, intArrayOf(old.photoTexture, old.depthTexture), 0)
                slots.remove(old)
            }
        }
        val ids = IntArray(2)
        GLES30.glGenTextures(2, ids, 0)
        val size = photos.size
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA, size, size, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, rgba)
        GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR_MIPMAP_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        clampToEdge()

        val v = photos.views[view]
        val distance = sqrt(
            (v.eye[0] - center[0]).let { it * it } + (v.eye[1] - center[1]).let { it * it } + (v.eye[2] - center[2]).let { it * it },
        )
        val near = max(0.005f, distance - 2f * radius)
        val far = distance + 2f * radius
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[1])
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D, 0, GLES30.GL_DEPTH_COMPONENT24, DEPTH_SIZE, DEPTH_SIZE, 0,
            GLES30.GL_DEPTH_COMPONENT, GLES30.GL_UNSIGNED_INT, null,
        )
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        clampToEdge()
        if (!renderDepth(ids[1], v, near, far)) {
            GLES30.glDeleteTextures(2, ids, 0)
            failed += view
            return
        }
        slots += Slot(view, ids[0], ids[1], near, far).also { it.lastUsed = frame }
    }

    private fun renderDepth(texture: Int, v: PhotoViews.View, near: Float, far: Float): Boolean {
        val viewport = IntArray(4)
        GLES30.glGetIntegerv(GLES30.GL_VIEWPORT, viewport, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, depthFbo)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_DEPTH_ATTACHMENT, GLES30.GL_TEXTURE_2D, texture, 0)
        GLES30.glDrawBuffers(1, intArrayOf(GLES30.GL_NONE), 0)
        val complete = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER) == GLES30.GL_FRAMEBUFFER_COMPLETE
        if (complete) {
            GLES30.glViewport(0, 0, DEPTH_SIZE, DEPTH_SIZE)
            GLES30.glClear(GLES30.GL_DEPTH_BUFFER_BIT)
            GLES30.glDisable(GLES30.GL_CULL_FACE)
            GLES30.glUseProgram(depthProgram)
            GLES30.glUniformMatrix3fv(GLES30.glGetUniformLocation(depthProgram, "uR"), 1, true, v.rotation, 0)
            GLES30.glUniform3fv(GLES30.glGetUniformLocation(depthProgram, "uT"), 1, v.translation, 0)
            GLES30.glUniform3f(GLES30.glGetUniformLocation(depthProgram, "uA0"), v.affine[0], v.affine[1], v.affine[2])
            GLES30.glUniform3f(GLES30.glGetUniformLocation(depthProgram, "uA1"), v.affine[3], v.affine[4], v.affine[5])
            GLES30.glUniform1f(GLES30.glGetUniformLocation(depthProgram, "uSize"), photos.size.toFloat())
            GLES30.glUniform2f(GLES30.glGetUniformLocation(depthProgram, "uRange"), near, far)
            val aPos = GLES30.glGetAttribLocation(depthProgram, "aPos")
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, depthPositions)
            GLES30.glEnableVertexAttribArray(aPos)
            GLES30.glVertexAttribPointer(aPos, 3, GLES30.GL_FLOAT, false, 0, 0)
            if (indexCount > 0) {
                GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, indexBuffer)
                GLES30.glDrawElements(GLES30.GL_TRIANGLES, indexCount, GLES30.GL_UNSIGNED_INT, 0)
            } else {
                GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, vertexCount)
            }
            GLES30.glEnable(GLES30.GL_CULL_FACE)
        } else {
            Log.w(TAG, "Depth framebuffer incomplete")
        }
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_DEPTH_ATTACHMENT, GLES30.GL_TEXTURE_2D, 0, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(viewport[0], viewport[1], viewport[2], viewport[3])
        return complete
    }

    /** Stops loading; textures go with the GL context. */
    fun release() {
        released = true
        decoder.shutdownNow()
    }

    private fun clampToEdge() {
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
    }

    private fun dot(a: FloatArray, b: FloatArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    companion object {
        private const val TAG = "PhotoProjection"
        const val MAX_PHOTOS = 4
        private const val PREFETCH = 6
        private const val MAX_SLOTS = 8
        private const val DEPTH_SIZE = 512
        /** Weight falloff with the angle between the photo and the viewpoint (≈ halved at 10°). */
        private const val SHARPNESS = 45f

        /** RGBA bytes: the cut-out view with its mask as alpha (not premultiplied), or null. */
        fun decode(image: File, mask: File, size: Int): ByteBuffer? {
            val rgb = BitmapFactory.decodeFile(image.path) ?: return null
            val alpha = BitmapFactory.decodeFile(mask.path)
            try {
                if (rgb.width != size || rgb.height != size) return null
                if (alpha != null && (alpha.width != size || alpha.height != size)) return null
                val pixels = IntArray(size * size)
                rgb.getPixels(pixels, 0, size, 0, 0, size, size)
                val maskPixels = IntArray(size * size)
                alpha?.getPixels(maskPixels, 0, size, 0, 0, size, size)
                val out = ByteBuffer.allocateDirect(size * size * 4).order(ByteOrder.nativeOrder())
                for (i in pixels.indices) {
                    val p = pixels[i]
                    out.put((p shr 16 and 0xFF).toByte())
                    out.put((p shr 8 and 0xFF).toByte())
                    out.put((p and 0xFF).toByte())
                    // Masks are stored as alpha (PNG with transparency).
                    out.put(if (alpha != null) (maskPixels[i] ushr 24).toByte() else 0xFF.toByte())
                }
                out.position(0)
                return out
            } finally {
                rgb.recycle()
                alpha?.recycle()
            }
        }

        private const val DEPTH_VERTEX = """#version 300 es
            uniform mat3 uR;
            uniform vec3 uT;
            uniform vec3 uA0;
            uniform vec3 uA1;
            uniform float uSize;
            uniform vec2 uRange;
            in vec3 aPos;
            void main() {
                vec3 c = uR * aPos + uT;
                float z = max(c.z, 1e-4);
                vec3 h = vec3(c.xy / z, 1.0);
                vec2 ndc = (vec2(dot(uA0, h), dot(uA1, h)) + 0.5) / uSize * 2.0 - 1.0;
                float d = (c.z - uRange.x) / (uRange.y - uRange.x) * 2.0 - 1.0;
                gl_Position = vec4(ndc * c.z, d * c.z, c.z);
            }
        """
        private const val DEPTH_FRAGMENT = """#version 300 es
            precision mediump float;
            void main() {}
        """
    }
}
