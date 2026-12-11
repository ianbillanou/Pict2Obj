package com.pict2obj.mesh

import android.graphics.Bitmap
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import com.pict2obj.render.GlUtil
import com.pict2obj.render.TextureDecode
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Draws the object mesh (unlit: colours come from photos, as a texture or per vertex) with an orbit
 * camera. With [photos] (and [photoMode] on), the real photos closest to the viewpoint are
 * projected onto the shape instead of the baked texture (see [PhotoProjection]).
 */
class MeshRenderer(
    private val mesh: GlbMesh,
    private val photos: PhotoViews? = null,
    private val scanDir: File? = null,
) : GLSurfaceView.Renderer {
    @Volatile var photoMode = false
    /** Set by the view that hosts this renderer: runs a block on the GL thread. */
    var queueEvent: ((Runnable) -> Unit)? = null
    @Volatile var azimuthDeg = 30f
    @Volatile var elevationDeg = 20f
    @Volatile var zoom = 1f
    @Volatile private var captureCallback: ((Bitmap) -> Unit)? = null
    /** Set by the view that hosts this renderer. */
    var requestRender: (() -> Unit)? = null

    private var program = 0
    private var photoProgram = 0
    private var projection: PhotoProjection? = null
    private var buffers = IntArray(4)
    private var textureId = 0
    private var width = 1
    private var height = 1
    private val perspective = FloatArray(16)
    private val squarePerspective = FloatArray(16)
    /** Video being recorded (GL thread only). */
    @Volatile private var spin: Spin? = null
    private val view = FloatArray(16)
    private val mvp = FloatArray(16)
    private val target = floatArrayOf(0f, (mesh.min[1] + mesh.max[1]) / 2, 0f)
    private val radius = 0.5f * max(mesh.max[0] - mesh.min[0], max(mesh.max[1] - mesh.min[1], mesh.max[2] - mesh.min[2]))

    fun capture(callback: (Bitmap) -> Unit) {
        captureCallback = callback
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        program = GlUtil.createProgram(VERTEX, FRAGMENT)
        GLES20.glGenBuffers(4, buffers, 0)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[0])
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, mesh.positions.capacity(), mesh.positions, GLES20.GL_STATIC_DRAW)
        mesh.colors?.let {
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[1])
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, it.capacity(), it, GLES20.GL_STATIC_DRAW)
        }
        mesh.uvs?.let {
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[3])
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, it.capacity(), it, GLES20.GL_STATIC_DRAW)
        }
        mesh.indices?.let {
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, buffers[2])
            GLES20.glBufferData(GLES20.GL_ELEMENT_ARRAY_BUFFER, it.capacity(), it, GLES20.GL_STATIC_DRAW)
        }
        mesh.texture?.let { encoded ->
            TextureDecode.decode(encoded)?.let { bitmap ->
                val ids = IntArray(1)
                GLES20.glGenTextures(1, ids, 0)
                textureId = ids[0]
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textureId)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bitmap, 0)
                bitmap.recycle()
            }
        }
        projection?.release()
        projection = null
        // A new GL context: a video in progress cannot go on.
        spin?.let {
            spin = null
            it.encoder.cancel()
            it.onDone(null)
        }
        val photoData = photos
        val photoDir = scanDir
        if (photoData != null && photoDir != null && textureId != 0 && mesh.uvs != null) {
            // Photo mode is optional: if the device refuses its shaders, the texture view remains.
            runCatching {
                photoProgram = GlUtil.createProgram(PHOTO_VERTEX, PHOTO_FRAGMENT)
                projection = PhotoProjection(
                    photoData, photoDir, radius, target,
                    queueEvent = { r -> queueEvent?.invoke(r) },
                    requestRender = { requestRender?.invoke() },
                ).also { it.onSurfaceCreated(buffers[0], mesh.vertexCount, buffers[2], if (mesh.indices != null) mesh.indexCount else 0) }
            }.onFailure {
                android.util.Log.w("MeshRenderer", "Photo mode unavailable", it)
                photoProgram = 0
                projection = null
            }
        }
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glEnable(GLES20.GL_CULL_FACE)
        GLES20.glClearColor(1f, 1f, 1f, 1f)
    }

    /** Whether this object can be shown in photo mode (on this device). */
    val photoModeAvailable: Boolean get() = photos != null && mesh.uvs != null && mesh.texture != null

    /** Stops background photo loading. */
    fun release() {
        projection?.release()
        spin?.let {
            spin = null
            it.encoder.cancel()
        }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        this.width = width
        this.height = height
        GLES20.glViewport(0, 0, width, height)
        Matrix.perspectiveM(perspective, 0, FOV_DEG, width.toFloat() / height, radius * 0.05f, radius * 50f)
        Matrix.perspectiveM(squarePerspective, 0, FOV_DEG, 1f, radius * 0.05f, radius * 50f)
    }

    override fun onDrawFrame(gl: GL10?) {
        val recording = spin
        if (recording == null) {
            drawScene(perspective)
        } else {
            stepSpin(recording)
        }
        captureCallback?.let { callback ->
            captureCallback = null
            callback(readPixels())
        }
    }

    /**
     * Records a full turn of the object, as shown now (photo or texture mode, height, zoom), into
     * [file] (square MP4). [onProgress] gets 0..1; [onDone] the file, or null on failure. The
     * calls come on the GL thread. Must be called on the main thread; GL work is queued.
     */
    fun recordSpin(file: File, onProgress: (Float) -> Unit, onDone: (File?) -> Unit) {
        val queue = queueEvent ?: return onDone(null)
        queue(
            Runnable {
                if (spin != null) return@Runnable
                try {
                    val encoder = SpinVideoEncoder.start(file, VIDEO_SIZE)
                    spin = Spin(encoder, azimuthDeg, onProgress, onDone)
                } catch (e: Exception) {
                    android.util.Log.w("MeshRenderer", "Video could not start", e)
                    onDone(null)
                }
                requestRender?.invoke()
            },
        )
    }

    private class Spin(
        val encoder: SpinVideoEncoder,
        val startAzimuth: Float,
        val onProgress: (Float) -> Unit,
        val onDone: (File?) -> Unit,
    ) {
        var frame = 0
        var waitStartMs = 0L
    }

    /** One step of the recording: draws the next angle on screen, and into the video once its photos are loaded. */
    private fun stepSpin(s: Spin) {
        azimuthDeg = s.startAzimuth + 360f * s.frame / SPIN_FRAMES
        drawScene(perspective)
        val waiting = photoMode && projection != null && photoProgram != 0 && projection?.ready != true
        val now = System.currentTimeMillis()
        if (waiting) {
            if (s.waitStartMs == 0L) s.waitStartMs = now
            // Photos load in the background and ask for a new frame; do not wait forever though.
            if (now - s.waitStartMs < MAX_PHOTO_WAIT_MS) {
                requestRender?.invoke()
                return
            }
        }
        s.waitStartMs = 0L
        val ok = s.encoder.drawFrame(s.frame) {
            GLES20.glViewport(0, 0, VIDEO_SIZE, VIDEO_SIZE)
            drawScene(squarePerspective)
        }
        GLES20.glViewport(0, 0, width, height)
        if (!ok) {
            spin = null
            s.encoder.cancel()
            azimuthDeg = s.startAzimuth
            s.onDone(null)
            return
        }
        s.frame++
        s.onProgress(s.frame.toFloat() / SPIN_FRAMES)
        if (s.frame >= SPIN_FRAMES) {
            spin = null
            azimuthDeg = s.startAzimuth
            val done = s.encoder.finish()
            s.onDone(if (done) s.encoder.file else null)
        }
        requestRender?.invoke()
    }

    private fun drawScene(proj: FloatArray) {
        val az = Math.toRadians(azimuthDeg.toDouble())
        val el = Math.toRadians(elevationDeg.toDouble())
        val distance = radius * DISTANCE_FACTOR / zoom
        val eye = floatArrayOf(
            target[0] + distance * (cos(el) * sin(az)).toFloat(),
            target[1] + distance * sin(el).toFloat(),
            target[2] + distance * (cos(el) * cos(az)).toFloat(),
        )
        Matrix.setLookAtM(view, 0, eye[0], eye[1], eye[2], target[0], target[1], target[2], 0f, 1f, 0f)
        Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val photoView = photoMode && projection != null && photoProgram != 0
        val program = if (photoView) photoProgram else program
        GLES20.glUseProgram(program)
        if (photoView) {
            projection?.bind(program, eye)
            GLES20.glUniform3f(GLES20.glGetUniformLocation(program, "uViewEye"), eye[0], eye[1], eye[2])
        }
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(program, "uMvp"), 1, false, mvp, 0)
        // The two programs may number their attributes differently: start from a clean state.
        for (i in 0 until 4) GLES20.glDisableVertexAttribArray(i)
        val aPos = GLES20.glGetAttribLocation(program, "aPos")
        val aColor = GLES20.glGetAttribLocation(program, "aColor")
        val aUv = GLES20.glGetAttribLocation(program, "aUv")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[0])
        GLES20.glEnableVertexAttribArray(aPos)
        GLES20.glVertexAttribPointer(aPos, 3, GLES20.GL_FLOAT, false, 0, 0)
        if (aColor < 0) {
            // Not used by this program (photo mode).
        } else if (mesh.colors != null) {
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[1])
            GLES20.glEnableVertexAttribArray(aColor)
            GLES20.glVertexAttribPointer(aColor, 4, GLES20.GL_UNSIGNED_BYTE, true, 0, 0)
        } else {
            GLES20.glDisableVertexAttribArray(aColor)
            GLES20.glVertexAttrib4f(aColor, 1f, 1f, 1f, 1f)
        }
        val textured = textureId != 0 && mesh.uvs != null
        if (textured && aUv >= 0) {
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[3])
            GLES20.glEnableVertexAttribArray(aUv)
            GLES20.glVertexAttribPointer(aUv, 2, GLES20.GL_FLOAT, false, 0, 0)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textureId)
            GLES20.glUniform1i(GLES20.glGetUniformLocation(program, "uTex"), 0)
        } else if (aUv >= 0) {
            GLES20.glDisableVertexAttribArray(aUv)
            GLES20.glVertexAttrib2f(aUv, 0f, 0f)
        }
        GLES20.glUniform1f(GLES20.glGetUniformLocation(program, "uTextured"), if (textured) 1f else 0f)
        if (mesh.indices != null) {
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, buffers[2])
            GLES20.glDrawElements(GLES20.GL_TRIANGLES, mesh.indexCount, GLES20.GL_UNSIGNED_INT, 0)
        } else {
            GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, mesh.vertexCount)
        }
    }

    private fun readPixels(): Bitmap {
        val buffer = ByteBuffer.allocateDirect(width * height * 4).order(ByteOrder.nativeOrder())
        GLES20.glReadPixels(0, 0, width, height, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buffer)
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.copyPixelsFromBuffer(buffer)
        // GL rows start at the bottom.
        val flip = android.graphics.Matrix().apply { postScale(1f, -1f) }
        return Bitmap.createBitmap(bitmap, 0, 0, width, height, flip, false).also { bitmap.recycle() }
    }

    companion object {
        private const val FOV_DEG = 35f
        private const val VIDEO_SIZE = 720
        /** 6 s at 30 frames/s: one turn. */
        private const val SPIN_FRAMES = 180
        private const val MAX_PHOTO_WAIT_MS = 4000L
        private const val DISTANCE_FACTOR = 3.6f
        private const val VERTEX = """
            uniform mat4 uMvp;
            attribute vec3 aPos;
            attribute vec4 aColor;
            attribute vec2 aUv;
            varying vec4 vColor;
            varying vec2 vUv;
            void main() {
                vColor = aColor;
                vUv = aUv;
                gl_Position = uMvp * vec4(aPos, 1.0);
            }
        """
        private const val FRAGMENT = """
            precision mediump float;
            uniform sampler2D uTex;
            uniform float uTextured;
            varying vec4 vColor;
            varying vec2 vUv;
            void main() {
                vec4 tex = texture2D(uTex, vUv);
                gl_FragColor = mix(vColor, tex, uTextured);
            }
        """

        private const val PHOTO_VERTEX = """#version 300 es
            uniform mat4 uMvp;
            in vec3 aPos;
            in vec4 aColor;
            in vec2 aUv;
            out vec3 vPos;
            out vec2 vUv;
            void main() {
                vPos = aPos;
                vUv = aUv;
                gl_Position = uMvp * vec4(aPos, 1.0);
            }
        """

        // Up to 4 photos, each with its colour+mask texture and depth map (samplers cannot be
        // indexed by a loop variable in GLSL ES 3.00, hence the explicit calls).
        private const val PHOTO_FRAGMENT = """#version 300 es
            precision highp float;
            uniform sampler2D uTex;
            uniform sampler2D uPhoto0;
            uniform sampler2D uPhoto1;
            uniform sampler2D uPhoto2;
            uniform sampler2D uPhoto3;
            uniform highp sampler2D uDepth0;
            uniform highp sampler2D uDepth1;
            uniform highp sampler2D uDepth2;
            uniform highp sampler2D uDepth3;
            uniform mat3 uR[4];
            uniform vec3 uT[4];
            uniform vec3 uA0[4];
            uniform vec3 uA1[4];
            uniform vec3 uEye[4];
            uniform vec3 uGain[4];
            uniform vec2 uRange[4];
            uniform float uW[4];
            uniform int uPhotoCount;
            uniform float uSize;
            uniform vec3 uViewEye;
            in vec3 vPos;
            in vec2 vUv;
            out vec4 fragColor;

            void addPhoto(sampler2D photo, sampler2D depth, int i, vec3 n, inout vec3 acc, inout float wsum) {
                vec3 c = uR[i] * vPos + uT[i];
                if (c.z <= 1e-4) return;
                vec3 h = vec3(c.xy / c.z, 1.0);
                vec2 uv = (vec2(dot(uA0[i], h), dot(uA1[i], h)) + 0.5) / uSize;
                if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return;
                float facing = dot(n, normalize(uEye[i] - vPos));
                if (facing < 0.15) return;
                float range = uRange[i].y - uRange[i].x;
                float d = (c.z - uRange[i].x) / range;
                if (d > texture(depth, uv).r + (0.003 + 0.01 * c.z) / range) return;  // hidden from this photo
                vec4 p = texture(photo, uv);
                float edge = clamp(min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) * 25.0, 0.0, 1.0);
                float w = uW[i] * facing * facing * edge * smoothstep(0.6, 0.95, p.a);
                acc += w * p.rgb * uGain[i];
                wsum += w;
            }

            void main() {
                vec4 base = texture(uTex, vUv);
                // Face normal from the surface itself, turned towards the viewer.
                vec3 n = normalize(cross(dFdx(vPos), dFdy(vPos)));
                if (dot(n, uViewEye - vPos) < 0.0) n = -n;
                vec3 acc = vec3(0.0);
                float wsum = 0.0;
                if (uPhotoCount > 0) addPhoto(uPhoto0, uDepth0, 0, n, acc, wsum);
                if (uPhotoCount > 1) addPhoto(uPhoto1, uDepth1, 1, n, acc, wsum);
                if (uPhotoCount > 2) addPhoto(uPhoto2, uDepth2, 2, n, acc, wsum);
                if (uPhotoCount > 3) addPhoto(uPhoto3, uDepth3, 3, n, acc, wsum);
                vec3 photo = wsum > 0.0 ? acc / wsum : base.rgb;
                fragColor = vec4(mix(base.rgb, clamp(photo, 0.0, 1.0), clamp(wsum / 0.1, 0.0, 1.0)), 1.0);
            }
        """
    }
}
