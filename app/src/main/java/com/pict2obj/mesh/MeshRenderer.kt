package com.pict2obj.mesh

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import com.pict2obj.render.GlUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/** Draws the object mesh (unlit: colours come from photos, as a texture or per vertex) with an orbit camera. */
class MeshRenderer(private val mesh: GlbMesh) : GLSurfaceView.Renderer {
    @Volatile var azimuthDeg = 30f
    @Volatile var elevationDeg = 20f
    @Volatile var zoom = 1f
    @Volatile private var captureCallback: ((Bitmap) -> Unit)? = null
    /** Set by the view that hosts this renderer. */
    var requestRender: (() -> Unit)? = null

    private var program = 0
    private var buffers = IntArray(4)
    private var textureId = 0
    private var width = 1
    private var height = 1
    private val projection = FloatArray(16)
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
            BitmapFactory.decodeByteArray(encoded, 0, encoded.size)?.let { bitmap ->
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
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glEnable(GLES20.GL_CULL_FACE)
        GLES20.glClearColor(1f, 1f, 1f, 1f)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        this.width = width
        this.height = height
        GLES20.glViewport(0, 0, width, height)
        Matrix.perspectiveM(projection, 0, FOV_DEG, width.toFloat() / height, radius * 0.05f, radius * 50f)
    }

    override fun onDrawFrame(gl: GL10?) {
        val az = Math.toRadians(azimuthDeg.toDouble())
        val el = Math.toRadians(elevationDeg.toDouble())
        val distance = radius * DISTANCE_FACTOR / zoom
        Matrix.setLookAtM(
            view, 0,
            target[0] + distance * (cos(el) * sin(az)).toFloat(),
            target[1] + distance * sin(el).toFloat(),
            target[2] + distance * (cos(el) * cos(az)).toFloat(),
            target[0], target[1], target[2],
            0f, 1f, 0f,
        )
        Matrix.multiplyMM(mvp, 0, projection, 0, view, 0)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        GLES20.glUseProgram(program)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(program, "uMvp"), 1, false, mvp, 0)
        val aPos = GLES20.glGetAttribLocation(program, "aPos")
        val aColor = GLES20.glGetAttribLocation(program, "aColor")
        val aUv = GLES20.glGetAttribLocation(program, "aUv")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[0])
        GLES20.glEnableVertexAttribArray(aPos)
        GLES20.glVertexAttribPointer(aPos, 3, GLES20.GL_FLOAT, false, 0, 0)
        if (mesh.colors != null) {
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[1])
            GLES20.glEnableVertexAttribArray(aColor)
            GLES20.glVertexAttribPointer(aColor, 4, GLES20.GL_UNSIGNED_BYTE, true, 0, 0)
        } else {
            GLES20.glDisableVertexAttribArray(aColor)
            GLES20.glVertexAttrib4f(aColor, 1f, 1f, 1f, 1f)
        }
        val textured = textureId != 0 && mesh.uvs != null
        if (textured) {
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[3])
            GLES20.glEnableVertexAttribArray(aUv)
            GLES20.glVertexAttribPointer(aUv, 2, GLES20.GL_FLOAT, false, 0, 0)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textureId)
            GLES20.glUniform1i(GLES20.glGetUniformLocation(program, "uTex"), 0)
        } else {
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

        captureCallback?.let { callback ->
            captureCallback = null
            callback(readPixels())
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
    }
}
