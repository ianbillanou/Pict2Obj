package com.pict2obj.ar

import android.opengl.GLES20
import android.opengl.GLUtils
import com.pict2obj.render.GlUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Draws a [GlbModel] (unlit: its colours come from the photos) and a soft contact shadow under it.
 * All calls run on the GL thread.
 */
class ModelRenderer(private val model: GlbModel) {

    private class GpuPart(
        val part: GlbModel.Part,
        val positions: Int,
        val colors: Int,
        val uvs: Int,
        val indices: Int,
        val texture: Int,
    )

    private var program = 0
    private var shadowProgram = 0
    private val gpuParts = mutableListOf<GpuPart>()
    private var shadowBuffer = 0

    /** Footprint of the model on the floor, in model units (before scale). */
    private val halfX = (model.max[0] - model.min[0]) / 2
    private val halfZ = (model.max[2] - model.min[2]) / 2

    fun createOnGlThread() {
        program = GlUtil.createProgram(VERTEX, FRAGMENT)
        shadowProgram = GlUtil.createProgram(SHADOW_VERTEX, SHADOW_FRAGMENT)
        gpuParts.clear()
        model.parts.forEach { part ->
            val ids = IntArray(4)
            GLES20.glGenBuffers(4, ids, 0)
            upload(GLES20.GL_ARRAY_BUFFER, ids[0], floats(part.positions))
            part.colors?.let { upload(GLES20.GL_ARRAY_BUFFER, ids[1], floats(it)) }
            part.uvs?.let { upload(GLES20.GL_ARRAY_BUFFER, ids[2], floats(it)) }
            upload(GLES20.GL_ELEMENT_ARRAY_BUFFER, ids[3], ints(part.indices))
            val texture = part.texture?.let { bitmap ->
                val tex = IntArray(1)
                GLES20.glGenTextures(1, tex, 0)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex[0])
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR_MIPMAP_LINEAR)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bitmap, 0)
                GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D)
                tex[0]
            } ?: 0
            gpuParts += GpuPart(
                part,
                ids[0],
                if (part.colors != null) ids[1] else 0,
                if (part.uvs != null && texture != 0) ids[2] else 0,
                ids[3],
                texture,
            )
        }
        // Shadow quad on the floor (y = 0), in footprint units: corners at ±1.
        val ids = IntArray(1)
        GLES20.glGenBuffers(1, ids, 0)
        shadowBuffer = ids[0]
        upload(GLES20.GL_ARRAY_BUFFER, shadowBuffer, floats(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)))
    }

    /**
     * @param modelMatrix places the model in the world (see [ArPhotoEngine]); the floor is y = 0
     *   of the model's own space once [floorOffset] is applied.
     * @param tint light correction from ARCore, multiplied with the colours.
     */
    fun draw(viewProjection: FloatArray, modelMatrix: FloatArray, tint: FloatArray) {
        val mvp = FloatArray(16)
        android.opengl.Matrix.multiplyMM(mvp, 0, viewProjection, 0, modelMatrix, 0)
        drawShadow(mvp)

        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(true)
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glUseProgram(program)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(program, "uMvp"), 1, false, mvp, 0)
        GLES20.glUniform3f(GLES20.glGetUniformLocation(program, "uTint"), tint[0], tint[1], tint[2])
        val aPos = GLES20.glGetAttribLocation(program, "aPos")
        val aColor = GLES20.glGetAttribLocation(program, "aColor")
        val aUv = GLES20.glGetAttribLocation(program, "aUv")
        val uBase = GLES20.glGetUniformLocation(program, "uBase")
        val uUseTex = GLES20.glGetUniformLocation(program, "uUseTex")
        GLES20.glUniform1i(GLES20.glGetUniformLocation(program, "uTex"), 0)

        gpuParts.forEach { gpu ->
            val base = gpu.part.baseColor
            GLES20.glUniform4f(uBase, base[0], base[1], base[2], base[3])
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, gpu.positions)
            GLES20.glEnableVertexAttribArray(aPos)
            GLES20.glVertexAttribPointer(aPos, 3, GLES20.GL_FLOAT, false, 0, 0)
            if (gpu.colors != 0) {
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, gpu.colors)
                GLES20.glEnableVertexAttribArray(aColor)
                GLES20.glVertexAttribPointer(aColor, 4, GLES20.GL_FLOAT, false, 0, 0)
            } else {
                GLES20.glDisableVertexAttribArray(aColor)
                GLES20.glVertexAttrib4f(aColor, 1f, 1f, 1f, 1f)
            }
            if (gpu.uvs != 0) {
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, gpu.uvs)
                GLES20.glEnableVertexAttribArray(aUv)
                GLES20.glVertexAttribPointer(aUv, 2, GLES20.GL_FLOAT, false, 0, 0)
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, gpu.texture)
                GLES20.glUniform1f(uUseTex, 1f)
            } else {
                GLES20.glDisableVertexAttribArray(aUv)
                GLES20.glVertexAttrib2f(aUv, 0f, 0f)
                GLES20.glUniform1f(uUseTex, 0f)
            }
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, gpu.indices)
            GLES20.glDrawElements(GLES20.GL_TRIANGLES, gpu.part.indices.size, GLES20.GL_UNSIGNED_INT, 0)
        }
        GLES20.glDisableVertexAttribArray(aPos)
        GLES20.glDisableVertexAttribArray(aColor)
        GLES20.glDisableVertexAttribArray(aUv)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
        GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, 0)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
    }

    private fun drawShadow(mvp: FloatArray) {
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(false)
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glUseProgram(shadowProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(shadowProgram, "uMvp"), 1, false, mvp, 0)
        val centerX = (model.min[0] + model.max[0]) / 2
        val centerZ = (model.min[2] + model.max[2]) / 2
        GLES20.glUniform4f(
            GLES20.glGetUniformLocation(shadowProgram, "uFootprint"),
            centerX, centerZ, halfX * SHADOW_SPREAD, halfZ * SHADOW_SPREAD,
        )
        GLES20.glUniform1f(GLES20.glGetUniformLocation(shadowProgram, "uFloor"), model.min[1])
        val aCorner = GLES20.glGetAttribLocation(shadowProgram, "aCorner")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, shadowBuffer)
        GLES20.glEnableVertexAttribArray(aCorner)
        GLES20.glVertexAttribPointer(aCorner, 2, GLES20.GL_FLOAT, false, 0, 0)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(aCorner)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
        GLES20.glDepthMask(true)
        GLES20.glDisable(GLES20.GL_BLEND)
    }

    private fun upload(target: Int, id: Int, data: ByteBuffer) {
        GLES20.glBindBuffer(target, id)
        GLES20.glBufferData(target, data.capacity(), data, GLES20.GL_STATIC_DRAW)
        GLES20.glBindBuffer(target, 0)
    }

    private fun floats(values: FloatArray): ByteBuffer =
        ByteBuffer.allocateDirect(values.size * 4).order(ByteOrder.nativeOrder()).apply {
            asFloatBuffer().put(values)
            position(0)
        }

    private fun ints(values: IntArray): ByteBuffer =
        ByteBuffer.allocateDirect(values.size * 4).order(ByteOrder.nativeOrder()).apply {
            asIntBuffer().put(values)
            position(0)
        }

    private companion object {
        /** The shadow reaches a bit beyond the object's footprint. */
        const val SHADOW_SPREAD = 1.6f

        const val VERTEX = """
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
        const val FRAGMENT = """
            precision mediump float;
            uniform sampler2D uTex;
            uniform float uUseTex;
            uniform vec4 uBase;
            uniform vec3 uTint;
            varying vec4 vColor;
            varying vec2 vUv;
            void main() {
                vec4 c = vColor * uBase;
                if (uUseTex > 0.5) c *= texture2D(uTex, vUv);
                gl_FragColor = vec4(clamp(c.rgb * uTint, 0.0, 1.0), 1.0);
            }
        """
        const val SHADOW_VERTEX = """
            uniform mat4 uMvp;
            uniform vec4 uFootprint;
            uniform float uFloor;
            attribute vec2 aCorner;
            varying vec2 vLocal;
            void main() {
                vLocal = aCorner;
                vec3 p = vec3(uFootprint.x + aCorner.x * uFootprint.z, uFloor + 0.0005, uFootprint.y + aCorner.y * uFootprint.w);
                gl_Position = uMvp * vec4(p, 1.0);
            }
        """
        const val SHADOW_FRAGMENT = """
            precision mediump float;
            varying vec2 vLocal;
            void main() {
                float d = length(vLocal);
                // Dark core right under the object, fading softly outwards.
                float a = 0.5 * (1.0 - smoothstep(0.15, 1.0, d)) + 0.2 * (1.0 - smoothstep(0.0, 0.55, d));
                gl_FragColor = vec4(0.0, 0.0, 0.0, a);
            }
        """
    }
}
