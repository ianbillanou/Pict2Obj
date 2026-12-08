package com.pict2obj.render

import android.opengl.GLES20
import java.nio.FloatBuffer

/**
 * Draws small, per-frame-built batches of coloured lines, points and triangles in world space.
 * Each vertex is 7 floats: x, y, z, r, g, b, a.
 */
class PrimitiveRenderer {
    private var program = 0
    private var positionAttr = 0
    private var colorAttr = 0
    private var mvpUniform = 0
    private var pointSizeUniform = 0
    private var roundUniform = 0
    private var buffer: FloatBuffer = GlUtil.floatBuffer(1024)

    fun createOnGlThread() {
        program = GlUtil.createProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        positionAttr = GLES20.glGetAttribLocation(program, "a_Position")
        colorAttr = GLES20.glGetAttribLocation(program, "a_Color")
        mvpUniform = GLES20.glGetUniformLocation(program, "u_Mvp")
        pointSizeUniform = GLES20.glGetUniformLocation(program, "u_PointSize")
        roundUniform = GLES20.glGetUniformLocation(program, "u_RoundPoints")
    }

    fun draw(mode: Int, vertices: FloatArray, viewProjection: FloatArray, pointSize: Float = 1f, lineWidth: Float = 1f) {
        if (vertices.isEmpty()) return
        if (buffer.capacity() < vertices.size) buffer = GlUtil.floatBuffer(vertices.size * 2)
        buffer.clear()
        buffer.put(vertices)

        GLES20.glUseProgram(program)
        GLES20.glUniformMatrix4fv(mvpUniform, 1, false, viewProjection, 0)
        GLES20.glUniform1f(pointSizeUniform, pointSize)
        GLES20.glUniform1f(roundUniform, if (mode == GLES20.GL_POINTS) 1f else 0f)
        GLES20.glLineWidth(lineWidth)

        val stride = FLOATS_PER_VERTEX * 4
        buffer.position(0)
        GLES20.glVertexAttribPointer(positionAttr, 3, GLES20.GL_FLOAT, false, stride, buffer)
        buffer.position(3)
        GLES20.glVertexAttribPointer(colorAttr, 4, GLES20.GL_FLOAT, false, stride, buffer)
        GLES20.glEnableVertexAttribArray(positionAttr)
        GLES20.glEnableVertexAttribArray(colorAttr)
        GLES20.glDrawArrays(mode, 0, vertices.size / FLOATS_PER_VERTEX)
        GLES20.glDisableVertexAttribArray(positionAttr)
        GLES20.glDisableVertexAttribArray(colorAttr)
    }

    companion object {
        const val FLOATS_PER_VERTEX = 7

        private const val VERTEX_SHADER = """
            uniform mat4 u_Mvp;
            uniform float u_PointSize;
            attribute vec3 a_Position;
            attribute vec4 a_Color;
            varying vec4 v_Color;
            void main() {
                gl_Position = u_Mvp * vec4(a_Position, 1.0);
                gl_PointSize = u_PointSize;
                v_Color = a_Color;
            }
        """
        private const val FRAGMENT_SHADER = """
            precision mediump float;
            uniform float u_RoundPoints;
            varying vec4 v_Color;
            void main() {
                if (u_RoundPoints > 0.5) {
                    // Round dot with a dark rim so it stays visible on light and dark backgrounds.
                    float d = length(gl_PointCoord - vec2(0.5)) * 2.0;
                    if (d > 1.0) discard;
                    gl_FragColor = d > 0.72 ? vec4(0.0, 0.0, 0.0, 0.85 * v_Color.a + 0.15) : v_Color;
                } else {
                    gl_FragColor = v_Color;
                }
            }
        """
    }
}

/** Accumulates vertices for [PrimitiveRenderer]. */
class VertexBatch {
    private var data = FloatArray(256)
    private var size = 0

    fun add(x: Float, y: Float, z: Float, color: FloatArray) {
        if (size + PrimitiveRenderer.FLOATS_PER_VERTEX > data.size) data = data.copyOf(data.size * 2)
        data[size++] = x; data[size++] = y; data[size++] = z
        data[size++] = color[0]; data[size++] = color[1]; data[size++] = color[2]; data[size++] = color[3]
    }

    fun add(p: FloatArray, color: FloatArray) = add(p[0], p[1], p[2], color)

    fun clear() { size = 0 }

    fun toArray(): FloatArray = data.copyOf(size)
}
