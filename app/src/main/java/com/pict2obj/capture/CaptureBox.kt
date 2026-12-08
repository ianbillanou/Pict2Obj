package com.pict2obj.capture

import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Object bounding box resting on the support plane. Units: metres, world frame with Y up. */
data class CaptureBox(
    val width: Float = 0.25f,
    val depth: Float = 0.25f,
    val height: Float = 0.25f,
    val yawDeg: Float = 0f,
) {
    val boundingRadius: Float get() = 0.5f * sqrt(width * width + depth * depth + height * height)

    fun center(base: FloatArray): FloatArray = floatArrayOf(base[0], base[1] + height / 2f, base[2])

    /** 8 corners: indices 0..3 bottom, 4..7 top. [base] is the bottom-centre point on the plane. */
    fun corners(base: FloatArray): List<FloatArray> {
        val yaw = Math.toRadians(yawDeg.toDouble())
        val c = cos(yaw).toFloat()
        val s = sin(yaw).toFloat()
        val hw = width / 2f
        val hd = depth / 2f
        val footprint = listOf(-hw to -hd, hw to -hd, hw to hd, -hw to hd)
        return listOf(0f, height).flatMap { y ->
            footprint.map { (x, z) ->
                floatArrayOf(base[0] + x * c - z * s, base[1] + y, base[2] + x * s + z * c)
            }
        }
    }

    companion object {
        val EDGES = listOf(0 to 1, 1 to 2, 2 to 3, 3 to 0, 4 to 5, 5 to 6, 6 to 7, 7 to 4, 0 to 4, 1 to 5, 2 to 6, 3 to 7)
    }
}
