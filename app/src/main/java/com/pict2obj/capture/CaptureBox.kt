package com.pict2obj.capture

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

enum class BoxShape { Cuboid, Dome }

/**
 * Volume around the object, resting on the support. Units: metres, world frame with Y up.
 * Cuboid: [width] × [depth] × [height], turned by [yawDeg]. Dome: half-sphere of radius
 * [domeRadius] (width = depth = 2 × radius, height = radius).
 */
data class CaptureBox(
    val width: Float = 0.25f,
    val depth: Float = 0.25f,
    val height: Float = 0.25f,
    val yawDeg: Float = 0f,
    val shape: BoxShape = BoxShape.Cuboid,
) {
    val domeRadius: Float get() = width / 2f

    val boundingRadius: Float
        get() = when (shape) {
            BoxShape.Cuboid -> 0.5f * sqrt(width * width + depth * depth + height * height)
            BoxShape.Dome -> sqrt(domeRadius * domeRadius + (height / 2f) * (height / 2f))
        }

    fun withShape(newShape: BoxShape): CaptureBox = when (newShape) {
        BoxShape.Cuboid -> copy(shape = BoxShape.Cuboid)
        BoxShape.Dome -> asDome(max(width, depth) / 2f)
    }

    fun asDome(radius: Float): CaptureBox =
        copy(shape = BoxShape.Dome, width = 2 * radius, depth = 2 * radius, height = radius)

    fun center(base: FloatArray): FloatArray = floatArrayOf(base[0], base[1] + height / 2f, base[2])

    /** Box-local point (x right, y up, z) to world, given the bottom-centre [base]. */
    fun toWorld(local: FloatArray, base: FloatArray): FloatArray {
        val yaw = Math.toRadians(yawDeg.toDouble())
        val c = cos(yaw).toFloat()
        val s = sin(yaw).toFloat()
        return floatArrayOf(base[0] + local[0] * c - local[2] * s, base[1] + local[1], base[2] + local[0] * s + local[2] * c)
    }

    /** World point to box-local coordinates. */
    fun toLocal(world: FloatArray, base: FloatArray): FloatArray = toLocalVector(
        floatArrayOf(world[0] - base[0], world[1] - base[1], world[2] - base[2]),
    )

    fun toLocalVector(v: FloatArray): FloatArray {
        val yaw = Math.toRadians(yawDeg.toDouble())
        val c = cos(yaw).toFloat()
        val s = sin(yaw).toFloat()
        return floatArrayOf(v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c)
    }

    /** 8 corners of the bounding cuboid (dome included): indices 0..3 bottom, 4..7 top. */
    fun corners(base: FloatArray): List<FloatArray> {
        val hw = width / 2f
        val hd = depth / 2f
        val footprint = listOf(-hw to -hd, hw to -hd, hw to hd, -hw to hd)
        return listOf(0f, height).flatMap { y -> footprint.map { (x, z) -> toWorld(floatArrayOf(x, y, z), base) } }
    }

    /** Line segments (pairs of world points) outlining the volume. */
    fun wireframe(base: FloatArray): List<Pair<FloatArray, FloatArray>> = when (shape) {
        BoxShape.Cuboid -> corners(base).let { c -> EDGES.map { (a, b) -> c[a] to c[b] } }
        BoxShape.Dome -> {
            val r = domeRadius
            val segments = 32
            val lines = ArrayList<Pair<FloatArray, FloatArray>>()
            for (lat in listOf(0.0, 30.0, 60.0)) {
                val ringR = r * cos(Math.toRadians(lat)).toFloat()
                val y = height * sin(Math.toRadians(lat)).toFloat()
                for (i in 0 until segments) {
                    val a0 = 2 * PI * i / segments
                    val a1 = 2 * PI * (i + 1) / segments
                    lines += toWorld(floatArrayOf(ringR * cos(a0).toFloat(), y, ringR * sin(a0).toFloat()), base) to
                        toWorld(floatArrayOf(ringR * cos(a1).toFloat(), y, ringR * sin(a1).toFloat()), base)
                }
            }
            for (k in 0 until 4) {
                val az = PI * k / 4
                for (i in 0 until segments) {
                    val e0 = PI * i / segments
                    val e1 = PI * (i + 1) / segments
                    fun p(e: Double) = toWorld(
                        floatArrayOf((r * cos(e) * cos(az)).toFloat(), (height * sin(e)).toFloat(), (r * cos(e) * sin(az)).toFloat()),
                        base,
                    )
                    lines += p(e0) to p(e1)
                }
            }
            lines
        }
    }

    /** A small area of the box surface, in box-local coordinates. */
    class Patch(val position: FloatArray, val normal: FloatArray)

    /** Roughly [target] evenly spread patches over the visible surface (sides and top, no bottom). */
    fun surfacePatches(target: Int = 120): List<Patch> = when (shape) {
        BoxShape.Cuboid -> {
            val hw = width / 2f
            val hd = depth / 2f
            val area = 2 * (width + depth) * height + width * depth
            val step = max(sqrt(area / target), 0.01f)
            val patches = ArrayList<Patch>()
            fun grid(lenU: Float, lenV: Float, make: (Float, Float) -> Patch) {
                val nu = max(1, (lenU / step).roundToInt())
                val nv = max(1, (lenV / step).roundToInt())
                for (i in 0 until nu) for (j in 0 until nv) make((i + 0.5f) / nu, (j + 0.5f) / nv).let { patches += it }
            }
            grid(depth, height) { u, v -> Patch(floatArrayOf(hw, v * height, -hd + u * depth), floatArrayOf(1f, 0f, 0f)) }
            grid(depth, height) { u, v -> Patch(floatArrayOf(-hw, v * height, -hd + u * depth), floatArrayOf(-1f, 0f, 0f)) }
            grid(width, height) { u, v -> Patch(floatArrayOf(-hw + u * width, v * height, hd), floatArrayOf(0f, 0f, 1f)) }
            grid(width, height) { u, v -> Patch(floatArrayOf(-hw + u * width, v * height, -hd), floatArrayOf(0f, 0f, -1f)) }
            grid(width, depth) { u, v -> Patch(floatArrayOf(-hw + u * width, height, -hd + v * depth), floatArrayOf(0f, 1f, 0f)) }
            patches
        }
        BoxShape.Dome -> {
            // Uniform heights give uniform area on a sphere; golden-angle spiral spreads azimuths.
            val golden = PI * (3 - sqrt(5.0))
            (0 until target).map { i ->
                val y = (i + 0.5) / target
                val ring = sqrt(1 - y * y)
                val phi = golden * i
                val n = floatArrayOf((ring * cos(phi)).toFloat(), y.toFloat(), (ring * sin(phi)).toFloat())
                Patch(floatArrayOf(n[0] * domeRadius, n[1] * height, n[2] * domeRadius), n)
            }
        }
    }

    private companion object {
        val EDGES = listOf(0 to 1, 1 to 2, 2 to 3, 3 to 0, 4 to 5, 5 to 6, 6 to 7, 7 to 4, 0 to 4, 1 to 5, 2 to 6, 3 to 7)
    }
}
