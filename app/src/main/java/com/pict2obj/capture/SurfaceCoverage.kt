package com.pict2obj.capture

import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Close-up coverage of the box surface. Each patch wants [TARGET_VIEWS] photos taken from
 * clearly different directions, close enough for detail. Thread-safe (GL thread reads, saving
 * thread commits accepted photos). All vectors are box-local.
 */
class SurfaceCoverage(val patches: List<CaptureBox.Patch>) {
    private val views = Array(patches.size) { ArrayList<FloatArray>(TARGET_VIEWS) }

    /** One patch that a photo from this viewpoint would improve, with the view direction to record. */
    class Contribution(val patch: Int, val direction: FloatArray)

    /**
     * Patches seen well from a camera at [camera] with axes [forward], [right], [up] (box-local).
     * [tanHalfX] / [tanHalfY]: tangent of the half field of view along the image width / height.
     */
    @Synchronized
    fun contributions(
        camera: FloatArray,
        forward: FloatArray,
        right: FloatArray,
        up: FloatArray,
        tanHalfX: Float,
        tanHalfY: Float,
        maxDistance: Float,
    ): List<Contribution> {
        val out = ArrayList<Contribution>()
        patches.forEachIndexed { i, patch ->
            val d = sub(camera, patch.position)
            val dist = norm(d)
            if (dist < MIN_DISTANCE_M || dist > maxDistance) return@forEachIndexed
            val dir = scale(d, 1f / dist)
            if (dot(dir, patch.normal) < COS_MAX_INCIDENCE) return@forEachIndexed
            // In frame: project the patch into the image.
            val toPatch = scale(d, -1f)
            val depth = dot(toPatch, forward)
            if (depth <= 0f) return@forEachIndexed
            if (kotlin.math.abs(dot(toPatch, right) / depth) > tanHalfX * IN_FRAME_FRACTION) return@forEachIndexed
            if (kotlin.math.abs(dot(toPatch, up) / depth) > tanHalfY * IN_FRAME_FRACTION) return@forEachIndexed
            val existing = views[i]
            if (existing.size >= TARGET_VIEWS) return@forEachIndexed
            if (existing.any { angle(it, dir) < MIN_VIEW_SEPARATION_RAD }) return@forEachIndexed
            out += Contribution(i, dir)
        }
        return out
    }

    @Synchronized
    fun commit(contributions: List<Contribution>) {
        contributions.forEach { c ->
            val existing = views[c.patch]
            if (existing.size < TARGET_VIEWS && existing.none { angle(it, c.direction) < MIN_VIEW_SEPARATION_RAD }) {
                existing += c.direction
            }
        }
    }

    /** Undoes [commit] for a photo that was finally rejected (blur, exposure). */
    @Synchronized
    fun withdraw(contributions: List<Contribution>) {
        contributions.forEach { c -> views[c.patch].removeAll { it === c.direction } }
    }

    @Synchronized
    fun counts(): IntArray = IntArray(patches.size) { views[it].size }

    /** 0..1, each patch counting up to [TARGET_VIEWS] views. */
    @Synchronized
    fun progress(): Float = views.sumOf { it.size }.toFloat() / (patches.size * TARGET_VIEWS)

    /** Minimum number of new patch views that makes a close-up worth taking. */
    val minUsefulGain: Int get() = maxOf(2, patches.size * TARGET_VIEWS / 90)

    companion object {
        const val TARGET_VIEWS = 3
        private const val MIN_DISTANCE_M = 0.08f
        private const val COS_MAX_INCIDENCE = 0.42f // 65°
        private const val IN_FRAME_FRACTION = 0.95f
        private val MIN_VIEW_SEPARATION_RAD = Math.toRadians(10.0).toFloat()

        fun sub(a: FloatArray, b: FloatArray) = floatArrayOf(a[0] - b[0], a[1] - b[1], a[2] - b[2])
        fun dot(a: FloatArray, b: FloatArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        fun norm(a: FloatArray) = sqrt(dot(a, a))
        fun scale(a: FloatArray, k: Float) = floatArrayOf(a[0] * k, a[1] * k, a[2] * k)
        fun angle(a: FloatArray, b: FloatArray) = acos((dot(a, b) / (norm(a) * norm(b))).coerceIn(-1f, 1f))
    }
}
