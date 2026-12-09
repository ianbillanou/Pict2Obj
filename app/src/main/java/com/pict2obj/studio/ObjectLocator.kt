package com.pict2obj.studio

import com.pict2obj.scans.ScanFrame
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Object silhouette in one photo, in photo pixels: centre, equivalent-disc radius (robust size
 * measure) and [extent], the distance from the centre to its farthest pixel (long objects).
 */
data class Silhouette(val cx: Float, val cy: Float, val radius: Float, val extent: Float = radius)

/** [radius]: bounding radius of the object (world metres). */
data class LocatedObject(val center: FloatArray, val radius: Float, val keptFrames: Set<Int>)

/**
 * Finds the object in 3D from its silhouettes: the point closest to all rays through the silhouette
 * centres, and its size. Photos whose silhouette is implausible (wrong thing segmented, pose far
 * off) are left out.
 */
object ObjectLocator {
    private const val SIZE_TOLERANCE = 1.6f
    private const val RESIDUAL_TOLERANCE = 2.5f
    private const val EXTENT_PERCENTILE = 0.8f

    fun locate(frames: List<ScanFrame>, silhouettes: List<Silhouette?>): LocatedObject? {
        val radii = silhouettes.mapNotNull { it?.radius }.sorted()
        if (radii.size < 3) return null
        val medianRadius = radii[radii.size / 2]
        var kept = frames.indices.filter { i ->
            val s = silhouettes[i] ?: return@filter false
            s.radius in medianRadius / SIZE_TOLERANCE..medianRadius * SIZE_TOLERANCE
        }
        val center = triangulate(frames, silhouettes, kept) ?: return null
        val residuals = kept.associateWith { i ->
            val p = frames[i].project(center) ?: return@associateWith Float.MAX_VALUE
            val s = silhouettes[i]!!
            sqrt((p[0] - s.cx) * (p[0] - s.cx) + (p[1] - s.cy) * (p[1] - s.cy))
        }
        val medianResidual = residuals.values.sorted()[residuals.size / 2]
        kept = kept.filter { residuals.getValue(it) <= RESIDUAL_TOLERANCE * medianResidual + 1f }
        if (kept.size < 3) return null
        val refined = triangulate(frames, silhouettes, kept) ?: return null
        // Bounding radius: a long object (shoe) looks long only from some sides, so a high
        // percentile of the per-photo extents is used rather than the median.
        val sizes = kept.mapNotNull { i ->
            val depth = frames[i].project(refined)?.get(2) ?: return@mapNotNull null
            silhouettes[i]!!.extent * depth / frames[i].fx
        }.sorted()
        if (sizes.isEmpty()) return null
        return LocatedObject(refined, sizes[(sizes.size * EXTENT_PERCENTILE).toInt().coerceAtMost(sizes.size - 1)], kept.toSet())
    }

    private fun triangulate(frames: List<ScanFrame>, silhouettes: List<Silhouette?>, indices: List<Int>): FloatArray? {
        val p = Array(3) { DoubleArray(3) }
        val q = DoubleArray(3)
        for (i in indices) {
            val f = frames[i]
            val s = silhouettes[i] ?: continue
            val m = f.cameraToWorld
            // Ray through the pixel, OpenGL camera (y up, looking down -z).
            val dc = doubleArrayOf(((s.cx - f.cx) / f.fx).toDouble(), (-(s.cy - f.cy) / f.fy).toDouble(), -1.0)
            val d = DoubleArray(3) { r -> m[r * 4] * dc[0] + m[r * 4 + 1] * dc[1] + m[r * 4 + 2] * dc[2] }
            val n = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            for (k in 0..2) d[k] /= n
            val o = doubleArrayOf(m[3].toDouble(), m[7].toDouble(), m[11].toDouble())
            for (r in 0..2) for (c in 0..2) {
                val a = (if (r == c) 1.0 else 0.0) - d[r] * d[c]
                p[r][c] += a
                q[r] += a * o[c]
            }
        }
        return solve3(p, q)?.let { x -> FloatArray(3) { x[it].toFloat() } }
    }

    private fun solve3(a: Array<DoubleArray>, b: DoubleArray): DoubleArray? {
        fun det(m: Array<DoubleArray>) =
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        val d = det(a)
        if (abs(d) < 1e-12) return null
        return DoubleArray(3) { col ->
            det(Array(3) { r -> DoubleArray(3) { c -> if (c == col) b[r] else a[r][c] } }) / d
        }
    }
}
