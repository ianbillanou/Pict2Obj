package com.pict2obj.capture

import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.sin

/**
 * Close-up pass: a half-sphere of view-direction tiles around the object (azimuth × elevation),
 * whatever the box shape. Each tile wants [TARGET_VIEWS] sharp photos taken from inside it, at
 * close range, from slightly different spots. Directions are unit vectors from the object centre
 * towards the camera (world frame, Y up). Thread-safe: the GL thread reads, the saving thread
 * withdraws rejected photos.
 */
class DirectionCoverage {
    class Tile(
        val elevationMinDeg: Float,
        val elevationMaxDeg: Float,
        val azimuthMinDeg: Float,
        val azimuthMaxDeg: Float,
    ) {
        val center: FloatArray = direction((elevationMinDeg + elevationMaxDeg) / 2f, (azimuthMinDeg + azimuthMaxDeg) / 2f)

        fun contains(elevationDeg: Float, azimuthDeg: Float): Boolean =
            elevationDeg >= elevationMinDeg && elevationDeg < elevationMaxDeg &&
                azimuthDeg >= azimuthMinDeg && azimuthDeg < azimuthMaxDeg
    }

    /** A photo from this spot would add a view to [tile]. */
    class Contribution(val tile: Int, val direction: FloatArray)

    private class Ring(val elevationMinDeg: Float, val elevationMaxDeg: Float, val slices: Int)

    private val rings = listOf(
        Ring(3f, 25f, 12),
        Ring(25f, 50f, 10),
        Ring(50f, 72f, 7),
        Ring(72f, 90.01f, 3),
    )

    val tiles: List<Tile> = rings.flatMap { ring ->
        val step = 360f / ring.slices
        (0 until ring.slices).map { i -> Tile(ring.elevationMinDeg, ring.elevationMaxDeg, i * step, (i + 1) * step) }
    }

    private val views = Array(tiles.size) { ArrayList<FloatArray>(TARGET_VIEWS) }

    fun tileIndexFor(elevationDeg: Float, azimuthDeg: Float): Int? {
        val az = ((azimuthDeg % 360f) + 360f) % 360f
        return tiles.indexOfFirst { it.contains(elevationDeg, az) }.takeIf { it >= 0 }
    }

    /** What a photo from ([elevationDeg], [azimuthDeg]) would add, or null if nothing. */
    @Synchronized
    fun contribution(elevationDeg: Float, azimuthDeg: Float): Contribution? {
        val index = tileIndexFor(elevationDeg, azimuthDeg) ?: return null
        val existing = views[index]
        if (existing.size >= TARGET_VIEWS) return null
        val dir = direction(elevationDeg, azimuthDeg)
        if (existing.any { angle(it, dir) < MIN_VIEW_SEPARATION_RAD }) return null
        return Contribution(index, dir)
    }

    @Synchronized
    fun commit(c: Contribution) {
        val existing = views[c.tile]
        if (existing.size < TARGET_VIEWS) existing += c.direction
    }

    /** Undoes [commit] for a photo that was finally rejected (blur, exposure). */
    @Synchronized
    fun withdraw(c: Contribution) {
        views[c.tile].removeAll { it === c.direction }
    }

    @Synchronized
    fun counts(): IntArray = IntArray(tiles.size) { views[it].size }

    /** 0..1, each tile counting up to [TARGET_VIEWS] views. */
    @Synchronized
    fun progress(): Float = views.sumOf { it.size }.toFloat() / (tiles.size * TARGET_VIEWS)

    /** Least-covered tile, nearest to [from] among equals; null when everything is done. */
    @Synchronized
    fun nextTarget(from: FloatArray): Int? {
        val min = views.minOf { it.size }
        if (min >= TARGET_VIEWS) return null
        return tiles.indices.filter { views[it].size == min }.minByOrNull { angle(tiles[it].center, from) }
    }

    companion object {
        const val TARGET_VIEWS = 3
        private val MIN_VIEW_SEPARATION_RAD = Math.toRadians(4.0).toFloat()

        fun direction(elevationDeg: Float, azimuthDeg: Float): FloatArray {
            val e = Math.toRadians(elevationDeg.toDouble())
            val a = Math.toRadians(azimuthDeg.toDouble())
            return floatArrayOf((cos(e) * cos(a)).toFloat(), sin(e).toFloat(), (cos(e) * sin(a)).toFloat())
        }

        private fun angle(a: FloatArray, b: FloatArray): Float =
            acos((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).coerceIn(-1f, 1f))
    }
}
