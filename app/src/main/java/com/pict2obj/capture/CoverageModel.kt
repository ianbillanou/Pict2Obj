package com.pict2obj.capture

import kotlin.math.cos
import kotlin.math.sin

/**
 * Splits the upper hemisphere around the object into viewing sectors (rings of elevation ×
 * slices of azimuth). One accepted photo fills one sector. Thread-safe: the GL thread reads
 * it while the saving thread marks sectors as filled.
 */
class CoverageModel {
    data class Sector(
        val ring: Int,
        val index: Int,
        val elevationMinDeg: Float,
        val elevationMaxDeg: Float,
        val azimuthMinDeg: Float,
        val azimuthMaxDeg: Float,
    ) {
        val elevationCenterDeg get() = (elevationMinDeg + elevationMaxDeg) / 2f
        val azimuthCenterDeg get() = (azimuthMinDeg + azimuthMaxDeg) / 2f

        /** Unit vector from the object towards the sector centre (Y up). */
        fun direction(): FloatArray {
            val e = Math.toRadians(elevationCenterDeg.toDouble())
            val a = Math.toRadians(azimuthCenterDeg.toDouble())
            return floatArrayOf((cos(e) * cos(a)).toFloat(), sin(e).toFloat(), (cos(e) * sin(a)).toFloat())
        }
    }

    private class Ring(val elevationMinDeg: Float, val elevationMaxDeg: Float, val slices: Int)

    private val rings = listOf(
        // Overview pass only: close-up detail is tracked by DirectionCoverage.
        Ring(5f, 35f, 16),
        Ring(35f, 65f, 11),
        Ring(65f, 88f, 4),
    )

    val sectors: List<Sector> = rings.flatMapIndexed { ringIndex, ring ->
        val step = 360f / ring.slices
        (0 until ring.slices).map { i ->
            Sector(ringIndex, i, ring.elevationMinDeg, ring.elevationMaxDeg, i * step, (i + 1) * step)
        }
    }

    private val filled = BooleanArray(sectors.size)

    val size: Int get() = sectors.size

    fun sectorIndexFor(elevationDeg: Float, azimuthDeg: Float): Int? {
        val az = ((azimuthDeg % 360f) + 360f) % 360f
        val index = sectors.indexOfFirst {
            elevationDeg >= it.elevationMinDeg && elevationDeg < it.elevationMaxDeg &&
                az >= it.azimuthMinDeg && az < it.azimuthMaxDeg
        }
        return index.takeIf { it >= 0 }
    }

    @Synchronized fun isFilled(index: Int): Boolean = filled[index]

    @Synchronized fun markFilled(index: Int) { filled[index] = true }

    @Synchronized fun filledCount(): Int = filled.count { it }

    @Synchronized fun snapshot(): BooleanArray = filled.copyOf()
}
