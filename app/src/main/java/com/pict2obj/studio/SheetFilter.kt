package com.pict2obj.studio

import android.graphics.Matrix
import com.pict2obj.scans.ScanFrame
import kotlin.math.abs

/**
 * Removes the printed marker sheet from a cut-out. The sheet's pose and printed layout are known,
 * so each view pixel can be traced to the point of the sheet it would show: if the pixel has the
 * neutral colour expected there (white paper, grey centre, black and white markers), it is the
 * sheet, not the object. Subject segmentation often keeps the sheet with the object.
 *
 * Near the object ([near] sphere), only a close colour match counts, so that white or grey parts
 * of the object are kept: the brightness must match the paper or the grey centre within a narrow
 * band on both sides (a dark grey lid seen against the grey centre was removed when only an upper
 * bound was used, pepper mill, build 154), and marker areas must be black ink or bright paper.
 * Removed pixels must also connect to the background through other removed pixels: neutral labels
 * inside the object's outline stay.
 */
object SheetFilter {
    // Sheet layout (tools/make_marker_sheet.py), metres, sheet frame: x across, z along the page.
    private const val HALF_WIDTH = 0.105f
    private const val HALF_LENGTH = 0.1485f
    private const val GREY_HALF_WIDTH = 0.060f
    private const val GREY_HALF_LENGTH = 0.103f
    private const val MARKER_HALF = 0.018f // 32 mm marker + margin
    private val MARKERS = listOf(
        -0.081f to -0.1245f, -0.081f to -0.0415f, -0.081f to 0.0415f, -0.081f to 0.1245f,
        0.081f to -0.1245f, 0.081f to -0.0415f, 0.081f to 0.0415f, 0.081f to 0.1245f,
        0f to -0.1245f, 0f to 0.1245f,
    )
    private const val OUTER_MARGIN = 0.008f // pose error at the page edge
    private const val EDGE_BAND = 0.004f

    private const val OFF = 0
    private const val WHITE = 1
    private const val GREY = 2
    private const val ANY = 3 // markers and page edge: black or white

    class Sphere(val center: FloatArray, val radius: Float)

    /** Zeroes [alpha] where the view shows the sheet. [pixels] are the view's ARGB pixels. */
    fun apply(
        alpha: FloatArray,
        pixels: IntArray,
        size: Int,
        matrix: Matrix,
        frame: ScanFrame,
        worldFromSheet: FloatArray,
        near: Sphere?,
    ) {
        val inverse = Matrix().also { if (!matrix.invert(it)) return }
        val v = FloatArray(9).also(inverse::getValues)
        val m = frame.cameraToWorld
        val o = frame.position
        val s = worldFromSheet
        val e1 = floatArrayOf(s[0], s[4], s[8])
        val n = floatArrayOf(s[1], s[5], s[9])
        val e3 = floatArrayOf(s[2], s[6], s[10])
        val p0 = floatArrayOf(s[3], s[7], s[11])
        val originToPlane = (p0[0] - o[0]) * n[0] + (p0[1] - o[1]) * n[1] + (p0[2] - o[2]) * n[2]

        val count = size * size
        val cls = ByteArray(count)
        val isNear = BooleanArray(count)
        for (i in 0 until count) {
            val x = i % size + 0.5f
            val y = i / size + 0.5f
            val u = v[0] * x + v[1] * y + v[2]
            val w = v[3] * x + v[4] * y + v[5]
            val dcx = (u - frame.cx) / frame.fx
            val dcy = -(w - frame.cy) / frame.fy
            val dx = m[0] * dcx + m[1] * dcy - m[2]
            val dy = m[4] * dcx + m[5] * dcy - m[6]
            val dz = m[8] * dcx + m[9] * dcy - m[10]
            if (near != null) isNear[i] = hitsSphere(o, dx, dy, dz, near)
            val den = dx * n[0] + dy * n[1] + dz * n[2]
            if (abs(den) < 1e-9f) continue
            val t = originToPlane / den
            if (t <= 0f) continue
            val rx = o[0] + t * dx - p0[0]
            val ry = o[1] + t * dy - p0[1]
            val rz = o[2] + t * dz - p0[2]
            cls[i] = classify(rx * e1[0] + ry * e1[1] + rz * e1[2], rx * e3[0] + ry * e3[1] + rz * e3[2]).toByte()
        }

        // Brightness of the paper and of the grey centre in this photo (median of neutral pixels).
        val whiteHist = IntArray(256)
        val greyHist = IntArray(256)
        for (i in 0 until count) {
            val c = cls[i].toInt()
            if (c != WHITE && c != GREY) continue
            val p = pixels[i]
            if (!neutral(p, loose = true)) continue
            if (c == WHITE) whiteHist[brightness(p)]++ else greyHist[brightness(p)]++
        }
        val white = median(whiteHist)
        val grey = median(greyHist)

        val sheet = BooleanArray(count)
        for (i in 0 until count) {
            val c = cls[i].toInt()
            if (c == OFF || alpha[i] <= 0f) continue
            val p = pixels[i]
            val b = brightness(p)
            val tight = isNear[i]
            sheet[i] = when (c) {
                // Near the object, a marker or the page edge is only black ink or bright paper.
                ANY -> if (!tight) neutral(p, loose = true) else white != null && neutral(p, loose = false) &&
                    (b < 0.3f * white || (b > 0.85f * white && b < 1.15f * white))
                WHITE -> white != null && neutral(p, loose = !tight) &&
                    if (tight) b > 0.85f * white && b < 1.15f * white else b > 0.45f * white
                GREY -> grey != null && neutral(p, loose = !tight) &&
                    if (tight) b > 0.8f * grey && b < 1.2f * grey else b < 1.5f * grey
                else -> false
            }
        }

        // Keep only sheet pixels connected to the background through sheet pixels.
        val queue = IntArray(count)
        var head = 0
        var tail = 0
        val seen = BooleanArray(count)
        for (i in 0 until count) {
            if (alpha[i] < 0.5f) {
                seen[i] = true
                queue[tail++] = i
            }
        }
        while (head < tail) {
            val p = queue[head++]
            val x = p % size
            val y = p / size
            for (q in intArrayOf(if (x > 0) p - 1 else -1, if (x < size - 1) p + 1 else -1, if (y > 0) p - size else -1, if (y < size - 1) p + size else -1)) {
                if (q < 0 || seen[q] || !sheet[q]) continue
                seen[q] = true
                alpha[q] = 0f
                queue[tail++] = q
            }
        }
    }

    private fun hitsSphere(o: FloatArray, dx: Float, dy: Float, dz: Float, sphere: Sphere): Boolean {
        val ox = o[0] - sphere.center[0]
        val oy = o[1] - sphere.center[1]
        val oz = o[2] - sphere.center[2]
        val dd = dx * dx + dy * dy + dz * dz
        val b = (dx * ox + dy * oy + dz * oz) / dd
        val c = (ox * ox + oy * oy + oz * oz - sphere.radius * sphere.radius) / dd
        return b * b - c > 0f
    }

    private fun classify(x: Float, z: Float): Int {
        val ax = abs(x)
        val az = abs(z)
        if (ax > HALF_WIDTH + OUTER_MARGIN || az > HALF_LENGTH + OUTER_MARGIN) return OFF
        if (ax > HALF_WIDTH - EDGE_BAND || az > HALF_LENGTH - EDGE_BAND) return ANY
        for ((mx, mz) in MARKERS) if (abs(x - mx) <= MARKER_HALF && abs(z - mz) <= MARKER_HALF) return ANY
        return if (ax <= GREY_HALF_WIDTH && az <= GREY_HALF_LENGTH) GREY else WHITE
    }

    private fun brightness(p: Int): Int = ((p shr 16 and 0xFF) + (p shr 8 and 0xFF) + (p and 0xFF)) / 3

    private fun neutral(p: Int, loose: Boolean): Boolean {
        val r = p shr 16 and 0xFF
        val g = p shr 8 and 0xFF
        val b = p and 0xFF
        val max = maxOf(r, g, b)
        val spread = max - minOf(r, g, b)
        return if (loose) spread < 0.18f * max + 14 else spread < 0.10f * max + 8
    }

    private fun median(hist: IntArray): Float? {
        val total = hist.sum()
        if (total < MIN_SAMPLES) return null
        var acc = 0
        for (k in hist.indices) {
            acc += hist[k]
            if (acc * 2 >= total) return k.toFloat()
        }
        return null
    }

    private const val MIN_SAMPLES = 200
}
