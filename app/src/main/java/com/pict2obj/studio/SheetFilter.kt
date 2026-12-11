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
 *
 * The grey centre's reference brightness comes only from mid-grey pixels.
 *
 * Near the object, a dark pixel counts as ink only with bright paper of the sheet in sight within
 * about half a square around it: every spot of a visible sheet has some, while a black object
 * standing over the squares hides them all (the lower part of a black speaker housing was erased
 * on every photo, build 205).
 */
object SheetFilter {
    // Page and margins, metres, sheet frame: x across, z down the page, origin at the centre.
    private const val HALF_WIDTH = 0.105f
    private const val HALF_LENGTH = 0.1485f
    private const val OUTER_MARGIN = 0.008f // pose error at the page edge
    private const val EDGE_BAND = 0.004f

    // Layout 1 (tools/make_marker_sheet.py): ten 32 mm markers on white, grey centre.
    private const val V1_GREY_HALF_WIDTH = 0.060f
    private const val V1_GREY_HALF_LENGTH = 0.103f
    private const val V1_MARKER_HALF = 0.018f // 32 mm marker + margin
    private val V1_MARKERS = listOf(
        -0.081f to -0.1245f, -0.081f to -0.0415f, -0.081f to 0.0415f, -0.081f to 0.1245f,
        0.081f to -0.1245f, 0.081f to -0.0415f, 0.081f to 0.0415f, 0.081f to 0.1245f,
        0f to -0.1245f, 0f to 0.1245f,
    )

    // Layout 2 (tools/make_charuco_sheet.py): ChArUco board of 7 × 10 squares of 26 mm, top-left
    // square black, markers in the white squares; plain grey centre with white text bands.
    private const val V2_SQUARE = 0.026f
    private const val V2_COLUMNS = 7
    private const val V2_ROWS = 10
    private const val V2_LEFT = -0.091f
    private const val V2_TOP = -0.130f
    private const val V2_GREY_HALF_WIDTH = 0.065f
    private const val V2_GREY_HALF_LENGTH = 0.078f
    private const val V2_TEXT_FROM = 0.058f // white text and scale bar near the grey's top and bottom
    private const val V2_SQUARE_EDGE = 0.0015f // pose error across a square border

    // What the sheet may look like at a point: any combination of these.
    private const val OFF = 0
    private const val WHITE = 1
    private const val GREY = 2
    private const val BLACK = 4
    private const val ANY = WHITE or BLACK // markers and page edge: black ink or paper

    class Sphere(val center: FloatArray, val radius: Float)

    /** Zeroes [alpha] where the view shows the sheet. [pixels] are the view's ARGB pixels. */
    fun apply(
        alpha: FloatArray,
        pixels: IntArray,
        size: Int,
        matrix: Matrix,
        frame: ScanFrame,
        worldFromSheet: FloatArray,
        layout: Int,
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
        // Camera depth of the sheet point behind each pixel, for the size of a square there.
        val depth = FloatArray(count)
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
            depth[i] = t
            val rx = o[0] + t * dx - p0[0]
            val ry = o[1] + t * dy - p0[1]
            val rz = o[2] + t * dz - p0[2]
            cls[i] = classify(layout, rx * e1[0] + ry * e1[1] + rz * e1[2], rx * e3[0] + ry * e3[1] + rz * e3[2]).toByte()
        }

        // Brightness of the paper and of the grey centre in this photo (median of neutral pixels).
        // Only spots that are plainly paper, plainly grey or plainly ink set the reference.
        val whiteHist = IntArray(256)
        val greyHist = IntArray(256)
        val blackHist = IntArray(256)
        for (i in 0 until count) {
            val hist = when (cls[i].toInt()) {
                WHITE -> whiteHist
                GREY -> greyHist
                BLACK -> blackHist
                else -> continue
            }
            val p = pixels[i]
            if (neutral(p, loose = true)) hist[brightness(p)]++
        }
        val white = median(whiteHist)
        // The grey centre is mostly hidden under the object: only mid-grey pixels set its reference,
        // or a dark object over it becomes the "grey" and is erased (black speaker housing, build 205).
        if (white != null) {
            for (k in greyHist.indices) if (k < GREY_MIN * white || k > GREY_MAX * white) greyHist[k] = 0
        }
        val grey = if (white != null) median(greyHist) else null
        // Ink of the black squares (second sheet only); a dark object part is often a little
        // lighter than the ink, so near the object it must match the ink, not just be dark.
        val black = median(blackHist)?.takeIf { white != null && it < 0.5f * white }

        val sheet = BooleanArray(count)
        for (i in 0 until count) {
            val c = cls[i].toInt()
            if (c == OFF || alpha[i] <= 0f) continue
            val p = pixels[i]
            val b = brightness(p)
            val tight = isNear[i]
            // Near the object, only a close match counts: paper or grey within a narrow band,
            // ink well darker than the paper.
            sheet[i] = ((c and WHITE) != 0 && white != null && neutral(p, loose = !tight) &&
                if (tight) b > 0.85f * white && b < 1.15f * white else b > 0.45f * white) ||
                ((c and GREY) != 0 && grey != null && neutral(p, loose = !tight) &&
                    if (tight) b > 0.8f * grey && b < 1.2f * grey else b < 1.5f * grey) ||
                ((c and BLACK) != 0 && neutral(p, loose = !tight) &&
                    if (tight) white != null && b < 0.3f * white && (black == null || b < black + 0.08f * white) else true)
        }

        // Near the object, dark ink needs bright paper close by (see the class comment).
        val paper = IntArray((size + 1) * (size + 1)) // integral image of paper pixels
        for (y in 0 until size) {
            var row = 0
            for (x in 0 until size) {
                val i = y * size + x
                val c = cls[i].toInt()
                val b = brightness(pixels[i])
                // Whether or not the cut-out kept it: most of the visible sheet is already background.
                val isPaper = c != OFF && neutral(pixels[i], loose = true) && (
                    ((c and WHITE) != 0 && white != null && b > PAPER_MIN * white) ||
                        ((c and GREY) != 0 && grey != null && b > 0.8f * grey && b < 1.2f * grey)
                    )
                if (isPaper) row++
                paper[(y + 1) * (size + 1) + x + 1] = paper[y * (size + 1) + x + 1] + row
            }
        }
        // View pixels per photo pixel, then view pixels per metre at depth t: focal × scale / t.
        val scale = kotlin.math.sqrt(abs(v[0] * v[4] - v[1] * v[3])).let { if (it > 1e-9f) 1f / it else 0f }
        val pixelsPerMetre = frame.fx * scale
        val reach = when (layout) {
            3 -> PAPER_REACH_V2 * A3_SCALE
            2 -> PAPER_REACH_V2
            else -> PAPER_REACH_V1
        }
        for (i in 0 until count) {
            if (!sheet[i] || !isNear[i] || depth[i] <= 0f) continue
            val c = cls[i].toInt()
            if ((c and BLACK) == 0) continue
            val b = brightness(pixels[i])
            if (white != null && b > PAPER_MIN * white) continue // paper itself
            val r = (pixelsPerMetre * reach / depth[i]).coerceIn(1f, size.toFloat()).toInt()
            val x = i % size
            val y = i / size
            val x0 = maxOf(0, x - r)
            val x1 = minOf(size, x + r + 1)
            val y0 = maxOf(0, y - r)
            val y1 = minOf(size, y + r + 1)
            val found = paper[y1 * (size + 1) + x1] - paper[y0 * (size + 1) + x1] -
                paper[y1 * (size + 1) + x0] + paper[y0 * (size + 1) + x0]
            val area = (x1 - x0) * (y1 - y0)
            if (found < maxOf(2, (PAPER_MIN_FRACTION * area).toInt())) sheet[i] = false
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

    private fun classify(layout: Int, sx: Float, sz: Float): Int {
        // Layout 3 (A3) is the A4 ChArUco design scaled by √2: classify in A4 units.
        val unit = if (layout == 3) A3_SCALE else 1f
        val x = sx / unit
        val z = sz / unit
        val ax = abs(x)
        val az = abs(z)
        if (ax > HALF_WIDTH + OUTER_MARGIN || az > HALF_LENGTH + OUTER_MARGIN) return OFF
        if (ax > HALF_WIDTH - EDGE_BAND || az > HALF_LENGTH - EDGE_BAND) return ANY
        return if (layout >= 2) classifyV2(x, z, ax, az) else classifyV1(x, z, ax, az)
    }

    private fun classifyV1(x: Float, z: Float, ax: Float, az: Float): Int {
        for ((mx, mz) in V1_MARKERS) if (abs(x - mx) <= V1_MARKER_HALF && abs(z - mz) <= V1_MARKER_HALF) return ANY
        return if (ax <= V1_GREY_HALF_WIDTH && az <= V1_GREY_HALF_LENGTH) GREY else WHITE
    }

    private fun classifyV2(x: Float, z: Float, ax: Float, az: Float): Int {
        val gx = V2_GREY_HALF_WIDTH
        val gz = V2_GREY_HALF_LENGTH
        val e = V2_SQUARE_EDGE
        if (ax <= gx - e && az <= gz - e) return if (az >= V2_TEXT_FROM) GREY or WHITE else GREY
        if (ax <= gx + e && az <= gz + e) return GREY or ANY
        val col = (x - V2_LEFT) / V2_SQUARE
        val row = (z - V2_TOP) / V2_SQUARE
        if (col < 0f || row < 0f || col >= V2_COLUMNS || row >= V2_ROWS) {
            // Paper around the board; its border may show either.
            val nearBoard = col > -e / V2_SQUARE && row > -e / V2_SQUARE &&
                col < V2_COLUMNS + e / V2_SQUARE && row < V2_ROWS + e / V2_SQUARE
            return if (nearBoard) ANY else WHITE
        }
        val fx = col - col.toInt()
        val fz = row - row.toInt()
        val edge = e / V2_SQUARE
        if (fx < edge || fx > 1f - edge || fz < edge || fz > 1f - edge) return ANY
        // Top-left square black; white squares hold a marker (black and white).
        return if ((col.toInt() + row.toInt()) % 2 == 0) BLACK else ANY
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
    private const val A3_SCALE = 1.4142135f // must match MarkerSheet.A3_SCALE (√2)

    // Bright paper around dark ink: at least this share of the paper's brightness, within this
    // distance on the sheet (a bit over half a square or marker), covering this share of the area.
    private const val PAPER_MIN = 0.6f
    private const val PAPER_REACH_V2 = 0.6f * V2_SQUARE
    private const val PAPER_REACH_V1 = 0.020f
    private const val PAPER_MIN_FRACTION = 0.02f

    // Printed grey (128/255) as seen next to the paper, with room for lighting.
    private const val GREY_MIN = 0.3f
    private const val GREY_MAX = 0.85f
}
