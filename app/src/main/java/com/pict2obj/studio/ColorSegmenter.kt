package com.pict2obj.studio

/**
 * Simplified cut-out used when the ML Kit model cannot be downloaded: inside the projected capture
 * box, a pixel is kept when its colour looks more like the box centre than like the surroundings
 * just outside the box (table, wall). Works for an object on a plain, differently coloured support.
 */
object ColorSegmenter {
    private const val BINS = 16
    private const val RING_PX = 12

    fun segment(pixels: IntArray, hull: BooleanArray, size: Int): FloatArray {
        val background = FloatArray(BINS * BINS * BINS) { 1f }
        val foreground = FloatArray(BINS * BINS * BINS) { 1f }
        val nearHull = dilate(hull, size, RING_PX)
        var minX = size
        var maxX = 0
        var minY = size
        var maxY = 0
        for (i in hull.indices) {
            if (!hull[i]) continue
            val x = i % size
            val y = i / size
            if (x < minX) minX = x
            if (x > maxX) maxX = x
            if (y < minY) minY = y
            if (y > maxY) maxY = y
        }
        val cx = (minX + maxX) / 2
        val cy = (minY + maxY) / 2
        val rx = (maxX - minX) / 6
        val ry = (maxY - minY) / 6
        for (i in pixels.indices) {
            val x = i % size
            val y = i / size
            val bin = bin(pixels[i])
            when {
                nearHull[i] && !hull[i] -> background[bin] += 1f
                hull[i] && x in cx - rx..cx + rx && y in cy - ry..cy + ry -> foreground[bin] += 1f
            }
        }
        normalise(background)
        normalise(foreground)
        return FloatArray(pixels.size) { i ->
            if (!hull[i]) {
                0f
            } else {
                val b = bin(pixels[i])
                val f = foreground[b]
                f / (f + background[b])
            }
        }
    }

    private fun bin(p: Int): Int {
        val r = (p shr 16 and 0xFF) * BINS / 256
        val g = (p shr 8 and 0xFF) * BINS / 256
        val b = (p and 0xFF) * BINS / 256
        return (r * BINS + g) * BINS + b
    }

    private fun normalise(h: FloatArray) {
        val sum = h.sum()
        for (i in h.indices) h[i] /= sum
    }

    private fun dilate(mask: BooleanArray, size: Int, radius: Int): BooleanArray {
        val rows = BooleanArray(mask.size)
        for (y in 0 until size) {
            var last = -radius - 1
            for (x in 0 until size) {
                if (mask[y * size + x]) last = x
                rows[y * size + x] = x - last <= radius
            }
            last = size + radius + 1
            for (x in size - 1 downTo 0) {
                if (mask[y * size + x]) last = x
                if (last - x <= radius) rows[y * size + x] = true
            }
        }
        val out = BooleanArray(mask.size)
        for (x in 0 until size) {
            var last = -radius - 1
            for (y in 0 until size) {
                if (rows[y * size + x]) last = y
                out[y * size + x] = y - last <= radius
            }
            last = size + radius + 1
            for (y in size - 1 downTo 0) {
                if (rows[y * size + x]) last = y
                if (last - y <= radius) out[y * size + x] = true
            }
        }
        return out
    }
}
