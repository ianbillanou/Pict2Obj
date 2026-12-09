package com.pict2obj.capture

import android.media.Image

data class QualityReport(val sharpness: Double, val meanLuma: Double, val clippedFraction: Double)

object ImageQuality {
    /** Converts a YUV_420_888 camera image into a packed NV21 array (handles row/pixel strides). */
    fun toNv21(image: Image): ByteArray {
        val width = image.width
        val height = image.height
        val out = ByteArray(width * height * 3 / 2)

        val yPlane = image.planes[0]
        val yBuffer = yPlane.buffer
        val yRowStride = yPlane.rowStride
        for (row in 0 until height) {
            yBuffer.position(row * yRowStride)
            yBuffer.get(out, row * width, width)
        }

        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer
        var offset = width * height
        for (row in 0 until height / 2) {
            for (col in 0 until width / 2) {
                out[offset++] = vBuffer.get(row * vPlane.rowStride + col * vPlane.pixelStride)
                out[offset++] = uBuffer.get(row * uPlane.rowStride + col * uPlane.pixelStride)
            }
        }
        return out
    }

    /** Copies only the Y (luma) plane of a YUV_420_888 image into a packed width × height array. */
    fun lumaPlane(image: Image): ByteArray {
        val width = image.width
        val height = image.height
        val out = ByteArray(width * height)
        val plane = image.planes[0]
        val buffer = plane.buffer
        for (row in 0 until height) {
            buffer.position(row * plane.rowStride)
            buffer.get(out, row * width, width)
        }
        return out
    }

    /** Variance of the Laplacian on the central half of the image (higher = sharper) plus exposure stats. */
    fun analyze(nv21: ByteArray, width: Int, height: Int): QualityReport {
        var sum = 0.0
        var sumSq = 0.0
        var n = 0
        for (y in height / 4 until height * 3 / 4 step 2) {
            val row = y * width
            for (x in width / 4 until width * 3 / 4 step 2) {
                val c = luma(nv21, row + x)
                val lap = 4 * c - luma(nv21, row + x - 1) - luma(nv21, row + x + 1) -
                    luma(nv21, row + x - width) - luma(nv21, row + x + width)
                sum += lap
                sumSq += lap.toDouble() * lap
                n++
            }
        }
        val mean = sum / n
        val sharpness = sumSq / n - mean * mean

        var lumaSum = 0L
        var clipped = 0
        var count = 0
        for (y in 0 until height step 4) {
            for (x in 0 until width step 4) {
                val v = luma(nv21, y * width + x)
                lumaSum += v
                if (v >= 250) clipped++
                count++
            }
        }
        return QualityReport(sharpness, lumaSum.toDouble() / count, clipped.toDouble() / count)
    }

    private fun luma(data: ByteArray, i: Int): Int = data[i].toInt() and 0xFF
}
