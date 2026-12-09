package com.pict2obj.render

import android.graphics.Bitmap
import android.graphics.BitmapFactory

/**
 * Decodes a texture image no larger than [MAX_SIZE] on its longest side. Textures from the PC app
 * can be up to 16384 px: decoded as is, that is 1 GB of memory, and above many GPUs' limit.
 */
object TextureDecode {
    const val MAX_SIZE = 4096

    fun decode(bytes: ByteArray, offset: Int = 0, length: Int = bytes.size, maxSize: Int = MAX_SIZE): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, offset, length, bounds)
        var sample = 1
        while (bounds.outWidth / sample > maxSize || bounds.outHeight / sample > maxSize) sample *= 2
        val bitmap = BitmapFactory.decodeByteArray(bytes, offset, length, BitmapFactory.Options().apply { inSampleSize = sample })
            ?: return null
        val longest = maxOf(bitmap.width, bitmap.height)
        if (longest <= maxSize) return bitmap
        // Non power-of-two sizes: finish with a scale.
        val scale = maxSize.toFloat() / longest
        val scaled = Bitmap.createScaledBitmap(bitmap, (bitmap.width * scale).toInt().coerceAtLeast(1), (bitmap.height * scale).toInt().coerceAtLeast(1), true)
        if (scaled !== bitmap) bitmap.recycle()
        return scaled
    }
}
