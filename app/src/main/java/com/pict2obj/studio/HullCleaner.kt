package com.pict2obj.studio

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.pict2obj.recon.SplatCamera
import com.pict2obj.scans.ScanFrame
import java.io.File

/**
 * Final clean-up of the cut-outs using all of them together. The object is the volume that most
 * whole-object views agree on; a leftover piece of sheet or table shows up in only a few views,
 * so it lies outside that volume. Each mask is cut to the projection of the volume.
 *
 * Safeguards (a wooden pepper mill on a wooden table came out full of holes, build 144): close-ups
 * do not vote (the segmenter often misses part of the object at close range), a simple majority
 * decides, and a view that would lose more than [MAX_REMOVED] of its mask is left as it is.
 */
object HullCleaner {
    private const val SIZE = 256 // mask resolution used for the vote
    private const val GRID = 64
    private const val AGREEMENT = 0.5f
    private const val MAX_REMOVED = 0.15f
    private const val MIN_VOTES = 3
    private const val MIN_VOXELS = 50

    /** Views changed and views left alone because the cut looked wrong. */
    data class Result(val changed: Int, val skipped: Int)

    /** Returns what was changed, or null when the volume was too uncertain to use. */
    fun clean(
        dir: File,
        views: List<StudioView>,
        framesByIndex: Map<Int, ScanFrame>,
        viewSize: Int,
        center: FloatArray,
        radius: Float,
        floorY: Float,
    ): Result? {
        val cameras = views.map { framesByIndex[it.frameIndex]?.let { f -> SplatCamera.forStudioView(f, it, viewSize, SIZE) } }
        val masks = views.map { loadMask(File(dir, it.mask)) }

        // 1. Vote: a voxel is the object when nearly every view that sees it sees the object there.
        val cell = 2 * radius / (GRID - 1)
        val occupied = ArrayList<FloatArray>()
        val point = FloatArray(3)
        val pixel = IntArray(2)
        for (k in 0 until GRID) for (j in 0 until GRID) for (i in 0 until GRID) {
            point[0] = center[0] - radius + i * cell
            point[1] = center[1] - radius + j * cell
            point[2] = center[2] - radius + k * cell
            if (point[1] < floorY) continue
            val dx = point[0] - center[0]
            val dy = point[1] - center[1]
            val dz = point[2] - center[2]
            if (dx * dx + dy * dy + dz * dz > radius * radius) continue
            var seen = 0
            var inside = 0
            for (v in views.indices) {
                if (views[v].closeUp) continue // partial and less reliable: no vote
                val camera = cameras[v] ?: continue
                val mask = masks[v] ?: continue
                seen++
                if (project(camera, point, pixel) && mask[pixel[1] * SIZE + pixel[0]]) inside++
            }
            if (seen >= MIN_VOTES && inside >= AGREEMENT * seen) occupied += point.copyOf()
        }
        if (occupied.size < MIN_VOXELS) return null

        // 2. Cut each mask (and its white-background view) to the volume's projection.
        var changed = 0
        var skipped = 0
        for (v in views.indices) {
            val camera = cameras[v] ?: continue
            val mask = masks[v] ?: continue
            val coverage = BooleanArray(SIZE * SIZE)
            for (p in occupied) {
                if (project(camera, p, pixel)) coverage[pixel[1] * SIZE + pixel[0]] = true
            }
            val filled = dilate(erode(dilate(coverage, 2), 2), 1)
            val kept = mask.count { it }
            val lost = mask.indices.count { mask[it] && !filled[it] }
            if (kept == 0 || lost > MAX_REMOVED * kept) {
                skipped++ // the volume disagrees too much with this view: trust the view
                continue
            }
            if (cut(File(dir, views[v].mask), File(dir, views[v].image), filled)) changed++
        }
        return Result(changed, skipped)
    }

    /** Projects [p] into the SIZE×SIZE view; false when behind the camera or outside the frame. */
    private fun project(camera: SplatCamera, p: FloatArray, out: IntArray): Boolean {
        val r = camera.rotation
        val t = camera.translation
        val a = camera.affine
        val z = r[6] * p[0] + r[7] * p[1] + r[8] * p[2] + t[2]
        if (z < 1e-3f) return false
        val x = (r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + t[0]) / z
        val y = (r[3] * p[0] + r[4] * p[1] + r[5] * p[2] + t[1]) / z
        val u = a[0] * x + a[1] * y + a[2]
        val w = a[3] * x + a[4] * y + a[5]
        if (u < 0f || w < 0f || u >= SIZE || w >= SIZE) return false
        out[0] = u.toInt()
        out[1] = w.toInt()
        return true
    }

    private fun loadMask(file: File): BooleanArray? {
        val bitmap = BitmapFactory.decodeFile(file.path) ?: return null
        val small = if (bitmap.width == SIZE) bitmap else Bitmap.createScaledBitmap(bitmap, SIZE, SIZE, true)
        val px = IntArray(SIZE * SIZE)
        small.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        if (small !== bitmap) small.recycle()
        bitmap.recycle()
        return BooleanArray(px.size) { (px[it] ushr 24) > 127 }
    }

    /** Clears mask and view pixels outside [coverage]; true when something changed. */
    private fun cut(maskFile: File, imageFile: File, coverage: BooleanArray): Boolean {
        val mask = BitmapFactory.decodeFile(maskFile.path, BitmapFactory.Options().apply { inMutable = true }) ?: return false
        val n = mask.width
        val scale = n / SIZE
        val maskPx = IntArray(n * n)
        mask.getPixels(maskPx, 0, n, 0, 0, n, n)
        val removed = BooleanArray(n * n)
        var any = false
        for (i in maskPx.indices) {
            if (maskPx[i] ushr 24 == 0) continue
            val c = (i / n / scale) * SIZE + (i % n) / scale
            if (!coverage[c]) {
                maskPx[i] = 0
                removed[i] = true
                any = true
            }
        }
        if (!any) {
            mask.recycle()
            return false
        }
        mask.setPixels(maskPx, 0, n, 0, 0, n, n)
        maskFile.outputStream().use { mask.compress(Bitmap.CompressFormat.PNG, 100, it) }
        mask.recycle()
        val image = BitmapFactory.decodeFile(imageFile.path, BitmapFactory.Options().apply { inMutable = true }) ?: return true
        val px = IntArray(n * n)
        image.getPixels(px, 0, n, 0, 0, n, n)
        for (i in px.indices) if (removed[i]) px[i] = -1 // opaque white
        image.setPixels(px, 0, n, 0, 0, n, n)
        imageFile.outputStream().use { image.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        image.recycle()
        return true
    }

    private fun dilate(m: BooleanArray, r: Int): BooleanArray = morph(m, r, grow = true)

    private fun erode(m: BooleanArray, r: Int): BooleanArray = morph(m, r, grow = false)

    /** Square structuring element of half-size [r]. */
    private fun morph(m: BooleanArray, r: Int, grow: Boolean): BooleanArray {
        val out = BooleanArray(m.size)
        for (y in 0 until SIZE) for (x in 0 until SIZE) {
            var hit = !grow
            loop@ for (dy in -r..r) for (dx in -r..r) {
                val xx = x + dx
                val yy = y + dy
                val v = if (xx < 0 || yy < 0 || xx >= SIZE || yy >= SIZE) false else m[yy * SIZE + xx]
                if (grow && v) { hit = true; break@loop }
                if (!grow && !v) { hit = false; break@loop }
            }
            out[y * SIZE + x] = hit
        }
        return out
    }
}
