package com.pict2obj.studio

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import com.google.android.gms.common.moduleinstall.ModuleInstall
import com.google.android.gms.common.moduleinstall.ModuleInstallRequest
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import com.pict2obj.scans.ScanFrame
import com.pict2obj.scans.ScanMetadata
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.atan2
import kotlin.math.roundToInt
import kotlin.math.sqrt

sealed interface CutoutProgress {
    data object DownloadingModel : CutoutProgress
    data class Frame(val done: Int, val total: Int) : CutoutProgress
}

class ModelUnavailableException : Exception("Subject segmentation model could not be downloaded")

/**
 * Step 2: for every photo, frames the object (centred, upright, constant size), removes the
 * background with ML Kit subject segmentation restricted to the projected capture box, and writes
 * a white-background view plus its alpha mask into the scan's studio folder.
 */
class CutoutProcessor(context: Context) {
    private val moduleInstall = ModuleInstall.getClient(context.applicationContext)
    private val segmenter = SubjectSegmentation.getClient(
        SubjectSegmenterOptions.Builder().enableForegroundConfidenceMask().build(),
    )

    suspend fun process(scanDir: File, onProgress: (CutoutProgress) -> Unit): StudioViews {
        ensureModel(onProgress)
        return withContext(Dispatchers.Default) {
            val meta = ScanMetadata.read(scanDir)
            val outDir = StudioViews.directory(scanDir).apply {
                deleteRecursively()
                mkdirs()
            }
            val views = mutableListOf<StudioView>()
            meta.frames.forEachIndexed { i, frame ->
                ensureActive()
                onProgress(CutoutProgress.Frame(i, meta.frames.size))
                processFrame(meta, frame, outDir)?.let(views::add)
            }
            onProgress(CutoutProgress.Frame(meta.frames.size, meta.frames.size))
            StudioViews(SIZE, views).also { it.write(scanDir) }
        }
    }

    fun close() = segmenter.close()

    private suspend fun ensureModel(onProgress: (CutoutProgress) -> Unit) {
        if (moduleInstall.areModulesAvailable(segmenter).await().areModulesAvailable()) return
        onProgress(CutoutProgress.DownloadingModel)
        moduleInstall.installModules(ModuleInstallRequest.newBuilder().addApi(segmenter).build()).await()
        repeat(MODEL_WAIT_SECONDS) {
            if (moduleInstall.areModulesAvailable(segmenter).await().areModulesAvailable()) return
            delay(1_000)
        }
        throw ModelUnavailableException()
    }

    private suspend fun processFrame(meta: ScanMetadata, frame: ScanFrame, outDir: File): StudioView? {
        val center = meta.boxCenter
        val pc = frame.project(center) ?: return null
        val pUp = frame.project(floatArrayOf(center[0], center[1] + 0.05f, center[2])) ?: return null
        val corners = meta.box.corners(meta.boxBase).map { frame.project(it) ?: return null }

        // Similarity transform photo → view: box centre in the middle, world "up" pointing up,
        // and the box's bounding sphere always the same size, so views line up when spinning.
        val upAngle = Math.toDegrees(atan2((pUp[1] - pc[1]).toDouble(), (pUp[0] - pc[0]).toDouble())).toFloat()
        val radiusPx = frame.fx * meta.box.boundingRadius / pc[2]
        val scale = FILL * SIZE / 2f / radiusPx
        val matrix = Matrix().apply {
            postTranslate(-pc[0], -pc[1])
            postRotate(-90f - upAngle)
            postScale(scale, scale)
            postTranslate(SIZE / 2f, SIZE / 2f)
        }

        val photo = BitmapFactory.decodeFile(frame.image.path) ?: return null
        val view = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        Canvas(view).drawBitmap(photo, matrix, Paint(Paint.FILTER_BITMAP_FLAG))
        photo.recycle()

        val hull = boxHull(corners, matrix)
        val confidence = segmenter.process(InputImage.fromBitmap(view, 0)).await()
            .foregroundConfidenceMask ?: return null
        val alpha = FloatArray(SIZE * SIZE)
        confidence.rewind()
        for (i in alpha.indices) {
            val c = confidence.get()
            alpha[i] = if (hull[i]) c else 0f
        }
        keepMainParts(alpha)

        val coverage = alpha.count { it > 0.5f }
        if (coverage < SIZE * SIZE / 400) return null

        val pixels = IntArray(SIZE * SIZE)
        view.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        val maskPixels = IntArray(SIZE * SIZE)
        for (i in pixels.indices) {
            val a = alpha[i]
            val p = pixels[i]
            val r = ((p shr 16 and 0xFF) * a + 255 * (1 - a)).roundToInt()
            val g = ((p shr 8 and 0xFF) * a + 255 * (1 - a)).roundToInt()
            val b = ((p and 0xFF) * a + 255 * (1 - a)).roundToInt()
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            maskPixels[i] = (a * 255).roundToInt() shl 24
        }
        view.setPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        val viewFile = File(outDir, "view_%03d.jpg".format(frame.index))
        viewFile.outputStream().use { view.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        view.setPixels(maskPixels, 0, SIZE, 0, 0, SIZE, SIZE)
        val maskFile = File(outDir, "mask_%03d.png".format(frame.index))
        maskFile.outputStream().use { view.compress(Bitmap.CompressFormat.PNG, 100, it) }
        view.recycle()

        val cam = frame.position
        val dx = cam[0] - center[0]
        val dy = cam[1] - center[1]
        val dz = cam[2] - center[2]
        val values = FloatArray(9).also(matrix::getValues)
        return StudioView(
            frameIndex = frame.index,
            image = viewFile.name,
            mask = maskFile.name,
            azimuthDeg = Math.toDegrees(atan2(dx.toDouble(), dz.toDouble())).toFloat(),
            elevationDeg = Math.toDegrees(atan2(dy.toDouble(), sqrt((dx * dx + dz * dz).toDouble()))).toFloat(),
            photoToView = values,
        )
    }

    /** Pixels inside the projected capture box, slightly enlarged to tolerate pose error. */
    private fun boxHull(corners: List<FloatArray>, matrix: Matrix): BooleanArray {
        val points = FloatArray(corners.size * 2)
        corners.forEachIndexed { i, c ->
            points[2 * i] = c[0]
            points[2 * i + 1] = c[1]
        }
        matrix.mapPoints(points)
        val path = Path()
        for (face in BOX_FACES) {
            path.moveTo(points[2 * face[0]], points[2 * face[0] + 1])
            for (k in 1 until face.size) path.lineTo(points[2 * face[k]], points[2 * face[k] + 1])
            path.close()
        }
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL_AND_STROKE
            strokeWidth = SIZE * HULL_MARGIN
            strokeJoin = Paint.Join.ROUND
        }
        Canvas(bitmap).drawPath(path, paint)
        val pixels = IntArray(SIZE * SIZE)
        bitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        bitmap.recycle()
        return BooleanArray(pixels.size) { (pixels[it] ushr 24) > 127 }
    }

    /** Drops small detached blobs (bits of table, background objects grazing the box). */
    private fun keepMainParts(alpha: FloatArray) {
        val label = IntArray(alpha.size) { -1 }
        val sizes = mutableListOf<Int>()
        val stack = IntArray(alpha.size)
        for (start in alpha.indices) {
            if (alpha[start] < 0.5f || label[start] >= 0) continue
            val id = sizes.size
            var top = 0
            var count = 0
            stack[top++] = start
            label[start] = id
            while (top > 0) {
                val p = stack[--top]
                count++
                val x = p % SIZE
                val y = p / SIZE
                if (x > 0) top = visit(p - 1, id, alpha, label, stack, top)
                if (x < SIZE - 1) top = visit(p + 1, id, alpha, label, stack, top)
                if (y > 0) top = visit(p - SIZE, id, alpha, label, stack, top)
                if (y < SIZE - 1) top = visit(p + SIZE, id, alpha, label, stack, top)
            }
            sizes += count
        }
        val largest = sizes.maxOrNull() ?: return
        val keep = BooleanArray(sizes.size) { sizes[it] >= largest * MIN_PART_RATIO }
        for (i in alpha.indices) {
            val l = label[i]
            if (l >= 0 && !keep[l]) alpha[i] = 0f
        }
    }

    private fun visit(p: Int, id: Int, alpha: FloatArray, label: IntArray, stack: IntArray, top: Int): Int {
        if (alpha[p] < 0.5f || label[p] >= 0) return top
        label[p] = id
        stack[top] = p
        return top + 1
    }

    companion object {
        const val SIZE = 1024
        private const val FILL = 0.92f
        private const val HULL_MARGIN = 0.03f
        private const val MIN_PART_RATIO = 0.15f
        private const val MODEL_WAIT_SECONDS = 180
        private val BOX_FACES = listOf(
            intArrayOf(0, 1, 2, 3), intArrayOf(4, 5, 6, 7),
            intArrayOf(0, 1, 5, 4), intArrayOf(1, 2, 6, 5), intArrayOf(2, 3, 7, 6), intArrayOf(3, 0, 4, 7),
        )
    }
}
