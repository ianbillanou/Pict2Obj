package com.pict2obj.studio

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import com.google.android.gms.common.moduleinstall.InstallStatusListener
import com.google.android.gms.common.moduleinstall.ModuleInstall
import com.google.android.gms.common.moduleinstall.ModuleInstallStatusUpdate
import com.google.android.gms.common.moduleinstall.ModuleInstallRequest
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import com.pict2obj.scans.ScanFrame
import com.pict2obj.scans.ScanMetadata
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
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
    /** [percent] is null while Google Play has not started the download. */
    data class DownloadingModel(val percent: Int?) : CutoutProgress
    data class Frame(val done: Int, val total: Int) : CutoutProgress
}

class ModelUnavailableException(cause: Throwable?) : Exception("Subject segmentation model could not be downloaded", cause)

/**
 * Step 2: removes the background of every photo with ML Kit subject segmentation restricted to the
 * projected capture box, and writes a white-background view (object centred, upright, constant
 * size) plus its alpha mask into the scan's studio folder.
 * Two passes: the first finds the silhouettes, from which [ObjectLocator] triangulates the object
 * and measures each photo's pose error; the second frames each photo on the object.
 */
class CutoutProcessor(context: Context) {
    private var useColorSegmenter = false
    private val moduleInstall = ModuleInstall.getClient(context.applicationContext)
    private val segmenter = SubjectSegmentation.getClient(
        SubjectSegmenterOptions.Builder().enableForegroundConfidenceMask().build(),
    )

    /** With [simplified], ML Kit is skipped and [ColorSegmenter] is used instead. */
    suspend fun process(scanDir: File, simplified: Boolean, onProgress: (CutoutProgress) -> Unit): StudioViews {
        useColorSegmenter = simplified
        if (!simplified) ensureModel(onProgress)
        return withContext(Dispatchers.Default) {
            val meta = ScanMetadata.read(scanDir)
            val outDir = StudioViews.directory(scanDir).apply {
                deleteRecursively()
                mkdirs()
            }
            val total = meta.frames.size * 2
            // Pass 1: framed on the capture box, only to find the object's silhouette.
            val boxCenter = meta.boxCenter
            val silhouettes = meta.frames.mapIndexed { i, frame ->
                ensureActive()
                onProgress(CutoutProgress.Frame(i, total))
                val pc = frame.project(boxCenter) ?: return@mapIndexed null
                val framing = framing(frame, boxCenter, pc[0], pc[1], frame.fx * meta.box.boundingRadius / pc[2], PASS1_SIZE)
                    ?: return@mapIndexed null
                segment(meta, frame, framing, PASS1_SIZE, onObject = false)?.let { (view, alpha) ->
                    view.recycle()
                    silhouette(alpha, framing, PASS1_SIZE)
                }
            }
            val located = ObjectLocator.locate(meta.frames, silhouettes) ?: return@withContext StudioViews(SIZE, emptyList())
            // Pass 2: each photo framed on its own silhouette, at a size matching the object.
            val views = mutableListOf<StudioView>()
            meta.frames.forEachIndexed { i, frame ->
                ensureActive()
                onProgress(CutoutProgress.Frame(meta.frames.size + i, total))
                val sil = silhouettes[i]
                if (sil == null || i !in located.keptFrames) return@forEachIndexed
                processFrame(meta, frame, sil, located, outDir)?.let(views::add)
            }
            onProgress(CutoutProgress.Frame(total, total))
            StudioViews(SIZE, views, located.center, located.radius).also { it.write(scanDir) }
        }
    }

    fun close() = segmenter.close()

    private suspend fun ensureModel(onProgress: (CutoutProgress) -> Unit) {
        if (moduleInstall.areModulesAvailable(segmenter).await().areModulesAvailable()) return
        onProgress(CutoutProgress.DownloadingModel(null))
        val finished = CompletableDeferred<Boolean>()
        var lastChange = System.currentTimeMillis()
        val listener = InstallStatusListener { update ->
            lastChange = System.currentTimeMillis()
            when (update.installState) {
                ModuleInstallStatusUpdate.InstallState.STATE_COMPLETED -> finished.complete(true)
                ModuleInstallStatusUpdate.InstallState.STATE_FAILED,
                ModuleInstallStatusUpdate.InstallState.STATE_CANCELED -> finished.complete(false)
                else -> update.progressInfo?.let { info ->
                    if (info.totalBytesToDownload > 0) {
                        onProgress(
                            CutoutProgress.DownloadingModel(
                                (100 * info.bytesDownloaded / info.totalBytesToDownload).toInt(),
                            ),
                        )
                    }
                }
            }
        }
        try {
            val response = moduleInstall.installModules(
                ModuleInstallRequest.newBuilder().addApi(segmenter).setListener(listener).build(),
            ).await()
            if (response.areModulesAlreadyInstalled()) return
            // Gives up after a while without any news from Google Play.
            while (!finished.isCompleted) {
                if (System.currentTimeMillis() - lastChange > MODEL_STALL_MS) break
                delay(500)
                if (moduleInstall.areModulesAvailable(segmenter).await().areModulesAvailable()) return
            }
            if (finished.isCompleted && finished.await()) return
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            throw ModelUnavailableException(e)
        } finally {
            moduleInstall.unregisterListener(listener)
        }
        throw ModelUnavailableException(null)
    }

    private suspend fun processFrame(
        meta: ScanMetadata,
        frame: ScanFrame,
        silhouette: Silhouette,
        located: LocatedObject,
        outDir: File,
    ): StudioView? {
        val center = located.center
        val pc = frame.project(center) ?: return null
        val radiusPx = frame.fx * located.radius * OBJECT_MARGIN / pc[2]
        val matrix = framing(frame, center, silhouette.cx, silhouette.cy, radiusPx, SIZE) ?: return null
        val (view, alpha) = segment(meta, frame, matrix, SIZE, onObject = true) ?: return null
        if (alpha.count { it > 0.5f } < SIZE * SIZE / 400) {
            view.recycle()
            return null
        }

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
            poseCorrection = floatArrayOf(silhouette.cx - pc[0], silhouette.cy - pc[1]),
        )
    }

    /**
     * Similarity transform photo → view: ([cx], [cy]) in the middle, world "up" (seen at [anchor])
     * pointing up, and a circle of [radiusPx] photo pixels filling the view. Views line up when spinning.
     */
    private fun framing(frame: ScanFrame, anchor: FloatArray, cx: Float, cy: Float, radiusPx: Float, size: Int): Matrix? {
        val pa = frame.project(anchor) ?: return null
        val pUp = frame.project(floatArrayOf(anchor[0], anchor[1] + 0.05f, anchor[2])) ?: return null
        val upAngle = Math.toDegrees(atan2((pUp[1] - pa[1]).toDouble(), (pUp[0] - pa[0]).toDouble())).toFloat()
        val scale = FILL * size / 2f / radiusPx
        return Matrix().apply {
            postTranslate(-cx, -cy)
            postRotate(-90f - upAngle)
            postScale(scale, scale)
            postTranslate(size / 2f, size / 2f)
        }
    }

    /** Returns the framed photo and the object's alpha (0..1), restricted to the capture box. */
    /**
     * Returns the framed photo and the object's alpha (0..1). Pass 1 ([onObject] false) keeps what
     * lies in the capture box; pass 2 keeps what lies in the framing circle around the located
     * object, which drops furniture touching the object and survives pose drift.
     */
    private suspend fun segment(
        meta: ScanMetadata,
        frame: ScanFrame,
        matrix: Matrix,
        size: Int,
        onObject: Boolean,
    ): Pair<Bitmap, FloatArray>? {
        val corners = meta.box.corners(meta.boxBase).map { frame.project(it) ?: return null }
        val photo = BitmapFactory.decodeFile(frame.image.path) ?: return null
        val view = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(view).apply {
            drawColor(android.graphics.Color.WHITE)
            drawBitmap(photo, matrix, Paint(Paint.FILTER_BITMAP_FLAG))
        }
        photo.recycle()
        val hull = if (onObject) framingDisc(size) else boxHull(corners, matrix, size)
        val alpha = if (useColorSegmenter) {
            val pixels = IntArray(size * size)
            view.getPixels(pixels, 0, size, 0, 0, size, size)
            ColorSegmenter.segment(pixels, hull, size)
        } else {
            val confidence = segmenter.process(InputImage.fromBitmap(view, 0)).await().foregroundConfidenceMask
            if (confidence == null) {
                view.recycle()
                return null
            }
            confidence.rewind()
            // The model's soft edge drags a ring of background in; a steeper ramp trims it.
            FloatArray(size * size) { i ->
                val c = confidence.get()
                if (hull[i]) ((c - EDGE_LOW) / (EDGE_HIGH - EDGE_LOW)).coerceIn(0f, 1f) else 0f
            }
        }
        keepMainParts(alpha, size)
        return view to alpha
    }

    /** Silhouette centre and equivalent radius, in photo pixels. */
    private fun silhouette(alpha: FloatArray, matrix: Matrix, size: Int): Silhouette? {
        var sx = 0.0
        var sy = 0.0
        var count = 0
        for (i in alpha.indices) {
            if (alpha[i] > 0.5f) {
                sx += i % size
                sy += i / size
                count++
            }
        }
        if (count < size * size / 400) return null
        val inverse = Matrix().also { if (!matrix.invert(it)) return null }
        val point = floatArrayOf((sx / count).toFloat(), (sy / count).toFloat())
        inverse.mapPoints(point)
        val viewRadius = sqrt(count / Math.PI).toFloat()
        return Silhouette(point[0], point[1], inverse.mapRadius(viewRadius))
    }

    private fun framingDisc(size: Int): BooleanArray {
        val r = FILL * size / 2f
        val c = size / 2f
        return BooleanArray(size * size) { i ->
            val dx = i % size + 0.5f - c
            val dy = i / size + 0.5f - c
            dx * dx + dy * dy <= r * r
        }
    }

    /** Pixels inside the projected capture box, slightly enlarged to tolerate pose error. */
    private fun boxHull(corners: List<FloatArray>, matrix: Matrix, size: Int): BooleanArray {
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
        val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL_AND_STROKE
            strokeWidth = size * HULL_MARGIN
            strokeJoin = Paint.Join.ROUND
        }
        Canvas(bitmap).drawPath(path, paint)
        val pixels = IntArray(size * size)
        bitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        bitmap.recycle()
        return BooleanArray(pixels.size) { (pixels[it] ushr 24) > 127 }
    }

    /** Drops small detached blobs (bits of table, background objects grazing the box). */
    private fun keepMainParts(alpha: FloatArray, size: Int) {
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
                val x = p % size
                val y = p / size
                if (x > 0) top = visit(p - 1, id, alpha, label, stack, top)
                if (x < size - 1) top = visit(p + 1, id, alpha, label, stack, top)
                if (y > 0) top = visit(p - size, id, alpha, label, stack, top)
                if (y < size - 1) top = visit(p + size, id, alpha, label, stack, top)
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
        private const val PASS1_SIZE = 512
        private const val FILL = 0.92f
        private const val OBJECT_MARGIN = 1.25f
        private const val EDGE_LOW = 0.35f
        private const val EDGE_HIGH = 0.75f
        private const val HULL_MARGIN = 0.03f
        private const val MIN_PART_RATIO = 0.15f
        private const val MODEL_STALL_MS = 120_000L
        private val BOX_FACES = listOf(
            intArrayOf(0, 1, 2, 3), intArrayOf(4, 5, 6, 7),
            intArrayOf(0, 1, 5, 4), intArrayOf(1, 2, 6, 5), intArrayOf(2, 3, 7, 6), intArrayOf(3, 0, 4, 7),
        )
    }
}
