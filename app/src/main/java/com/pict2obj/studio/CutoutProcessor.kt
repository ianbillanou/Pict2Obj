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
import com.pict2obj.capture.BoxShape
import com.pict2obj.capture.CaptureBox
import com.pict2obj.scans.DebugReport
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
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin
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
            // Camera calibration and sheet poses checked again first (once per scan).
            try {
                SheetRelocator.run(scanDir) { done, total ->
                    ensureActive()
                    onProgress(CutoutProgress.Frame(done, total))
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                // Throwable: an OpenCV or memory problem must not stop the cut-out.
                DebugReport.error(scanDir, "Relocate: failed, capture poses kept", e)
            }
            val meta = ScanMetadata.read(scanDir)
            val outDir = StudioViews.directory(scanDir).apply {
                deleteRecursively()
                mkdirs()
            }
            val total = meta.frames.size * 2
            val started = System.currentTimeMillis()
            DebugReport.event(
                scanDir,
                "Cutout v${StudioViews.VERSION}: start, simplified=$simplified, photos=${meta.frames.size} " +
                    "(close-ups ${meta.frames.count { it.closeUp }}), box=${meta.box}",
            )
            // Pass 1: framed on the capture box, only to find the object's silhouette.
            val searchBox = tall(meta.box)
            val boxCenter = searchBox.center(meta.boxBase)
            val silhouettes = meta.frames.mapIndexed { i, frame ->
                ensureActive()
                onProgress(CutoutProgress.Frame(i, total))
                // Close-ups count too (the object fills them, so the support is rarely kept), but
                // only when the object lies entirely inside the photo (see [silhouette]).
                val pc = frame.project(boxCenter) ?: return@mapIndexed null
                val framing = framing(frame, boxCenter, pc[0], pc[1], frame.fx * searchBox.boundingRadius / pc[2], PASS1_SIZE)
                    ?: return@mapIndexed null
                segment(meta, frame, framing, PASS1_SIZE, Region.Box)?.let { (view, alpha) ->
                    view.recycle()
                    silhouette(alpha, framing, PASS1_SIZE, frame)
                }
            }
            DebugReport.event(scanDir, "Cutout pass 1: ${silhouettes.count { it != null }} usable silhouettes")
            val located = ObjectLocator.locate(meta.frames, silhouettes)
            if (located == null) {
                DebugReport.event(scanDir, "Cutout: object not located")
                return@withContext StudioViews(SIZE, emptyList())
            }
            DebugReport.event(
                scanDir,
                "Cutout: object at ${located.center.joinToString { "%.3f".format(it) }}, bounding radius " +
                    "%.3f m, %d photos agree".format(located.radius, located.keptFrames.size),
            )
            // Pass 2: each photo framed on its own silhouette, at a size matching the object.
            val views = mutableListOf<StudioView>()
            meta.frames.forEachIndexed { i, frame ->
                ensureActive()
                onProgress(CutoutProgress.Frame(meta.frames.size + i, total))
                if (frame.closeUp) {
                    processCloseUp(meta, frame, located, outDir)?.let(views::add)
                    return@forEachIndexed
                }
                // Overviews whose silhouette was rejected (usually: the support was kept with the
                // object) are framed on the located object instead, without a pose correction.
                val sil = silhouettes[i]?.takeIf { i in located.keptFrames }
                    ?: frame.project(located.center)?.let { Silhouette(it[0], it[1], 0f) }
                    ?: return@forEachIndexed
                processFrame(meta, frame, sil, located, outDir)?.let(views::add)
            }
            // Final pass: the views vote on the object's volume; what only a few views kept (pieces
            // of sheet or table) and anything below the support plane is cut away.
            val cleaned = HullCleaner.clean(
                outDir, views, meta.frames.associateBy { it.index }, SIZE,
                located.center, located.radius * CLEAN_MARGIN, meta.boxBase[1] + FLOOR_MARGIN,
            )
            DebugReport.event(
                scanDir,
                if (cleaned == null) "Cutout: volume clean-up skipped (volume too uncertain)"
                else "Cutout: volume clean-up changed ${cleaned.changed} views, left ${cleaned.skipped} alone",
            )
            onProgress(CutoutProgress.Frame(total, total))
            DebugReport.event(
                scanDir,
                "Cutout: done in ${System.currentTimeMillis() - started} ms, ${views.size} views (close-ups ${views.count { it.closeUp }})",
            )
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
        val (view, alpha) = segment(meta, frame, matrix, SIZE, Region.Disc, located) ?: return null
        return writeView(frame, view, alpha, matrix, center, floatArrayOf(silhouette.cx - pc[0], silhouette.cy - pc[1]), closeUp = false, outDir)
    }

    /**
     * A close-up keeps its own framing, entirely inside the photo: the object may extend past the
     * photo's border, so the view must not contain any pixel that the photo did not see.
     */
    private suspend fun processCloseUp(meta: ScanMetadata, frame: ScanFrame, located: LocatedObject, outDir: File): StudioView? {
        val center = located.center
        val pc = frame.project(center) ?: return null
        val pUp = frame.project(floatArrayOf(center[0], center[1] + 0.05f, center[2])) ?: return null
        val roll = Math.toRadians(-90.0 - Math.toDegrees(atan2((pUp[1] - pc[1]).toDouble(), (pUp[0] - pc[0]).toDouble())))
        val fit = (abs(cos(roll)) + abs(sin(roll))).toFloat()
        val halfSide = minOf(frame.width, frame.height) / (2f * fit)
        val matrix = framing(frame, center, frame.width / 2f, frame.height / 2f, halfSide * FILL, SIZE) ?: return null
        val (view, alpha) = segment(meta, frame, matrix, SIZE, Region.BoxInPhoto, located) ?: return null
        return writeView(frame, view, alpha, matrix, center, floatArrayOf(0f, 0f), closeUp = true, outDir)
    }

    private fun writeView(
        frame: ScanFrame,
        view: Bitmap,
        alpha: FloatArray,
        matrix: Matrix,
        center: FloatArray,
        poseCorrection: FloatArray,
        closeUp: Boolean,
        outDir: File,
    ): StudioView? {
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
            poseCorrection = poseCorrection,
            closeUp = closeUp,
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

    /** Where the object may be, in a framed view. */
    private enum class Region {
        /** Inside the projected capture shape (pass 1). */
        Box,
        /** Inside the framing circle around the located object, which drops furniture touching it. */
        Disc,
        /** Close-ups: inside the projected capture shape (the view lies inside the photo). */
        BoxInPhoto,
    }

    /** Returns the framed photo and the object's alpha (0..1), restricted to [region]. */
    private suspend fun segment(
        meta: ScanMetadata,
        frame: ScanFrame,
        matrix: Matrix,
        size: Int,
        region: Region,
        located: LocatedObject? = null,
    ): Pair<Bitmap, FloatArray>? {
        val outline = if (region == Region.Disc) null else shapeOutline(meta, frame) ?: return null
        val photo = decodePhoto(frame, matrix, size) ?: return null
        val view = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(view).apply {
            drawColor(android.graphics.Color.WHITE)
            drawBitmap(photo.bitmap, Matrix(matrix).apply { preScale(photo.scale, photo.scale) }, Paint(Paint.FILTER_BITMAP_FLAG))
        }
        photo.bitmap.recycle()
        val hull = if (outline == null) framingDisc(size) else outlineMask(outline, matrix, size)
        if (located != null) aboveSupport(hull, frame, matrix, size, meta.boxBase[1], located)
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
        meta.worldFromSheet?.let { sheet ->
            val pixels = IntArray(size * size)
            view.getPixels(pixels, 0, size, 0, 0, size, size)
            SheetFilter.apply(alpha, pixels, size, matrix, frame, sheet, meta.sheetLayout, located?.let { SheetFilter.Sphere(it.center, it.radius) })
        }
        keepMainParts(alpha, size)
        return view to alpha
    }

    /**
     * Silhouette centre and equivalent radius, in photo pixels. Null when it touches the border of
     * the photo: the object is then only partly seen and its size would be wrong.
     */
    private fun silhouette(alpha: FloatArray, matrix: Matrix, size: Int, frame: ScanFrame): Silhouette? {
        val inverse = Matrix().also { if (!matrix.invert(it)) return null }
        val v = FloatArray(9).also(inverse::getValues)
        val border = inverse.mapRadius(BORDER_PX)
        for (i in alpha.indices) {
            if (alpha[i] <= 0.5f) continue
            val x = i % size + 0.5f
            val y = i / size + 0.5f
            val u = v[0] * x + v[1] * y + v[2]
            val w = v[3] * x + v[4] * y + v[5]
            if (u < border || w < border || u > frame.width - border || w > frame.height - border) return null
        }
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
        val mx = (sx / count).toFloat()
        val my = (sy / count).toFloat()
        var extent2 = 0f
        for (i in alpha.indices) {
            if (alpha[i] > 0.5f) {
                val dx = i % size - mx
                val dy = i / size - my
                extent2 = maxOf(extent2, dx * dx + dy * dy)
            }
        }
        val point = floatArrayOf(mx, my)
        inverse.mapPoints(point)
        val viewRadius = sqrt(count / Math.PI).toFloat()
        return Silhouette(point[0], point[1], inverse.mapRadius(viewRadius), inverse.mapRadius(sqrt(extent2)))
    }

    /**
     * Keeps only pixels whose line of sight meets the object's bounding sphere above the support
     * plane: the part of the sheet or table in front of the object (seen below it in the photo)
     * cannot be the object, whatever the segmentation thinks.
     */
    private fun aboveSupport(hull: BooleanArray, frame: ScanFrame, matrix: Matrix, size: Int, floorY: Float, located: LocatedObject) {
        val inverse = Matrix().also { if (!matrix.invert(it)) return }
        val v = FloatArray(9).also(inverse::getValues)
        val m = frame.cameraToWorld
        val o = frame.position
        val c = located.center
        val r = located.radius * OBJECT_MARGIN
        val ox = o[0] - c[0]
        val oy = o[1] - c[1]
        val oz = o[2] - c[2]
        val cc = ox * ox + oy * oy + oz * oz - r * r
        for (i in hull.indices) {
            if (!hull[i]) continue
            val x = i % size + 0.5f
            val y = i / size + 0.5f
            val u = v[0] * x + v[1] * y + v[2]
            val w = v[3] * x + v[4] * y + v[5]
            // Camera ray (OpenGL axes) to world.
            val dcx = (u - frame.cx) / frame.fx
            val dcy = -(w - frame.cy) / frame.fy
            val dx = m[0] * dcx + m[1] * dcy - m[2]
            val dy = m[4] * dcx + m[5] * dcy - m[6]
            val dz = m[8] * dcx + m[9] * dcy - m[10]
            val dd = dx * dx + dy * dy + dz * dz
            val b = (dx * ox + dy * oy + dz * oz) / dd
            val disc = b * b - cc / dd
            if (disc < 0f) {
                hull[i] = false
                continue
            }
            val tEnter = maxOf(0f, -b - sqrt(disc))
            if (o[1] + tEnter * dy < floorY - FLOOR_TOLERANCE) hull[i] = false
        }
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

    /**
     * Outline of the capture shape (cuboid or dome) in photo pixels: convex hull of its projected
     * points. Null when part of it is behind the camera. The shape is made at least as tall as it
     * is wide: a tall object (bottle) often sticks out of a dome, whose height is only its radius.
     */
    private fun shapeOutline(meta: ScanMetadata, frame: ScanFrame): List<FloatArray>? {
        val box = tall(meta.box)
        val base = meta.boxBase
        val points = when (box.shape) {
            BoxShape.Cuboid -> box.corners(base)
            BoxShape.Dome -> buildList {
                for (lat in 0..90 step 15) {
                    val phi = Math.toRadians(lat.toDouble())
                    for (lon in 0 until 360 step 15) {
                        val theta = Math.toRadians(lon.toDouble())
                        add(
                            floatArrayOf(
                                base[0] + box.domeRadius * (cos(phi) * cos(theta)).toFloat(),
                                base[1] + box.height * sin(phi).toFloat(),
                                base[2] + box.domeRadius * (cos(phi) * sin(theta)).toFloat(),
                            ),
                        )
                    }
                }
            }
        }
        return convexHull(points.map { frame.project(it) ?: return null })
    }

    /** The capture shape made at least as tall as it is wide, to search for the object in. */
    private fun tall(box: CaptureBox) = box.copy(height = maxOf(box.height, box.width, box.depth))

    /** Andrew's monotone chain on the (u, v) of the points. */
    private fun convexHull(points: List<FloatArray>): List<FloatArray> {
        val sorted = points.sortedWith(compareBy({ it[0] }, { it[1] }))
        if (sorted.size < 3) return sorted
        fun cross(o: FloatArray, a: FloatArray, b: FloatArray) = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        val lower = ArrayList<FloatArray>()
        for (p in sorted) {
            while (lower.size >= 2 && cross(lower[lower.size - 2], lower[lower.size - 1], p) <= 0) lower.removeAt(lower.size - 1)
            lower += p
        }
        val upper = ArrayList<FloatArray>()
        for (p in sorted.asReversed()) {
            while (upper.size >= 2 && cross(upper[upper.size - 2], upper[upper.size - 1], p) <= 0) upper.removeAt(upper.size - 1)
            upper += p
        }
        return lower.dropLast(1) + upper.dropLast(1)
    }

    /** Pixels inside the projected outline, slightly enlarged to tolerate pose error. */
    private fun outlineMask(outline: List<FloatArray>, matrix: Matrix, size: Int): BooleanArray {
        val points = FloatArray(outline.size * 2)
        outline.forEachIndexed { i, c ->
            points[2 * i] = c[0]
            points[2 * i + 1] = c[1]
        }
        matrix.mapPoints(points)
        val path = Path()
        path.moveTo(points[0], points[1])
        for (k in 1 until outline.size) path.lineTo(points[2 * k], points[2 * k + 1])
        path.close()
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

    private class Photo(val bitmap: Bitmap, val scale: Float)

    /**
     * Decodes the photo at no more than about twice the resolution the framed view needs: full
     * resolution photos (~4000 px) are large. [scale] maps decoded pixels back to photo pixels.
     */
    private fun decodePhoto(frame: ScanFrame, matrix: Matrix, size: Int): Photo? {
        val viewScale = matrix.mapRadius(1f)  // view pixels per photo pixel
        var sample = 1
        while (viewScale * sample * 2 <= 0.5f && sample < 8) sample *= 2
        val bitmap = BitmapFactory.decodeFile(frame.image.path, BitmapFactory.Options().apply { inSampleSize = sample })
            ?: return null
        return Photo(bitmap, frame.width.toFloat() / bitmap.width)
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
        private const val OBJECT_MARGIN = 1.12f
        private const val CLEAN_MARGIN = 1.4f // the clean-up volume must not clip tall objects
        private const val EDGE_LOW = 0.35f
        private const val EDGE_HIGH = 0.75f
        private const val HULL_MARGIN = 0.03f
        private const val BORDER_PX = 2f  // pass-1 view pixels, as a margin from the photo's edge
        private const val FLOOR_MARGIN = 0.002f // metres above the support plane, as Yan suggested
        private const val FLOOR_TOLERANCE = 0.003f  // metres, pose error of the support plane
        private const val MIN_PART_RATIO = 0.15f
        private const val MODEL_STALL_MS = 120_000L
    }
}
