package com.pict2obj.recon

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.pict2obj.scans.ScanMetadata
import com.pict2obj.studio.StudioViews
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File

data class TrainingProgress(
    val iteration: Int,
    val total: Int,
    val gaussians: Int,
    val elapsedMs: Long,
    val preview: Bitmap?,
)

/** Step 3: trains a Gaussian Splatting model from the cut-out views, entirely on the phone. */
class Reconstructor {

    suspend fun reconstruct(scanDir: File, onProgress: (TrainingProgress) -> Unit): SplatModelFiles =
        withContext(Dispatchers.Default) {
            val start = System.currentTimeMillis()
            val meta = ScanMetadata.read(scanDir)
            val studio = requireNotNull(StudioViews.readOrNull(scanDir)) { "Cut-out views missing" }
            val framesByIndex = meta.frames.associateBy { it.index }
            val box = meta.box
            val center = meta.boxCenter
            val boxArray = floatArrayOf(
                center[0], center[1], center[2],
                box.width / 2, box.height / 2, box.depth / 2,
                Math.toRadians(box.yawDeg.toDouble()).toFloat(),
            )
            NativeSplat.trainer(boxArray, ITERATIONS).use { splat ->
                val dir = StudioViews.directory(scanDir)
                studio.views.forEach { view ->
                    ensureActive()
                    val frame = framesByIndex[view.frameIndex] ?: return@forEach
                    val argb = loadTrainingImage(File(dir, view.image), File(dir, view.mask)) ?: return@forEach
                    splat.addView(argb, TRAIN_SIZE, TRAIN_SIZE, SplatCamera.forStudioView(frame, view, studio.size, TRAIN_SIZE))
                }
                val obj = studio.objectCenter
                splat.initFromSurface(floatArrayOf(obj[0], obj[1], obj[2], studio.objectRadius, meta.boxBase[1]))

                val target = studio.objectCenter
                val distance = SplatCamera.framingDistance(studio.objectRadius * OBJECT_MARGIN)
                val elevation = studio.overviews.map { it.elevationDeg }.sorted()[studio.overviews.size / 2]
                val previewPixels = IntArray(PREVIEW_SIZE * PREVIEW_SIZE)
                var iteration = 0
                while (iteration < ITERATIONS) {
                    ensureActive()
                    val n = minOf(CHUNK, ITERATIONS - iteration)
                    splat.step(n)
                    iteration += n
                    val preview = if (iteration % PREVIEW_EVERY == 0 || iteration == ITERATIONS) {
                        val az = studio.overviews.first().azimuthDeg + iteration * 360f / ITERATIONS
                        splat.render(SplatCamera.orbit(target, az, elevation, distance, PREVIEW_SIZE), previewPixels)
                        Bitmap.createBitmap(previewPixels, PREVIEW_SIZE, PREVIEW_SIZE, Bitmap.Config.ARGB_8888)
                    } else {
                        null
                    }
                    onProgress(
                        TrainingProgress(iteration, ITERATIONS, splat.gaussianCount, System.currentTimeMillis() - start, preview),
                    )
                }
                val files = SplatModelFiles.of(scanDir)
                files.directory.mkdirs()
                check(splat.save(files.model, files.ply)) { "Saving the model failed" }
                files.writeInfo(target, distance, elevation, studio.overviews.first().azimuthDeg)
                files
            }
        }

    private fun loadTrainingImage(image: File, mask: File): IntArray? {
        val options = BitmapFactory.Options().apply { inSampleSize = 2 }
        val rgb = BitmapFactory.decodeFile(image.path, options) ?: return null
        val alpha = BitmapFactory.decodeFile(mask.path, options) ?: return null
        val rgbSmall = Bitmap.createScaledBitmap(rgb, TRAIN_SIZE, TRAIN_SIZE, true)
        val alphaSmall = Bitmap.createScaledBitmap(alpha, TRAIN_SIZE, TRAIN_SIZE, true)
        val out = IntArray(TRAIN_SIZE * TRAIN_SIZE)
        val a = IntArray(TRAIN_SIZE * TRAIN_SIZE)
        rgbSmall.getPixels(out, 0, TRAIN_SIZE, 0, 0, TRAIN_SIZE, TRAIN_SIZE)
        alphaSmall.getPixels(a, 0, TRAIN_SIZE, 0, 0, TRAIN_SIZE, TRAIN_SIZE)
        for (i in out.indices) out[i] = (out[i] and 0xFFFFFF) or (a[i] and 0xFF000000.toInt())
        listOf(rgb, alpha, rgbSmall, alphaSmall).distinct().forEach(Bitmap::recycle)
        return out
    }

    companion object {
        const val ITERATIONS = 2000
        const val TRAIN_SIZE = 256
        const val OBJECT_MARGIN = 1.3f
        private const val CHUNK = 20
        private const val PREVIEW_EVERY = 100
        private const val PREVIEW_SIZE = 256
    }
}
