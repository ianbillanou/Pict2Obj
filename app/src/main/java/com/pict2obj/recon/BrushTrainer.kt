package com.pict2obj.recon

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.pict2obj.scans.ScanMetadata
import com.pict2obj.studio.StudioViews
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.coroutines.coroutineContext
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/** Splat quality chosen by the user: more detail costs more time. */
enum class SplatQuality(val steps: Int, val resolution: Int, val maxSplats: Int, val estimatedMinutes: Int) {
    Fast(steps = 3000, resolution = 512, maxSplats = 100_000, estimatedMinutes = 3),
    Normal(steps = 7000, resolution = 768, maxSplats = 200_000, estimatedMinutes = 8),
    Fine(steps = 15000, resolution = 1024, maxSplats = 300_000, estimatedMinutes = 20),
}

/**
 * Step 3, GPU path: trains the splat with Brush (open-source Gaussian Splatting on the phone's
 * GPU). The cut-out views become a Nerfstudio dataset (RGBA images, alpha = mask); each view's
 * camera is the photo camera followed by its 2D framing (in-plane rotation, scale, crop).
 */
class BrushTrainer {

    suspend fun train(scanDir: File, quality: SplatQuality, onProgress: (TrainingProgress) -> Unit): SplatModelFiles =
        withContext(Dispatchers.Default) {
            val start = System.currentTimeMillis()
            val meta = ScanMetadata.read(scanDir)
            val studio = requireNotNull(StudioViews.readOrNull(scanDir)) { "Cut-out views missing" }
            val dataset = File(scanDir, "splat_dataset").apply {
                deleteRecursively()
                File(this, "images").mkdirs()
            }
            writeDataset(meta, studio, scanDir, dataset, quality.resolution)

            val files = SplatModelFiles.of(scanDir)
            files.delete()
            files.directory.mkdirs()
            val context = coroutineContext
            val options = intArrayOf(quality.steps, quality.resolution, quality.maxSplats, SH_DEGREE)
            val result = nativeTrain(dataset.path, files.directory.path, files.ply.name, options) { iteration, splats ->
                onProgress(TrainingProgress(iteration, quality.steps, splats, System.currentTimeMillis() - start, null))
                context.isActive
            }
            dataset.deleteRecursively()
            ensureActive()
            check(result == 0 && files.ply.exists()) { "GPU training failed ($result)" }

            val target = studio.objectCenter
            val distance = SplatCamera.framingDistance(studio.objectRadius * Reconstructor.OBJECT_MARGIN)
            val elevation = studio.overviews.map { it.elevationDeg }.sorted()[studio.overviews.size / 2]
            files.writeInfo(target, distance, elevation, studio.overviews.first().azimuthDeg)
            files
        }

    private fun writeDataset(meta: ScanMetadata, studio: StudioViews, scanDir: File, dataset: File, size: Int) {
        val framesByIndex = meta.frames.associateBy { it.index }
        val dir = StudioViews.directory(scanDir)
        val frames = JSONArray()
        studio.views.forEach { view ->
            val frame = framesByIndex[view.frameIndex] ?: return@forEach
            val name = "images/view_%03d.png".format(view.frameIndex)
            if (!writeRgba(File(dir, view.image), File(dir, view.mask), File(dataset, name), size)) return@forEach
            // Studio view = similarity transform of the photo: rotation θ, scale s, translation.
            val a = view.photoToView
            val s = size.toFloat() / studio.size
            val scale = hypot(a[0], a[3])
            val theta = atan2(a[3], a[0])
            val cx = frame.cx + view.poseCorrection[0]
            val cy = frame.cy + view.poseCorrection[1]
            val focal = 0.5f * (frame.fx + frame.fy) * scale * s
            val ppx = (a[0] * cx + a[1] * cy + a[2]) * s
            val ppy = (a[3] * cx + a[4] * cy + a[5]) * s
            frames.put(
                JSONObject()
                    .put("file_path", name)
                    .put("transform_matrix", rolledPose(frame.cameraToWorld, theta))
                    .put("fl_x", focal.toDouble())
                    .put("fl_y", focal.toDouble())
                    .put("cx", ppx.toDouble())
                    .put("cy", ppy.toDouble())
                    .put("w", size)
                    .put("h", size),
            )
        }
        check(frames.length() >= 3) { "Not enough views" }
        writeInitPoints(File(dataset, INIT_PLY), studio.objectCenter, studio.objectRadius)
        File(dataset, "transforms.json").writeText(
            JSONObject().put("frames", frames).put("ply_file_path", INIT_PLY).toString(),
        )
    }

    /** Seed points filling the located object's sphere (Brush otherwise seeds the whole scene). */
    private fun writeInitPoints(file: File, center: FloatArray, radius: Float) {
        val random = java.util.Random(1)
        val header = "ply\nformat binary_little_endian 1.0\nelement vertex $INIT_POINTS\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        val body = java.nio.ByteBuffer.allocate(INIT_POINTS * 15).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        repeat(INIT_POINTS) {
            var x: Float
            var y: Float
            var z: Float
            do {
                x = random.nextFloat() * 2 - 1
                y = random.nextFloat() * 2 - 1
                z = random.nextFloat() * 2 - 1
            } while (x * x + y * y + z * z > 1f)
            body.putFloat(center[0] + radius * x).putFloat(center[1] + radius * y).putFloat(center[2] + radius * z)
            body.put(128.toByte()).put(128.toByte()).put(128.toByte())
        }
        file.outputStream().use {
            it.write(header.toByteArray(Charsets.US_ASCII))
            it.write(body.array())
        }
    }

    /**
     * Camera-to-world (row-major, OpenGL camera) after rolling the image by θ: in OpenCV axes the
     * new camera is Rz(θ)·old, i.e. c2w_cv' = c2w_cv·Rz(θ)ᵀ; OpenGL ↔ OpenCV flips y and z.
     */
    private fun rolledPose(m: FloatArray, theta: Float): JSONArray {
        val c = cos(theta)
        val s = sin(theta)
        // F·Rz(θ)ᵀ·F with F = diag(1, -1, -1) = [[c, -s, 0], [s, c, 0], [0, 0, 1]].
        val roll = floatArrayOf(c, -s, 0f, s, c, 0f, 0f, 0f, 1f)
        val rows = JSONArray()
        for (r in 0..2) {
            val row = JSONArray()
            for (k in 0..2) {
                var v = 0f
                for (j in 0..2) v += m[r * 4 + j] * roll[j * 3 + k]
                row.put(v.toDouble())
            }
            row.put(m[r * 4 + 3].toDouble())
            rows.put(row)
        }
        rows.put(JSONArray(listOf(0.0, 0.0, 0.0, 1.0)))
        return rows
    }

    private fun writeRgba(image: File, mask: File, out: File, size: Int): Boolean {
        val rgb = BitmapFactory.decodeFile(image.path) ?: return false
        val alpha = BitmapFactory.decodeFile(mask.path) ?: return false.also { rgb.recycle() }
        val rgbS = if (rgb.width == size) rgb else Bitmap.createScaledBitmap(rgb, size, size, true)
        val alphaS = if (alpha.width == size) alpha else Bitmap.createScaledBitmap(alpha, size, size, true)
        val px = IntArray(size * size)
        val a = IntArray(size * size)
        rgbS.getPixels(px, 0, size, 0, 0, size, size)
        alphaS.getPixels(a, 0, size, 0, 0, size, size)
        for (i in px.indices) px[i] = (px[i] and 0xFFFFFF) or (a[i] and 0xFF000000.toInt())
        val result = Bitmap.createBitmap(px, size, size, Bitmap.Config.ARGB_8888)
        out.outputStream().use { result.compress(Bitmap.CompressFormat.PNG, 100, it) }
        listOf(rgb, alpha, rgbS, alphaS, result).distinct().forEach(Bitmap::recycle)
        return true
    }

    /** Called from native code after training steps; return false to stop. */
    fun interface ProgressListener {
        fun onProgress(iteration: Int, splats: Int): Boolean
    }

    companion object {
        private const val SH_DEGREE = 1
        private const val INIT_PLY = "init.ply"
        private const val INIT_POINTS = 20_000

        init {
            System.loadLibrary("gs")
        }

        /** True when the GPU trainer library is present on this phone. */
        val available: Boolean by lazy { runCatching { nativeAvailable() }.getOrDefault(false) }

        @JvmStatic private external fun nativeAvailable(): Boolean
        @JvmStatic private external fun nativeTrain(
            dataset: String, exportDir: String, exportName: String, options: IntArray, listener: ProgressListener,
        ): Int
    }
}
