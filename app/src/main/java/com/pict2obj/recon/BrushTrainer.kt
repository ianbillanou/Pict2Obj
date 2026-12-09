package com.pict2obj.recon

import android.app.ActivityManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import android.util.Log
import com.pict2obj.scans.ScanMetadata
import com.pict2obj.settings.ReconSettings
import com.pict2obj.studio.StudioViews
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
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
class BrushTrainer(context: Context) {
    private val appContext = context.applicationContext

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
            val options = intArrayOf(quality.steps, quality.resolution, quality.maxSplats, SH_DEGREE)
            // Marked until the end: if the whole app dies meanwhile, the GPU path is turned off.
            prefs(appContext).edit().putLong(KEY_ATTEMPT, versionCode(appContext)).commit()
            val result = try {
                runInService(dataset.path, files.directory.path, files.ply.name, options) { iteration, splats ->
                    onProgress(TrainingProgress(iteration, quality.steps, splats, System.currentTimeMillis() - start, null))
                }
            } catch (e: GpuProcessDiedException) {
                writeCrashReport(scanDir)
                throw e
            } finally {
                prefs(appContext).edit().remove(KEY_ATTEMPT).commit()
                dataset.deleteRecursively()
            }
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

    /** Trains in [BrushService]'s process; returns the native result code. */
    private suspend fun runInService(
        dataset: String,
        exportDir: String,
        exportName: String,
        options: IntArray,
        onProgress: (iteration: Int, splats: Int) -> Unit,
    ): Int {
        val main = Handler(Looper.getMainLooper())
        var service: Messenger? = null
        var connection: ServiceConnection? = null
        try {
            return suspendCancellableCoroutine { continuation ->
                fun died(cause: Throwable?) {
                    if (continuation.isActive) continuation.resumeWithException(GpuProcessDiedException(cause))
                }
                val replies = Messenger(
                    Handler(Looper.getMainLooper()) { msg ->
                        when (msg.what) {
                            BrushService.MSG_PROGRESS -> onProgress(msg.arg1, msg.arg2)
                            BrushService.MSG_DONE -> if (continuation.isActive) continuation.resume(msg.arg1)
                        }
                        true
                    },
                )
                val conn = object : ServiceConnection {
                    override fun onServiceConnected(name: ComponentName, binder: IBinder) {
                        val messenger = Messenger(binder)
                        service = messenger
                        val train = Message.obtain(null, BrushService.MSG_TRAIN).apply {
                            replyTo = replies
                            data = Bundle().apply {
                                putString(BrushService.KEY_DATASET, dataset)
                                putString(BrushService.KEY_EXPORT_DIR, exportDir)
                                putString(BrushService.KEY_EXPORT_NAME, exportName)
                                putIntArray(BrushService.KEY_OPTIONS, options)
                            }
                        }
                        runCatching { messenger.send(train) }.onFailure { died(it) }
                    }

                    override fun onServiceDisconnected(name: ComponentName) = died(null)

                    override fun onBindingDied(name: ComponentName) = died(null)
                }
                connection = conn
                val intent = Intent(appContext, BrushService::class.java)
                if (!appContext.bindService(intent, conn, Context.BIND_AUTO_CREATE)) {
                    continuation.resumeWithException(IllegalStateException("GPU service unavailable"))
                }
                continuation.invokeOnCancellation {
                    main.post { runCatching { service?.send(Message.obtain(null, BrushService.MSG_CANCEL)) } }
                }
            }
        } finally {
            connection?.let { conn -> main.post { runCatching { appContext.unbindService(conn) } } }
        }
    }

    /** Saves why the GPU process died (Android 11+) next to the scan, to be shared with it. */
    private fun writeCrashReport(scanDir: File) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return
        runCatching {
            val am = appContext.getSystemService(ActivityManager::class.java)
            val process = appContext.packageName + BrushService.PROCESS_SUFFIX
            val exit = am.getHistoricalProcessExitReasons(appContext.packageName, 0, 10)
                .firstOrNull { it.processName == process } ?: return
            val trace = runCatching { exit.traceInputStream?.use { it.readBytes() } }.getOrNull()
            File(scanDir, CRASH_REPORT).writeText(
                "time=${exit.timestamp} reason=${exit.reason} status=${exit.status}\n" +
                    "description=${exit.description}\n" +
                    (trace?.let { String(it, Charsets.ISO_8859_1).take(MAX_TRACE_CHARS) } ?: "no trace") + "\n",
            )
        }.onFailure { Log.w(TAG, "No crash report", it) }
    }

    /** Called from native code after training steps; return false to stop. */
    fun interface ProgressListener {
        fun onProgress(iteration: Int, splats: Int): Boolean
    }

    companion object {
        private const val TAG = "BrushTrainer"
        private const val SH_DEGREE = 1
        const val CRASH_REPORT = "gpu_crash.txt"
        private const val MAX_TRACE_CHARS = 60_000
        private const val INIT_PLY = "init.ply"
        private const val INIT_POINTS = 20_000

        init {
            System.loadLibrary("gs")
        }

        private const val PREFS = "gpu_splat"
        private const val KEY_ATTEMPT = "attempt_version"

        /** True when the GPU trainer library is present on this phone. */
        val available: Boolean by lazy { runCatching { nativeAvailable() }.getOrDefault(false) }

        /**
         * True when the GPU trainer can be offered: present, and this app version did not die
         * during a previous GPU training.
         */
        fun usable(context: Context): Boolean =
            available && ReconSettings.gpuSplat(context) && prefs(context).getLong(KEY_ATTEMPT, -1L) != versionCode(context)

        /** Lets the GPU be tried again after it was turned off by a stop during training. */
        fun allowAgain(context: Context) {
            prefs(context).edit().remove(KEY_ATTEMPT).apply()
        }

        private fun prefs(context: Context) = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

        @Suppress("DEPRECATION")
        private fun versionCode(context: Context): Long {
            val info = context.packageManager.getPackageInfo(context.packageName, 0)
            return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) info.longVersionCode else info.versionCode.toLong()
        }

        /** Runs Brush on the calling thread (inside [BrushService]'s process). */
        fun trainNative(dataset: String, exportDir: String, exportName: String, options: IntArray, listener: ProgressListener): Int =
            nativeTrain(dataset, exportDir, exportName, options, listener)

        @JvmStatic private external fun nativeAvailable(): Boolean
        @JvmStatic private external fun nativeTrain(
            dataset: String, exportDir: String, exportName: String, options: IntArray, listener: ProgressListener,
        ): Int
    }
}

/** The GPU training process stopped without answering (crash in the driver or in Brush). */
class GpuProcessDiedException(cause: Throwable?) : Exception("GPU training process died", cause)
