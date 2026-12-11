package com.pict2obj.studio

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.pict2obj.capture.MarkerSheet
import com.pict2obj.scans.DebugReport
import com.pict2obj.scans.ScanWriter
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Second look at the scan's camera data, before the cut-out.
 *
 * 1. Focal length: ARCore's intrinsics, scaled up to the full-resolution photo, can be several
 *    per cent off (8 % on a real scan, where only 10 of 125 photos then matched the printed
 *    sheet). The camera reports its own calibration with each photo
 *    (`camera.lens_intrinsic_calibration`, which follows the focus): its focal length is used
 *    instead, with ARCore's principal point (that pairing fitted the sheet best).
 * 2. Sheet poses: every photo is searched again for the printed sheet with that focal length.
 *    Photos that still miss it are placed from the sheet photos taken just before and after them,
 *    as at capture time.
 *
 * transforms.json is rewritten once; the capture's values are kept beside the new ones
 * (`*_capture` keys) and `pict2obj.relocated` marks the scan as done.
 */
object SheetRelocator {
    private const val VERSION = 1
    private const val MAX_FOCAL_CHANGE = 0.2f
    private const val NEARBY_SHEET_FRAMES = 4
    private const val NEARBY_MAX_GAP_NS = 15_000_000_000L
    private const val NEARBY_MAX_SPREAD_M = 0.012f

    class Result(val focalFixed: Int, val sheetBefore: Int, val sheetAfter: Int, val nearby: Int)

    /** Returns null when there was nothing to do (already done, or no data to improve). */
    fun run(scanDir: File, onProgress: (done: Int, total: Int) -> Unit): Result? {
        val file = File(scanDir, ScanWriter.TRANSFORMS_FILE)
        val root = JSONObject(file.readText())
        val p2o = root.optJSONObject("pict2obj") ?: return null
        if (p2o.optInt("relocated", 0) >= VERSION) return null
        val frames = root.getJSONArray("frames")
        val count = frames.length()
        if (count == 0) return null
        // Scans from the capture that already uses the camera's calibration need nothing.
        if ((0 until count).any { frames.getJSONObject(it).has("intrinsics_source") }) return null

        // 1. Focal length from the camera's own calibration.
        var focalFixed = 0
        for (i in 0 until count) {
            val f = frames.getJSONObject(i)
            if (f.optString("image_source") != "full_resolution") continue
            val calibration = f.optJSONObject("camera")?.optJSONArray("lens_intrinsic_calibration") ?: continue
            if (calibration.length() < 2) continue
            val fx = calibration.optDouble(0, Double.NaN).toFloat()
            val fy = calibration.optDouble(1, Double.NaN).toFloat()
            val oldFx = f.optDouble("fl_x", Double.NaN).toFloat()
            val oldFy = f.optDouble("fl_y", Double.NaN).toFloat()
            if (!(fx > 0f) || !(fy > 0f) || !(oldFx > 0f) || !(oldFy > 0f)) continue
            if (abs(fx / oldFx - 1f) > MAX_FOCAL_CHANGE || abs(fy / oldFy - 1f) > MAX_FOCAL_CHANGE) continue
            if (!f.has("fl_x_capture")) {
                f.put("fl_x_capture", oldFx.toDouble())
                f.put("fl_y_capture", oldFy.toDouble())
            }
            f.put("fl_x", fx.toDouble())
            f.put("fl_y", fy.toDouble())
            focalFixed++
        }

        // Nothing changed: the capture's sheet poses stand (searching again would give the same).
        if (focalFixed == 0) return null

        // 2. Sheet poses, with those focal lengths.
        val sheet = p2o.optJSONObject("sheet")
        val worldFromSheet = sheet?.takeIf { it.optBoolean("used") }?.optJSONArray("world_from_sheet")?.let(::matrix)
        val sheetBefore = (0 until count).count { frames.getJSONObject(it).optString("pose_source") == "sheet" }
        var sheetAfter = sheetBefore
        var nearbyCount = 0
        if (worldFromSheet != null) {
            val cameraToSheet = arrayOfNulls<FloatArray>(count)
            for (i in 0 until count) {
                onProgress(i, count)
                cameraToSheet[i] = locate(scanDir, frames.getJSONObject(i))
            }
            val located = (0 until count).filter { cameraToSheet[it] != null }
            // Keep the capture's poses unless this pass finds the sheet at least as often.
            if (located.size >= sheetBefore && located.isNotEmpty()) {
                // Sheet pose in ARCore's world, per located photo: arcore · (camera→sheet)⁻¹.
                val sheetInArcore = located.associateWith { i ->
                    arcoreOf(frames.getJSONObject(i))?.let { multiply(it, rigidInverse(cameraToSheet[i]!!)) }
                }
                for (i in 0 until count) {
                    val f = frames.getJSONObject(i)
                    if (!f.has("transform_matrix_capture")) {
                        f.put("transform_matrix_capture", f.get("transform_matrix"))
                        f.put("pose_source_capture", f.optString("pose_source"))
                    }
                    val c2s = cameraToSheet[i]
                    if (c2s != null) {
                        f.put("transform_matrix", json(multiply(worldFromSheet, c2s)))
                        f.put("pose_source", "sheet")
                        continue
                    }
                    val arcore = arcoreOf(f)
                    val nearby = arcore?.let { nearbySheet(f.optLong("timestamp_ns"), frames, sheetInArcore) }
                    if (arcore != null && nearby != null) {
                        f.put("transform_matrix", json(multiply(worldFromSheet, multiply(rigidInverse(nearby), arcore))))
                        f.put("pose_source", "sheet_nearby")
                        nearbyCount++
                    } else {
                        f.put("transform_matrix", f.get("transform_matrix_capture"))
                        f.put("pose_source", if (f.optString("pose_source_capture") == "sheet") "arcore" else f.optString("pose_source_capture"))
                    }
                }
                sheetAfter = located.size
                sheet.put("frames_with_sheet", located.size)
            }
        }
        p2o.put("relocated", VERSION)
        val tmp = File(scanDir, ScanWriter.TRANSFORMS_FILE + ".tmp")
        tmp.writeText(root.toString(2))
        if (!tmp.renameTo(file)) {
            tmp.delete()
            return null
        }
        return Result(focalFixed, sheetBefore, sheetAfter, nearbyCount).also {
            DebugReport.event(
                scanDir,
                "Relocate: focal from camera calibration on ${it.focalFixed} photos, sheet found on " +
                    "${it.sheetBefore} -> ${it.sheetAfter} photos, ${it.nearby} placed from neighbours",
            )
        }
    }

    /** Camera→sheet matrix (row-major 4×4, OpenGL camera axes) or null when the sheet is not found. */
    private fun locate(scanDir: File, f: JSONObject): FloatArray? {
        val path = f.optString("file_path").takeIf { it.isNotEmpty() } ?: return null
        val image = File(scanDir, path)
        if (!image.isFile) return null
        val fx = f.optDouble("fl_x", Double.NaN).toFloat()
        val fy = f.optDouble("fl_y", Double.NaN).toFloat()
        val cx = f.optDouble("cx", Double.NaN).toFloat()
        val cy = f.optDouble("cy", Double.NaN).toFloat()
        if (!(fx > 0f) || !(fy > 0f) || !cx.isFinite() || !cy.isFinite()) return null
        val bitmap = BitmapFactory.decodeFile(image.path) ?: return null
        try {
            val w = bitmap.width
            val h = bitmap.height
            // The intrinsics belong to the image size written in the frame.
            if (w != f.optInt("w", w) || h != f.optInt("h", h)) return null
            val luma = ByteArray(w * h)
            val row = IntArray(w)
            for (y in 0 until h) {
                bitmap.getPixels(row, 0, w, 0, y, w, 1)
                for (x in 0 until w) {
                    val p = row[x]
                    luma[y * w + x] = ((77 * (p shr 16 and 0xFF) + 150 * (p shr 8 and 0xFF) + 29 * (p and 0xFF)) shr 8).toByte()
                }
            }
            val pose = MarkerSheet.locate(luma, w, h, fx, fy, cx, cy) ?: return null
            val m = FloatArray(16)
            pose.cameraToSheet.toMatrix(m, 0) // column-major
            return FloatArray(16) { k -> m[(k % 4) * 4 + k / 4] }
        } finally {
            bitmap.recycle()
        }
    }

    private fun arcoreOf(f: JSONObject): FloatArray? = f.optJSONArray("arcore_transform_matrix")?.let(::matrix)

    /** Mean sheet pose in ARCore's world from the located photos closest in time, or null if they disagree. */
    private fun nearbySheet(timestampNs: Long, frames: JSONArray, sheetInArcore: Map<Int, FloatArray?>): FloatArray? {
        if (timestampNs == 0L) return null
        val nearest = sheetInArcore.entries
            .filter { it.value != null }
            .map { it.value!! to abs(frames.getJSONObject(it.key).optLong("timestamp_ns") - timestampNs) }
            .filter { it.second <= NEARBY_MAX_GAP_NS }
            .sortedBy { it.second }
            .take(NEARBY_SHEET_FRAMES)
            .map { it.first }
        if (nearest.size < 2) return null
        val mean = averageRigid(nearest)
        val spread = nearest.maxOf { m ->
            val dx = m[3] - mean[3]
            val dy = m[7] - mean[7]
            val dz = m[11] - mean[11]
            sqrt(dx * dx + dy * dy + dz * dz)
        }
        return mean.takeIf { spread <= NEARBY_MAX_SPREAD_M }
    }

    private fun matrix(rows: JSONArray): FloatArray? {
        if (rows.length() < 4) return null
        val m = FloatArray(16)
        for (r in 0 until 4) {
            val row = rows.optJSONArray(r) ?: return null
            if (row.length() < 4) return null
            for (c in 0 until 4) m[r * 4 + c] = row.optDouble(c, Double.NaN).toFloat()
        }
        return m.takeIf { it.all(Float::isFinite) }
    }

    private fun json(m: FloatArray) = JSONArray((0 until 4).map { r -> JSONArray((0 until 4).map { c -> m[r * 4 + c].toDouble() }) })

    internal fun multiply(a: FloatArray, b: FloatArray) = FloatArray(16) { k ->
        val r = k / 4
        val c = k % 4
        a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c]
    }

    internal fun rigidInverse(m: FloatArray): FloatArray {
        val out = FloatArray(16)
        for (r in 0 until 3) for (c in 0 until 3) out[r * 4 + c] = m[c * 4 + r]
        for (r in 0 until 3) out[r * 4 + 3] = -(out[r * 4] * m[3] + out[r * 4 + 1] * m[7] + out[r * 4 + 2] * m[11])
        out[15] = 1f
        return out
    }

    /** Mean of nearby rigid transforms: mean translation, mean rotation made orthonormal again. */
    internal fun averageRigid(list: List<FloatArray>): FloatArray {
        val sum = FloatArray(16)
        list.forEach { m -> for (k in 0 until 16) sum[k] += m[k] / list.size }
        val x = floatArrayOf(sum[0], sum[4], sum[8]).normalized()
        var y = floatArrayOf(sum[1], sum[5], sum[9])
        val d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
        y = floatArrayOf(y[0] - d * x[0], y[1] - d * x[1], y[2] - d * x[2]).normalized()
        val z = floatArrayOf(x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
        return floatArrayOf(
            x[0], y[0], z[0], sum[3],
            x[1], y[1], z[1], sum[7],
            x[2], y[2], z[2], sum[11],
            0f, 0f, 0f, 1f,
        )
    }

    private fun FloatArray.normalized(): FloatArray {
        val n = sqrt(this[0] * this[0] + this[1] * this[1] + this[2] * this[2])
        return if (n > 1e-9f) floatArrayOf(this[0] / n, this[1] / n, this[2] / n) else floatArrayOf(1f, 0f, 0f)
    }
}
