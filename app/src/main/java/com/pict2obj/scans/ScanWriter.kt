package com.pict2obj.scans

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import com.google.ar.core.Pose
import com.pict2obj.capture.BoxShape
import com.pict2obj.capture.CaptureBox
import com.pict2obj.capture.SheetPose
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Writes one scan folder:
 *  images/frame_000.jpg …  (camera sensor orientation, not rotated)
 *  transforms.json         (Nerfstudio-style: per-frame intrinsics + camera-to-world matrix,
 *                           OpenGL camera convention, ARCore world in metres with Y up)
 * Not thread-safe: call from a single background thread.
 */
class ScanWriter(
    val directory: File,
    private val box: CaptureBox,
    private val boxBase: FloatArray,
    /** "WxH" of the full-resolution stream when the shared camera provides one. */
    private val fullResolutionStream: String?,
) {
    private val imagesDir = File(directory, "images").apply { mkdirs() }
    private val frames = JSONArray()
    private val records = ArrayList<PoseRecord>()

    /** Exposure and white balance were frozen for the whole capture. */
    @Volatile var exposureLocked = false
    /** Asks the 3D step to equalise brightness/colours across photos (frames[].camera exposure, ISO, WB gains). */
    @Volatile var equalizeColors = false
    /** Sheet format chosen in Settings ("A4" or "A3"); the one actually seen is sheet.format. */
    @Volatile var selectedSheetFormat = "A4"

    val frameCount: Int get() = frames.length()
    val sheetFrameCount: Int get() = records.count { it.sheet != null }

    private class PoseRecord(val arcore: Pose, val sheet: SheetPose?, val timestampNs: Long)

    fun addFrame(
        nv21: ByteArray,
        width: Int,
        height: Int,
        cameraToWorld: Pose,
        sheet: SheetPose?,
        rawCameraToWorldColumnMajor: FloatArray,
        anchorColumnMajor: FloatArray,
        intrinsics: Intrinsics,
        sharpness: Double,
        sectorIndex: Int?,
        timestampNs: Long,
        pass: String,
        imageSource: String,
        /** Camera2 capture result of this frame (focus distance, exposure, lens distortion), if known. */
        camera: JSONObject? = null,
        /** "camera2" (lens calibration of this frame) or "arcore". */
        intrinsicsSource: String = "arcore",
        arcoreIntrinsics: Intrinsics? = null,
        /** Full-resolution frame time minus the ARCore frame time, in ms (null: no full-res frame). */
        fullResOffsetMs: Double? = null,
        /** Why no full-resolution frame was found, when the photo fell back to ARCore's image. */
        fullResMiss: String? = null,
    ) {
        val name = "frame_%03d.jpg".format(frames.length())
        File(imagesDir, name).outputStream().use { out ->
            YuvImage(nv21, ImageFormat.NV21, width, height, null)
                .compressToJpeg(Rect(0, 0, width, height), JPEG_QUALITY, out)
        }
        frames.put(
            JSONObject()
                .put("file_path", "images/$name")
                .put("arcore_transform_matrix", rowMajor(rawCameraToWorldColumnMajor))
                .put("anchor_matrix", rowMajor(anchorColumnMajor))
                .put("fl_x", intrinsics.fx.toDouble())
                .put("fl_y", intrinsics.fy.toDouble())
                .put("cx", intrinsics.cx.toDouble())
                .put("cy", intrinsics.cy.toDouble())
                .put("w", width)
                .put("h", height)
                .put("sharpness", sharpness)
                .put("sector", sectorIndex ?: -1)
                .put("timestamp_ns", timestampNs)
                .put("capture_pass", pass)
                .put("image_source", imageSource)
                .apply { if (fullResOffsetMs != null) put("full_res_offset_ms", fullResOffsetMs) }
                .apply { if (fullResMiss != null) put("full_res_miss", fullResMiss) }
                .apply { if (camera != null) put("camera", camera) }
                .put("intrinsics_source", intrinsicsSource)
                .apply {
                    arcoreIntrinsics?.let { k ->
                        put("arcore_intrinsics", JSONArray(listOf(k.fx, k.fy, k.cx, k.cy).map(Float::toDouble)))
                    }
                }
                .apply {
                    if (sheet != null) {
                        put("sheet_transform_matrix", rowMajor(sheet.cameraToSheet))
                        put("sheet_markers", sheet.markerCount)
                        put("sheet_rms_px", sheet.rmsErrorPx)
                        put("sheet_layout", sheet.layout)
                        if (sheet.layout >= 2) put("sheet_corners", sheet.cornerCount)
                    }
                },
        )
        records += PoseRecord(cameraToWorld, sheet, timestampNs)
        writeJson(complete = false)
    }

    fun finish() = writeJson(complete = true)

    /**
     * When the marker sheet was seen often enough, poses come from it (no drift): the sheet is
     * placed in the ARCore frame once, from the first sightings, then each sheet-based camera pose
     * is mapped through that fixed transform. ARCore can jump by several centimetres during a
     * scan (8 cm measured on a real scan), so a frame without the sheet is placed relative to the
     * sheet photos taken just before and after it ("sheet_nearby", ~2 mm on that scan). If no
     * consistent neighbours exist it keeps its ARCore pose, flagged so the reconstruction drops it.
     */
    private fun assignPoses(): JSONObject {
        // One printed sheet per scan: the layout seen most often (A4 and A3 differ in scale, so a
        // stray sighting of another sheet must not be mixed in).
        val layout = records.mapNotNull { it.sheet?.layout }.groupingBy { it }.eachCount().maxByOrNull { it.value }?.key ?: 0
        val sheetRecords = records.filter { it.sheet?.layout == layout }
        val useSheet = sheetRecords.size >= MIN_SHEET_FRAMES
        val worldFromSheet = if (useSheet) {
            averagePose(sheetRecords.take(SHEET_ANCHOR_FRAMES).map { it.arcore.compose(it.sheet!!.cameraToSheet.inverse()) })
        } else {
            null
        }
        records.forEachIndexed { i, record ->
            val frame = frames.getJSONObject(i)
            val sheet = record.sheet?.takeIf { it.layout == layout }
            if (worldFromSheet != null && sheet != null) {
                frame.put("transform_matrix", rowMajor(worldFromSheet.compose(sheet.cameraToSheet)))
                frame.put("pose_source", "sheet")
            } else {
                val nearby = if (worldFromSheet != null) localSheetInWorld(record, sheetRecords) else null
                if (worldFromSheet != null && nearby != null) {
                    // Camera in the sheet frame from the neighbours' ARCore-to-sheet relation.
                    val cameraToSheet = nearby.inverse().compose(record.arcore)
                    frame.put("transform_matrix", rowMajor(worldFromSheet.compose(cameraToSheet)))
                    frame.put("pose_source", "sheet_nearby")
                } else {
                    frame.put("transform_matrix", rowMajor(record.arcore))
                    frame.put("pose_source", "arcore")
                }
            }
        }
        return JSONObject()
            .put("used", useSheet)
            .put("frames_with_sheet", sheetRecords.size)
            // Which printed sheet was used (1 = 10 markers A4, 2 = ChArUco A4, 3 = ChArUco A3).
            .put("layout", layout)
            .put("format", if (layout == 0) JSONObject.NULL else if (layout == 3) "A3" else "A4")
            .put("paper_size_m", if (layout == 0) JSONObject.NULL else if (layout == 3) JSONArray(listOf(0.297, 0.420)) else JSONArray(listOf(0.210, 0.297)))
            .put("format_selected_in_settings", selectedSheetFormat)
            .apply { worldFromSheet?.let { put("world_from_sheet", rowMajor(it)) } }
    }

    /**
     * The sheet's pose in this frame's ARCore world, from the sheet photos closest in time, or null
     * when they are too far in time or disagree (ARCore jumped between them).
     */
    private fun localSheetInWorld(record: PoseRecord, sheetRecords: List<PoseRecord>): Pose? {
        val nearest = sheetRecords
            .sortedBy { abs(it.timestampNs - record.timestampNs) }
            .take(NEARBY_SHEET_FRAMES)
            .filter { abs(it.timestampNs - record.timestampNs) <= NEARBY_MAX_GAP_NS }
        if (nearest.size < 2) return null
        val estimates = nearest.map { it.arcore.compose(it.sheet!!.cameraToSheet.inverse()) }
        val mean = averagePose(estimates)
        val spread = estimates.maxOf { e ->
            val a = e.translation
            val b = mean.translation
            sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]))
        }
        return mean.takeIf { spread <= NEARBY_MAX_SPREAD_M }
    }

    private fun averagePose(poses: List<Pose>): Pose {
        val t = FloatArray(3)
        val q = FloatArray(4)
        val reference = poses.first().rotationQuaternion
        poses.forEach { pose ->
            val tr = pose.translation
            for (i in 0 until 3) t[i] += tr[i] / poses.size
            val qr = pose.rotationQuaternion
            val sign = if ((0 until 4).sumOf { (qr[it] * reference[it]).toDouble() } < 0) -1f else 1f
            for (i in 0 until 4) q[i] += sign * qr[i]
        }
        val norm = kotlin.math.sqrt(q.sumOf { (it * it).toDouble() }).toFloat()
        return Pose(t, FloatArray(4) { q[it] / norm })
    }

    private fun writeJson(complete: Boolean) {
        val sheetInfo = assignPoses()
        val first = frames.optJSONObject(0)
        val root = JSONObject()
            .put("camera_model", "PINHOLE")
            .put("frames", frames)
            .put(
                "pict2obj",
                JSONObject()
                    .put("version", 4)
                    .put("full_resolution_stream", fullResolutionStream ?: JSONObject.NULL)
                    .put("exposure_locked", exposureLocked)
                    .put("equalize_colors", equalizeColors)
                    .put("frames_note", "w/h/fl/cx/cy are per frame: full-resolution and ARCore (1080p) photos can be mixed; capture_pass = overview (whole object in frame) or close (detail, object may be cut by the image border)")
                    .put("poses", "transform_matrix: from the printed marker sheet when pose_source = sheet, else ARCore pose relative to the object anchor (frame of the anchor at capture start); arcore_transform_matrix = raw ARCore pose; sheet_transform_matrix = camera in the sheet frame (origin sheet centre, +Y up)")
                    .put("sheet", sheetInfo)
                    .put("complete", complete)
                    .put("convention", "ARCore world (metres, +Y up); camera +X right, +Y up, -Z forward; images in sensor orientation")
                    .put(
                        "box",
                        JSONObject()
                            .put("base_center", JSONArray(boxBase.map { it.toDouble() }))
                            .put("width", box.width.toDouble())
                            .put("depth", box.depth.toDouble())
                            .put("height", box.height.toDouble())
                            .put("yaw_deg", box.yawDeg.toDouble())
                            .put("shape", if (box.shape == BoxShape.Dome) "dome" else "cuboid")
                            .apply { if (box.shape == BoxShape.Dome) put("radius", box.domeRadius.toDouble()) },
                    ),
            )
        if (first != null) {
            listOf("fl_x", "fl_y", "cx", "cy", "w", "h").forEach { root.put(it, first.get(it)) }
        }
        val tmp = File(directory, "transforms.json.tmp")
        tmp.writeText(root.toString(2))
        tmp.renameTo(File(directory, TRANSFORMS_FILE))
    }

    private fun rowMajor(pose: Pose) = rowMajor(FloatArray(16).also { pose.toMatrix(it, 0) })

    private fun rowMajor(m: FloatArray) = JSONArray(
        (0 until 4).map { row -> JSONArray((0 until 4).map { col -> m[col * 4 + row].toDouble() }) },
    )

    data class Intrinsics(val fx: Float, val fy: Float, val cx: Float, val cy: Float) {
        /** Same field of view at [factor] × the resolution (pixel-centre convention). */
        fun scaled(factor: Float) = Intrinsics(fx * factor, fy * factor, (cx + 0.5f) * factor - 0.5f, (cy + 0.5f) * factor - 0.5f)
    }

    companion object {
        const val TRANSFORMS_FILE = "transforms.json"
        private const val MIN_SHEET_FRAMES = 8
        private const val SHEET_ANCHOR_FRAMES = 5
        private const val NEARBY_SHEET_FRAMES = 4
        private const val NEARBY_MAX_GAP_NS = 15_000_000_000L
        private const val NEARBY_MAX_SPREAD_M = 0.012f
        private const val JPEG_QUALITY = 94
    }
}
