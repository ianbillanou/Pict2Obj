package com.pict2obj.scans

import com.pict2obj.capture.BoxShape
import com.pict2obj.capture.CaptureBox
import org.json.JSONObject
import java.io.File

/** One photo of a scan. [cameraToWorld] is row-major 4×4, OpenGL camera convention (looks down -Z). */
data class ScanFrame(
    val index: Int,
    val image: File,
    val cameraToWorld: FloatArray,
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val width: Int,
    val height: Int,
    /** Close-up photo: the object may be cut by the image border (capture_pass = "close"). */
    val closeUp: Boolean = false,
) {
    val position: FloatArray get() = floatArrayOf(cameraToWorld[3], cameraToWorld[7], cameraToWorld[11])

    /**
     * Projects a world point to pixel coordinates of the stored (sensor-oriented) image.
     * Returns null when the point is behind the camera.
     */
    fun project(world: FloatArray): FloatArray? {
        val m = cameraToWorld
        val dx = world[0] - m[3]
        val dy = world[1] - m[7]
        val dz = world[2] - m[11]
        // world→camera is the transpose of the rotation block.
        val xc = m[0] * dx + m[4] * dy + m[8] * dz
        val yc = m[1] * dx + m[5] * dy + m[9] * dz
        val zc = m[2] * dx + m[6] * dy + m[10] * dz
        if (zc > -1e-3f) return null
        return floatArrayOf(cx + fx * xc / -zc, cy - fy * yc / -zc, -zc)
    }
}

data class ScanMetadata(
    val box: CaptureBox,
    val boxBase: FloatArray,
    val frames: List<ScanFrame>,
    /** Pose of the printed marker sheet (row-major 4×4, sheet frame: x across, y up, z along), if used. */
    val worldFromSheet: FloatArray? = null,
    /** Printed sheet: 1 = ten markers (first version), 2 = full-page ChArUco board. */
    val sheetLayout: Int = 1,
    /** Even out brightness and colour between the photos in the texture (capture setting). */
    val equalizeColors: Boolean = true,
    /** Poses from the ChArUco sheet with each photo's own lens calibration (captures since PR 46). */
    val precisePoses: Boolean = false,
) {
    val boxCenter: FloatArray get() = box.center(boxBase)

    companion object {
        fun read(scanDir: File): ScanMetadata {
            val root = JSONObject(File(scanDir, ScanWriter.TRANSFORMS_FILE).readText())
            val boxJson = root.getJSONObject("pict2obj").getJSONObject("box")
            val base = boxJson.getJSONArray("base_center")
            val box = CaptureBox(
                width = boxJson.getDouble("width").toFloat(),
                depth = boxJson.getDouble("depth").toFloat(),
                height = boxJson.getDouble("height").toFloat(),
                yawDeg = boxJson.getDouble("yaw_deg").toFloat(),
                shape = if (boxJson.optString("shape") == "dome") BoxShape.Dome else BoxShape.Cuboid,
            )
            // With the printed marker sheet, poses come from it (no drift). Photos where the
            // sheet was not seen keep a drifting ARCore pose: leave them out of the reconstruction.
            val sheetJson = root.getJSONObject("pict2obj").optJSONObject("sheet")
            val sheetUsed = sheetJson?.optBoolean("used") == true
            val worldFromSheet = sheetJson?.optJSONArray("world_from_sheet")?.takeIf { sheetUsed }?.let { rows ->
                FloatArray(16) { k -> rows.getJSONArray(k / 4).getDouble(k % 4).toFloat() }
            }
            // Scans made before the second sheet carry no layout: they used the first one.
            val sheetLayout = sheetJson?.optInt("layout", 1)?.takeIf { it == 1 || it == 2 } ?: 1
            // Absent in older scans: harmless there (gains stay near 1 when the exposure was fixed).
            val equalizeColors = root.getJSONObject("pict2obj").optBoolean("equalize_colors", true)
            val framesJson = root.getJSONArray("frames")
            var camera2Frames = 0
            val frames = (0 until framesJson.length()).mapNotNull { i ->
                val f = framesJson.getJSONObject(i)
                if (sheetUsed && f.optString("pose_source") == "arcore") return@mapNotNull null
                if (f.optString("intrinsics_source") == "camera2") camera2Frames++
                val rows = f.getJSONArray("transform_matrix")
                val matrix = FloatArray(16) { k -> rows.getJSONArray(k / 4).getDouble(k % 4).toFloat() }
                ScanFrame(
                    index = i,
                    image = File(scanDir, f.getString("file_path")),
                    cameraToWorld = matrix,
                    fx = f.getDouble("fl_x").toFloat(),
                    fy = f.getDouble("fl_y").toFloat(),
                    cx = f.getDouble("cx").toFloat(),
                    cy = f.getDouble("cy").toFloat(),
                    width = f.getInt("w"),
                    height = f.getInt("h"),
                    closeUp = f.optString("capture_pass") == "close",
                )
            }.filter { it.image.exists() }
            return ScanMetadata(box, FloatArray(3) { base.getDouble(it).toFloat() }, frames, worldFromSheet, sheetLayout, equalizeColors,
                precisePoses = sheetLayout == 2 && frames.isNotEmpty() && camera2Frames * 5 >= frames.size * 4,
            )
        }
    }
}
