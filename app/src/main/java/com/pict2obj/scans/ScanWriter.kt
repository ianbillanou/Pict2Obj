package com.pict2obj.scans

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import com.pict2obj.capture.CaptureBox
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Writes one scan folder:
 *  images/frame_000.jpg …  (camera sensor orientation, not rotated)
 *  transforms.json         (Nerfstudio-style: per-frame intrinsics + camera-to-world matrix,
 *                           OpenGL camera convention, ARCore world in metres with Y up)
 * Not thread-safe: call from a single background thread.
 */
class ScanWriter(val directory: File, private val box: CaptureBox, private val boxBase: FloatArray) {
    private val imagesDir = File(directory, "images").apply { mkdirs() }
    private val frames = JSONArray()

    val frameCount: Int get() = frames.length()

    fun addFrame(
        nv21: ByteArray,
        width: Int,
        height: Int,
        cameraToWorldColumnMajor: FloatArray,
        rawCameraToWorldColumnMajor: FloatArray,
        anchorColumnMajor: FloatArray,
        intrinsics: Intrinsics,
        sharpness: Double,
        sectorIndex: Int?,
        timestampNs: Long,
    ) {
        val name = "frame_%03d.jpg".format(frames.length())
        File(imagesDir, name).outputStream().use { out ->
            YuvImage(nv21, ImageFormat.NV21, width, height, null)
                .compressToJpeg(Rect(0, 0, width, height), JPEG_QUALITY, out)
        }
        frames.put(
            JSONObject()
                .put("file_path", "images/$name")
                .put("transform_matrix", rowMajor(cameraToWorldColumnMajor))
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
                .put("timestamp_ns", timestampNs),
        )
        writeJson(complete = false)
    }

    fun finish() = writeJson(complete = true)

    private fun writeJson(complete: Boolean) {
        val first = frames.optJSONObject(0)
        val root = JSONObject()
            .put("camera_model", "PINHOLE")
            .put("frames", frames)
            .put(
                "pict2obj",
                JSONObject()
                    .put("version", 2)
                    .put("poses", "transform_matrix = camera pose relative to the object anchor, in the frame of the anchor at capture start; arcore_transform_matrix = raw ARCore pose")
                    .put("complete", complete)
                    .put("convention", "ARCore world (metres, +Y up); camera +X right, +Y up, -Z forward; images in sensor orientation")
                    .put(
                        "box",
                        JSONObject()
                            .put("base_center", JSONArray(boxBase.map { it.toDouble() }))
                            .put("width", box.width.toDouble())
                            .put("depth", box.depth.toDouble())
                            .put("height", box.height.toDouble())
                            .put("yaw_deg", box.yawDeg.toDouble()),
                    ),
            )
        if (first != null) {
            listOf("fl_x", "fl_y", "cx", "cy", "w", "h").forEach { root.put(it, first.get(it)) }
        }
        val tmp = File(directory, "transforms.json.tmp")
        tmp.writeText(root.toString(2))
        tmp.renameTo(File(directory, TRANSFORMS_FILE))
    }

    private fun rowMajor(m: FloatArray) = JSONArray(
        (0 until 4).map { row -> JSONArray((0 until 4).map { col -> m[col * 4 + row].toDouble() }) },
    )

    data class Intrinsics(val fx: Float, val fy: Float, val cx: Float, val cy: Float)

    companion object {
        const val TRANSFORMS_FILE = "transforms.json"
        private const val JPEG_QUALITY = 94
    }
}
