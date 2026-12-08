package com.pict2obj.studio

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs

/**
 * A cut-out view of the object. [photoToView] is the android.graphics.Matrix (9 values) that maps
 * pixels of the original photo to pixels of this view; the reconstruction step reuses it.
 */
data class StudioView(
    val frameIndex: Int,
    val image: String,
    val mask: String,
    val azimuthDeg: Float,
    val elevationDeg: Float,
    val photoToView: FloatArray,
)

data class StudioViews(val size: Int, val views: List<StudioView>) {

    fun write(scanDir: File) {
        val array = JSONArray()
        views.forEach { v ->
            array.put(
                JSONObject()
                    .put("frame_index", v.frameIndex)
                    .put("image", v.image)
                    .put("mask", v.mask)
                    .put("azimuth_deg", v.azimuthDeg.toDouble())
                    .put("elevation_deg", v.elevationDeg.toDouble())
                    .put("photo_to_view", JSONArray(v.photoToView.map { it.toDouble() })),
            )
        }
        val json = JSONObject().put("version", 1).put("size", size).put("views", array)
        val tmp = File(directory(scanDir), "$INDEX_FILE.tmp")
        tmp.writeText(json.toString(1))
        tmp.renameTo(File(directory(scanDir), INDEX_FILE))
    }

    companion object {
        private const val INDEX_FILE = "views.json"

        fun directory(scanDir: File) = File(scanDir, "studio")

        fun readOrNull(scanDir: File): StudioViews? {
            val file = File(directory(scanDir), INDEX_FILE)
            if (!file.exists()) return null
            return runCatching {
                val json = JSONObject(file.readText())
                val array = json.getJSONArray("views")
                StudioViews(
                    size = json.getInt("size"),
                    views = (0 until array.length()).map { i ->
                        val v = array.getJSONObject(i)
                        val m = v.getJSONArray("photo_to_view")
                        StudioView(
                            frameIndex = v.getInt("frame_index"),
                            image = v.getString("image"),
                            mask = v.getString("mask"),
                            azimuthDeg = v.getDouble("azimuth_deg").toFloat(),
                            elevationDeg = v.getDouble("elevation_deg").toFloat(),
                            photoToView = FloatArray(9) { m.getDouble(it).toFloat() },
                        )
                    },
                )
            }.getOrNull()
        }
    }
}

fun angleDiff(a: Float, b: Float): Float {
    val d = ((a - b) % 360f + 540f) % 360f - 180f
    return abs(d)
}

/** Index of the view closest to the requested viewing direction (elevation weighs more). */
fun List<StudioView>.nearest(azimuthDeg: Float, elevationDeg: Float): Int =
    indices.minByOrNull { i ->
        val v = this[i]
        val da = angleDiff(v.azimuthDeg, azimuthDeg)
        val de = 2f * abs(v.elevationDeg - elevationDeg)
        da * da + de * de
    } ?: 0
