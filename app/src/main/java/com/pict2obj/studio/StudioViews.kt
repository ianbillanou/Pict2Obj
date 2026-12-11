package com.pict2obj.studio

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs

/**
 * A cut-out view of the object. [photoToView] is the android.graphics.Matrix (9 values) that maps
 * pixels of the original photo to pixels of this view; the reconstruction step reuses it.
 * [poseCorrection] is the photo-pixel shift that makes the ARCore projection of the object centre
 * land on its silhouette (ARCore poses drift by a few centimetres over a scan).
 */
data class StudioView(
    val frameIndex: Int,
    val image: String,
    val mask: String,
    val azimuthDeg: Float,
    val elevationDeg: Float,
    val photoToView: FloatArray,
    val poseCorrection: FloatArray = floatArrayOf(0f, 0f),
    /** Close-up: framed inside the photo (only real pixels), left out of the 360° spin. */
    val closeUp: Boolean = false,
)

/** [objectCenter] (world, metres) and [objectRadius] locate the object found by the cut-out step. */
data class StudioViews(
    val size: Int,
    val views: List<StudioView>,
    val objectCenter: FloatArray = floatArrayOf(0f, 0f, 0f),
    val objectRadius: Float = 0.1f,
) {

    /** Views showing the whole object (close-ups left out), for the turntable and framing. */
    val overviews: List<StudioView> get() = views.filterNot { it.closeUp }.ifEmpty { views }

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
                    .put("photo_to_view", JSONArray(v.photoToView.map { it.toDouble() }))
                    .put("pose_correction", JSONArray(v.poseCorrection.map { it.toDouble() }))
                    .put("close_up", v.closeUp),
            )
        }
        val json = JSONObject().put("version", VERSION).put("size", size).put("views", array)
            .put("object_center", JSONArray(objectCenter.map { it.toDouble() }))
            .put("object_radius", objectRadius.toDouble())
        val tmp = File(directory(scanDir), "$INDEX_FILE.tmp")
        tmp.writeText(json.toString(1))
        tmp.renameTo(File(directory(scanDir), INDEX_FILE))
    }

    companion object {
        private const val INDEX_FILE = "views.json"
        // 2: framing on the located object + pose correction.
        // 3: framing on the object's full extent (long objects), close-ups. Older results are redone.
        const val VERSION = 5

        fun directory(scanDir: File) = File(scanDir, "studio")

        /** The views index (views.json): rewritten each time the cut-out is redone. */
        fun indexFile(scanDir: File) = File(directory(scanDir), INDEX_FILE)

        fun readOrNull(scanDir: File): StudioViews? {
            val file = File(directory(scanDir), INDEX_FILE)
            if (!file.exists()) return null
            return runCatching {
                val json = JSONObject(file.readText())
                if (json.optInt("version") < VERSION) return null
                val array = json.getJSONArray("views")
                val center = json.getJSONArray("object_center")
                StudioViews(
                    size = json.getInt("size"),
                    objectCenter = FloatArray(3) { center.getDouble(it).toFloat() },
                    objectRadius = json.getDouble("object_radius").toFloat(),
                    views = (0 until array.length()).map { i ->
                        val v = array.getJSONObject(i)
                        val m = v.getJSONArray("photo_to_view")
                        val corr = v.optJSONArray("pose_correction")
                        StudioView(
                            frameIndex = v.getInt("frame_index"),
                            image = v.getString("image"),
                            mask = v.getString("mask"),
                            azimuthDeg = v.getDouble("azimuth_deg").toFloat(),
                            elevationDeg = v.getDouble("elevation_deg").toFloat(),
                            photoToView = FloatArray(9) { m.getDouble(it).toFloat() },
                            poseCorrection = FloatArray(2) { corr?.optDouble(it, 0.0)?.toFloat() ?: 0f },
                            closeUp = v.optBoolean("close_up"),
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
