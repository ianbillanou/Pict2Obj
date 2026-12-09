package com.pict2obj.recon

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** Where a scan's 3D model lives, and the default viewpoint to show it from. */
class SplatModelFiles private constructor(val directory: File) {
    val model = File(directory, "model.pgs")
    val ply = File(directory, "model.ply")
    private val info = File(directory, "info.json")

    /** Our own model file (CPU trainer) when present, else the standard .ply (GPU trainer). */
    val viewerModel: File get() = if (model.exists()) model else ply

    val exists: Boolean get() = (model.exists() || ply.exists()) && info.exists()

    fun writeInfo(target: FloatArray, distance: Float, elevationDeg: Float, azimuthDeg: Float) {
        info.writeText(
            JSONObject()
                .put("target", JSONArray(target.map { it.toDouble() }))
                .put("distance", distance.toDouble())
                .put("elevation_deg", elevationDeg.toDouble())
                .put("azimuth_deg", azimuthDeg.toDouble())
                .toString(),
        )
    }

    fun readViewpoint(): Viewpoint? = runCatching {
        val json = JSONObject(info.readText())
        val t = json.getJSONArray("target")
        Viewpoint(
            target = FloatArray(3) { t.getDouble(it).toFloat() },
            distance = json.getDouble("distance").toFloat(),
            elevationDeg = json.getDouble("elevation_deg").toFloat(),
            azimuthDeg = json.getDouble("azimuth_deg").toFloat(),
        )
    }.getOrNull()

    fun delete() = directory.deleteRecursively()

    data class Viewpoint(val target: FloatArray, val distance: Float, val elevationDeg: Float, val azimuthDeg: Float)

    companion object {
        fun of(scanDir: File) = SplatModelFiles(File(scanDir, "model"))
    }
}
