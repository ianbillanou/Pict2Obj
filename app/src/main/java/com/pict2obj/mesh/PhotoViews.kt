package com.pict2obj.mesh

import com.pict2obj.recon.SplatCamera
import com.pict2obj.studio.StudioView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Cut-out views placed around a saved 3D object, for the viewer's photo mode: the real photos
 * are projected onto the shape. Cameras are in the GLB's frame (object centred at the origin,
 * standing on y = 0), OpenCV axes: pixel = A · (x/z, y/z, 1) with (x, y, z) = R·p + t.
 */
class PhotoViews(val size: Int, val views: List<View>) {

    class View(
        /** Paths relative to the scan folder. */
        val image: String,
        val mask: String,
        val rotation: FloatArray,
        val translation: FloatArray,
        val affine: FloatArray,
        /** Colour gains that match the photo to the others (1 when not evened out). */
        val gain: FloatArray,
        /** Camera centre in the GLB frame. */
        val eye: FloatArray,
    )

    companion object {
        private const val VERSION = 1

        /**
         * Turns the native builder's text output ([nativeText]: GLB origin, then per view its
         * alignment shift, width and gains) plus the cut-out views' cameras into [out].
         */
        fun write(nativeText: File, views: List<Pair<StudioView, SplatCamera>>, size: Int, out: File) {
            val lines = nativeText.readLines().filter { it.isNotBlank() }
            require(lines.size >= 2) { "Photo data missing" }
            val origin = lines[0].trim().split(Regex("\\s+")).map { it.toFloat() }
            require(origin.size == 3 && origin.all { it.isFinite() }) { "Bad origin" }
            val count = lines[1].trim().toInt()
            require(count == views.size && lines.size >= 2 + count) { "Photo count mismatch: $count vs ${views.size}" }
            val array = JSONArray()
            views.forEachIndexed { i, (view, camera) ->
                val v = lines[2 + i].trim().split(Regex("\\s+")).map { it.toFloat() }
                require(v.size == 6) { "Bad photo line ${i + 2}" }
                val fullWidth = v[2]
                val k = if (fullWidth > 0f) size / fullWidth else 0f
                val affine = camera.affine.copyOf()
                if (v[0].isFinite() && v[1].isFinite()) {
                    affine[2] += v[0] * k
                    affine[5] += v[1] * k
                }
                val r = camera.rotation
                // p_scan = p_glb + origin, so t_glb = t + R·origin.
                val t = FloatArray(3) { row ->
                    camera.translation[row] + r[row * 3] * origin[0] + r[row * 3 + 1] * origin[1] + r[row * 3 + 2] * origin[2]
                }
                // Camera centre: -Rᵀ·t.
                val eye = FloatArray(3) { c -> -(r[c] * t[0] + r[3 + c] * t[1] + r[6 + c] * t[2]) }
                val gain = FloatArray(3) { c -> v[3 + c].takeIf { it.isFinite() && it > 0f } ?: 1f }
                array.put(
                    JSONObject()
                        .put("image", "studio/${view.image}")
                        .put("mask", "studio/${view.mask}")
                        .put("R", floats(r))
                        .put("t", floats(t))
                        .put("A", floats(affine))
                        .put("gain", floats(gain))
                        .put("eye", floats(eye)),
                )
            }
            val json = JSONObject().put("version", VERSION).put("size", size).put("views", array)
            val tmp = File(out.parentFile, out.name + ".tmp")
            tmp.writeText(json.toString())
            if (out.exists()) out.delete()
            check(tmp.renameTo(out)) { "Cannot write $out" }
        }

        fun read(file: File): PhotoViews? = runCatching {
            val json = JSONObject(file.readText())
            if (json.optInt("version") != VERSION) return null
            val array = json.getJSONArray("views")
            val views = (0 until array.length()).map { i ->
                val v = array.getJSONObject(i)
                View(
                    image = v.getString("image"),
                    mask = v.getString("mask"),
                    rotation = floats(v.getJSONArray("R"), 9),
                    translation = floats(v.getJSONArray("t"), 3),
                    affine = floats(v.getJSONArray("A"), 6),
                    gain = floats(v.getJSONArray("gain"), 3),
                    eye = floats(v.getJSONArray("eye"), 3),
                )
            }
            PhotoViews(json.getInt("size"), views).takeIf { it.size > 0 && views.isNotEmpty() }
        }.getOrNull()

        private fun floats(values: FloatArray) = JSONArray().apply { values.forEach { put(it.toDouble()) } }

        private fun floats(array: JSONArray, n: Int): FloatArray {
            require(array.length() == n) { "Expected $n values" }
            return FloatArray(n) { array.getDouble(it).toFloat() }.also { v -> require(v.all { it.isFinite() }) }
        }
    }
}
