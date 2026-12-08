package com.pict2obj.ar

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * A glTF binary (.glb) model loaded for display: every triangle primitive of every mesh, with
 * vertex colours and/or a base-colour texture. Node transforms are ignored: the app's own GLB
 * files are written in metres, with the object standing on y = 0 and y pointing up.
 */
class GlbModel(val parts: List<Part>) {

    class Part(
        val positions: FloatArray,
        /** RGBA per vertex, or null (white). */
        val colors: FloatArray?,
        /** UV per vertex, or null when there is no texture. */
        val uvs: FloatArray?,
        val indices: IntArray,
        val texture: Bitmap?,
        val baseColor: FloatArray,
    )

    val min = FloatArray(3) { Float.MAX_VALUE }
    val max = FloatArray(3) { -Float.MAX_VALUE }

    init {
        parts.forEach { part ->
            for (i in 0 until part.positions.size / 3) {
                for (axis in 0..2) {
                    val v = part.positions[i * 3 + axis]
                    min[axis] = kotlin.math.min(min[axis], v)
                    max[axis] = kotlin.math.max(max[axis], v)
                }
            }
        }
    }

    val isEmpty: Boolean get() = parts.isEmpty() || min[0] > max[0]

    companion object {
        private const val MAGIC_GLTF = 0x46546C67
        private const val CHUNK_JSON = 0x4E4F534A
        private const val CHUNK_BIN = 0x004E4942
        private const val TRIANGLES = 4

        fun parse(bytes: ByteArray): GlbModel {
            val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(bytes.size >= 20 && buffer.getInt(0) == MAGIC_GLTF) { "Not a GLB file" }
            var offset = 12
            var json: JSONObject? = null
            var binOffset = -1
            while (offset + 8 <= bytes.size) {
                val length = buffer.getInt(offset)
                val type = buffer.getInt(offset + 4)
                when (type) {
                    CHUNK_JSON -> json = JSONObject(String(bytes, offset + 8, length, Charsets.UTF_8))
                    CHUNK_BIN -> if (binOffset < 0) binOffset = offset + 8
                }
                offset += 8 + length
            }
            requireNotNull(json) { "GLB without JSON" }
            require(binOffset >= 0) { "GLB without binary data" }
            return Reader(json, buffer, bytes, binOffset).read()
        }
    }

    private class Reader(
        private val json: JSONObject,
        private val buffer: ByteBuffer,
        private val bytes: ByteArray,
        private val binOffset: Int,
    ) {
        private val accessors = json.optJSONArray("accessors") ?: JSONArray()
        private val views = json.optJSONArray("bufferViews") ?: JSONArray()
        private val materials = json.optJSONArray("materials") ?: JSONArray()
        private val textureCache = HashMap<Int, Bitmap?>()

        fun read(): GlbModel {
            val parts = mutableListOf<Part>()
            val meshes = json.optJSONArray("meshes") ?: JSONArray()
            for (m in 0 until meshes.length()) {
                val primitives = meshes.getJSONObject(m).optJSONArray("primitives") ?: continue
                for (p in 0 until primitives.length()) {
                    readPrimitive(primitives.getJSONObject(p))?.let(parts::add)
                }
            }
            return GlbModel(parts)
        }

        private fun readPrimitive(primitive: JSONObject): Part? {
            if (primitive.optInt("mode", TRIANGLES) != TRIANGLES) return null
            val attributes = primitive.getJSONObject("attributes")
            if (!attributes.has("POSITION")) return null
            val positions = readFloats(attributes.getInt("POSITION"), 3)
            val vertexCount = positions.size / 3
            val colors = if (attributes.has("COLOR_0")) readColors(attributes.getInt("COLOR_0")) else null
            val indices = if (primitive.has("indices")) {
                readIndices(primitive.getInt("indices"))
            } else {
                IntArray(vertexCount) { it }
            }

            var baseColor = floatArrayOf(1f, 1f, 1f, 1f)
            var texture: Bitmap? = null
            var uvs: FloatArray? = null
            if (primitive.has("material")) {
                val pbr = materials.optJSONObject(primitive.getInt("material"))?.optJSONObject("pbrMetallicRoughness")
                pbr?.optJSONArray("baseColorFactor")?.let { f ->
                    baseColor = FloatArray(4) { f.optDouble(it, 1.0).toFloat() }
                }
                val textureInfo = pbr?.optJSONObject("baseColorTexture")
                if (textureInfo != null) {
                    val uvSet = "TEXCOORD_" + textureInfo.optInt("texCoord", 0)
                    if (attributes.has(uvSet)) {
                        texture = loadTexture(textureInfo.getInt("index"))
                        if (texture != null) uvs = readFloats(attributes.getInt(uvSet), 2)
                    }
                }
            }
            return Part(positions, colors, uvs, indices, texture, baseColor)
        }

        private fun loadTexture(index: Int): Bitmap? = textureCache.getOrPut(index) {
            val source = json.optJSONArray("textures")?.optJSONObject(index)?.optInt("source", -1) ?: -1
            val image = json.optJSONArray("images")?.optJSONObject(source) ?: return@getOrPut null
            if (!image.has("bufferView")) return@getOrPut null
            val view = views.getJSONObject(image.getInt("bufferView"))
            BitmapFactory.decodeByteArray(bytes, binOffset + view.optInt("byteOffset", 0), view.getInt("byteLength"))
        }

        private class Layout(val start: Int, val stride: Int, val count: Int, val componentType: Int, val normalized: Boolean)

        private fun layout(accessorIndex: Int, components: Int): Layout {
            val accessor = accessors.getJSONObject(accessorIndex)
            val view = views.getJSONObject(accessor.getInt("bufferView"))
            val componentType = accessor.getInt("componentType")
            val size = when (componentType) {
                5120, 5121 -> 1
                5122, 5123 -> 2
                else -> 4
            }
            val start = binOffset + view.optInt("byteOffset", 0) + accessor.optInt("byteOffset", 0)
            val stride = view.optInt("byteStride", 0).takeIf { it > 0 } ?: (size * components)
            return Layout(start, stride, accessor.getInt("count"), componentType, accessor.optBoolean("normalized", false))
        }

        private fun component(at: Int, type: Int, normalized: Boolean): Float = when (type) {
            5126 -> buffer.getFloat(at)
            5121 -> (bytes[at].toInt() and 0xFF).let { if (normalized) it / 255f else it.toFloat() }
            5123 -> (buffer.getShort(at).toInt() and 0xFFFF).let { if (normalized) it / 65535f else it.toFloat() }
            5120 -> bytes[at].toFloat().let { if (normalized) max(it / 127f, -1f) else it }
            5122 -> buffer.getShort(at).toFloat().let { if (normalized) max(it / 32767f, -1f) else it }
            else -> buffer.getInt(at).toFloat()
        }

        private fun componentSize(type: Int) = when (type) {
            5120, 5121 -> 1
            5122, 5123 -> 2
            else -> 4
        }

        private fun readFloats(accessorIndex: Int, components: Int): FloatArray {
            val l = layout(accessorIndex, components)
            val size = componentSize(l.componentType)
            val out = FloatArray(l.count * components)
            for (i in 0 until l.count) {
                for (c in 0 until components) {
                    out[i * components + c] = component(l.start + i * l.stride + c * size, l.componentType, l.normalized)
                }
            }
            return out
        }

        private fun readColors(accessorIndex: Int): FloatArray {
            val accessor = accessors.getJSONObject(accessorIndex)
            val components = if (accessor.optString("type") == "VEC3") 3 else 4
            val l = layout(accessorIndex, components)
            val size = componentSize(l.componentType)
            // Colours stored as integers are always normalised in glTF.
            val normalized = l.componentType != 5126
            val out = FloatArray(l.count * 4)
            for (i in 0 until l.count) {
                for (c in 0 until 4) {
                    out[i * 4 + c] = if (c < components) {
                        component(l.start + i * l.stride + c * size, l.componentType, normalized)
                    } else {
                        1f
                    }
                }
            }
            return out
        }

        private fun readIndices(accessorIndex: Int): IntArray {
            val l = layout(accessorIndex, 1)
            val size = componentSize(l.componentType)
            val stride = views.getJSONObject(accessors.getJSONObject(accessorIndex).getInt("bufferView"))
                .optInt("byteStride", 0).takeIf { it > 0 } ?: size
            return IntArray(l.count) { i ->
                val at = l.start + i * stride
                when (l.componentType) {
                    5121 -> bytes[at].toInt() and 0xFF
                    5123 -> buffer.getShort(at).toInt() and 0xFFFF
                    else -> buffer.getInt(at)
                }
            }
        }
    }
}
