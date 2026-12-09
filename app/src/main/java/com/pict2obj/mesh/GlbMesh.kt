package com.pict2obj.mesh

import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Geometry of a GLB written by the native builder: one primitive with POSITION and either a
 * photo texture (TEXCOORD_0 + JPEG image, not indexed) or vertex colours (COLOR_0 + indices).
 */
class GlbMesh(
    val positions: ByteBuffer,      // float xyz
    val vertexCount: Int,
    val colors: ByteBuffer?,        // rgba bytes
    val uvs: ByteBuffer?,           // float uv
    val texture: ByteArray?,        // encoded image (JPEG/PNG)
    val indices: ByteBuffer?,       // uint32
    val indexCount: Int,
    val min: FloatArray,
    val max: FloatArray,
) {
    companion object {
        fun read(file: File): GlbMesh {
            val bytes = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            require(bytes.getInt(0) == 0x46546C67) { "Not a GLB file" }
            val jsonLength = bytes.getInt(12)
            val json = JSONObject(String(bytes.array(), 20, jsonLength, Charsets.UTF_8))
            val binStart = 20 + jsonLength + 8
            val primitive = json.getJSONArray("meshes").getJSONObject(0).getJSONArray("primitives").getJSONObject(0)
            val attributes = primitive.getJSONObject("attributes")
            val accessors = json.getJSONArray("accessors")
            val views = json.getJSONArray("bufferViews")
            fun slice(accessorIndex: Int): ByteBuffer {
                val view = views.getJSONObject(accessors.getJSONObject(accessorIndex).getInt("bufferView"))
                val offset = binStart + view.optInt("byteOffset", 0)
                val length = view.getInt("byteLength")
                return ByteBuffer.allocateDirect(length).order(ByteOrder.nativeOrder()).apply {
                    put(bytes.array(), offset, length)
                    position(0)
                }
            }
            val position = accessors.getJSONObject(attributes.getInt("POSITION"))
            val indexAccessor = if (primitive.has("indices")) primitive.getInt("indices") else -1
            fun vec(name: String) = position.getJSONArray(name).let { a -> FloatArray(3) { a.getDouble(it).toFloat() } }
            val texture = json.optJSONArray("images")?.optJSONObject(0)?.let { image ->
                val view = views.getJSONObject(image.getInt("bufferView"))
                val offset = binStart + view.optInt("byteOffset", 0)
                bytes.array().copyOfRange(offset, offset + view.getInt("byteLength"))
            }
            return GlbMesh(
                positions = slice(attributes.getInt("POSITION")),
                vertexCount = position.getInt("count"),
                colors = if (attributes.has("COLOR_0")) slice(attributes.getInt("COLOR_0")) else null,
                uvs = if (texture != null && attributes.has("TEXCOORD_0")) slice(attributes.getInt("TEXCOORD_0")) else null,
                texture = texture,
                indices = if (indexAccessor >= 0) slice(indexAccessor) else null,
                indexCount = if (indexAccessor >= 0) accessors.getJSONObject(indexAccessor).getInt("count") else 0,
                min = vec("min"),
                max = vec("max"),
            )
        }
    }
}
