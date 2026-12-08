package com.pict2obj.mesh

import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Geometry of a GLB written by the native builder (one primitive: POSITION, COLOR_0, indices). */
class GlbMesh(
    val positions: ByteBuffer,  // float xyz
    val colors: ByteBuffer,     // rgba bytes
    val indices: ByteBuffer,    // uint32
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
            val indexAccessor = primitive.getInt("indices")
            fun vec(name: String) = position.getJSONArray(name).let { a -> FloatArray(3) { a.getDouble(it).toFloat() } }
            return GlbMesh(
                positions = slice(attributes.getInt("POSITION")),
                colors = slice(attributes.getInt("COLOR_0")),
                indices = slice(indexAccessor),
                indexCount = accessors.getJSONObject(indexAccessor).getInt("count"),
                min = vec("min"),
                max = vec("max"),
            )
        }
    }
}
