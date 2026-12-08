package com.pict2obj.mesh

import com.pict2obj.recon.SplatCamera
import java.io.File

/** Native textured-mesh builder (visual hull + photo colours), writing a GLB file. */
object NativeMesh {
    init {
        System.loadLibrary("gs")
    }

    /** Returns the number of vertices written, 0 on failure. */
    fun build(
        views: List<IntArray>,
        cameras: List<SplatCamera>,
        size: Int,
        center: FloatArray,
        radius: Float,
        floorY: Float,
        glb: File,
    ): Int {
        val cams = FloatArray(cameras.size * 18)
        cameras.forEachIndexed { i, c ->
            c.rotation.copyInto(cams, i * 18)
            c.translation.copyInto(cams, i * 18 + 9)
            c.affine.copyInto(cams, i * 18 + 12)
        }
        val params = floatArrayOf(center[0], center[1], center[2], radius, floorY)
        return nativeBuild(views.toTypedArray(), cams, size, params, glb.path)
    }

    @JvmStatic private external fun nativeBuild(
        pixels: Array<IntArray>, cameras: FloatArray, size: Int, params: FloatArray, glbPath: String,
    ): Int
}
