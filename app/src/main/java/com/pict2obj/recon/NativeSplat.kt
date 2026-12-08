package com.pict2obj.recon

import java.io.File

/**
 * Gaussian Splatting model in native memory: either a trainer or a saved model opened for viewing.
 * Not thread-safe: callers serialise access.
 */
class NativeSplat private constructor(private var handle: Long) : AutoCloseable {

    val gaussianCount: Int get() = nativeCount(checkHandle())

    fun addView(argb: IntArray, width: Int, height: Int, camera: SplatCamera) =
        nativeAddView(checkHandle(), argb, width, height, camera.rotation, camera.translation, camera.affine)

    /** Seeds the model on the object's surface; [obj] = centre xyz, radius, floor height. */
    fun initFromSurface(obj: FloatArray): Int = nativeInit(checkHandle(), obj)

    fun step(count: Int): Float = nativeStep(checkHandle(), count)

    fun render(camera: SplatCamera, out: IntArray) =
        nativeRender(checkHandle(), camera.rotation, camera.translation, camera.affine, camera.width, camera.height, out)

    fun save(model: File, ply: File): Boolean = nativeSave(checkHandle(), model.path, ply.path)

    override fun close() {
        if (handle != 0L) nativeRelease(handle)
        handle = 0
    }

    private fun checkHandle(): Long = handle.also { check(it != 0L) { "NativeSplat already closed" } }

    companion object {
        init {
            System.loadLibrary("gs")
        }

        /** [box]: centre xyz, half extents xyz, yaw in radians. */
        fun trainer(box: FloatArray, iterations: Int) = NativeSplat(nativeCreateTrainer(box, iterations))

        fun load(model: File): NativeSplat? = nativeLoad(model.path).takeIf { it != 0L }?.let(::NativeSplat)

        @JvmStatic private external fun nativeCreateTrainer(box: FloatArray, iterations: Int): Long
        @JvmStatic private external fun nativeLoad(path: String): Long
        @JvmStatic private external fun nativeAddView(
            handle: Long, argb: IntArray, width: Int, height: Int,
            rotation: FloatArray, translation: FloatArray, affine: FloatArray,
        )
        @JvmStatic private external fun nativeInit(handle: Long, obj: FloatArray): Int
        @JvmStatic private external fun nativeStep(handle: Long, steps: Int): Float
        @JvmStatic private external fun nativeCount(handle: Long): Int
        @JvmStatic private external fun nativeRender(
            handle: Long, rotation: FloatArray, translation: FloatArray, affine: FloatArray,
            width: Int, height: Int, out: IntArray,
        )
        @JvmStatic private external fun nativeSave(handle: Long, model: String, ply: String): Boolean
        @JvmStatic private external fun nativeRelease(handle: Long)
    }
}
