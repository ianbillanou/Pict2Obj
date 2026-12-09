package com.pict2obj.mesh

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.pict2obj.recon.SplatCamera
import com.pict2obj.scans.ScanMetadata
import com.pict2obj.studio.StudioViews
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File

/** Step 3: builds the object's textured mesh from the cut-out views, as a GLB file. */
class MeshBuilder {

    suspend fun build(scanDir: File): File = withContext(Dispatchers.Default) {
        val meta = ScanMetadata.read(scanDir)
        val studio = requireNotNull(StudioViews.readOrNull(scanDir)) { "Cut-out views missing" }
        val framesByIndex = meta.frames.associateBy { it.index }
        val dir = StudioViews.directory(scanDir)
        val pixels = mutableListOf<IntArray>()
        val cameras = mutableListOf<SplatCamera>()
        val closeUps = mutableListOf<Boolean>()
        val textureViews = mutableListOf<NativeMesh.TextureView>()
        studio.views.forEach { view ->
            ensureActive()
            val frame = framesByIndex[view.frameIndex] ?: return@forEach
            val image = File(dir, view.image)
            val mask = File(dir, view.mask)
            val argb = loadView(image, mask) ?: return@forEach
            pixels += argb
            cameras += SplatCamera.forStudioView(frame, view, studio.size, SIZE)
            closeUps += view.closeUp
            textureViews += NativeMesh.TextureView(
                image, mask, SplatCamera.forStudioView(frame, view, studio.size, studio.size),
            )
        }
        check(pixels.size >= 3) { "Not enough views" }
        val files = MeshFiles.of(scanDir)
        files.directory.mkdirs()
        val vertices = NativeMesh.build(
            pixels, cameras, closeUps, SIZE, textureViews, studio.objectCenter, studio.objectRadius, meta.boxBase[1], files.glb,
        )
        check(vertices > 0) { "Mesh is empty" }
        files.glb
    }

    private fun loadView(image: File, mask: File): IntArray? {
        val options = BitmapFactory.Options().apply { inSampleSize = 2 }
        val rgb = BitmapFactory.decodeFile(image.path, options) ?: return null
        val alpha = BitmapFactory.decodeFile(mask.path, options) ?: return null
        val rgbS = if (rgb.width == SIZE) rgb else Bitmap.createScaledBitmap(rgb, SIZE, SIZE, true)
        val alphaS = if (alpha.width == SIZE) alpha else Bitmap.createScaledBitmap(alpha, SIZE, SIZE, true)
        val out = IntArray(SIZE * SIZE)
        val a = IntArray(SIZE * SIZE)
        rgbS.getPixels(out, 0, SIZE, 0, 0, SIZE, SIZE)
        alphaS.getPixels(a, 0, SIZE, 0, 0, SIZE, SIZE)
        for (i in out.indices) out[i] = (out[i] and 0xFFFFFF) or (a[i] and 0xFF000000.toInt())
        listOf(rgb, alpha, rgbS, alphaS).distinct().forEach(Bitmap::recycle)
        return out
    }

    companion object {
        private const val SIZE = 512
    }
}

class MeshFiles private constructor(val directory: File) {
    val glb = File(directory, "objet.glb")
    val exists: Boolean get() = glb.exists()
    fun delete() = directory.deleteRecursively()

    companion object {
        fun of(scanDir: File) = MeshFiles(File(scanDir, "mesh"))
    }
}
