package com.pict2obj.mesh

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import com.pict2obj.recon.SplatCamera
import com.pict2obj.scans.DebugReport
import com.pict2obj.scans.ScanFrame
import com.pict2obj.scans.ScanMetadata
import com.pict2obj.settings.TextureQuality
import com.pict2obj.studio.StudioView
import com.pict2obj.studio.StudioViews
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.roundToInt

/** Step 3: builds the object's textured mesh from the cut-out views, as a GLB file. */
class MeshBuilder {

    /**
     * Builds into [outDir]: objet.glb, plus photos.json for the viewer's photo mode.
     * [options]: grid, photo alignment and painting (see [NativeMesh.MeshOptions]).
     */
    suspend fun build(
        scanDir: File,
        outDir: File,
        texture: TextureQuality = TextureQuality.Standard,
        options: NativeMesh.MeshOptions = DEFAULT_OPTIONS,
    ): File = withContext(Dispatchers.Default) {
        val meta = ScanMetadata.read(scanDir)
        // Close-ups are worth preferring only when every photo is placed precisely (ChArUco sheet
        // and per-photo lens calibration): on older scans a close-up slightly off blurs the texture.
        val scanOptions = options.copy(
            equalizeColors = meta.equalizeColors,
            detailWeight = if (meta.precisePoses) DETAIL_WEIGHT else 0f,
        )
        DebugReport.event(scanDir, "3D object: equalize colours ${meta.equalizeColors}, precise poses ${meta.precisePoses}")
        val studio = requireNotNull(StudioViews.readOrNull(scanDir)) { "Cut-out views missing" }
        val framesByIndex = meta.frames.associateBy { it.index }
        val dir = StudioViews.directory(scanDir)
        val pixels = mutableListOf<IntArray>()
        val cameras = mutableListOf<SplatCamera>()
        val closeUps = mutableListOf<Boolean>()
        val textureViews = mutableListOf<NativeMesh.TextureView>()
        // The cut-out view behind each texture view, for photos.json.
        val photoViews = mutableListOf<Pair<StudioView, SplatCamera>>()
        outDir.mkdirs()
        val glb = File(outDir, MeshLibrary.GLB)
        val photosText = File(outDir, "photos.txt")
        val sharpDir = File(outDir, "texture_views")
        sharpDir.deleteRecursively()
        studio.views.forEach { view ->
            ensureActive()
            val frame = framesByIndex[view.frameIndex] ?: return@forEach
            val image = File(dir, view.image)
            val mask = File(dir, view.mask)
            val argb = loadView(image, mask) ?: return@forEach
            pixels += argb
            cameras += SplatCamera.forStudioView(frame, view, studio.size, SIZE)
            closeUps += view.closeUp
            val sharp = if (texture.viewSize > studio.size) {
                sharpView(frame, view, studio.size, texture.viewSize, image, mask, sharpDir)
            } else {
                null
            }
            val studioCamera = SplatCamera.forStudioView(frame, view, studio.size, studio.size)
            textureViews += sharp ?: NativeMesh.TextureView(image, mask, studioCamera)
            photoViews += view to studioCamera
        }
        check(pixels.size >= 3) { "Not enough views" }
        try {
            val vertices = NativeMesh.build(
                pixels, cameras, closeUps, SIZE, textureViews, studio.objectCenter, studio.objectRadius, meta.boxBase[1],
                texture.atlasSize, scanOptions, glb, photosText,
            )
            check(vertices > 0) { "Mesh is empty" }
            // The photo mode is a bonus: the object stays usable without it.
            runCatching { PhotoViews.write(photosText, photoViews, studio.size, File(outDir, MeshLibrary.PHOTOS)) }
                .onFailure { DebugReport.event(scanDir, "3D object: photo mode data not written: ${it.message}") }
        } finally {
            sharpDir.deleteRecursively()
            photosText.delete()
        }
        glb
    }

    /**
     * Redraws a cut-out view at [size] px straight from the original photo (the stored view is
     * only [viewSize] px), with its mask scaled up, so the texture gets the photo's full detail.
     */
    private fun sharpView(
        frame: ScanFrame,
        view: StudioView,
        viewSize: Int,
        size: Int,
        image: File,
        mask: File,
        dir: File,
    ): NativeMesh.TextureView? {
        val k = size.toFloat() / viewSize
        val matrix = Matrix().apply {
            setValues(view.photoToView)
            postScale(k, k)
        }
        // Decode the photo at no less than the view's resolution.
        val viewScale = matrix.mapRadius(1f)
        var sample = 1
        while (viewScale * sample * 2 <= 1f && sample < 8) sample *= 2
        val photo = BitmapFactory.decodeFile(frame.image.path, BitmapFactory.Options().apply { inSampleSize = sample })
            ?: return null
        val alphaSmall = BitmapFactory.decodeFile(mask.path) ?: run {
            photo.recycle()
            return null
        }
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(out).apply {
            drawColor(Color.WHITE)
            val scale = frame.width.toFloat() / photo.width
            drawBitmap(photo, Matrix(matrix).apply { preScale(scale, scale) }, Paint(Paint.FILTER_BITMAP_FLAG))
        }
        photo.recycle()
        val alpha = Bitmap.createScaledBitmap(alphaSmall, size, size, true)
        if (alpha !== alphaSmall) alphaSmall.recycle()
        val pixels = IntArray(size * size)
        val maskPixels = IntArray(size * size)
        out.getPixels(pixels, 0, size, 0, 0, size, size)
        alpha.getPixels(maskPixels, 0, size, 0, 0, size, size)
        alpha.recycle()
        // Same look as the stored views: the photo blended onto white by the mask.
        for (i in pixels.indices) {
            val a = (maskPixels[i] ushr 24) / 255f
            val p = pixels[i]
            val r = ((p shr 16 and 0xFF) * a + 255 * (1 - a)).roundToInt()
            val g = ((p shr 8 and 0xFF) * a + 255 * (1 - a)).roundToInt()
            val b = ((p and 0xFF) * a + 255 * (1 - a)).roundToInt()
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            maskPixels[i] = maskPixels[i] and 0xFF000000.toInt()
        }
        dir.mkdirs()
        val imageFile = File(dir, image.nameWithoutExtension + ".jpg")
        val maskFile = File(dir, mask.nameWithoutExtension + ".png")
        out.setPixels(pixels, 0, size, 0, 0, size, size)
        imageFile.outputStream().use { out.compress(Bitmap.CompressFormat.JPEG, 95, it) }
        out.setPixels(maskPixels, 0, size, 0, 0, size, size)
        maskFile.outputStream().use { out.compress(Bitmap.CompressFormat.PNG, 100, it) }
        out.recycle()
        return NativeMesh.TextureView(imageFile, maskFile, SplatCamera.forStudioView(frame, view, viewSize, size))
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
        val DEFAULT_OPTIONS = NativeMesh.MeshOptions(resolution = 192, alignPasses = 0, sharpness = 0f)
        private const val SIZE = 512
        private const val DETAIL_WEIGHT = 3f
    }
}

