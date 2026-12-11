package com.pict2obj.mesh

import com.pict2obj.recon.SplatCamera
import java.io.File

/** Native textured-mesh builder (visual hull + photo texture), writing a GLB file. */
object NativeMesh {
    init {
        System.loadLibrary("gs")
    }

    /**
     * [resolution]: voxels across the object; [alignPasses]: photo alignment passes before the
     * texture (0 = none); [sharpness]: 0 blends the photos, > 0 favours the best photo per triangle;
     * [equalizeColors]: evens out brightness and colour between the photos before painting;
     * [detailWeight]: with the best-photo painting, how much the photo showing a spot with the most
     * pixels (closest) is preferred over the most frontal one (0 = not at all);
     * [hollows]: carves the silhouette shape where depth measured between neighbouring photos shows
     * a hollow (bowl, inside of a box). Slower.
     */
    data class MeshOptions(
        val resolution: Int,
        val alignPasses: Int,
        val sharpness: Float,
        val equalizeColors: Boolean = false,
        val detailWeight: Float = 0f,
        val hollows: Boolean = false,
    )

    /** A full-size cut-out view (JPEG + PNG mask) used for the photo texture. */
    class TextureView(val image: File, val mask: File, val camera: SplatCamera)

    /**
     * Shape from [shapeViews] (cut-out JPEG + PNG mask with the camera at the files' size, read and
     * reduced to [size] px natively; [closeUps] marks views that show only part of the object,
     * which have no say outside their frame), photo texture from [textureViews] (read one at a time
     * natively). Returns the number of vertices written, 0 on failure.
     */
    fun build(
        shapeViews: List<TextureView>,
        closeUps: List<Boolean>,
        size: Int,
        textureViews: List<TextureView>,
        center: FloatArray,
        radius: Float,
        floorY: Float,
        atlasSize: Int,
        options: MeshOptions,
        glb: File,
        photos: File? = null,
    ): Int {
        require(closeUps.size == shapeViews.size) { "One close-up flag per shape view" }
        // After the 5 shape values: one flag per view, 1 for a close-up (only part of the object in frame).
        val params = floatArrayOf(center[0], center[1], center[2], radius, floorY) +
            FloatArray(shapeViews.size) { if (closeUps[it]) 1f else 0f }
        return nativeBuild(
            shapeViews.map { it.image.path }.toTypedArray(),
            shapeViews.map { it.mask.path }.toTypedArray(),
            pack(shapeViews.map { it.camera }),
            size,
            params,
            textureViews.map { it.image.path }.toTypedArray(),
            textureViews.map { it.mask.path }.toTypedArray(),
            pack(textureViews.map { it.camera }),
            atlasSize,
            floatArrayOf(
                options.resolution.toFloat(),
                options.alignPasses.toFloat(),
                options.sharpness,
                if (options.equalizeColors) 1f else 0f,
                options.detailWeight,
                if (options.hollows) 1f else 0f,
            ),
            glb.path,
            photos?.path,
        )
    }

    private fun pack(cameras: List<SplatCamera>): FloatArray {
        val cams = FloatArray(cameras.size * 18)
        cameras.forEachIndexed { i, c ->
            c.rotation.copyInto(cams, i * 18)
            c.translation.copyInto(cams, i * 18 + 9)
            c.affine.copyInto(cams, i * 18 + 12)
        }
        return cams
    }

    @JvmStatic private external fun nativeBuild(
        shapeImages: Array<String>,
        shapeMasks: Array<String>,
        cameras: FloatArray,
        size: Int,
        params: FloatArray,
        textureImages: Array<String>,
        textureMasks: Array<String>,
        textureCameras: FloatArray,
        atlasSize: Int,
        options: FloatArray,
        glbPath: String,
        photosPath: String?,
    ): Int
}
