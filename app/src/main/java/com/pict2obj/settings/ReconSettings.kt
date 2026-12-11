package com.pict2obj.settings

import android.content.Context

/** Photo texture of the 3D object: atlas side and size of the views it is painted from. */
enum class TextureQuality(val atlasSize: Int, val viewSize: Int) {
    /** Cut-out views as they are (1024 px). */
    Standard(atlasSize = 2048, viewSize = 1024),

    /** Views re-drawn at 2048 px from the full-resolution photos. */
    High(atlasSize = 4096, viewSize = 2048),
}

/** Voxels across the object for the 3D object's shape: finer = more detail, slower, heavier file. */
enum class MeshGrid(val resolution: Int) {
    Normal(192),
    Fine(256),
    VeryFine(320),
}

/** How the 3D object's shape is found. */
enum class MeshShape {
    /** From the silhouettes only: reliable, but hollows (bowl, inside of a box) come out filled. */
    Silhouettes,

    /** Silhouettes, then carved where the depth measured between neighbouring photos shows a hollow. */
    Hollows,
}

/** How the texture is painted from the photos. */
enum class TexturePainting(val sharpness: Float) {
    /** Average of the photos facing each spot: smooth, a bit soft. */
    Blend(0f),

    /** Mostly the most frontal photo for each spot: sharper, possible faint seams. */
    BestPhoto(4f),
}

/** User preferences for the 3D steps, kept across launches. */
object ReconSettings {
    private const val PREFS = "recon_settings"
    private const val KEY_TEXTURE = "texture_quality"
    private const val KEY_ALIGN = "align_photos"
    private const val KEY_PAINTING = "texture_painting"
    private const val KEY_GRID = "mesh_grid"
    private const val KEY_SHAPE = "mesh_shape"

    /** Line the photos up with each other before painting the texture (removes doubled edges). */
    fun alignPhotos(context: Context): Boolean = prefs(context).getBoolean(KEY_ALIGN, true)

    fun setAlignPhotos(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_ALIGN, enabled).apply()
    }

    fun painting(context: Context): TexturePainting = enumPref(context, KEY_PAINTING, TexturePainting.BestPhoto)

    fun setPainting(context: Context, value: TexturePainting) = putEnum(context, KEY_PAINTING, value)

    fun grid(context: Context): MeshGrid = enumPref(context, KEY_GRID, MeshGrid.Normal)

    fun setGrid(context: Context, value: MeshGrid) = putEnum(context, KEY_GRID, value)

    fun shape(context: Context): MeshShape = enumPref(context, KEY_SHAPE, MeshShape.Silhouettes)

    fun setShape(context: Context, value: MeshShape) = putEnum(context, KEY_SHAPE, value)

    private inline fun <reified E : Enum<E>> enumPref(context: Context, key: String, default: E): E {
        val name = prefs(context).getString(key, null)
        return enumValues<E>().firstOrNull { it.name == name } ?: default
    }

    private fun putEnum(context: Context, key: String, value: Enum<*>) {
        prefs(context).edit().putString(key, value.name).apply()
    }

    fun textureQuality(context: Context): TextureQuality {
        return enumPref(context, KEY_TEXTURE, TextureQuality.Standard)
    }

    fun setTextureQuality(context: Context, quality: TextureQuality) = putEnum(context, KEY_TEXTURE, quality)

    private fun prefs(context: Context) = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
}
