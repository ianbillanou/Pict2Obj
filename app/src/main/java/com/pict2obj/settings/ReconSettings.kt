package com.pict2obj.settings

import android.content.Context

/** Photo texture of the 3D object: atlas side and size of the views it is painted from. */
enum class TextureQuality(val atlasSize: Int, val viewSize: Int) {
    /** Cut-out views as they are (1024 px). */
    Standard(atlasSize = 2048, viewSize = 1024),

    /** Views re-drawn at 2048 px from the full-resolution photos. */
    High(atlasSize = 4096, viewSize = 2048),
}

/** User preferences for the 3D steps, kept across launches. */
object ReconSettings {
    private const val PREFS = "recon_settings"
    private const val KEY_TEXTURE = "texture_quality"
    private const val KEY_GPU = "gpu_splat"

    fun textureQuality(context: Context): TextureQuality {
        val name = prefs(context).getString(KEY_TEXTURE, null)
        return TextureQuality.entries.firstOrNull { it.name == name } ?: TextureQuality.Standard
    }

    fun setTextureQuality(context: Context, quality: TextureQuality) {
        prefs(context).edit().putString(KEY_TEXTURE, quality.name).apply()
    }

    /** Whether the splat may use the graphics chip (it falls back to the processor otherwise). */
    fun gpuSplat(context: Context): Boolean = prefs(context).getBoolean(KEY_GPU, true)

    fun setGpuSplat(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_GPU, enabled).apply()
    }

    private fun prefs(context: Context) = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
}
