package com.pict2obj.capture

import android.content.Context

/** User preferences for capture, kept across launches. */
object CaptureSettings {
    private const val PREFS = "capture_settings"
    private const val KEY_HIGH_RES = "high_resolution"

    fun highResolution(context: Context): Boolean =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(KEY_HIGH_RES, true)

    fun setHighResolution(context: Context, enabled: Boolean) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_HIGH_RES, enabled).apply()
    }
}
