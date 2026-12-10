package com.pict2obj.capture

import android.content.Context

/** User preferences for capture, kept across launches. */
object CaptureSettings {
    private const val PREFS = "capture_settings"
    private const val KEY_HIGH_RES = "high_resolution"
    private const val KEY_LOCK_EXPOSURE = "lock_exposure"

    fun highResolution(context: Context): Boolean =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(KEY_HIGH_RES, true)

    fun setHighResolution(context: Context, enabled: Boolean) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_HIGH_RES, enabled).apply()
    }

    /** Freeze exposure and white balance when the capture starts (needs full-resolution mode). */
    fun lockExposure(context: Context): Boolean =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(KEY_LOCK_EXPOSURE, true)

    fun setLockExposure(context: Context, enabled: Boolean) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_LOCK_EXPOSURE, enabled).apply()
    }
}
