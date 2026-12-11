package com.pict2obj.capture

import android.content.Context

/** Printed marker sheet paper size; both are recognised during capture. */
enum class SheetFormat(val asset: String) {
    A4("pict2obj_feuille_A4.pdf"),
    A3("pict2obj_feuille_A3.pdf"),
}

/** User preferences for capture, kept across launches. */
object CaptureSettings {
    private const val PREFS = "capture_settings"
    private const val KEY_HIGH_RES = "high_resolution"
    private const val KEY_LOCK_EXPOSURE = "lock_exposure"
    private const val KEY_SHEET_FORMAT = "sheet_format"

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

    /** Paper size of the marker sheet the user prints (A4 by default). */
    fun sheetFormat(context: Context): SheetFormat {
        val name = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_SHEET_FORMAT, null)
        return SheetFormat.entries.firstOrNull { it.name == name } ?: SheetFormat.A4
    }

    fun setSheetFormat(context: Context, format: SheetFormat) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY_SHEET_FORMAT, format.name).apply()
    }
}
