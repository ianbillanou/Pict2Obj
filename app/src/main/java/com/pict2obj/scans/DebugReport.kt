package com.pict2obj.scans

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.util.Log
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Debugging aids that travel with a shared scan: a per-scan log of the processing steps
 * (debug/events.txt), and at sharing time the phone/app details, the app's recent system log
 * and why its processes last stopped (crashes included).
 */
object DebugReport {
    private const val TAG = "Pict2Obj"
    private const val DIR = "debug"
    private const val MAX_EVENTS_BYTES = 512 * 1024
    private const val LOGCAT_LINES = "8000"
    private const val MAX_TRACE_CHARS = 200_000

    /** Appends a timestamped line to the scan's step log (and to the system log). */
    fun event(scanDir: File, message: String) {
        Log.i(TAG, message)
        runCatching {
            val file = File(File(scanDir, DIR).apply { mkdirs() }, "events.txt")
            if (file.length() > MAX_EVENTS_BYTES) file.writeText("(log restarted, too long)\n")
            file.appendText("${stamp()} $message\n")
        }
    }

    fun error(scanDir: File, message: String, error: Throwable) {
        event(scanDir, "$message: ${error.javaClass.simpleName}: ${error.message}\n${Log.getStackTraceString(error).take(4000)}")
    }

    /** Writes the sharing-time files into the scan's debug folder. */
    fun writeSnapshot(context: Context, scanDir: File) {
        val dir = File(scanDir, DIR).apply { mkdirs() }
        runCatching { File(dir, "device.txt").writeText(device(context)) }
        runCatching { File(dir, "exit_reasons.txt").writeText(exitReasons(context)) }
        runCatching { File(dir, "logcat.txt").writeText(logcat()) }
    }

    private fun device(context: Context): String {
        val info = context.packageManager.getPackageInfo(context.packageName, 0)
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else "?"
        val memory = ActivityManager.MemoryInfo().also { context.getSystemService(ActivityManager::class.java).getMemoryInfo(it) }
        return buildString {
            appendLine("time=${stamp()}")
            appendLine("app=${info.versionName}")
            appendLine("device=${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE})")
            appendLine("android=${Build.VERSION.RELEASE} sdk=${Build.VERSION.SDK_INT}")
            appendLine("soc=$soc abis=${Build.SUPPORTED_ABIS.joinToString()}")
            appendLine("ram_total_mb=${memory.totalMem shr 20} ram_free_mb=${memory.availMem shr 20}")
        }
    }

    private fun exitReasons(context: Context): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return "needs Android 11\n"
        val am = context.getSystemService(ActivityManager::class.java)
        return buildString {
            am.getHistoricalProcessExitReasons(context.packageName, 0, 16).forEach { exit ->
                appendLine("== ${stamp(exit.timestamp)} process=${exit.processName} reason=${exit.reason} status=${exit.status} importance=${exit.importance} pss_kb=${exit.pss}")
                appendLine("description=${exit.description}")
                val trace = runCatching { exit.traceInputStream?.use { it.readBytes() } }.getOrNull()
                if (trace != null) {
                    // Native crash reports are binary (tombstone); keep their readable text.
                    appendLine(String(trace, Charsets.ISO_8859_1).filter { it == '\n' || it in ' '..'~' }.take(MAX_TRACE_CHARS))
                }
            }
        }
    }

    /** The app's own recent system log (Android only shows an app its own lines). */
    private fun logcat(): String {
        val process = ProcessBuilder("logcat", "-d", "-v", "threadtime", "-t", LOGCAT_LINES).redirectErrorStream(true).start()
        return process.inputStream.bufferedReader().use { it.readText() }.also { process.waitFor() }
    }

    private fun stamp(time: Long = System.currentTimeMillis()) =
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(Date(time))
}
