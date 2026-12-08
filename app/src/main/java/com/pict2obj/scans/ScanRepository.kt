package com.pict2obj.scans

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

data class ScanSummary(val id: String, val directory: File, val photoCount: Int, val createdAt: Long)

class ScanRepository(context: Context) {
    private val appContext = context.applicationContext
    private val root: File = File(appContext.getExternalFilesDir(null) ?: appContext.filesDir, "scans")

    fun newScanDirectory(): File {
        val name = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        return File(root, name).apply { mkdirs() }
    }

    suspend fun list(): List<ScanSummary> = withContext(Dispatchers.IO) {
        root.listFiles { f -> f.isDirectory }.orEmpty()
            .map { dir ->
                val count = File(dir, "images").listFiles { f -> f.extension == "jpg" }?.size ?: 0
                ScanSummary(dir.name, dir, count, dir.lastModified())
            }
            .filter { it.photoCount > 0 }
            .sortedByDescending { it.id }
    }

    suspend fun delete(scan: ScanSummary) = withContext(Dispatchers.IO) {
        scan.directory.deleteRecursively()
    }

    suspend fun thumbnail(scan: ScanSummary): Bitmap? = withContext(Dispatchers.IO) {
        val first = File(scan.directory, "images").listFiles { f -> f.extension == "jpg" }
            ?.minByOrNull { it.name } ?: return@withContext null
        val bitmap = BitmapFactory.decodeFile(first.path, BitmapFactory.Options().apply { inSampleSize = 8 })
            ?: return@withContext null
        // Photos are stored in sensor (landscape) orientation; the app is used in portrait.
        Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, Matrix().apply { postRotate(90f) }, true)
    }

    /** Zips the scan into the cache folder exposed by the FileProvider. */
    suspend fun zipForSharing(scan: ScanSummary): File = withContext(Dispatchers.IO) {
        val shareDir = File(appContext.cacheDir, "share").apply {
            deleteRecursively()
            mkdirs()
        }
        val zip = File(shareDir, "${scan.id}.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { out ->
            scan.directory.walkTopDown().filter { it.isFile && !it.name.endsWith(".tmp") }.forEach { file ->
                out.putNextEntry(ZipEntry("${scan.id}/${file.relativeTo(scan.directory).path}"))
                file.inputStream().use { it.copyTo(out) }
                out.closeEntry()
            }
        }
        zip
    }
}
