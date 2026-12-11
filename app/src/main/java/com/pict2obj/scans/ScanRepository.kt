package com.pict2obj.scans

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import com.pict2obj.capture.CaptureSettings
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.InputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

data class ScanSummary(
    val id: String,
    val directory: File,
    val photoCount: Int,
    val createdAt: Long,
    /** The 3D object was rebuilt by the PC app and imported back (pc/reconstruction.json). */
    val fromPc: Boolean = false,
)

class ScanRepository(context: Context) {
    private val appContext = context.applicationContext
    private val root: File = File(appContext.getExternalFilesDir(null) ?: appContext.filesDir, "scans")

    fun newScanDirectory(): File {
        val name = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        return File(root, name).apply { mkdirs() }
    }

    fun directory(scanId: String) = File(root, scanId)

    suspend fun list(): List<ScanSummary> = withContext(Dispatchers.IO) {
        // Folders starting with "." are imports in progress.
        root.listFiles { f -> f.isDirectory && !f.name.startsWith(".") }.orEmpty()
            .map { dir ->
                val count = File(dir, "images").listFiles { f -> f.extension == "jpg" }?.size ?: 0
                ScanSummary(dir.name, dir, count, dir.lastModified(), File(dir, ScanImporter.PC_MARKER).isFile)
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

    /** Copies files into the cache folder exposed by the FileProvider, named for the recipient. */
    fun copyForSharing(files: List<File>, prefix: String): List<File> {
        val shareDir = File(appContext.cacheDir, "share").apply {
            deleteRecursively()
            mkdirs()
        }
        return files.mapIndexed { i, file ->
            file.copyTo(File(shareDir, "${prefix}_${i + 1}.${file.extension}"), overwrite = true)
        }
    }

    /** Zips the scan into the cache folder exposed by the FileProvider. */
    suspend fun zipForSharing(scan: ScanSummary): File = withContext(Dispatchers.IO) {
        val shareDir = File(appContext.cacheDir, "share").apply {
            deleteRecursively()
            mkdirs()
        }
        DebugReport.writeSnapshot(appContext, scan.directory)
        val zip = File(shareDir, "${scan.id}.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { out ->
            // Saved 3D objects stay on the phone: only the selected one (mesh/objet.glb) goes in the zip.
            val objects = File(scan.directory, "mesh/objects")
            scan.directory.walkTopDown()
                .onEnter { it != objects }
                .filter { it.isFile && !it.name.endsWith(".tmp") }
                .forEach { file ->
                    out.putNextEntry(ZipEntry("${scan.id}/${file.relativeTo(scan.directory).path}"))
                    file.inputStream().use { it.copyTo(out) }
                    out.closeEntry()
                }
        }
        zip
    }

    /** Imports a scan zip (from this phone or completed by the PC app). See [ScanImporter]. */
    suspend fun importZip(input: InputStream, displayName: String?): ScanImporter.Result = withContext(Dispatchers.IO) {
        input.use { ScanImporter(root).import(it, displayName) }
    }

    /** Copies the printable marker sheet out of the assets so it can be opened / printed. */
    /** The printable sheet PDF of the format chosen in Settings, copied where it can be shared. */
    suspend fun markerSheetForSharing(): File = withContext(Dispatchers.IO) {
        val asset = CaptureSettings.sheetFormat(appContext).asset
        val file = File(File(appContext.cacheDir, "share").apply { mkdirs() }, asset)
        appContext.assets.open(asset).use { input -> file.outputStream().use { input.copyTo(it) } }
        file
    }
}
